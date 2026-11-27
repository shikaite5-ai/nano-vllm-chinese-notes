# Nano-vLLM 源码阅读指南

这份指南面向刚开始阅读推理框架源码的读者。建议先弄清楚“一条请求如何变成一串 token”，再逐步进入 GPU、缓存和并行实现。项目源码在 `nano-vllm-main/` 目录中；项目自带的说明仍在该目录下的 `README.md`。

Nano-vLLM 是一个用于学习推理引擎设计的小型实现，包含请求调度、KV Cache、前缀缓存、张量并行和 CUDA Graph 等机制。它有助于理解 vLLM 一类框架的核心思路，但不是 vLLM 的完整源码，也不应把两者的所有实现细节视为相同。

## 先建立整体图景

从一次 `generate` 调用开始，主路径大致如下：

```text
example.py
  -> LLM / LLMEngine.generate
  -> add_request：文字转 token，创建 Sequence
  -> Scheduler.schedule：挑选本轮要运行的请求
  -> ModelRunner.run：整理 GPU 输入并运行模型
  -> Qwen3ForCausalLM / Qwen3Model：计算隐藏状态和 logits
  -> Sampler：从 logits 选出下一个 token
  -> Scheduler.postprocess：更新请求，检查是否完成
```

循环执行直到所有请求完成。最值得反复对照的是 `LLMEngine.step`：它把“调度、运行、后处理”串成一次引擎迭代。

## 推荐阅读顺序

1. `nano-vllm-main/example.py`：先看最小使用示例。关注模型路径、tokenizer、聊天模板、采样参数和 `generate` 的输入输出。
2. `nano-vllm-main/nanovllm/llm.py`、`sampling_params.py`、`config.py`：了解公开 API、生成选项和配置从哪里来。
3. `nano-vllm-main/nanovllm/engine/llm_engine.py`：阅读 `generate`、`add_request` 和 `step`。先掌握主循环，不要急着追每个底层函数。
4. `nano-vllm-main/nanovllm/engine/sequence.py`：理解一个请求如何保存 token、状态、采样选项和 KV 块编号。
5. `nano-vllm-main/nanovllm/engine/scheduler.py`：对比 `schedule` 与 `postprocess`，理解请求如何在等待、运行、完成之间切换，以及 Prefill 和 Decode 的区别。
6. `nano-vllm-main/nanovllm/engine/block_manager.py`：了解固定大小 KV 块的分配、释放、引用计数和前缀哈希复用。
7. `nano-vllm-main/nanovllm/engine/model_runner.py`：先看 `run`，再看 `prepare_prefill`、`prepare_decode` 和 `allocate_kv_cache`。CUDA Graph、多进程和共享内存可以第二遍再细读。
8. `nano-vllm-main/nanovllm/models/qwen3.py`：从 `Qwen3ForCausalLM` 向下看 `Qwen3Model`、`Qwen3DecoderLayer`、注意力和 MLP，建立 Transformer 前向计算的结构图。
9. `nano-vllm-main/nanovllm/layers/`：按 `layernorm.py`、`rotary_embedding.py`、`linear.py`、`attention.py`、`activation.py`、`embed_head.py`、`sampler.py` 的顺序读基础算子和并行层。
10. `nano-vllm-main/nanovllm/utils/context.py`、`utils/loader.py`：最后看批次元数据如何传到注意力层，以及模型权重如何映射到参数。
11. `nano-vllm-main/bench.py`：理解基准输入如何构造，以及预热、计时和吞吐率统计。

## 建议带着这些问题阅读

- 一条请求从字符串到 token ID，经过哪些对象？生成结果怎样回到原来的请求顺序？
- Prefill 为什么一次处理提示词中的多个 token，而 Decode 通常每条请求每轮处理一个 token？
- `Sequence.block_table` 如何把逻辑 token 块映射到 KV Cache 中的物理块？
- 为什么完成请求时要减少块引用计数，而不是无条件马上销毁块？
- `ModelRunner` 如何把 Python 列表整理成 GPU 张量，注意力层又如何取得本轮上下文？
- 张量并行的线性层分别沿输入维度或输出维度切分时，哪些结果需要跨 GPU 汇总？
- 性能优化减少了什么开销？它们增加了哪些形状、设备或同步方面的限制？

## 阅读 Python 时可留意的写法

- `list[int]`、`torch.Tensor | None` 是类型标注，说明数据预期形态；通常不负责自动转换数据。
- `@property` 让方法像属性一样读取；`@dataclass` 自动生成常见的数据类方法。
- `@torch.inference_mode()` 关闭推理时不需要的梯度记录；`@torch.compile` 请求 PyTorch 编译函数以减少执行开销。
- `nn.Module` 是 PyTorch 模型组件的基础类。子模块赋值到 `self` 后，会被模型参数遍历和权重保存机制发现。
- `nn.Parameter` 表示可训练/可加载的模型参数；`torch.Tensor` 则是一般张量数据。
- `deque` 是适合队首/队尾操作的双端队列；`dict` 常用于从哈希或编号快速查找对象；`set` 用于快速判断元素是否存在。
- `yield`（本项目未大量使用）、装饰器、上下文管理器和特殊方法是 Python 常见机制。遇到不熟悉的写法时，可先查它定义的行为，再回到调用处看数据如何流动。

## 术语速查

- **Token**：模型处理的离散整数单位，不一定等于一个汉字或一个单词。
- **Logits**：模型为词表中每个候选 token 给出的未归一化分数。
- **Prefill**：读取提示词并建立其注意力 KV 状态的阶段。
- **Decode**：基于已有 KV 状态逐步生成后续 token 的阶段。
- **KV Cache**：缓存注意力计算产生的 Key 和 Value，避免每生成一个 token 都重算完整历史。
- **Block / block table**：KV Cache 的固定大小内存块，以及请求到这些物理块的映射表。
- **前缀缓存**：不同请求具有相同完整 token 块前缀时，尝试复用已有 KV 块。
- **张量并行**：把模型张量切分到多张 GPU 上协同计算；需要通信操作合并各卡的结果。
- **CUDA Graph**：记录一组固定形状的 GPU 操作以便重复执行，通常减少 Python 与 CPU 发起操作的开销。
- **Triton Kernel**：用 Triton 编写并由编译器生成的 GPU 内核；`attention.py` 中写缓存的函数属于这一类。

## 运行与调试注意事项

- 先检查项目自带的 `nano-vllm-main/README.md` 和 `pyproject.toml`，确认依赖、模型路径和安装方式。示例中的模型路径是作者机器上的示例，需要换成你自己的模型目录。
- 这不是只依赖 CPU 就能运行的普通 Python 示例。执行路径依赖 PyTorch CUDA、NCCL、Triton 和 FlashAttention；没有匹配的 GPU 软件环境时，导入或运行可能失败。
- 建议第一次运行使用 `enforce_eager=True`、单卡和较小请求，先理解数据流。CUDA Graph、多卡张量并行和大批量压测放到后面尝试。
- `max_num_batched_tokens`、`max_num_seqs`、上下文长度和 KV 块数都会影响显存占用。显存不足时，先缩小批次、序列长度或生成长度。
- 本项目包含 GPU 内核、分布式通信与硬件相关优化。追踪问题时，先确认张量的形状、设备、dtype 和所在 rank，再检查高层 Python 控制流。
- 注释用于辅助理解，不保证覆盖所有边界条件。遇到疑问时，以实际调用关系、张量形状和测试/运行结果为准。
- 推荐采用“先读主流程、再追一个函数、最后回到主流程”的方式。不要试图第一次就理解每个 Triton 内核或 CUDA Graph 细节。

## 可以尝试的小练习

1. 在纸上画出 `generate` 一轮循环中 `Sequence` 的状态变化。
2. 用一个短提示词，手算 `num_blocks`、`last_block_num_tokens` 和块表的含义。
3. 对照 `prepare_prefill` 与 `prepare_decode`，列出两阶段输入张量各自的形状和用途。
4. 暂时只阅读代码，不修改逻辑：追踪一个采样出的 token 如何被追加到请求，并在下一轮成为模型输入。
5. 学完 Nano-vLLM 后再去看 vLLM 对应概念的实现，比较职责划分和工程化差异；不要假设两边文件结构或算法细节一一对应。
