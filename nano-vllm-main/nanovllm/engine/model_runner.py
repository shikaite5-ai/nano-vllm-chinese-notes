import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


# 负责在 GPU 上准备输入、运行模型并管理 KV Cache。
class ModelRunner:

    # 初始化当前 GPU 的模型、进程通信和运行缓存。
    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        # rank 是当前进程的 GPU 编号；world_size 是参与张量并行的 GPU 数量。
        self.config = config  # 保存引擎配置供后续方法使用
        hf_config = config.hf_config  # 取出模型结构配置并使用短变量名
        self.block_size = config.kvcache_block_size  # 记录每个 KV 缓存块包含的 token 数
        self.enforce_eager = config.enforce_eager  # 记录是否强制使用普通即时执行
        self.world_size = config.tensor_parallel_size  # 记录张量并行使用的进程数量
        self.rank = rank  # 记录当前进程在并行组中的编号
        self.event = event  # 保存进程间同步事件

        # NCCL 负责 GPU 间通信；set_device 让本进程后续 CUDA 操作落到对应 GPU。
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)  # 创建 NCCL 进程组让多张 GPU 可以通信
        torch.cuda.set_device(rank)  # 把当前进程绑定到编号相同的 GPU
        default_dtype = torch.get_default_dtype()  # 保存程序原来的默认浮点类型
        torch.set_default_dtype(hf_config.dtype)  # 把默认浮点类型改成模型权重类型
        torch.set_default_device("cuda")  # 让新建张量默认直接放到 GPU
        self.model = Qwen3ForCausalLM(hf_config)  # 根据配置创建 Qwen3 模型结构
        load_model(self.model, config.model)  # 把模型目录中的权重加载进模型
        self.sampler = Sampler()  # 创建负责选择下一个 token 的采样器
        self.warmup_model()  # 先用假数据运行模型完成预热
        self.allocate_kv_cache()  # 根据剩余显存创建 KV Cache
        if not self.enforce_eager:  # 普通模式下才需要准备 CUDA Graph
            self.capture_cudagraph()  # 捕获不同批大小的 Decode 计算图
        torch.set_default_device("cpu")  # 初始化结束后把默认设备改回 CPU
        torch.set_default_dtype(default_dtype)  # 恢复程序原来的默认浮点类型

        if self.world_size > 1:  # 只有多进程时才需要共享内存通信
            if rank == 0:  # 零号进程作为控制其他进程的主进程
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)  # 主进程创建一块一兆字节的共享内存
                dist.barrier()  # 等待所有进程都完成共享内存准备
            else:
                dist.barrier()  # 工作进程先等待主进程创建共享内存
                self.shm = SharedMemory(name="nanovllm")  # 工作进程按名称连接同一块共享内存
                self.loop()  # 工作进程进入持续接收命令的循环

    # 释放共享内存并结束当前运行器进程。
    def exit(self):
        if self.world_size > 1:  # 多进程模式先清理共享内存资源
            self.shm.close()  # 关闭当前进程持有的共享内存句柄
            dist.barrier()  # 等待所有进程都关闭共享内存句柄
            if self.rank == 0:  # 只有创建者才能删除共享内存名称
                self.shm.unlink()  # 主进程正式删除共享内存
        if not self.enforce_eager:  # 使用 CUDA Graph 时还要释放图对象
            del self.graphs, self.graph_pool  # 删除已捕获的计算图和共享内存池
        torch.cuda.synchronize()  # 等待此前提交的 GPU 工作全部完成
        dist.destroy_process_group()  # 销毁 NCCL 分布式进程组

    # 在子进程中等待主进程命令并执行对应方法。
    def loop(self):
        # 非主进程等待主进程发来的方法名和参数，再执行相同的模型步骤。
        while True:  # 工作进程不断等待下一条命令
            method_name, args = self.read_shm()  # 从共享内存读取方法名和参数
            self.call(method_name, *args)  # 按照方法名调用本对象中的方法
            if method_name == "exit":  # 收到退出命令后准备结束循环
                break  # 跳出循环并结束工作进程

    # 从共享内存读取主进程发送的请求对象。
    def read_shm(self):
        # Event 是进程同步信号；共享内存中先存数据长度，再存 pickle 序列化内容。
        assert self.world_size > 1 and self.rank > 0  # 确认只有非零号工作进程会读取命令
        self.event.wait()  # 阻塞等待主进程发出有新数据的信号
        n = int.from_bytes(self.shm.buf[0:4], "little")  # 读取前四个字节得到序列化数据长度
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])  # 反序列化得到方法名和全部参数
        self.event.clear()  # 清除信号以便等待下一条命令
        return method_name, args  # 把方法名和参数列表交给调用方

    # 把请求对象写入共享内存供其他进程读取。
    def write_shm(self, method_name, *args):
        # *args 收集任意数量的位置参数；主进程通知每个工作进程开始处理。
        assert self.world_size > 1 and self.rank == 0  # 确认只有零号主进程会写入命令
        data = pickle.dumps([method_name, *args])  # 把方法名和参数序列化成字节
        n = len(data)  # 计算序列化数据占用的字节数
        self.shm.buf[0:4] = n.to_bytes(4, "little")  # 把数据长度写到共享内存开头
        self.shm.buf[4:n+4] = data  # 紧接着写入真正的序列化数据
        for event in self.event:  # 依次通知每一个工作进程
            event.set()  # 设置事件表示共享内存中已有新命令

    # 在本进程或多个 GPU 进程上调用指定运行器方法。
    def call(self, method_name, *args):
        # getattr 根据字符串取得对象方法，例如 "run" 对应 self.run。
        if self.world_size > 1 and self.rank == 0:  # 多进程主进程需要先广播本次调用
            self.write_shm(method_name, *args)  # 把同一方法和参数写给工作进程
        method = getattr(self, method_name, None)  # 用字符串从当前对象中找到对应方法
        return method(*args)  # 展开参数并真正执行这个方法

    # 用虚拟输入预热模型并准备 CUDA Graph。
    def warmup_model(self):
        # 用假输入提前运行一次，初始化 CUDA 并估算随后 KV Cache 可用显存。
        torch.cuda.empty_cache()  # 释放 PyTorch 当前没有使用的显存缓存
        torch.cuda.reset_peak_memory_stats()  # 清零峰值显存统计以便重新测量
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len  # 取出单批 token 上限和模型长度上限
        seq_len = min(max_num_batched_tokens, max_model_len)  # 选择一次预热序列可以使用的长度
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)  # 计算预热时可以同时构造多少条序列
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]  # 创建内容全为零的假请求列表
        for seq in seqs:  # 逐条设置假请求本轮要处理的长度
            seq.num_scheduled_tokens = seq_len  # 让每条假请求都完整参与预热
        self.run(seqs, True)  # 按 Prefill 路径执行一次模型
        torch.cuda.empty_cache()  # 释放预热结束后不再需要的临时显存

    # 按模型层和可用显存创建 KV Cache 张量。
    def allocate_kv_cache(self):
        # KV 保存注意力层的 Key/Value；首维 2 分别放 K 与 V，第二维对应模型层。
        config = self.config  # 使用短变量名保存 引擎配置，引擎配置包括模型结构配置、KV 缓存块大小、最大批 token 数量等
        hf_config = config.hf_config  # 使用短变量名保存 模型结构配置，模型结构配置包括模型层数、隐藏维度、注意力头数等
        free, total = torch.cuda.mem_get_info()  # 查询当前 GPU 的 空闲显存 和 总显存
        used = total - free  # 用总显存减空闲显存得到已用显存
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]  # 读取 预热期间 的峰值已分配显存，该数值的用处是预测
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # 读取当前仍被张量占用的显存。在预热期间，模型会创建一些临时张量，这些张量在预热结束后可能还没有被释放，所以当前已分配显存可能比峰值显存还要大。
        num_kv_heads = hf_config.num_key_value_heads // self.world_size  # 计算当前 GPU 实际负责的 KV 头数量
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)  # 计算每个注意力头的维度，如果模型结构配置中没有 head_dim 属性，则用隐藏维度除以注意力头数来计算
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize  # 计算一个 KV 块在所有层中占用的字节数 = 2（K 和 V）* 层数 * 块大小 * KV 头数 * 每个头的维度 * 数据类型字节数
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes  # 用允许使用的剩余显存计算可创建块数
        assert config.num_kvcache_blocks > 0  # 没有可用 KV 块时立即报告配置或显存错误
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)  # 创建 KV Cache 张量，首维 2 分别放 K 与 V，第二维对应模型层，第三维对应 KV 块，第四维是块大小，第五维是 KV 头数，第六维是每个头的维度
        layer_id = 0  # 初始化层编号为零
        for module in self.model.modules():  # 遍历模型中的所有子模块，子模块意思是模型中包含的层、块、子网络等组成部分
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):  # 找到带有 K Cache 和 V Cache 的注意力模块
                module.k_cache = self.kv_cache[0, layer_id]  # 把本层 K Cache 指向大张量中的对应切片
                module.v_cache = self.kv_cache[1, layer_id]  # 把本层 V Cache 指向大张量中的对应切片
                layer_id += 1  # 继续绑定下一层的缓存切片

    # 把各请求的块表整理成 GPU 可读的张量。
    def prepare_block_tables(self, seqs: list[Sequence]):
        # 每条请求的块数不同；用 -1 补齐为矩形张量，方便 GPU 内核读取。
        max_len = max(len(seq.block_table) for seq in seqs)  # 找到本批请求中最长的块表长度
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]  # 用负一补齐较短块表形成规则二维列表
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 把块表复制成 GPU 上的整数张量
        return block_tables  # 返回整理好的二维块表张量

    # 拼接提示词并构造 Prefill 阶段的模型输入和上下文。
    def prepare_prefill(self, seqs: list[Sequence]):
        # 将多条不同长度输入拼成一维 token 张量；累积长度数组记录各条序列边界。
        input_ids = []  # 创建保存本轮 token ID 的普通列表
        positions = []  # 创建保存每个 token 位置编号的列表
        cu_seqlens_q = [0]  # Query 累积长度从零开始
        cu_seqlens_k = [0]  # Key 累积长度从零开始
        max_seqlen_q = 0  # 记录本批最长 Query 长度
        max_seqlen_k = 0  # 记录本批最长 Key 长度
        slot_mapping = []  # 记录每个新 token 应写入的缓存位置
        block_tables = None  # 默认不使用前缀缓存块表
        for seq in seqs:  # 逐条整理本轮被调度的请求。
            start = seq.num_cached_tokens  # 已缓存 token 之前的部分不再重复计算，因为它们已经在 KV Cache 中了
            seqlen_q = seq.num_scheduled_tokens  # 本轮要处理的 Query token 数量
            end = start + seqlen_q  # 计算本轮处理区间的右边界
            seqlen_k = end  # Key 的长度等于 Query 的长度加上前缀缓存的长度
            input_ids.extend(seq[start:end])  # 把本轮要处理的 token ID 追加到合并列表
            positions.extend(range(start, end))  # 追加这些 token 对应的 位置编号
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)  # 记录下一条 Query 在合并张量中的起点
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)  # 记录下一条 Key 在合并张量中的起点
            max_seqlen_q = max(seqlen_q, max_seqlen_q)  # 更新本批 Query 的最大长度
            max_seqlen_k = max(seqlen_k, max_seqlen_k)  # 更新本批 Key 的最大长度
            if not seq.block_table:    # warmup；预热请求没有真实缓存块
                continue  # 直接处理下一条请求
            start_block = start // self.block_size  # 计算本轮起点落在哪个 逻辑块
            end_block = (end + self.block_size - 1) // self.block_size  # 向上取整得到本轮结束后的 逻辑块位置
            for i in range(start_block, end_block):  # 逐个处理本轮涉及的 逻辑块
                slot_start = seq.block_table[i] * self.block_size  # 计算当前物理块在 KV Cache 中的起始槽位
                if i == start_block:  # 首块可能从块中间开始写入
                    slot_start += start % self.block_size  # 跳过首块中已经缓存的 token
                if i != end_block - 1:  # 非末块会一直写到整个块的结尾
                    slot_end = seq.block_table[i] * self.block_size + self.block_size  # 计算完整物理块的结束槽位
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size  # 末块只写到当前序列真正结束的位置
                slot_mapping.extend(range(slot_start, slot_end))  # 把连续缓存槽位追加到映射列表
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache；Key 比 Query 长说明正在复用前缀缓存
            block_tables = self.prepare_block_tables(seqs)  # 获取当前批次每条请求的物理块编号表，供 Prefill 注意力读取 KV Cache，此时 KV Cache 中只有前缀缓存的内容。
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 把合并 token ID 异步复制到 GPU
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 把位置编号异步复制到 GPU
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 把 Query 累积长度异步复制到 GPU
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 把 Key 累积长度异步复制到 GPU
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 把缓存写入位置异步复制到 GPU
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)  # 保存 Prefill 注意力本轮需要的全部元数据
        return input_ids, positions  # 返回模型前向所需的 token 和位置张量

    # 整理 Decode 阶段每条请求的最新 token 和缓存元数据。
    def prepare_decode(self, seqs: list[Sequence]):
        # Decode 每条请求只送入最新 token，同时准备历史长度和 KV 块索引。
        input_ids = []  # 创建每条请求最新 token 的列表
        positions = []  # 创建最新 token 的位置列表
        slot_mapping = []  # 创建新 KV 应写入的缓存位置列表
        context_lens = []  # 创建每条请求当前上下文长度列表
        for seq in seqs:  # 逐条整理正在 Decode 的请求
            input_ids.append(seq.last_token)  # Decode 每条请求只输入最后一个 token
            positions.append(len(seq) - 1)  # 最后一个 token 的位置是序列长度减一
            context_lens.append(len(seq))  # 记录注意力可读取的完整上下文长度
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)  # **计算最后一个 token 在物理缓存中的槽位
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 把最新 token ID 异步复制到 GPU
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 把最新 token 的位置异步复制到 GPU
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 把缓存槽位映射异步复制到 GPU
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 把上下文长度异步复制到 GPU
        block_tables = self.prepare_block_tables(seqs)  # 把各请求的物理块编号整理成二维张量
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)  # 保存 Decode 注意力本轮需要的元数据
        return input_ids, positions  # 返回模型前向所需的 token 和位置张量

    # 为当前批次构造逐请求的采样温度张量。
    def prepare_sample(self, seqs: list[Sequence]):
        # Python 数字列表转换成 GPU 张量，供采样器按请求温度缩放 logits。
        temperatures = [seq.temperature for seq in seqs]  # 从每条请求中取出各自的采样温度
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)  # 把温度列表异步复制为 GPU 浮点张量
        return temperatures  # 返回采样器需要的温度张量

    # 设置批次上下文并执行模型前向计算。
    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # inference_mode 关闭梯度记录；Decode 可重放固定形状的 CUDA Graph 减少调度开销。
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:  # Prefill、大批量或即时模式直接执行模型
            return self.model.compute_logits(self.model(input_ids, positions))  # 先算隐藏状态再通过 LM Head 得到 logits
        else:
            bs = input_ids.size(0)  # 取得当前 Decode 批次的真实请求数量
            context = get_context()  # 读取 prepare_decode 刚设置的上下文
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]  # 选择第一个不小于真实批大小的已捕获图
            graph_vars = self.graph_vars  # 取得 CUDA Graph 共用的固定输入输出张量
            graph_vars["input_ids"][:bs] = input_ids  # 把真实 token 复制到固定输入张量前部
            graph_vars["positions"][:bs] = positions  # 把真实位置复制到固定输入张量前部
            graph_vars["slot_mapping"].fill_(-1)  # 先把未使用的缓存槽位置为负一
            graph_vars["slot_mapping"][:bs] = context.slot_mapping  # 写入真实请求对应的缓存槽位
            graph_vars["context_lens"].zero_()  # 先把未使用的上下文长度清零
            graph_vars["context_lens"][:bs] = context.context_lens  # 写入真实请求的上下文长度
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables  # 把真实块表复制到固定形状张量左上角
            graph.replay()  # 重放已经捕获好的 GPU 操作
            return self.model.compute_logits(graph_vars["outputs"][:bs])  # 只取真实批次输出并计算最终 logits

    # 准备本轮输入、运行模型并采样得到新 token。
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # 准备输入、执行前向计算、采样 token；上下文只在本次模型调用期间有效。
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)  # 根据阶段选择 Prefill 或 Decode 输入准备方法
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None  # 只有主进程需要准备温度并执行采样，主进程的意思是 rank 为零的进程（多卡并行里的主卡）
        logits = self.run_model(input_ids, positions, is_prefill)  # 运行模型得到词表中每个 token 的分数，数值越大表示该 token 越可能被采样，“被采样”意思是在下一步生成中被选中作为输出 token
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None  # 主进程采样并转成普通 Python 列表
        reset_context()  # 清除本轮注意力上下文，清除的内容包括 slot_mapping、context_lens、block_tables 等，避免影响下一轮模型调用
        return token_ids  # 返回每条请求采样出的 token ID，以上过程走完了数个请求的 prefill 和 decode 阶段

    # 为常见批次大小捕获并保存可复用的 CUDA Graph。
    @torch.inference_mode()
    def capture_cudagraph(self):
        # 预先捕获若干批大小的 Decode 操作，之后 graph.replay 可重放这些 GPU 操作。
        config = self.config  # 使用短变量名保存引擎配置
        hf_config = config.hf_config  # 使用短变量名保存模型结构配置
        max_bs = min(self.config.max_num_seqs, 512)  # CUDA Graph 最多为 512 条请求准备
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size  # 计算单条请求块表可能需要的最大列数
        input_ids = torch.zeros(max_bs, dtype=torch.int64)  # 创建固定形状的 token 输入缓冲区
        positions = torch.zeros(max_bs, dtype=torch.int64)  # 创建固定形状的位置输入缓冲区
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)  # 创建固定形状的缓存槽位缓冲区
        context_lens = torch.zeros(max_bs, dtype=torch.int32)  # 创建固定形状的上下文长度缓冲区
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)  # 创建固定形状的块表缓冲区
        outputs = torch.zeros(max_bs, hf_config.hidden_size)  # 创建固定形状的模型输出缓冲区
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))  # 列出要预先捕获的常用批大小
        self.graphs = {}  # 创建批大小到 CUDA Graph 的映射字典
        self.graph_pool = None  # 开始时还没有可复用的图内存池

        for bs in reversed(self.graph_bs):  # 从大批次到小批次依次捕获
            graph = torch.cuda.CUDAGraph()  # 为当前批大小创建一个 CUDA Graph 对象
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])  # 把当前缓冲区切片写入 Decode 上下文
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup；先运行一次来预热当前批大小
            with torch.cuda.graph(graph, self.graph_pool):  # 进入 CUDA Graph 捕获环境
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture；把当前模型操作记录进计算图
            if self.graph_pool is None:  # 第一次捕获后保存图使用的内存池
                self.graph_pool = graph.pool()  # 取得并保存可供后续图复用的内存池
            self.graphs[bs] = graph  # 按批大小保存捕获完成的图
            torch.cuda.synchronize()  # 等待当前图捕获相关 GPU 工作完成
            reset_context()  # 清除当前批大小使用的上下文

        self.graph_vars = dict(  # 把固定缓冲区集中保存在一个字典中
            input_ids=input_ids,  # 保存 token 输入缓冲区
            positions=positions,  # 保存位置输入缓冲区
            slot_mapping=slot_mapping,  # 保存缓存槽位缓冲区
            context_lens=context_lens,  # 保存上下文长度缓冲区
            block_tables=block_tables,  # 保存块表缓冲区
            outputs=outputs,  # 保存模型输出缓冲区
        )
