import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


# 把分词、调度、模型运行和结果收集串成完整的生成引擎。
class LLMEngine:

    # 加载配置、模型运行器、分词器和调度器。
    def __init__(self, model, **kwargs):
        # fields(Config) 读取 dataclass 字段；只把认识的关键字参数传给配置对象。
        config_fields = {field.name for field in fields(Config)}  # 收集 Config 支持的参数名
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}  # 过滤掉不属于引擎配置的参数
        config = Config(model, **config_kwargs)  # 创建并检查引擎配置
        Sequence.block_size = config.kvcache_block_size  # 让所有 Sequence 使用相同的块大小
        self.ps = []  # 保存子进程对象
        self.events = []  # 保存进程间通知事件
        # spawn 启动独立 Python 进程；rank 0 是主进程，其余进程各负责一张 GPU。
        ctx = mp.get_context("spawn")  # 选择 spawn 方式创建新进程
        for i in range(1, config.tensor_parallel_size):  # 为除主卡外的每张 GPU 创建进程
            event = ctx.Event()  # 创建该子进程的唤醒事件
            process = ctx.Process(target=ModelRunner, args=(config, i, event))  # 指定子进程运行 ModelRunner
            process.start()  # 真正启动子进程
            self.ps.append(process)  # 保存进程以便退出时等待
            self.events.append(event)  # 保存事件以便主进程通知它
        self.model_runner = ModelRunner(config, 0, self.events)  # 主进程使用 rank 0 创建模型运行器
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)  # 从模型目录加载分词器
        config.eos = self.tokenizer.eos_token_id  # 把结束符编号写入配置
        self.scheduler = Scheduler(config)  # 创建请求调度器
        atexit.register(self.exit)  # 程序退出时自动清理资源

    # 通知模型子进程退出并等待它们结束。
    def exit(self):
        self.model_runner.call("exit")  # 通知所有模型进程退出
        del self.model_runner  # 删除主进程中的模型运行器
        for p in self.ps:  # 逐个处理子进程
            p.join()  # 等待子进程完全结束

    # 把文本或 token ID 转成一条待调度请求。
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 联合类型注解 a | b 表示输入可以是字符串，也可以是 token ID 列表。
        if isinstance(prompt, str):  # 字符串提示词需要先分词
            prompt = self.tokenizer.encode(prompt)  # 把文本编码成 token ID
        seq = Sequence(prompt, sampling_params)  # 把输入包装成 Sequence 对象，sampling_params包含采样参数和生成长度等信息
        self.scheduler.add(seq)  # 把请求放入等待队列

    # 执行一轮调度、模型推理和请求状态更新。
    def step(self):
        # 每一步先由调度器挑选工作，再交给模型执行，最后更新请求状态。请求状态是指每条请求的已生成 token、是否结束等信息。
        seqs, is_prefill = self.scheduler.schedule()  # 取得本轮要执行的请求
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)  # 正数统计 Prefill token，负数统计 Decode 请求（本就是一个 token 一个 token ）。当 is_prefill 为 True 时，num_tokens 是本轮所有请求的总 token 数；否则 num_tokens 是本轮请求数的负数。
        token_ids = self.model_runner.call("run", seqs, is_prefill)  # 让模型为本轮请求生成下一个 token，call 内参数的意思是：调用模型运行器的 run 方法，传入本轮请求和是否是 Prefill 阶段的标志。返回值 token_ids 是模型生成的 token ID 列表。
        self.scheduler.postprocess(seqs, token_ids, is_prefill)  # 把模型结果写回请求并更新状态
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]  # 只收集本轮已经结束的请求
        return outputs, num_tokens  # 同时返回结果和吞吐量计数

    # 判断是否所有请求都已处理完成。
    def is_finished(self):
        return self.scheduler.is_finished()  # 队列都为空时生成结束

    # 批量提交提示词并循环生成，直到请求全部结束。
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 标量采样参数会复用给每条输入；列表形式允许每条输入使用不同参数。
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)  # 创建生成进度条
        if not isinstance(sampling_params, list):  # 单个参数需要扩展到所有请求，isinstance(要检查的对象, 类型) 是类型检查函数
            sampling_params = [sampling_params] * len(prompts)  # 列表乘法会重复引用同一个只读参数对象
        for prompt, sp in zip(prompts, sampling_params):  # 把提示词和采样参数逐一配对，prompts和sampling_params中内容本就是一一对应的
            self.add_request(prompt, sp)  # 逐条加入调度器
        outputs = {}  # 按请求编号保存最终输出
        prefill_throughput = decode_throughput = 0.  # 初始化两种阶段的吞吐量
        # 一直运行到等待队列和运行队列都清空。
        while not self.is_finished():  # 只要还有请求就继续执行
            t = perf_counter()  # 记录本轮开始时间
            output, num_tokens = self.step()  # 执行一次调度和模型计算
            if num_tokens > 0:  # 正数表示本轮是 Prefill
                prefill_throughput = num_tokens / (perf_counter() - t)  # 计算每秒处理的提示词 token 数，目的是统计吞吐量来显示
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)  # 负数表示本轮是 Decode
            pbar.set_postfix({  # 更新进度条右侧的速度信息
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:  # 遍历本轮完成的请求
                outputs[seq_id] = token_ids  # 按请求编号保存生成 token
                pbar.update(1)  # 进度条完成数量加一
        pbar.close()  # 关闭进度条
        # 请求可能不同批次完成；按递增请求 ID 排序，恢复输入顺序。
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]  # 按请求编号恢复输入顺序
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]  # 把 token 同时转成文本并保留原编号
        return outputs  # 返回所有请求的结果
