import os
from dataclasses import dataclass
from transformers import AutoConfig


# 集中保存模型推理引擎运行参数的配置类。
@dataclass(slots=True)
class Config:
    # 集中保存引擎配置；hf_config 是从模型目录读取的模型结构信息。
    model: str  # 模型目录是创建引擎时必须提供的参数
    # 1 batch 有 n 条 seq（请求）；1 seq 有 m 个 token；1 batch 的总 token 数 = n * m。
    max_num_batched_tokens: int = 16384  # 限制单次调度最多处理的 token 数
    max_num_seqs: int = 512  # 限制一次最多同时运行的请求数
    max_model_len: int = 4096  # 限制单条请求允许达到的总长度
    gpu_memory_utilization: float = 0.9  # 限制引擎最多使用多少比例的 GPU 显存
    tensor_parallel_size: int = 1  # 设置张量并行使用的 GPU 数量
    enforce_eager: bool = False  # 决定是否关闭 CUDA Graph 优化
    hf_config: AutoConfig | None = None  # 稍后保存 Hugging Face 模型结构配置
    eos: int = -1  # 稍后保存模型的结束 token ID
    kvcache_block_size: int = 256  # 设置每个 KV Cache 块的 token 数
    num_kvcache_blocks: int = -1  # 初始化后保存可分配的 KV Cache 块数

    # 在配置创建后检查参数，并读取模型本身的结构配置。
    def __post_init__(self):
        # assert 是运行时断言：条件不成立就立即报错，避免错误配置继续运行。
        assert os.path.isdir(self.model)  # 确认模型路径确实是一个目录
        assert self.kvcache_block_size % 256 == 0  # 确认块大小满足底层内核的对齐要求
        assert 1 <= self.tensor_parallel_size <= 8  # 限制本项目支持的张量并行规模
        self.hf_config = AutoConfig.from_pretrained(
            self.model)  # 从模型目录读取 Hugging Face 配置
        # 模型自身的位置上限可能更小，因此配置取两者中的较小值。
        self.max_model_len = min(
            self.max_model_len,
            self.hf_config.max_position_embeddings)  # 把允许长度限制在模型位置编码上限内
