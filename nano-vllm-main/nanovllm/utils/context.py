from dataclasses import dataclass
import torch


# 保存当前批次供各注意力层读取的运行上下文信息。
@dataclass(slots=True)
class Context:
    # 保存本轮注意力需要的批次元数据；避免把许多参数逐层传入每个模块。
    is_prefill: bool = False  # 标记当前是否处于 Prefill 阶段
    cu_seqlens_q: torch.Tensor | None = None  # 保存 Query 的累积序列边界
    cu_seqlens_k: torch.Tensor | None = None  # 保存 Key 的累积序列边界
    max_seqlen_q: int = 0  # 保存本批最长 Query 长度
    max_seqlen_k: int = 0  # 保存本批最长 Key 长度
    slot_mapping: torch.Tensor | None = None  # 保存新 K/V 的缓存写入位置
    context_lens: torch.Tensor | None = None  # 保存每条 Decode 请求的上下文长度
    block_tables: torch.Tensor | None = None  # 保存逻辑块到物理块的映射表

_CONTEXT = Context()  # 创建默认的空运行上下文

# 取出当前模型运行批次的上下文对象。
def get_context():
    # 读取当前全局上下文；模型运行器在调用模型前负责设置它。
    return _CONTEXT  # 返回当前模块级运行上下文

# 设置当前批次的注意力计算元数据。
def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    # global 声明表示这里要替换模块级变量，而不是创建同名局部变量。
    global _CONTEXT  # 声明下面修改的是模块级变量
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)  # 用本轮参数创建并替换运行上下文

# 清除当前批次上下文，避免影响下一次运行。
def reset_context():
    # 清空本轮数据，防止下一批次意外读取过期的序列信息。
    global _CONTEXT  # 声明下面修改的是模块级变量
    _CONTEXT = Context()  # 重新创建空上下文完成清理
