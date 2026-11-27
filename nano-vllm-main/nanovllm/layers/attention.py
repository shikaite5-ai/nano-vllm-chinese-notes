import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


# 由 GPU 并行程序把每个 token 的 Key 和 Value 写入指定缓存槽位。
@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    # Triton JIT 会把这个 Python 风格的函数编译成 GPU 内核；每个程序处理一个 token。
    idx = tl.program_id(0)  # 取得当前 GPU 程序负责的 token 编号
    slot = tl.load(slot_mapping_ptr + idx)  # 读取该 token 应写入的缓存槽位
    if slot == -1: return  # 负一表示这个 token 不需要写入缓存
    key_offsets = idx * key_stride + tl.arange(0, D)  # 计算当前 token 的 Key 数据地址范围
    value_offsets = idx * value_stride + tl.arange(0, D)  # 计算当前 token 的 Value 数据地址范围
    key = tl.load(key_ptr + key_offsets)  # 从显存读取当前 token 的 Key 向量
    value = tl.load(value_ptr + value_offsets)  # 从显存读取当前 token 的 Value 向量
    cache_offsets = slot * D + tl.arange(0, D)  # 计算目标缓存槽位的地址范围
    tl.store(k_cache_ptr + cache_offsets, key)  # 把 Key 向量写入 K Cache
    tl.store(v_cache_ptr + cache_offsets, value)  # 把 Value 向量写入 V Cache


# 检查张量布局并启动 GPU 内核（ ↑ store_kvcache_kernel）写入 KV Cache。
def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # 外层 Python 函数检查张量布局，再按 token 数启动对应数量的 GPU 程序。
    N, num_heads, head_dim = key.shape  # 从 Key 形状中取出 token 数、头数和头维度
    D = num_heads * head_dim  # 计算每个 token 的所有 KV 头总元素数
    assert key.stride(-1) == 1 and value.stride(-1) == 1  # `stride(-1) == 1` 表示沿最后一维移动时，内存地址跨过的元素数为 1 ，即每个头内部的数据在内存中连续
    assert key.stride(1) == head_dim and value.stride(1) == head_dim  # 维度 1 是头的维度，确认相邻 KV 头在内存中紧挨着
    assert k_cache.stride(1) == D and v_cache.stride(1) == D  # 确认缓存中相邻槽位的跨度符合预期
    assert slot_mapping.numel() == N  # numel 返回张量中元素数量，确认每个 token 都有一个槽位编号
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)  # 启动 N 个 Triton 程序并行写入缓存


# 根据当前批次上下文执行注意力计算并读取或写入 KV Cache。
class Attention(nn.Module):

    # 保存头数、缩放系数并初始化缓存占位张量。
    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.num_heads = num_heads  # 记录当前 GPU 的 Query 头数
        self.head_dim = head_dim  # 记录每个头的维度
        self.scale = scale  # 记录注意力分数缩放系数
        self.num_kv_heads = num_kv_heads  # 记录当前 GPU 的 KV 头数
        self.k_cache = self.v_cache = torch.tensor([])  # 先用空张量占位等待运行器绑定真实缓存

    # 根据 Prefill 或 Decode 上下文计算注意力输出。
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # 当前批次信息通过 Context 传入；Prefill 与 Decode 使用不同的 FlashAttention 接口。
        context = get_context()  # 读取模型运行器设置的本轮批次上下文
        k_cache, v_cache = self.k_cache, self.v_cache  # 取得当前注意力层绑定的 K/V 缓存
        if k_cache.numel() and v_cache.numel():  # 缓存已经分配时才写入本轮新 K/V
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)  # 按槽位映射把本轮 K/V 写入缓存
        if context.is_prefill:  # 根据上下文选择 Prefill 计算路径
            # Prefill 处理整段提示词；Decode 读取历史缓存，只追加本轮新的 K/V。
            if context.block_tables is not None:    # prefix cache；前缀缓存会使用块表读取 K/V
                k, v = k_cache, v_cache  # 让 K 和 V 指向包含历史内容的缓存
            o = flash_attn_varlen_func(q, k, v,  # 对不同长度的提示词批量执行 FlashAttention
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode；Decode 阶段使用缓存版注意力
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,  # 给 Query 增加长度为一的序列维度并读取 KV Cache
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o  # 返回注意力输出
