from functools import lru_cache
import torch
from torch import nn


# 把旋转位置编码应用到 Query 和 Key 张量。
# 也就是进行了如下计算：
# [x1 x2] [cosθ  sinθ] = [cosθ sinθ]
#          -sinθ cosθ
# 即对 [x1 x2] 旋转了 θ 角度
def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # 把向量分成两半并做旋转变换；cos/sin 编码 token 的位置。
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)  # 把 浮点输入 沿最后一维平均拆成两半
    y1 = x1 * cos - x2 * sin  # 计算旋转后向量的前半部分
    y2 = x2 * cos + x1 * sin  # 计算旋转后向量的后半部分
    return torch.cat((y1, y2), dim=-1).to(x.dtype)  # 拼回完整向量并恢复原数据类型


# 生成并应用旋转位置编码，让注意力感知 token 位置。
class RotaryEmbedding(nn.Module):

    # 根据头维度和位置上限预先生成旋转频率。
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        # 预先为最大位置范围计算 cos/sin，推理时按 positions 查表而不是重复计算。
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.head_size = head_size  # 记录注意力头维度
        assert rotary_dim == head_size  # 当前实现要求整个头维度都参与旋转
        inv_freq = 1.0 / (
            base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) /
                   rotary_dim))  # 计算每一对维度使用的旋转频率 = 1 / [base^(2i/d)]
        t = torch.arange(
            max_position_embeddings, dtype=torch.float
        )  # 生成从零到最大位置的位置编号，即 [0,1,2,3,4,...]，每个数代表一个 token 在序列里的位置
        freqs = torch.einsum(
            "i,j -> ij", t,
            inv_freq)  # 把位置和频率组合成每个位置的角度，得到角度表 freqs[m,i]=θ_{m,i}
        cos = freqs.cos()  # 预先计算全部角度的余弦
        sin = freqs.sin()  # 预先计算全部角度的正弦
        cache = torch.cat(
            (cos, sin), dim=-1).unsqueeze_(1)  # 拼接余弦正弦，并增加一个维度，供后续按位置快速查表和广播使用
        self.register_buffer("cos_sin_cache", cache,
                             persistent=False)  # 把查表缓存注册为不保存到 checkpoint 的缓冲区

    # 按 token 位置旋转 Query 和 Key 向量。
    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # positions 是每个 token 的位置编号；Query 和 Key 使用相同的位置旋转。
        cos_sin = self.cos_sin_cache[positions]  # 按本批 token 的位置编号查询余弦正弦
        cos, sin = cos_sin.chunk(2, dim=-1)  # 把查询结果重新拆成余弦和正弦
        # 以下，对位置 m ∈ 0~max 的 Q 与 K 执行 Qm' = RoPE(Qm, m), Km' = RoPE(Km, m)
        query = apply_rotary_emb(query, cos, sin)  # 对 Query 应用旋转位置编码
        key = apply_rotary_emb(key, cos, sin)  # 对 Key 应用同样的位置编码
        return query, key  # 返回旋转后的 Query 和 Key


# 按给定配置创建或复用旋转位置编码模块。
@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    # lru_cache(1) 缓存最近一次创建的实例，避免重复生成相同位置编码表。
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position,
                                 base)  # 根据参数创建旋转位置编码模块
    # **RotaryEmbedding 继承了 PyTorch 的 nn.Module，会自动调用其 forward **
    return rotary_emb  # 返回创建或缓存的 RoPE 模块
