import torch
from torch import nn
import torch.nn.functional as F


# 把输入分成两半并执行 SwiGLU 常用的 SiLU 门控计算。
class SiluAndMul(nn.Module):

    # 计算 SiLU 门控乘法并返回激活后的张量。
    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # chunk 沿最后一维平均切成两半；SwiGLU 用一半做门控，再与另一半逐元素相乘。
        x, y = x.chunk(2, -1)  # 把合并投影沿最后一维拆成门控和值；本项目只有 MLP 用到过 silu，即 silu(G)*U
        return F.silu(x) * y  # 对门控做 SiLU 后与另一半逐元素相乘
