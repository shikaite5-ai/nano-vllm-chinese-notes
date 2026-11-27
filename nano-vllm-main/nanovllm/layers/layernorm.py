import torch
from torch import nn


# 对隐藏状态做 RMS 归一化，并可融合残差相加。
class RMSNorm(nn.Module):
    # RMSNorm 归一化每个 token 的隐藏向量；比 LayerNorm 少计算均值中心化步骤。

    # 创建归一化缩放参数并保存计算精度设置。
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.eps = eps  # 保存防止除零的微小常数
        self.weight = nn.Parameter(torch.ones(hidden_size))  # 创建每个隐藏维度的可学习缩放权重

    # 计算 RMS 归一化并乘以可学习缩放参数。
    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # 先转 float32 计算平方均值，降低低精度运算的数值误差，再转回原类型。
        orig_dtype = x.dtype  # 记住输入原来的低精度类型（默认 16 位）
        x = x.float()  # 临时转成 float32 提高计算稳定性
        var = x.pow(2).mean(dim=-1, keepdim=True)  # 计算每个 token 隐藏向量的平方均值
        x.mul_(torch.rsqrt(var + self.eps))  # 乘以均方根的倒数完成归一化
        x = x.to(orig_dtype).mul_(self.weight)  # 恢复原类型并乘可学习缩放权重
        return x  # 返回归一化结果

    # 先把残差加到输入，再执行 RMS 归一化。和 rms_forward 的区别就是：没有残差时使用普通 RMSNorm，有残差用这个
    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 把残差相加和归一化融合在一起；返回归一化结果以及保留精度的残差。
        orig_dtype = x.dtype  # 记住输入原来的低精度类型
        x = x.float().add_(residual.float())  # 转成 float32 后 原地加上残差
        residual = x.to(orig_dtype)  # 保存相加后的低精度残差供后续层使用
        var = x.pow(2).mean(dim=-1, keepdim=True)  # 计算相加结果的平方均值
        x.mul_(torch.rsqrt(var + self.eps))  # 乘以均方根的倒数完成归一化
        x = x.to(orig_dtype).mul_(self.weight)  # 恢复原类型并乘可学习缩放权重
        return x, residual  # 同时返回归一化结果和累计残差

    # 选择普通归一化或融合残差的计算路径。
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # residual 可选；None 表示只归一化，提供时先与输入相加再归一化。
        if residual is None:  # 没有残差时使用普通 RMSNorm
            return self.rms_forward(x)  # 只归一化当前输入
        else:
            return self.add_rms_forward(x, residual)  # 有残差时使用融合加法的 RMSNorm
