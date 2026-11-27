import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


# 确认维度可以平均切分，并返回每份的大小。
def divide(numerator, denominator):
    # 并行切分要求能整除；// 是整除运算，结果仍为整数。
    assert numerator % denominator == 0  # 确认分子能够被分母整除
    return numerator // denominator  # 返回不带小数的整除结果

# **线性层就是一个可学习矩阵，有输入与输出，输出就是先行投影 y = xW^T + b**

# 保存线性层参数和张量并行所需的基本信息。
class LinearBase(nn.Module):

    # 创建线性层权重和偏置并记录并行分片信息。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
        # 基类保存权重和偏置；Parameter 会被 PyTorch 识别为模型参数。
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.tp_dim = tp_dim  # 记录权重沿哪个维度进行并行切分
        self.tp_rank = dist.get_rank()  # 取得当前进程的张量并行编号
        self.tp_size = dist.get_world_size()  # 取得张量并行进程总数
        self.weight = nn.Parameter(torch.empty(output_size, input_size))  # 创建形状为输出乘输入的权重参数
        self.weight.weight_loader = self.weight_loader  # 把专用加载函数挂到权重对象上
        if bias:  # 配置要求时创建偏置参数
            self.bias = nn.Parameter(torch.empty(output_size))  # 创建与输出维度相同的偏置
            self.bias.weight_loader = self.weight_loader  # 偏置也使用本层的加载函数
        else:
            self.register_parameter("bias", None)  # 没有偏置时显式注册一个空参数

    # 执行当前线性层的矩阵乘法。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # 基类不实现计算并要求子类覆盖此方法


# 在每张 GPU 上保存完整权重的线性层。
class ReplicatedLinear(LinearBase):

    # 创建每张 GPU 都保存完整参数的线性层。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)  # 复制层直接使用完整输入和输出尺寸

    # 将完整检查点权重复制到当前参数。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)  # 把完整 checkpoint 权重复制到参数中

    # 用完整权重计算线性输出。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)  # 执行普通线性变换


# 按输出维度切分权重并行计算线性层。
class ColumnParallelLinear(LinearBase):
    # 按输出维度切分矩阵，每张卡计算一部分输出列。

    # 创建按输出维度切分权重的线性层。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()  # 取得张量并行使用的 GPU 数量
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)  # 每张 GPU 只创建一部分输出行

    # 从完整权重中截取 **当前 GPU** 的输出分片。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data  # 取得当前 GPU 上参数的数据视图
        shard_size = param_data.size(self.tp_dim)  # 计算每张 GPU 需要加载的输出行数
        start_idx = self.tp_rank * shard_size  # 计算当前 GPU 在完整权重中的起始行
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)  # 从完整权重中 截取 当前 GPU 的行
        param_data.copy_(loaded_weight)  # 把截取结果复制到本地参数

    # 计算当前 GPU 负责的输出维度分片。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)  # 计算当前 GPU 负责的部分输出


# 合并多个按输出维度切分的线性投影。
class MergedColumnParallelLinear(ColumnParallelLinear):
    # 多个逻辑线性层合并存放；output_sizes 记录每段原本的大小。

    # 创建合并多个输出投影的并行线性层。
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes  # 保存每个合并子层原来的输出大小
        super().__init__(input_size, sum(output_sizes), bias)  # 创建总输出宽度等于各段之和的并行层

    # 把指定投影的权重分片加载到合并参数对应区段。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data  # 取得合并参数的数据视图
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size  # 计算目标子段在本地参数中的起点
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size  # 计算目标子段在本地参数中的长度
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)  # 从合并参数中选中要写入的子段
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]  # 把完整子层权重切分并取当前 GPU 部分
        param_data.copy_(loaded_weight)  # 把当前 GPU 权重复制进对应子段


# 合并并行计算 Query、Key 和 Value 三个投影。
class QKVParallelLinear(ColumnParallelLinear):
    # Q/K/V 合并计算和存储，但加载权重时仍按 q、k、v 子段分别切片。

    # 计算各 GPU 的 Q、K、V 头数并创建合并投影层。
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()  # 取得张量并行使用的 GPU 数量
        total_num_kv_heads = total_num_kv_heads or total_num_heads  # 没有单独 KV 头数时令它等于 Query 头数
        self.head_size = head_size  # 记录每个注意力头的维度
        self.num_heads = divide(total_num_heads, tp_size)  # 计算当前 GPU 负责的 Query 头数
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)  # 计算当前 GPU 负责的 KV 头数
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size  # 计算合并 QKV 投影的完整输出宽度
        super().__init__(hidden_size, output_size, bias)  # 创建按输出维度切分的合并 QKV 层

    # 把检查点中的 Q、K 或 V 权重 加载到本地对应区段。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data  # 取得合并 QKV 参数的数据视图
        assert loaded_shard_id in ["q", "k", "v"]  # 确认当前加载的是 Q、K 或 V 权重
        if loaded_shard_id == "q":  # 加载 Query 权重时选择 Q 区域
            shard_size = self.num_heads * self.head_size  # 计算本地 Query 区域长度
            shard_offset = 0  # Query 区域从合并参数开头开始
        elif loaded_shard_id == "k":  # 加载 Key 权重时选择 K 区域
            shard_size = self.num_kv_heads * self.head_size  # 计算本地 Key 区域长度
            shard_offset = self.num_heads * self.head_size  # Key 区域紧接在 Query 区域后
        else:
            shard_size = self.num_kv_heads * self.head_size  # 计算本地 Value 区域长度
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size  # Value 区域紧接在 Key 区域后
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)  # 从合并参数中选中 Q、K 或 V 子段
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]  # 切分完整权重并取当前 GPU 部分
        param_data.copy_(loaded_weight)  # 把权重复制到选中的合并子段


# 按输入维度切分权重；并将各卡的部分结果通过 all_reduce 求和得到完整输出。
class RowParallelLinear(LinearBase):

    # 创建按输入维度切分权重的线性层。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()  # 取得 张量并行 使用的 GPU 数量
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)  # 每张 GPU 只创建一部分输入列

    # （并行时）把完整权重的 **当前输入分片** 加载到本地参数。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data  # 取得当前 GPU 上参数的数据视图
        if param_data.ndim == 1:  # 一维参数表示是偏置，不需要按输入维度切分（二维是权重）
            param_data.copy_(loaded_weight)  # 把完整偏置复制到本地参数
            return  # 偏置处理完后提前返回
        shard_size = param_data.size(self.tp_dim)  # 计算当前 GPU 需要加载的输入列数
        start_idx = self.tp_rank * shard_size  # 计算当前 GPU 在完整权重中的起始列
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)  # 从完整权重中截取当前 GPU 的列
        param_data.copy_(loaded_weight)  # 把截取结果复制到本地参数

    # 计算本地部分结果并通过跨 GPU 求和得到完整输出。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)  # 计算当前 GPU 的部分线性结果
        if self.tp_size > 1:  # 多 GPU 时需要合并各卡部分结果
            dist.all_reduce(y)  # 跨 GPU 求和得到完整线性输出
        return y  # 返回合并后的输出
