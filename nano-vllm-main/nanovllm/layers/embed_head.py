import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


# 把 token ID 查成向量
class VocabParallelEmbedding(nn.Module):
    # 词表按 token 范围切给各 GPU；每张卡只保存一部分 embedding 行。

    # 按当前 GPU 的词表分片创建嵌入参数。
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.tp_rank = dist.get_rank()  # 取得当前进程的张量并行编号
        self.tp_size = dist.get_world_size()  # 取得张量并行进程总数
        assert num_embeddings % self.tp_size == 0  # 确认词表可以平均切分到所有 GPU
        self.num_embeddings = num_embeddings  # 记录完整词表大小
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size  # 计算每张 GPU 保存的词条数量
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank  # 计算当前 GPU 负责词表范围的起点
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition  # 计算当前 GPU 负责词表范围的终点
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))  # 只创建当前词表分片的嵌入权重
        self.weight.weight_loader = self.weight_loader  # 把专用加载函数挂到权重对象上

    # 把检查点中当前 GPU 所属的词表权重复制进来。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data  # 取得本地词表参数的数据视图
        shard_size = param_data.size(0)  # 计算当前 GPU 的词表分片大小
        start_idx = self.tp_rank * shard_size  # 计算当前分片在完整词表中的起点
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)  # 从完整嵌入权重中截取本地分片
        param_data.copy_(loaded_weight)  # 把截取结果复制到本地参数

    # 查找 本地词表分片的嵌入并合并各 GPU 结果。
    def forward(self, x: torch.Tensor):
        # 每张卡只查自己负责的 token；其他位置先置零，再跨卡求和合并。
        if self.tp_size > 1:  # 多 GPU 时先判断 token 是否属于本地词表范围
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)  # 生成属于当前 GPU 词表范围的布尔掩码
            x = mask * (x - self.vocab_start_idx)  # 把全局 token ID 转成本地词表下标
        y = F.embedding(x, self.weight)  # 用本地 token 下标查询嵌入向量
        if self.tp_size > 1:  # 多 GPU 时还要屏蔽不属于本卡的查询结果
            y = mask.unsqueeze(1) * y  # 把非本地 token 的嵌入结果置零
            dist.all_reduce(y)  # 跨 GPU 求和得到每个 token 的真实嵌入
        return y  # 返回 token 对应的隐藏向量


# 输入隐藏状态，输出该隐藏状态对应的所有可能后续 token 的预测分数
class ParallelLMHead(VocabParallelEmbedding):

    # 初始化与并行词表嵌入对应的输出投影层。
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias  # 当前 LM Head 实现不支持偏置
        super().__init__(num_embeddings, embedding_dim)  # 复用词表并行嵌入层的参数切分逻辑

    # 把隐藏状态投影到本 GPU 负责的词表 logits。
    # logits 即 各候选 token 的原始预测分数，这个分数后面会经过 softmax 转换成概率
    def forward(self, x: torch.Tensor):
        # Prefill 只需要每条序列最后位置的 logits，不必为提示词每个位置都采样。
        context = get_context()  # 读取当前模型运行上下文
        if context.is_prefill:  # Prefill 只为每条请求最后一个位置生成 token，所以要筛选到最后一个位置
            last_indices = context.cu_seqlens_q[
                1:] - 1  # 计算每条合并序列最后一个 token 的下标
            x = x[last_indices].contiguous()  # 只保留这些位置并整理成连续内存
        # 如果不是 prefill，就不用筛选序列的最后一个位置
        logits = F.linear(
            x, self.weight)  # x 是选中的隐藏状态，本步获得的是本 GPU 负责那部分候选 token 的预测分数
        if self.tp_size > 1:  # 多 GPU 时需要把各词表分片收集到主进程
            all_logits = [
                torch.empty_like(logits) for _ in range(self.tp_size)
            ] if self.tp_rank == 0 else None  # 主进程准备接收各 GPU logits 的列表
            dist.gather(logits, all_logits, 0)  # 把每张 GPU 的部分 logits 收集到零号进程
            logits = torch.cat(
                all_logits,
                -1) if self.tp_rank == 0 else None  # 主进程沿词表维度拼成完整 logits
        return logits  # 返回完整 logits 或工作进程上的空值
