import torch
from torch import nn


# 根据模型输出的 logits 和温度选择下一个 token。
class Sampler(nn.Module):

    # 按温度缩放 logits 并抽取下一个 token ID。
    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # temperature 调整分布尖锐程度；指数随机数技巧按概率分布抽取 token。
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))  # 按每条请求的温度缩放 logits
        probs = torch.softmax(logits, dim=-1)  # 把 logits 转成总和为一的概率
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)  # 使用指数随机数技巧按概率抽取 token
        return sample_tokens  # 返回每条请求抽到的 token ID
