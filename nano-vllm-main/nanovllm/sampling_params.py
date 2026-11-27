from dataclasses import dataclass


# 保存控制 token 采样和生成长度的参数。
@dataclass(slots=True)
class SamplingParams:
    # dataclass 自动生成初始化方法；类型标注说明每个选项预期的数据类型。
    temperature: float = 1.0  # 设置采样温度的默认值
    max_tokens: int = 64  # 设置最多生成 token 数的默认值
    ignore_eos: bool = False  # 决定生成时是否忽略结束 token

    # 检查温度和最大生成长度等采样参数是否有效。
    def __post_init__(self):
        # 对象创建后自动调用，用于检查参数是否合理。
        assert self.temperature > 1e-10, "greedy sampling is not permitted"  # 禁止接近零的温度以避免退化成贪心采样
