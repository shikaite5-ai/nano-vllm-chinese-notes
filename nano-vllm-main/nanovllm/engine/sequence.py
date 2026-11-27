from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


# 定义请求在等待、运行和完成时的状态名称。
class SequenceStatus(Enum):
    # Enum 为状态定义固定名字，避免在代码中散落难懂的数字或字符串。
    WAITING = auto()  # 表示请求还在等待调度
    RUNNING = auto()  # 表示请求正在执行
    FINISHED = auto()  # 表示请求已经生成完毕


# Sequence 对象保存了每条请求的输入 token、采样参数、生成状态和 KV Cache 占用情况，供这些信息给调度器和模型运行器使用。
class Sequence:
    # 类属性由所有请求共享；counter 用来给每个新请求分配不同编号。
    block_size = 256  # 每个缓存块默认容纳 256 个 token
    counter = count()  # count 会依次产生不重复的请求编号，作用是给每条请求分配唯一 ID，避免不同请求混淆。

    # 初始化请求 token、状态、采样参数和缓存信息。
    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # copy 防止外部修改原列表时影响请求内部状态。
        self.seq_id = next(Sequence.counter)  # 为当前请求取得唯一编号
        self.status = SequenceStatus.WAITING  # 新请求先进入等待状态
        self.token_ids = copy(token_ids)  # 复制输入列表，避免外部修改它
        self.last_token = token_ids[-1]  # 保存最新 token，Decode 时只需读取它
        self.num_tokens = len(self.token_ids)  # 记录当前序列的 token 总数
        self.num_prompt_tokens = len(token_ids)  # 记录提示词原始长度
        self.num_cached_tokens = 0  # 记录已有 KV Cache 的 token 数
        self.num_scheduled_tokens = 0  # 记录本轮准备计算的 token 数
        self.is_prefill = True  # 新请求首先执行 Prefill
        self.block_table = []  # 保存该请求占用的物理块编号
        self.temperature = sampling_params.temperature  # 保存采样温度
        self.max_tokens = sampling_params.max_tokens  # 保存最多生成多少个 token
        self.ignore_eos = sampling_params.ignore_eos  # 保存是否忽略结束符

    # 返回当前请求包含的 token 数。
    def __len__(self):
        return self.num_tokens  # 让 len(seq) 返回当前 token 数

    # 按下标读取请求中的 token ID。
    def __getitem__(self, key):
        return self.token_ids[key]  # 让 seq[key] 像列表一样取 token

    # 判断请求是否已进入完成状态。
    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED  # 判断请求是否已经结束

    # 计算模型已经生成的 token 数量。
    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens  # 用总长度减去提示词长度得到生成长度

    # 返回请求最初输入的提示词 token。
    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]  # 只返回提示词部分

    # 返回提示词之后新生成的 token。
    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]  # 只返回模型新生成的部分

    # 计算当前 token 总长度需要占用多少个缓存块。
    @property
    def num_blocks(self):
        # 向上取整：即使 token 数不足一个块，也必须占用一个块。
        return (self.num_tokens + self.block_size - 1) // self.block_size  # 向上取整得到所需缓存块数

    # 计算最后一个缓存块中已有多少 token。
    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size  # 计算最后一个缓存块已经装了多少 token

    # 返回指定逻辑缓存块（block）对应的 token 切片。
    def block(self, i):
        # 特殊方法让对象支持 len(seq)、seq[i] 等 Python 内置语法。
        assert 0 <= i < self.num_blocks  # 先检查块编号是否合法
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]  # 切出第 i 个块对应的 token

    # 把新生成的 token 追加到请求并更新长度。
    def append_token(self, token_id: int):
        self.token_ids.append(token_id)  # 把新 token 加到序列末尾
        self.last_token = token_id  # 同步更新最新 token
        self.num_tokens += 1  # 同步增加序列长度

    # 生成适合 跨进程传递 的请求状态数据。解释：Sequence 对象可能会在不同进程间传递，而 Python 的 pickle 模块用于序列化对象时，可能会遇到一些不适合直接传递的属性（例如包含线程锁、文件句柄等）。为了确保跨进程传递时只传递必要的状态数据，__getstate__ 方法被定义来返回一个最小化的状态表示。
    def __getstate__(self):
        # pickle 跨进程传递对象时调用这些方法；Decode 只传最后一个 token 以减少复制。
        last_state = self.last_token if not self.is_prefill else self.token_ids  # Prefill 传全部 token，Decode 只传最后一个
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)  # 返回可跨进程序列化的最小状态

    # 从 跨进程 传来的状态数据恢复请求字段。
    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state  # 从跨进程状态中恢复字段
        if isinstance(last_state, list):  # 列表说明传来的是 Prefill 输入
            self.token_ids = last_state  # 恢复完整 token 列表
            self.last_token = self.token_ids[-1]  # 取列表末尾作为最新 token
        else:
            self.token_ids = []  # Decode 不需要恢复历史 token 列表
            self.last_token = last_state  # 直接恢复最新 token
