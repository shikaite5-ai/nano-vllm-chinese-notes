from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


# 负责从等待和运行队列中 选择本轮要处理的请求。
class Scheduler:

    # 创建等待队列、运行队列和 KV Cache 块管理器。
    def __init__(self, config: Config):
        # waiting 保存尚未开始或被抢占的请求，running 保存正在逐 token 生成的请求。
        self.max_num_seqs = config.max_num_seqs  # 限制同一批最多包含多少条请求
        self.max_num_batched_tokens = config.max_num_batched_tokens  # 限制同一批最多计算多少个 token
        self.eos = config.eos  # 保存模型结束符编号
        self.block_size = config.kvcache_block_size  # 保存单个 KV 块大小
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size)  # 创建 KV Cache 块管理器
        self.waiting: deque[Sequence] = deque()  # 创建等待队列
        self.running: deque[Sequence] = deque()  # 创建运行队列

    # 检查等待队列和运行队列是否 都为空。
    def is_finished(self):
        return not self.waiting and not self.running  # 两个队列都为空才算全部结束

    # 把新请求放入等待队列末尾。
    def add(self, seq: Sequence):
        self.waiting.append(seq)  # 新请求追加到等待队尾

    # 按请求数和 token 预算选择 Prefill 或 Decode 批次。
    def schedule(self) -> tuple[list[Sequence], bool]:
        # ↑ 返回 本轮要处理的请求列表，以及标识本轮是 Prefill 还是 Decode 的布尔值。
        scheduled_seqs = []  # 收集本轮选中的请求
        num_batched_tokens = 0  # 累计本轮 Prefill token 数

        # Prefill 一次处理输入提示词；优先填满本批次允许的 token 预算。
        while self.waiting and len(
                scheduled_seqs) < self.max_num_seqs:  # 在 请求数预算内 优先处理等待请求
            seq = self.waiting[0]  # 只查看 队首 请求，保持先来先服务
            remaining = self.max_num_batched_tokens - num_batched_tokens  # 计算本 schedule 批次（batch）还剩多少 token 预算
            if remaining == 0:  # 预算耗尽时停止选取
                break  # 跳出 Prefill 选取循环
            if not seq.block_table:  # 没有块表说明请求尚未分配缓存
                num_cached_blocks = self.block_manager.can_allocate(
                    seq
                )  # 检查 可复用前缀 和 所需新块，返回的内容是：-1 表示当前缓存空间不足，0 表示没有可复用前缀，正数表示可复用的块数。
                if num_cached_blocks == -1:  # 负一表示当前缓存空间不足
                    break  # 暂时停止接纳更多 Prefill 请求
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size  # 命中前缀的 token 无需重新计算，从本轮 Prefill 需要计算的 token 数 'num_tokens' 中减掉。
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens  # 已分配请求只计算尚未缓存的部分
            if remaining < num_tokens and scheduled_seqs:  # 如果本轮已经选了请求，但这个请求的 token 数超过剩余预算，就不选它。
                break  # 保留该请求到下一轮
            if not seq.block_table:  # 首次调度时才分配缓存块
                self.block_manager.allocate(seq,
                                            num_cached_blocks)  # 建立请求到物理块的映射
            seq.num_scheduled_tokens = min(
                num_tokens,
                remaining)  # 本轮 token 数不能超过剩余预算，仅在本轮第一个请求超过预算时仍允许处理一部分
            num_batched_tokens += seq.num_scheduled_tokens  # 累加统计已使用的批次预算
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:  # 判断本轮是否覆盖了全部输入 token，seq.num_cached_tokens 是该请求已经缓存的 token 数，seq.num_scheduled_tokens 是本轮计划计算的 token 数，seq.num_tokens 是该请求总的 token 数。如果前两者之和等于总数，说明本轮已经处理完所有输入 token。
                seq.status = SequenceStatus.RUNNING  # 把请求状态改为运行中，下一步就是逐 token 生成输出
                # 真正的 prefill 是在 block_manager.allocate(seq, num_cached_blocks) 中完成的，运行到本行时已经完成了
                self.waiting.popleft()  # 从等待队首移除
                self.running.append(
                    seq)  # 加入 Decode 运行队列，因为 prefill 完成后，下一步就是逐 token 生成输出
            scheduled_seqs.append(seq)  # 记录本轮要执行的请求

        if scheduled_seqs:  # 只要选到了 Prefill 就立即返回
            return scheduled_seqs, True  # True 告诉执行器走 Prefill 路径

        # 这份 Nano-vLLM 实现中，一个调度批次不会同时混合 Prefill 和 Decode 请求！
        # 没有可继续的 Prefill 时，Decode 每条请求每轮 只处理一个新 token。
        while self.running and len(
                scheduled_seqs
        ) < self.max_num_seqs:  # 没有 Prefill 时从运行队列选择 Decode
            seq = self.running.popleft()  # 取出队首请求尝试安排
            while not self.block_manager.can_append(seq):  # 没有空闲块时需要抢占请求
                if self.running:  # 优先抢占队尾的其他请求
                    self.preempt(self.running.pop())  # 释放优先级最低请求的缓存
                else:
                    self.preempt(seq)  # 没有其他请求时只能抢占自己
                    break  # 结束当前请求的安排尝试
            else:  # while 正常结束才会进入这个 else
                seq.num_scheduled_tokens = 1  # Decode 每轮只计算一个 token
                seq.is_prefill = False  # 后续模型调用改走 Decode 路径
                self.block_manager.may_append(seq)  # 跨块时按需申请一个新块
                scheduled_seqs.append(seq)  # 加入本轮 Decode 批次
        assert scheduled_seqs  # Decode 批次不能为空，如果 running 队列为空，说明所有请求都已经完成，应该直接返回而不是走到这里。
        self.running.extendleft(reversed(scheduled_seqs))  # 把已选请求按原顺序放回队首
        return scheduled_seqs, False  # False 告诉执行器走 Decode 路径

    # 暂时抢占请求并释放其缓存块以腾出空间。
    # 在 decode 时，如果没有多余缓存空间，哪怕已经 prefill 好了，也是注定无法完成 decode 的。只能抢占其他请求的缓存块，或是抢占自己，即放弃本 seq 的全部进度，之后有机会再重新 prefill。
    def preempt(self, seq: Sequence):
        # 块空间不够时暂时释放请求占用的 KV 块，之后可重新 Prefill 恢复。
        seq.status = SequenceStatus.WAITING  # 被抢占请求重新变为等待状态
        seq.is_prefill = True  # 恢复时需要重新执行 Prefill
        self.block_manager.deallocate(seq)  # 释放它当前占用的所有缓存块
        self.waiting.appendleft(seq)  # 插入队首以便尽快恢复

    # 接收采样结果、更新请求并清理已完成请求。
    # 采样结果是按请求顺序返回的 token_id 列表，长度等于本轮 schedule 的请求数。
    def postprocess(self, seqs: list[Sequence], token_ids: list[int],
                    is_prefill: bool):
        # zip 按位置配对请求和模型返回的 token，再更新缓存状态并检查结束条件。
        for seq, token_id in zip(seqs, token_ids):  # 逐一处理模型返回的 token
            self.block_manager.hash_blocks(seq)  # 登记本轮刚填满的缓存块，目的是为了后续 Prefill 时能复用这些块，就是前缀块
            seq.num_cached_tokens += seq.num_scheduled_tokens  # 把本轮计算量计入已缓存长度
            seq.num_scheduled_tokens = 0  # 清零本轮调度计数
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:  # 分块 Prefill 尚未完成时不追加新 token
                continue  # 直接等待下一轮继续 Prefill
            seq.append_token(token_id)  # 把模型采样结果追加到序列
            if (
                    not seq.ignore_eos and token_id == self.eos
            ) or seq.num_completion_tokens == seq.max_tokens:  # 遇到结束符或长度上限就停止
                seq.status = SequenceStatus.FINISHED  # 把请求标记为已完成
                self.block_manager.deallocate(seq)  # 释放已完成请求的缓存块
                self.running.remove(seq)  # 从运行队列移除已完成请求
