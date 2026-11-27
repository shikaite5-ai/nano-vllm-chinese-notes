from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


# 记录一个 KV Cache 物理块及其引用和前缀信息。
class Block:
    # 一个 Block 代表一段 KV Cache 空间；ref_count 允许多个请求共享相同前缀块。

    # 初始化块编号、引用计数和内容标记。
    def __init__(self, block_id):
        self.block_id = block_id  # 保存物理缓存块编号
        self.ref_count = 0  # 零表示当前没有请求使用它
        self.hash = -1  # 负一表示该块还没有内容哈希
        self.token_ids = []  # 保存块对应的 token 便于校验哈希

    # 记录该块当前 token 内容对应的哈希。哈希是前一块哈希和当前块 token 的组合，用于查找可复用的前缀块。
    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash  # 记录新的内容哈希
        self.token_ids = token_ids  # 记录哈希对应的完整 token

    # 清除旧块信息并将引用计数设为新分配状态。
    def reset(self):
        self.ref_count = 1  # 新分配块先有一个引用
        self.hash = -1  # 清除旧内容哈希
        self.token_ids = []  # 清除旧 token 内容


# 负责分配、复用和释放 KV Cache 物理块。
class BlockManager:

    # 创建物理块列表及空闲、占用和哈希索引。
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size  # 保存每个块可容纳的 token 数
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)
                                    ]  # 预先创建全部块对象，共有 num_blocks 个
        self.hash_to_block_id: dict[
            int, int] = dict()  # 创建了一个空字典，存的是哈希值到物理块编号的映射，用于快速查找可复用的前缀块。
        self.free_block_ids: deque[int] = deque(
            range(num_blocks))  # 队列中保存所有空闲块编号
        self.used_block_ids: set[int] = set()  # 集合中保存正在使用的块编号

    # 把当前块内容和前一块哈希合成为前缀指纹。
    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 把 token 序列及前一块的哈希压成指纹，用于查找可复用的前缀。
        h = xxhash.xxh64()  # 创建 64 位哈希计算器
        if prefix != -1:  # 有前缀块时把前缀哈希也加入计算
            h.update(prefix.to_bytes(8, "little"))  # 用固定 8 字节写入前缀哈希
        h.update(np.array(token_ids).tobytes())  # 把当前块 token 的字节加入哈希
        return h.intdigest()  # 返回最终整数哈希值

    # 从空闲队列取出并初始化一个物理块。初始时所有 block 都是空闲的。
    def _allocate_block(self) -> int:   # 这个方法名前面加了一个下划线的含义是：这是一个私有方法，通常不希望在类的外部直接调用它。
        block_id = self.free_block_ids.popleft()  # 从空闲队首取一个物理块，回收时再把块放回队尾
        block = self.blocks[block_id]  # 取得对应的 Block 对象，是 Block 类型数据
        assert block.ref_count == 0  # 确认该块确实无人引用
        if block.hash != -1 and self.hash_to_block_id.get(
                block.hash) == block_id:  # 旧哈希仍指向此块时需要移除
            del self.hash_to_block_id[block.hash]  # 删除已经失效的哈希索引
        block.reset()  # 重置块内元数据
        self.used_block_ids.add(block_id)  # 把块标记为正在使用
        return block_id  # 返回分配到的物理块编号

    # 把不再使用的物理块放回空闲队列。
    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0  # 只有引用数为零的块才能释放
        self.used_block_ids.remove(block_id)  # 从已用集合移除
        self.free_block_ids.append(block_id)  # 放回空闲队尾等待复用

    # 检查请求需要多少新块以及是否可复用已有前缀。
    # 返回可直接复用的块数
    def can_allocate(self, seq: Sequence) -> int:
        # 检查请求的前缀是否已经在缓存中有对应的块，就可以复用这些块，而不需要为这些前缀重新分配新的块。
        # 返回 -1 表示空闲块数量不足，0 表示没有可复用前缀，正数表示可复用的块数。
        h = -1  # 负一表示尚无前缀哈希
        num_cached_blocks = 0  # 从零开始统计命中的缓存块
        num_new_blocks = seq.num_blocks  # 最坏情况需要为每个逻辑块新建物理块
        for i in range(seq.num_blocks - 1):  # 最后一个不完整块不参与前缀缓存，因为它可能还没有填满，无法复用
            token_ids = seq.block(i)  # 取得当前完整块的 token，用在哈希计算
            h = self.compute_hash(token_ids, h)  # 把前一块哈希串入当前哈希
            block_id = self.hash_to_block_id.get(h, -1)  # 按哈希查找候选物理块
            if block_id == -1 or self.blocks[
                    block_id].token_ids != token_ids:  # 哈希或 token 不匹配就停止复用，为什么不是只用判断哈希就可以，因为哈希可能会碰撞，两个不同的 token 序列可能会得到相同的哈希值，所以还需要额外检查 token 内容是否一致。
                break  # 退出前缀匹配循环
            num_cached_blocks += 1  # 累计命中的完整块数
            if block_id in self.used_block_ids:  # 如该块已经被其他请求使用了，则不需要再从空闲队列中分配新的块。
                num_new_blocks -= 1  # 减少需要新取的空闲块数量
        if len(self.free_block_ids) < num_new_blocks:  # 空闲块不足时不能分配
            return -1  # 用负一通知调度器等待
        return num_cached_blocks  # 返回可直接复用的块数

    # 为请求建立块表，并增加复用块的引用计数。
    def allocate(self, seq: Sequence, num_cached_blocks: int):
        # 命中块增加引用计数，其余块新分配；block_table 记录请求使用的块编号。
        assert not seq.block_table  # 新请求的块表必须为空
        h = -1  # 从第一个块开始构造链式哈希
        for i in range(num_cached_blocks):  # 先处理命中的前缀块
            token_ids = seq.block(i)  # 取得该逻辑块的 token
            h = self.compute_hash(token_ids, h)  # 计算与查询时相同的链式哈希
            block_id = self.hash_to_block_id[h]  # 找到对应物理块编号
            block = self.blocks[block_id]  # 取得物理块对象
            if block_id in self.used_block_ids:  # 正在使用的块可以共享
                block.ref_count += 1  # 共享时引用数加一
            else:
                block.ref_count = 1  # 未使用的缓存块重新设为一个引用，即使用该块的请求数为 1
                self.free_block_ids.remove(block_id)  # 从空闲队列移除该块
                self.used_block_ids.add(block_id)  # 把它重新标记为正在使用
            seq.block_table.append(block_id)  # 把物理块编号写入请求块表
        for i in range(num_cached_blocks, seq.num_blocks):  # 未命中的逻辑块需要新分配
            seq.block_table.append(self._allocate_block())  # 为每个剩余逻辑块申请物理块
        seq.num_cached_tokens = num_cached_blocks * self.block_size  # 记录无需重新计算的 token 数

    # 释放请求的块引用 并 如果无人使用，回收块。
    def deallocate(self, seq: Sequence):
        # 引用计数减到 0 才真正释放；反向遍历逐块归还空间。
        for block_id in reversed(seq.block_table):  # 按相反顺序释放请求的块
            block = self.blocks[block_id]  # 取得当前物理块
            block.ref_count -= 1  # 当前请求不再引用此块
            if block.ref_count == 0:  # 没有其他请求引用时才真正回收
                self._deallocate_block(block_id)  # 把块放回空闲队列
        seq.num_cached_tokens = 0  # 清零请求的缓存长度
        seq.block_table.clear()  # 清空请求的逻辑块表

    # 检查 Decode 增加 token 时是否有足够缓存空间。
    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1
                                            )  # 如果当前请求的长度刚好跨入新块（即长度对块大小取模等于 1），则需要至少一个空闲块才能继续追加 token，否则不需要新块，返回 True。

    # 在需要跨入新块时更新请求的块表。
    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:  # 如果当前请求的长度刚好跨入新块（即长度对块大小取模等于 1），则需要申请一个新块。
            seq.block_table.append(self._allocate_block())  # 申请新块并追加到块表

    # 为请求中完整的 token 块建立前缀哈希索引。
    def hash_blocks(self, seq: Sequence):   # 在 Scheduler 的 postprocess 方法中会调用这个方法。
        # 只为新完成的整块计算哈希，不缓存未填满的块。
        start = seq.num_cached_tokens // self.block_size  # 找到尚未哈希的起始块
        end = (seq.num_cached_tokens +
               seq.num_scheduled_tokens) // self.block_size  # 找到本轮新填满块的结束位置
        if start == end: return  # 没有新完整块时直接返回
        h = self.blocks[seq.block_table[
            start - 1]].hash if start > 0 else -1  # 获取前一块的哈希
        for i in range(start, end):  # 遍历本轮新填满的完整块，来登记它们的哈希和 token 内容。
            block = self.blocks[seq.block_table[i]]  # 取得请求使用的物理块
            token_ids = seq.block(i)  # 取得该逻辑块的完整 token
            h = self.compute_hash(token_ids, h)  # 计算当前块的链式哈希，用到前面的 compute_hash 方法
            block.update(h, token_ids)  # 把哈希和 token 写入块元数据
            self.hash_to_block_id[h] = block.block_id  # 建立哈希到物理块的快速索引
