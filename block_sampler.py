"""
顺序块采样 (block sampling) — 为网络/对象存储 (TOS FUSE 挂载) 优化的数据读取顺序。

背景
----
之前的瓶颈: DistributedSampler(shuffle=True) 产生 *全局随机* 索引, 每个 micro-batch 的
样本散落在 924 个 lance 分片里, lance.take() 变成大量随机单行读 (每次一个 seek + 网络往返),
GPU 被数据饿死 (利用率 ~12%, 锯齿状)。

本模块用两件事消除随机读:
  1. split_parts_by_rows : 按 *分片(part)* 划分 train/val, 而不是按行随机打散。
     -> 同一分片的行保持连续, 且 val 仍是随机抽取的若干段录音 (代表性好, 无同段泄漏)。
  2. DistributedBlockBatchSampler : 每个 batch = 同一分片内 batch_size 个 *连续* 行。
     -> lance.take() 变成一次连续读, 每样本 seek 次数下降 ~batch_size 倍。
     打乱发生在 *block* 粒度 (batch 之间的顺序随机), 对 SGD 足够随机。

所有 rank 产出的 batch 数严格相等 (尾部不足部分丢弃), 满足 DDP 对齐要求。
"""

import torch
from torch.utils.data import Sampler


def split_parts_by_rows(part_lengths, train_ratio=0.8, seed=42):
    """
    按分片划分 train/val, 目标 train 占总行数约 train_ratio。

    返回 (train_ranges, val_ranges), 每个是 [(global_offset, length), ...],
    指向 *完整* 数据集 (MultiLance 拼接后) 的全局行区间。
    """
    part_lengths = [int(n) for n in part_lengths]
    n_parts = len(part_lengths)

    # 每个分片在拼接数据集里的全局起始偏移
    offsets = []
    acc = 0
    for n in part_lengths:
        offsets.append(acc)
        acc += n
    total_rows = acc

    # 确定性打乱分片顺序
    g = torch.Generator()
    g.manual_seed(int(seed))
    order = torch.randperm(n_parts, generator=g).tolist()

    target_train_rows = int(total_rows * train_ratio)

    train_ranges, val_ranges = [], []
    running = 0
    for p in order:
        rng = (offsets[p], part_lengths[p])
        # 累加到目标行数前都算 train, 之后算 val (保证至少 1 个分片在 val)
        if running < target_train_rows and len(val_ranges) + (n_parts - len(train_ranges) - 1) >= 1:
            train_ranges.append(rng)
            running += part_lengths[p]
        else:
            val_ranges.append(rng)

    # 兜底: 极端情况下确保两边都非空
    if not val_ranges:
        val_ranges.append(train_ranges.pop())
    if not train_ranges:
        train_ranges.append(val_ranges.pop())

    return train_ranges, val_ranges


class DistributedBlockBatchSampler(Sampler):
    """
    产出 batch (索引列表), 每个 batch = 同一分片内 batch_size 个连续全局索引。

    - 在所有 (offset, length) 区间内切出对齐 batch_size 的连续块, 丢弃每个分片尾部
      不足 batch_size 的部分 (占比极小)。
    - shuffle=True 时按 seed+epoch 打乱块顺序; False 时保持顺序 (val 用, 确定性)。
    - 块按 rank 跨步分配并截断到等长, 保证各 rank 步数一致 (DDP 不会 hang)。

    用法: DataLoader(dataset, batch_sampler=this, ...) — 不要再传 batch_size/shuffle/
    sampler/drop_last。每个 epoch 前调用 set_epoch(epoch) 重新打乱。
    """

    def __init__(self, part_ranges, batch_size, num_replicas=1, rank=0,
                 shuffle=True, seed=42, locality_group_size=1):
        self.batch_size = int(batch_size)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.locality_group_size = max(1, int(locality_group_size))
        self.epoch = 0

        # 每个块用其起始全局索引表示; 块覆盖 [start, start+batch_size)
        self._block_starts = []
        self._locality_groups = []
        kept_rows = 0
        total_rows = 0
        for offset, length in part_ranges:
            total_rows += int(length)
            n_full = int(length) // self.batch_size
            part_block_indices = []
            for b in range(n_full):
                part_block_indices.append(len(self._block_starts))
                self._block_starts.append(int(offset) + b * self.batch_size)
            for i in range(0, len(part_block_indices), self.locality_group_size):
                self._locality_groups.append(
                    part_block_indices[i:i + self.locality_group_size]
                )
            kept_rows += n_full * self.batch_size

        self.dropped_rows = total_rows - kept_rows
        self.total_rows = total_rows

        # 每个 rank 等长的块数 (跨步分配后截断)
        self._blocks_per_rank = len(self._block_starts) // self.num_replicas

    def __len__(self):
        return self._blocks_per_rank

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        n = len(self._block_starts)
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            group_order = torch.randperm(len(self._locality_groups), generator=g).tolist()
            order = [
                block_idx
                for group_idx in group_order
                for block_idx in self._locality_groups[group_idx]
            ]
        else:
            order = list(range(n))

        # 跨步分片, 截断到等长 -> 各 rank 步数严格一致
        mine = order[self.rank::self.num_replicas][:self._blocks_per_rank]

        bs = self.batch_size
        for block_idx in mine:
            start = self._block_starts[block_idx]
            yield list(range(start, start + bs))
