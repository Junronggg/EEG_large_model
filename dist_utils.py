import os

import torch
import torch.distributed as dist


def setup_ddp(backend="nccl"):
    """
    从 torchrun 注入的环境变量初始化进程组。

    返回 (rank, local_rank, world_size, device_index)。
    device_index 是本进程实际使用的 GPU 序号, 已处理两种情况:
      1) 容器里可见的 GPU 数 < local_rank+1 (取模避免 invalid device ordinal)
      2) 平台给每个进程单独 pin 了一块卡 (本进程只看到 1 块, 用 cuda:0)
    未用 torchrun 启动时退化为单进程 (0, 0, 1, 0)。
    """
    if "RANK" not in os.environ:
        device_index = 0
        if torch.cuda.is_available():
            torch.cuda.set_device(device_index)
        return 0, 0, 1, device_index

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    n_visible = torch.cuda.device_count()
    if n_visible <= 1:
        # 每进程只 pin 了一块卡 -> 本进程只看到 cuda:0
        device_index = 0
    else:
        device_index = local_rank % n_visible

    # 先 set_device 再 init_process_group (NCCL 推荐顺序)
    torch.cuda.set_device(device_index)
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return rank, local_rank, world_size, device_index


def is_main_process():
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def reduce_mean(value, world_size, device):
    """把一个标量在所有 rank 上求平均 (用于日志)。"""
    if world_size == 1:
        return value
    t = torch.tensor([value], dtype=torch.float32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / world_size).item()


def cleanup_ddp():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def rank0_print(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)
