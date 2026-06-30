from dataclasses import dataclass, field


@dataclass
class DataConfig:

    use_multi_lance_parts: bool = True

    set_paths: list = field(default_factory=lambda: [
        "data/sub01_01_EC.set",
    ])

    lance_path: str = "data/pretrain_processed.lance"

    lance_part_list_file: str = "./part_paths.txt"
    storage_options_path: str = "./storage_options.json"

    # 数据来源:
    #   "mount" : 从 TOS Fuse 挂载点 (mount_root) 直接读本地文件 (推荐, 避免 S3 列举权限问题)
    #   "s3"    : 走 TOS S3 API (需要 storage_options.json, 且 List 权限正常)
    data_source: str = "mount"
    mount_root: str = "/mnt/tos"

    # 仅 data_source="s3" 时使用: 直接从 TOS 扫描所有 *.lance 分片
    auto_scan_parts: bool = True
    tos_bucket: str = "jianyu"
    tos_prefix: str = "AAAI2026/processed_parts/"

    convert_v_to_uv: bool = True
    clip_seconds: float = 10.0
    clip_stride_seconds: float = 10.0
    target_sfreq: float = 100.0
    n_channels: int = 64
    patch_seconds: float = 1.0
    patch_stride_seconds: float = 1.0
    target_frame_seconds: float = 0.2
    stft_window_seconds: float = 1.0
    stft_hop_seconds: float = 0.1
    band_defs: list = field(default_factory=lambda: [
        ("delta", 1.0, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
        ("gamma_low", 30.0, 45.0),
    ])
    eps: float = 1e-6






@dataclass
class MaskConfig:
    """
    mask 相关配置。
    """
    mask_ratio: float = 0.75
    min_block_tokens: int = 4
    max_block_tokens: int = 32


@dataclass
class ModelConfig:
    """
    模型相关配置。
    """
    d_model: int = 2048
    n_heads: int = 16
    depth: int = 24
    mlp_ratio: float = 4.0
    dropout: float = 0.1


@dataclass
class TrainConfig:
    """
    训练相关配置。
    """
    seed: int = 42
    device: str = "cuda"

    batch_size: int = 64            # per-GPU micro-batch (conservative for 40GB+)
    num_workers: int = 4           # feed GPUs from TOS without starving them
    prefetch_factor: int = 2        # DataLoader batches prefetched per worker
    # lance 不是 fork-safe; DataLoader worker 必须用 spawn/forkserver 创建, 否则 segfault。
    # 设为 0 则不开 worker (单进程读取, 最稳但最慢)。
    dataloader_mp_context: str = "spawn"

    use_prefetch_loader: bool = True
    prefetch: int = 2

    num_epochs: int = 5

    lr: float = 3e-4               # peak LR (cosine target)
    weight_decay: float = 0.1      # 0.1 is standard for 1B transformers
    betas: tuple = (0.9, 0.95)     # 0.95 is standard for transformer pretraining
    print_every: int = 50
    print_timing_all_ranks: bool = False
    print_step_timing: bool = True
    # Shuffle groups of adjacent batches instead of every individual batch.
    # This keeps TOS/FUSE reads local for longer while preserving epoch shuffle.
    locality_group_size: int = 64

    # ---- scaling additions ----
    use_amp: bool = True           # Step 1: bf16 mixed precision
    amp_dtype: str = "bf16"        # "bf16" or "fp16"
    use_grad_checkpoint: bool = True   # Step 2
    grad_clip: float = 1.0         # Step 4
    warmup_steps: int = 1000       # Step 4
    grad_accum_steps: int = 1      # Step 5: effective batch = batch_size * grad_accum * world_size
    use_fused_adam: bool = True    # Step 6

    # ---- distributed (launch with 4 GPUs via torchrun --nproc_per_node=4) ----
    distributed: bool = True
    backend: str = "nccl"
    # "ddp"  : 每卡一份完整模型 (简单, 但不省显存; 需要 >=40GB 卡)
    # "fsdp" : ZeRO-3 分片 params/grads/optimizer (把 ~19GB 模型态分到 8 卡 ~2.4GB/卡)
    parallel_mode: str = "ddp"

    save_path: str = "/mnt/tos/LargeScalePretrainResults/checkpoints/pretrain_checkpoint.pt"
    vis_dir: str = "/mnt/tos/LargeScalePretrainResults/results/outputs/reconstruction_train"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
