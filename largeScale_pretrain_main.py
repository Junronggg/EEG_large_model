import math
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import matplotlib.pyplot as plt

from configs import Config
from channel_config import STANDARD_64_CHANNELS

from dataset import collate_fn
from lance_dataset import LanceEEGPretrainDataset
from prefetch_loader import PrefetchLoader

from model import EEGPretrainModel
from losses import BalancedBandTokenTrajectoryLoss
from trainer import train_one_epoch, validate_one_epoch
from masking import generate_block_mask, apply_token_mask
from utils import set_seed, ensure_dir_for_file

import functools

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
    FullStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from lance_dataset import (
    MultiLanceEEGPretrainDataset,
    load_storage_options,
    load_lance_part_paths,
    resolve_part_paths,
    resolve_dataset_inputs,
)
from model import TransformerBlock
from dist_utils import (
    setup_ddp,
    is_main_process,
    reduce_mean,
    cleanup_ddp,
    rank0_print,
)
from block_sampler import split_parts_by_rows, DistributedBlockBatchSampler





class BatchedSubset(Dataset):
    """
    保留底层 dataset.__getitems__ 批量读取能力的子集包装器。
    """

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = [int(i) for i in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[int(idx)]]

    def __getitems__(self, idxs):
        mapped_indices = [self.indices[int(i)] for i in idxs]
        if hasattr(self.dataset, "__getitems__"):
            return self.dataset.__getitems__(mapped_indices)
        return [self.dataset[i] for i in mapped_indices]


def compute_shape_params(cfg):
    patch_len = int(round(cfg.data.patch_seconds * cfg.data.target_sfreq))
    patch_stride = int(round(cfg.data.patch_stride_seconds * cfg.data.target_sfreq))
    total_points = int(round(cfg.data.clip_seconds * cfg.data.target_sfreq))

    num_time_patches = int(
        np.floor((total_points - patch_len) / patch_stride) + 1
    )

    if num_time_patches <= 0:
        raise ValueError(
            f"num_time_patches <= 0. "
            f"Please check clip_seconds={cfg.data.clip_seconds}, "
            f"patch_seconds={cfg.data.patch_seconds}, "
            f"target_sfreq={cfg.data.target_sfreq}"
        )

    num_tokens = cfg.data.n_channels * num_time_patches
    frames_per_patch = int(round(cfg.data.patch_seconds / cfg.data.target_frame_seconds))
    n_bands = len(cfg.data.band_defs)

    return {
        "patch_len": patch_len,
        "patch_stride": patch_stride,
        "total_points": total_points,
        "num_time_patches": num_time_patches,
        "num_tokens": num_tokens,
        "frames_per_patch": frames_per_patch,
        "n_bands": n_bands,
    }


def build_batch_token_mask(batch_size, num_tokens, cfg, device):
    masks = []
    for _ in range(batch_size):
        mask = generate_block_mask(
            num_tokens=num_tokens,
            mask_ratio=cfg.mask.mask_ratio,
        )
        masks.append(mask)

    return torch.tensor(
        np.stack(masks, axis=0),
        dtype=torch.float32,
        device=device,
    )


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if value.device.type == "cpu":
                moved[key] = value.to(device, non_blocking=True)
            else:
                moved[key] = value
        else:
            moved[key] = value
    return moved


@torch.no_grad()
def visualize_train_reconstruction(
    model,
    loader,
    cfg,
    device,
    save_dir,
    max_samples=4,
):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    batch = next(iter(loader))
    batch = move_batch_to_device(batch, device)

    token_inputs = batch["token_inputs"]
    targets = batch["targets"]
    token_channel_indices = batch["token_channel_indices"]
    token_time_indices = batch["token_time_indices"]
    token_valid_mask = batch["token_valid_mask"]

    B, S, _ = token_inputs.shape

    token_mask = build_batch_token_mask(B, S, cfg, device)
    masked_inputs = apply_token_mask(tokens=token_inputs, token_mask=token_mask)

    pred_norm = model(
        token_inputs=masked_inputs,
        token_channel_indices=token_channel_indices,
        token_time_indices=token_time_indices,
    )

    pred = pred_norm.detach().cpu().numpy()
    target = targets.detach().cpu().numpy()
    token_mask_np = token_mask.detach().cpu().numpy()
    token_valid_np = token_valid_mask.detach().cpu().numpy()
    token_ch_np = token_channel_indices.detach().cpu().numpy()
    token_t_np = token_time_indices.detach().cpu().numpy()

    band_names = [x[0] for x in cfg.data.band_defs]
    num_to_plot = min(max_samples, B)

    for b in range(num_to_plot):
        valid_indices = np.where(token_valid_np[b] > 0.5)[0]
        masked_valid_indices = np.where(
            (token_valid_np[b] > 0.5) & (token_mask_np[b] > 0.5)
        )[0]
        unmasked_valid_indices = np.where(
            (token_valid_np[b] > 0.5) & (token_mask_np[b] < 0.5)
        )[0]

        if len(valid_indices) == 0:
            print(f"[Visualization] sample {b}: no valid token, skip.")
            continue
        if len(masked_valid_indices) == 0:
            print(f"[Visualization] sample {b}: no masked valid token, skip.")
            continue
        if len(unmasked_valid_indices) == 0:
            print(f"[Visualization] sample {b}: no unmasked valid token, skip.")
            continue

        masked_token_idx = int(np.random.choice(masked_valid_indices))
        unmasked_token_idx = int(np.random.choice(unmasked_valid_indices))

        examples = [("masked", masked_token_idx), ("unmasked", unmasked_token_idx)]

        F = target.shape[2]
        K = target.shape[3]
        x = np.arange(K)

        fig, axes = plt.subplots(
            nrows=F,
            ncols=2,
            figsize=(12, 2.2 * F),
            squeeze=False,
        )

        for col, (case_name, tok_idx) in enumerate(examples):
            ch_idx = int(token_ch_np[b, tok_idx])
            time_idx = int(token_t_np[b, tok_idx])
            ch_name = STANDARD_64_CHANNELS[ch_idx]

            for f in range(F):
                ax = axes[f][col]
                ax.plot(x, target[b, tok_idx, f], marker="o", linewidth=2, label="target")
                ax.plot(x, pred[b, tok_idx, f], marker="x", linewidth=2, label="pred")
                ax.set_title(
                    f"{case_name} | token={tok_idx} | {ch_name} | patch={time_idx} | {band_names[f]}"
                )
                ax.set_xlabel("frame inside patch")
                ax.set_ylabel("log band power")
                ax.grid(True, alpha=0.3)
                if f == 0:
                    ax.legend()

        plt.tight_layout()
        save_path = os.path.join(save_dir, f"train_reconstruction_sample_{b}.png")
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"[Visualization] saved: {save_path}")


def main():
    cfg = Config()

    # ---- DDP init (torchrun 注入 RANK/LOCAL_RANK/WORLD_SIZE) ----
    if cfg.train.distributed:
        rank, local_rank, world_size, device_index = setup_ddp(cfg.train.backend)
    else:
        rank, local_rank, world_size, device_index = 0, 0, 1, 0

    device = torch.device(f"cuda:{device_index}")
    set_seed(cfg.train.seed + rank)   # 每个 rank 用不同随机性 (mask 多样性)
    rank0_print(f"Distributed: mode={cfg.train.parallel_mode}, "
                f"world_size={world_size}, rank={rank}, device={device}")

    # 期望多卡但只起了一个进程 -> 多半忘了用 torchrun, 1.2B 单卡会 OOM
    if cfg.train.distributed and world_size == 1:
        rank0_print(
            "[WARN] distributed=True but world_size==1. "
            "用 `torchrun --standalone --nproc_per_node=4 largeScale_pretrain_main.py` 启动, "
            "否则会单卡跑 (1.2B 很可能 OOM)。"
        )

    if cfg.data.use_multi_lance_parts:
        part_paths, storage_options = resolve_dataset_inputs(cfg)
        rank0_print(
            f"Found {len(part_paths)} lance parts "
            f"(data_source={getattr(cfg.data, 'data_source', 'mount')})."
        )
        dataset = MultiLanceEEGPretrainDataset(
            lance_paths=part_paths,
            storage_options=storage_options,
        )
    else:
        dataset = LanceEEGPretrainDataset(
            lance_path=cfg.data.lance_path,
        )

    rank0_print("Using device:", device)

    shape_params = compute_shape_params(cfg)

    patch_len = shape_params["patch_len"]
    num_time_patches = shape_params["num_time_patches"]
    frames_per_patch = shape_params["frames_per_patch"]
    n_bands = shape_params["n_bands"]

    rank0_print("\n===== Shape Params =====")
    for k, v in shape_params.items():
        rank0_print(f"{k}: {v}")

    # dataset 已在上方按 auto_scan_parts 构建, 这里不再重复构建/扫描。
    rank0_print("\n===== Loading Processed EEG Samples From Lance =====")
    rank0_print("dataset size:", len(dataset))

    if len(dataset) < 2:
        raise ValueError(
            "Too few samples. Need at least 2 for train/val split. "
            "Please regenerate Lance with shorter clip_seconds or use longer recordings."
        )

    s0 = dataset[0]

    rank0_print("\nFirst Lance sample:")
    rank0_print("  token_inputs:          ", tuple(s0["token_inputs"].shape))
    rank0_print("  targets:               ", tuple(s0["targets"].shape))
    rank0_print("  token_channel_indices: ", tuple(s0["token_channel_indices"].shape))
    rank0_print("  token_time_indices:    ", tuple(s0["token_time_indices"].shape))
    rank0_print("  token_valid_mask:      ", tuple(s0["token_valid_mask"].shape))
    rank0_print("  channel_valid_mask:    ", tuple(s0["channel_valid_mask"].shape))
    rank0_print("  valid channels:        ", int(s0["channel_valid_mask"].sum().item()), "/ 64")

    rank0_print("dataset size:", len(dataset))

    n_total = len(dataset)
    if hasattr(dataset, "lengths") and len(getattr(dataset, "lengths")) > 1:
        train_ranges, val_ranges = split_parts_by_rows(
            dataset.lengths,
            train_ratio=0.8,
            seed=cfg.train.seed,
        )
    else:
        n_train = max(1, int(n_total * 0.8))
        n_val = n_total - n_train
        if n_val == 0:
            n_train = n_total - 1
            n_val = 1
        train_ranges = [(0, n_train)]
        val_ranges = [(n_train, n_val)]

    n_train = sum(length for _, length in train_ranges)
    n_val = sum(length for _, length in val_ranges)
    train_set = dataset
    val_set = dataset

    rank0_print(f"\n===== Dataset Split =====")
    rank0_print(f"train: {n_train}, val: {n_val}")
    rank0_print(
        f"part-local block sampling: train_ranges={len(train_ranges)}, "
        f"val_ranges={len(val_ranges)}"
    )

    train_batch_size = min(cfg.train.batch_size, n_train)
    val_batch_size = min(cfg.train.batch_size, n_val)

    train_batch_sampler = DistributedBlockBatchSampler(
        train_ranges,
        batch_size=train_batch_size,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=cfg.train.seed,
        locality_group_size=getattr(cfg.train, "locality_group_size", 1),
    )
    val_batch_sampler = DistributedBlockBatchSampler(
        val_ranges,
        batch_size=val_batch_size,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        seed=cfg.train.seed,
        locality_group_size=1,
    )
    rank0_print(
        f"train batches/rank={len(train_batch_sampler)}, "
        f"val batches/rank={len(val_batch_sampler)}, "
        f"dropped_train_rows={train_batch_sampler.dropped_rows}, "
        f"locality_group_size={getattr(cfg.train, 'locality_group_size', 1)}"
    )

    # lance 不是 fork-safe -> worker 必须用 spawn/forkserver 创建 (num_workers=0 时不需要)
    mp_ctx = cfg.train.dataloader_mp_context if cfg.train.num_workers > 0 else None

    base_train_loader = DataLoader(
        train_set,
        batch_sampler=train_batch_sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=False,                    # PrefetchLoader 自己 pin
        collate_fn=collate_fn,
        persistent_workers=(cfg.train.num_workers > 0),
        multiprocessing_context=mp_ctx,
        prefetch_factor=getattr(cfg.train, "prefetch_factor", 2) if cfg.train.num_workers > 0 else None,
    )

    base_val_loader = DataLoader(
        val_set,
        batch_sampler=val_batch_sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=False,
        collate_fn=collate_fn,
        persistent_workers=(cfg.train.num_workers > 0),
        multiprocessing_context=mp_ctx,
        prefetch_factor=getattr(cfg.train, "prefetch_factor", 2) if cfg.train.num_workers > 0 else None,
    )

    use_prefetch_loader = getattr(cfg.train, "use_prefetch_loader", True)
    prefetch = getattr(cfg.train, "prefetch", 2)

    if use_prefetch_loader:
        train_loader = PrefetchLoader(
            base_train_loader,
            device=device,
            prefetch=prefetch,
        )
        val_loader = PrefetchLoader(
            base_val_loader,
            device=device,
            prefetch=prefetch,
        )
        rank0_print(f"PrefetchLoader enabled: prefetch={prefetch}")
    else:
        train_loader = base_train_loader
        val_loader = base_val_loader
        rank0_print("PrefetchLoader disabled")


    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    rank0_print("\n===== Building Model =====")
    model = EEGPretrainModel(
        input_dim=patch_len,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        depth=cfg.model.depth,
        mlp_ratio=cfg.model.mlp_ratio,
        dropout=cfg.model.dropout,
        n_channels=cfg.data.n_channels,
        n_time_patches=num_time_patches,
        n_bands=n_bands,
        frames_per_patch=frames_per_patch,
        use_grad_checkpoint=cfg.train.use_grad_checkpoint,
    ).to(device)

    total_params = count_parameters(model)

    rank0_print(' ')
    rank0_print("--------------------------------------------------------------------------")
    rank0_print(f"Total trainable parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    rank0_print("--------------------------------------------------------------------------")
    rank0_print(' ')

    # ---- 多卡包裹: DDP (复制) 或 FSDP (ZeRO-3 分片) ----
    if cfg.train.distributed and world_size > 1:
        if cfg.train.parallel_mode == "fsdp":
            # 按 TransformerBlock 为单位分片; bf16 计算 + fp32 梯度规约
            wrap_policy = functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls={TransformerBlock},
            )
            mp_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.bfloat16,
            )
            model = FSDP(
                model,
                auto_wrap_policy=wrap_policy,
                mixed_precision=mp_policy,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                device_id=device_index,
                use_orig_params=True,          # 保留原始参数名/形状, optimizer 分组才正确
                limit_all_gathers=True,
            )
            rank0_print("Wrapped model in FSDP (FULL_SHARD, bf16).")
        else:
            model = DDP(
                model,
                device_ids=[device_index],
                output_device=device_index,
                find_unused_parameters=False,  # 所有参数都参与, 关掉以提速
                gradient_as_bucket_view=True,
            )
            rank0_print("Wrapped model in DDP.")

    # 不对 norm / bias / embedding 做 weight decay
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "embed" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=tuple(cfg.train.betas),
        fused=cfg.train.use_fused_adam,
    )
    steps_per_epoch = max(1, len(train_loader) // cfg.train.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.train.num_epochs

    def lr_lambda(step):
        if step < cfg.train.warmup_steps:
            return step / max(1, cfg.train.warmup_steps)
        progress = (step - cfg.train.warmup_steps) / max(1, total_steps - cfg.train.warmup_steps)
        progress = min(1.0, progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine decay to 0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = BalancedBandTokenTrajectoryLoss()

    # bf16 不需要 scaler; 只有 fp16 才用
    use_scaler = cfg.train.use_amp and cfg.train.amp_dtype == "fp16"
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler) if use_scaler else None

    rank0_print("\n===== Start Training =====")
    best_val = float("inf")

    if is_main_process():
        ensure_dir_for_file(cfg.train.save_path)

    for epoch in range(cfg.train.num_epochs):
        rank0_print(f"\n===== Epoch {epoch + 1}/{cfg.train.num_epochs} =====")

        train_batch_sampler.set_epoch(epoch)   # 每个 epoch 换 block 顺序
        val_batch_sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            cfg=cfg,
            scheduler=scheduler,
            scaler=scaler,
        )

        val_loss = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            cfg=cfg,
        )

        # 把各 rank 的 loss 求平均, 得到全局 loss
        train_loss = reduce_mean(train_loss, world_size, device)
        val_loss = reduce_mean(val_loss, world_size, device)

        rank0_print(f"Epoch {epoch + 1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        # 取完整权重: FSDP 下需要所有 rank 一起进入 gather 上下文, 只有 rank0 拿到张量
        if isinstance(model, FSDP):
            save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_cfg):
                state_dict = model.state_dict()
        elif hasattr(model, "module"):     # DDP
            state_dict = model.module.state_dict()
        else:                              # 单卡
            state_dict = model.state_dict()

        if is_main_process():
            base_dir = os.path.dirname(cfg.train.save_path)
            base_name = os.path.basename(cfg.train.save_path).replace(".pt", "")
            save_path = os.path.join(base_dir, f"{base_name}_{epoch}.pt")

            torch.save(
                {
                    "model_state_dict": state_dict,
                    "config": cfg,
                    "shape_params": shape_params,
                },
                save_path,
            )
            rank0_print(f"Saved model to {save_path}")

        if val_loss < best_val:
            best_val = val_loss

    # FSDP 下单 rank 前向是 collective, 会 hang -> 跳过可视化 (用保存的 ckpt 离线画)
    if isinstance(model, FSDP):
        rank0_print("\n[Visualization] FSDP 模式跳过 (请用保存的 checkpoint 离线可视化)。")
    elif is_main_process():
        rank0_print("\n===== Visualizing Train Reconstruction =====")
        vis_model = model.module if hasattr(model, "module") else model
        visualize_train_reconstruction(
            model=vis_model,
            loader=train_loader,
            cfg=cfg,
            device=device,
            save_dir=cfg.train.vis_dir,
            max_samples=4,
        )

    rank0_print("\nDone.")
    rank0_print(f"Best val loss: {best_val:.6f}")
    rank0_print(f"Visualization saved to: {cfg.train.vis_dir}")

    cleanup_ddp()


if __name__ == "__main__":
    main()
