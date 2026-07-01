import contextlib
import time

import torch
import torch.distributed as dist
import numpy as np
from masking import generate_block_mask, apply_token_mask
from dist_utils import is_main_process


def _amp_ctx(cfg, device):
    """Return an autocast context manager (no-op if AMP disabled)."""
    if not cfg.train.use_amp or device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if cfg.train.amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def build_batch_token_mask(batch_size, num_tokens, cfg, device):
    masks = np.stack([
        generate_block_mask(
            num_tokens=num_tokens,
            mask_ratio=cfg.mask.mask_ratio,
        )
        for _ in range(batch_size)
    ], axis=0)

    return torch.from_numpy(masks).float().to(device)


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


def _rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _should_print_timing(cfg, step):
    if not getattr(cfg.train, "print_step_timing", True):
        return False
    print_every = int(getattr(cfg.train, "print_every", 50))
    if print_every <= 0 or step % print_every != 0:
        return False
    if getattr(cfg.train, "print_timing_all_ranks", False):
        return True
    return is_main_process()


def _sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    cfg,
    scheduler=None,
    scaler=None,
):
    model.train()
    total_loss = 0.0
    num_batches = 0
    accum = max(1, cfg.train.grad_accum_steps)
    total_batches = len(loader)

    optimizer.zero_grad(set_to_none=True)
    end = time.perf_counter()

    for step, batch in enumerate(loader):
        data_time = time.perf_counter() - end
        _sync_if_cuda(device)
        compute_start = time.perf_counter()

        batch = move_batch_to_device(batch, device)

        token_inputs = batch["token_inputs"]                    # [B, S, L]
        targets = batch["targets"]                              # [B, S, F, K]
        token_channel_indices = batch["token_channel_indices"]  # [B, S]
        token_time_indices = batch["token_time_indices"]        # [B, S]
        token_valid_mask = batch["token_valid_mask"]            # [B, S]

        B, S, _ = token_inputs.shape

        token_mask = build_batch_token_mask(
            batch_size=B,
            num_tokens=S,
            cfg=cfg,
            device=device,
        )

        masked_inputs = apply_token_mask(
            tokens=token_inputs,
            token_mask=token_mask,
        )

        is_step = ((step + 1) % accum == 0)

        # 累积梯度的非更新步, 跳过 DDP 的梯度 all-reduce (省一次通信)。
        if (not is_step) and hasattr(model, "no_sync"):
            sync_ctx = model.no_sync()
        else:
            sync_ctx = contextlib.nullcontext()

        with sync_ctx:
            with _amp_ctx(cfg, device):
                pred = model(
                    token_inputs=masked_inputs,
                    token_channel_indices=token_channel_indices,
                    token_time_indices=token_time_indices,
                    token_valid_mask=token_valid_mask,   # 注意力屏蔽无效 token
                )

                loss = criterion(
                    pred=pred,
                    target=targets,
                    token_valid_mask=token_valid_mask,
                    token_mask=token_mask,               # 只在被 mask 的 token 上算 loss
                )

            # 除以 accum 让累积的梯度等价于一个大 batch 的平均梯度。
            loss_to_backward = loss / accum

            if scaler is not None:
                scaler.scale(loss_to_backward).backward()
            else:
                loss_to_backward.backward()

        if is_step:
            if cfg.train.grad_clip and cfg.train.grad_clip > 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                # FSDP 的梯度是分片的, 必须用它自带的 clip_grad_norm_ 做跨 rank 规约;
                # DDP/单卡用标准接口即可。
                if hasattr(model, "clip_grad_norm_"):
                    model.clip_grad_norm_(cfg.train.grad_clip)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        total_loss += loss.item()
        num_batches += 1
        _sync_if_cuda(device)
        compute_time = time.perf_counter() - compute_start
        end = time.perf_counter()

        if _should_print_timing(cfg, step):
            current_step = step + 1
            progress = 100.0 * current_step / max(1, total_batches)
            cur_lr = optimizer.param_groups[0]["lr"]
            update_tag = "update" if is_step else "accum"
            print(
                f"rank={_rank()} step={current_step}/{total_batches} "
                f"({progress:.2f}%), "
                f"loss={loss.item():.6f}, "
                f"lr={cur_lr:.2e}, "
                f"input_mask_ratio={token_mask.mean().item():.3f}, "
                f"data_time={data_time:.3f}s, "
                f"compute_time={compute_time:.3f}s, "
                f"{update_tag}",
                flush=True,
            )

    return total_loss / max(1, num_batches)


@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    criterion,
    device,
    cfg,
):
    model.eval()
    total_loss = 0.0

    for step, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)

        token_inputs = batch["token_inputs"]
        targets = batch["targets"]
        token_channel_indices = batch["token_channel_indices"]
        token_time_indices = batch["token_time_indices"]
        token_valid_mask = batch["token_valid_mask"]

        B, S, _ = token_inputs.shape

        # 验证集用确定性 mask, 保证 val loss 跨 epoch 可比 (不污染全局 RNG)
        rng_state = np.random.get_state()
        np.random.seed(1234 + step)
        token_mask = build_batch_token_mask(
            batch_size=B,
            num_tokens=S,
            cfg=cfg,
            device=device,
        )
        np.random.set_state(rng_state)

        masked_inputs = apply_token_mask(
            tokens=token_inputs,
            token_mask=token_mask,
        )

        with _amp_ctx(cfg, device):
            pred = model(
                token_inputs=masked_inputs,
                token_channel_indices=token_channel_indices,
                token_time_indices=token_time_indices,
                token_valid_mask=token_valid_mask,
            )

            loss = criterion(
                pred=pred,
                target=targets,
                token_valid_mask=token_valid_mask,
                token_mask=token_mask,
            )

        total_loss += loss.item()

    return total_loss / max(1, len(loader))
