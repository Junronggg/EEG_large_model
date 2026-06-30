import bisect
import json
import os

import lance
import numpy as np
import torch
from torch.utils.data import Dataset


def load_storage_options(storage_options_path):
    with open(storage_options_path, "r", encoding="utf-8") as f:
        storage_options = json.load(f)
    return {k: str(v) for k, v in storage_options.items()}


def load_lance_part_paths(list_file):
    part_paths = []
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            path = line.strip()
            if not path:
                continue
            part_paths.append(path)
    return part_paths


def list_lance_parts(bucket, prefix, storage_options=None, scheme="https"):
    """
    列出 TOS 上 s3://{bucket}/{prefix} 下所有 *.lance 数据集目录。

    复用 storage_options.json 里的凭证, 返回排序后的 s3:// 路径列表。
    """
    import pyarrow.fs as pafs

    so = storage_options or {}

    # storage_options.json 里的 endpoint 是 virtual-hosted 形式 (bucket 已在 host 里,
    # 例如 jianyu.tos-s3-...)。pyarrow 需要不含 bucket 的 regional host。
    endpoint = so.get("aws_endpoint", "")
    host = endpoint.split("://", 1)[-1].rstrip("/")
    if host.startswith(bucket + "."):
        host = host[len(bucket) + 1:]

    fs = pafs.S3FileSystem(
        access_key=so.get("aws_access_key_id"),
        secret_key=so.get("aws_secret_access_key"),
        endpoint_override=host,
        region=so.get("aws_region"),
        scheme=scheme,
    )

    base = f"{bucket}/{prefix.strip('/')}/"
    selector = pafs.FileSelector(base, recursive=False)
    infos = fs.get_file_info(selector)

    parts = sorted(
        f"s3://{info.path.rstrip('/')}/"
        for info in infos
        if info.type == pafs.FileType.Directory
        and info.path.rstrip("/").endswith(".lance")
    )

    if len(parts) == 0:
        raise RuntimeError(
            f"No .lance parts found under s3://{bucket}/{prefix} "
            f"(endpoint={host}). Check tos_bucket / tos_prefix / credentials."
        )

    return parts


def resolve_part_paths(cfg, storage_options):
    """
    决定 lance 分片列表的来源:
      - auto_scan_parts=True : 实时扫描 TOS
      - 否则                 : 读取本地 part_paths.txt
    """
    if getattr(cfg.data, "auto_scan_parts", False):
        return list_lance_parts(
            bucket=cfg.data.tos_bucket,
            prefix=cfg.data.tos_prefix,
            storage_options=storage_options,
        )
    return load_lance_part_paths(cfg.data.lance_part_list_file)


def list_lance_parts_local(mount_root, prefix):
    """
    从已挂载的本地路径 (TOS Fuse 挂载, 如 /mnt/tos) 下列出所有 *.lance 目录。
    返回排序后的本地绝对路径列表; 这些路径用 lance.dataset(path) 直接打开,
    不需要 storage_options。
    """
    base = os.path.join(mount_root, prefix.strip("/"))
    if not os.path.isdir(base):
        raise RuntimeError(
            f"挂载路径不存在: {base} 。请确认 TOS 已挂载到 {mount_root}, "
            f"且 tos_prefix={prefix} 正确。"
        )

    parts = sorted(
        os.path.join(base, name)
        for name in os.listdir(base)
        if name.endswith(".lance") and os.path.isdir(os.path.join(base, name))
    )

    if len(parts) == 0:
        raise RuntimeError(f"在 {base} 下没找到任何 .lance 分片。")

    return parts


def resolve_dataset_inputs(cfg):
    """
    根据 data_source 决定 (part_paths, storage_options):
      - "mount": 从本地挂载点列分片, 直接读本地文件 (storage_options=None)
      - "s3"   : 走 TOS S3 API (扫描/读取都用 storage_options)
    """
    mode = getattr(cfg.data, "data_source", "mount")

    if mode == "mount":
        paths = list_lance_parts_local(cfg.data.mount_root, cfg.data.tos_prefix)
        return paths, None

    storage_options = load_storage_options(cfg.data.storage_options_path)
    paths = resolve_part_paths(cfg, storage_options)
    return paths, storage_options


class LanceEEGPretrainDataset(Dataset):
    COLUMNS = [
        "num_tokens",
        "patch_len",
        "n_bands",
        "frames_per_patch",
        "n_channels",
        "token_inputs",
        "targets",
        "token_channel_indices",
        "token_time_indices",
        "token_valid_mask",
        "channel_valid_mask",
    ]

    def __init__(self, lance_path, storage_options=None):
        self.lance_path = lance_path
        self.storage_options = storage_options
        self.ds = None
        self.length = self._get_length()
        # 关闭主进程里打开的句柄, 让 DataLoader 的 worker 进程 fork 后各自重开,
        # 避免跨 fork 共享 lance/object_store 连接导致的问题。
        self.ds = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["ds"] = None
        return state

    def _open(self):
        if self.ds is None:
            if self.storage_options is None:
                self.ds = lance.dataset(self.lance_path)
            else:
                self.ds = lance.dataset(
                    self.lance_path,
                    storage_options=self.storage_options,
                )
        return self.ds

    def _get_length(self):
        ds = self._open()
        return ds.count_rows()

    def __len__(self):
        return self.length

    def _row_to_sample(self, row):
        num_tokens = int(row["num_tokens"])
        patch_len = int(row["patch_len"])
        n_bands = int(row["n_bands"])
        frames_per_patch = int(row["frames_per_patch"])
        n_channels = int(row["n_channels"])

        token_inputs = np.asarray(row["token_inputs"], dtype=np.float32).reshape(
            num_tokens, patch_len
        )
        targets = np.asarray(row["targets"], dtype=np.float32).reshape(
            num_tokens, n_bands, frames_per_patch
        )
        token_channel_indices = np.asarray(row["token_channel_indices"], dtype=np.int64)
        token_time_indices = np.asarray(row["token_time_indices"], dtype=np.int64)
        token_valid_mask = np.asarray(row["token_valid_mask"], dtype=np.float32)
        channel_valid_mask = np.asarray(row["channel_valid_mask"], dtype=np.float32)

        if channel_valid_mask.shape[0] != n_channels:
            raise ValueError(
                f"channel_valid_mask shape mismatch: {channel_valid_mask.shape[0]} != {n_channels}"
            )

        return {
            "token_inputs": torch.from_numpy(token_inputs),
            "targets": torch.from_numpy(targets),
            "token_channel_indices": torch.from_numpy(token_channel_indices),
            "token_time_indices": torch.from_numpy(token_time_indices),
            "token_valid_mask": torch.from_numpy(token_valid_mask),
            "channel_valid_mask": torch.from_numpy(channel_valid_mask),
        }

    def __getitem__(self, idx):
        ds = self._open()
        batch = ds.take(indices=[int(idx)], columns=self.COLUMNS)
        row = batch.to_pylist()[0]
        return self._row_to_sample(row)

    def __getitems__(self, indices):
        ds = self._open()
        if len(indices) == 0:
            return []

        indices = [int(i) for i in indices]
        sorted_pairs = sorted(enumerate(indices), key=lambda x: x[1])
        sorted_positions = [pos for pos, _ in sorted_pairs]
        sorted_indices = [idx for _, idx in sorted_pairs]

        batch = ds.take(indices=sorted_indices, columns=self.COLUMNS)
        samples = [self._row_to_sample(row) for row in batch.to_pylist()]

        outputs = [None] * len(indices)
        for pos, sample in zip(sorted_positions, samples):
            outputs[pos] = sample
        return outputs


class MultiLanceEEGPretrainDataset(Dataset):
    """
    把多个 .lance 分片包装成一个总数据集。
    """

    def __init__(self, lance_paths, storage_options=None):
        if len(lance_paths) == 0:
            raise ValueError("lance_paths is empty")

        self.datasets = [
            LanceEEGPretrainDataset(
                lance_path=path,
                storage_options=storage_options,
            )
            for path in lance_paths
        ]

        self.lengths = [len(ds) for ds in self.datasets]
        self.cumulative_sizes = []
        total = 0
        for n in self.lengths:
            total += n
            self.cumulative_sizes.append(total)

    def __getstate__(self):
        state = self.__dict__.copy()
        for ds in state.get("datasets", []):
            ds.ds = None
        return state

    def __len__(self):
        return self.cumulative_sizes[-1]

    def _locate_index(self, idx):
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"index {idx} out of range")

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        prev_cum = 0 if dataset_idx == 0 else self.cumulative_sizes[dataset_idx - 1]
        sample_idx = idx - prev_cum
        return dataset_idx, sample_idx

    def __getitem__(self, idx):
        dataset_idx, sample_idx = self._locate_index(int(idx))
        return self.datasets[dataset_idx][sample_idx]

    def __getitems__(self, indices):
        if len(indices) == 0:
            return []

        grouped = {}

        for pos, idx in enumerate(indices):
            dataset_idx, sample_idx = self._locate_index(int(idx))
            if dataset_idx not in grouped:
                grouped[dataset_idx] = []
            grouped[dataset_idx].append((pos, sample_idx))

        outputs = [None] * len(indices)

        for dataset_idx, items in grouped.items():
            items = sorted(items, key=lambda x: x[1])
            local_indices = [sample_idx for _, sample_idx in items]
            samples = self.datasets[dataset_idx].__getitems__(local_indices)
            for (pos, _), sample in zip(items, samples):
                outputs[pos] = sample

        return outputs
