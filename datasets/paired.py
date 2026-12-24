"""Load paired observations from NumPy archives with pickle loading disabled."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PairedNPZDataset(Dataset):
    """Read one scene per .npz, using float arrays with these shapes.

    lr_hsi: (C, h, w)
    pan: (1, H, W)
    srf: (C,)
    kernels: (M, kH, kW)
    hsi_weights: (M, 1 or C, H, W)
    pan_weights: (M, 1, H, W)
    pan_reliability: (1, H, W), optional, defaults to one
    reference: (C, H, W), required for training
    """

    required_keys = ("lr_hsi", "pan", "srf", "kernels", "hsi_weights", "pan_weights")

    def __init__(self, path, *, scale):
        path = Path(path)
        self.paths = sorted(path.glob("*.npz")) if path.is_dir() else [path]
        if not self.paths or any(p.suffix.lower() != ".npz" or not p.is_file() for p in self.paths):
            raise ValueError(f"Expected a .npz file or a directory containing .npz files: {path}")
        self.scale = scale

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with np.load(path, allow_pickle=False) as scene:
            missing = set(self.required_keys) - set(scene.files)
            if missing:
                raise ValueError(f"{path.name} is missing {', '.join(sorted(missing))}.")
            keys = (*self.required_keys, "pan_reliability", "reference")
            arrays = {key: torch.from_numpy(scene[key].astype(np.float32, copy=False))
                      for key in keys if key in scene}

        lr_hsi, pan = arrays["lr_hsi"], arrays["pan"]
        if lr_hsi.ndim != 3 or any(size == 0 for size in lr_hsi.shape):
            raise ValueError(f"{path.name}: lr_hsi must have shape (C, h, w).")
        bands, height, width = lr_hsi.shape
        hr_shape = (height * self.scale, width * self.scale)
        if pan.shape != (1, *hr_shape):
            raise ValueError(f"{path.name}: pan must have shape (1, {hr_shape[0]}, {hr_shape[1]}).")
        if arrays["srf"].shape != (bands,) or arrays["kernels"].ndim != 3:
            raise ValueError(f"{path.name}: expected srf (C,) and kernels (M, kH, kW).")
        count = arrays["kernels"].shape[0]
        if arrays["hsi_weights"].shape not in ((count, 1, *hr_shape), (count, bands, *hr_shape)):
            raise ValueError(f"{path.name}: invalid hsi_weights shape.")
        if arrays["pan_weights"].shape != (count, 1, *hr_shape):
            raise ValueError(f"{path.name}: invalid pan_weights shape.")
        if "reference" in arrays and arrays["reference"].shape != (bands, *hr_shape):
            raise ValueError(f"{path.name}: reference must have shape (C, H, W).")
        if "pan_reliability" not in arrays:
            arrays["pan_reliability"] = torch.ones_like(pan)
        if arrays["pan_reliability"].shape != pan.shape:
            raise ValueError(f"{path.name}: pan_reliability must have the same shape as pan.")
        return {"name": path.stem, **arrays}
