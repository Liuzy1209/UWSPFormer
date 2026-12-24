"""Deterministic synthetic samples with the same layout as paired archives."""

import torch
from torch.utils.data import Dataset

from uwspformer.synthetic import make_pair


class SyntheticPairs(Dataset):
    def __init__(self, *, size, scale, seed):
        if type(size) is not int or size < 1:
            raise ValueError("synthetic_samples must be a positive integer.")
        self.size = size
        self.scale = scale
        self.seed = seed

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        generator = torch.Generator().manual_seed(self.seed + index)
        reference, lr_hsi, pan, optics = make_pair(generator=generator, scale=self.scale)
        return {
            "name": f"synthetic_{index:04d}",
            "reference": reference[0],
            "lr_hsi": lr_hsi[0],
            "pan": pan[0],
            "pan_reliability": torch.ones_like(pan[0]),
            "srf": optics["srf"][0],
            "kernels": optics["kernels"],
            "hsi_weights": optics["hsi_weights"][0],
            "pan_weights": optics["pan_weights"][0],
        }
