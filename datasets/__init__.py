"""Paired HSI and PAN datasets."""

from .paired import PairedNPZDataset
from .synthetic import SyntheticPairs


def build_dataset(data_config, *, scale, seed):
    if data_config["path"] is None:
        return SyntheticPairs(size=data_config["synthetic_samples"], scale=scale, seed=seed)
    return PairedNPZDataset(data_config["path"], scale=scale)
