"""Prepare one scene for a model that uses batched tensor layouts."""

from .paired import PairedNPZDataset


def model_inputs(sample, device):
    keys = (*PairedNPZDataset.required_keys, "pan_reliability")
    inputs = {key: sample[key].unsqueeze(0).to(device) for key in keys if key != "kernels"}
    inputs["kernels"] = sample["kernels"].to(device)
    return inputs
