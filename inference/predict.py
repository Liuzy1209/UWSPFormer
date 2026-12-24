"""Reconstruct an HSI for one paired scene."""

import torch

from datasets.batching import model_inputs


@torch.inference_mode()
def predict(model, sample, *, device):
    """Return a CPU tensor of shape (C, H, W)."""
    reconstruction = model(**model_inputs(sample, device))[0].cpu()
    if not torch.isfinite(reconstruction).all():
        raise ValueError(f"Reconstruction is nonfinite for {sample['name']}.")
    return reconstruction
