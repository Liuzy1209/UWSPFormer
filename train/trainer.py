"""Fit the HSI and PAN step sizes against reference images."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from datasets import SyntheticPairs
from datasets.batching import model_inputs
from uwspformer import DataConsistencyReconstruction


def train_step_sizes(*, iterations, learning_rate, seed, dataset=None, model=None, device="cpu"):
    """Return the fitted HSI and PAN step sizes and the final training loss."""
    if iterations < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Iterations and learning rate must be positive.")

    if model is None:
        model = DataConsistencyReconstruction()
    if dataset is None:
        dataset = SyntheticPairs(size=8, scale=model.scale, seed=seed)

    model = model.to(device).train()
    initial_steps = torch.tensor((model.hsi_step, model.pan_step), device=device).clamp_min(1e-6)
    raw_step_sizes = nn.Parameter(initial_steps + torch.log(-torch.expm1(-initial_steps)))
    optimizer = torch.optim.AdamW([raw_step_sizes], lr=learning_rate, weight_decay=0)
    loader = DataLoader(
        dataset, batch_size=None, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    samples = iter(loader)
    for _ in range(iterations):
        sample = next(samples, None)
        if sample is None:
            samples = iter(loader)
            sample = next(samples)
        if "reference" not in sample:
            raise ValueError(f"{sample['name']} needs a reference HSI for training.")
        reference = sample["reference"].unsqueeze(0).to(device)
        output = model(**model_inputs(sample, device), step_sizes=F.softplus(raw_step_sizes))
        loss = F.smooth_l1_loss(output, reference, beta=0.01)
        if not torch.isfinite(loss):
            raise ValueError(f"Training loss is nonfinite for {sample['name']}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    hsi_step, pan_step = F.softplus(raw_step_sizes.detach()).tolist()
    return hsi_step, pan_step, loss.detach().item()
