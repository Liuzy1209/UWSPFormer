"""Run reconstruction on a synthetic HSI and PAN pair."""

import argparse

import torch

from .model import DataConsistencyReconstruction
from .synthetic import make_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1, help="Number of data-consistency updates.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be a positive integer.")

    generator = torch.Generator().manual_seed(0)
    scale = 4
    truth, lr_hsi, pan, optics = make_pair(generator=generator, scale=scale)
    reconstruct = DataConsistencyReconstruction(scale=scale, steps=args.steps)
    updated = reconstruct(
        lr_hsi, pan, **optics, pan_reliability=torch.ones_like(pan),
    )
    assert updated.shape == truth.shape and bool(torch.isfinite(updated).all())
    print(f"Data-consistency output shape (N, C, H, W) = {tuple(updated.shape)}")


if __name__ == "__main__":
    main()
