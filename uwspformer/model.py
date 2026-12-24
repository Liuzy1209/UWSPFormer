"""Reconstruction from paired low-resolution HSI and high-resolution PAN."""

import math

from torch import nn

from .modules.observation import bicubic_initialization, data_consistency_step


class DataConsistencyReconstruction(nn.Module):
    """Initialize on the PAN grid and apply fixed-coefficient SV-DCU updates.

    All image tensors use NCHW layout. The caller supplies the observation
    coefficients for its sensor pair. The same coefficients are used in each
    update, and the result has the HSI band count and the PAN spatial size.
    """

    def __init__(self, *, scale=4, steps=1, hsi_step=0.5, pan_step=0.5):
        super().__init__()
        if type(scale) is not int or scale < 1:
            raise ValueError("Scale must be a positive integer.")
        if type(steps) is not int or steps < 1:
            raise ValueError("Steps must be a positive integer.")
        if any(not math.isfinite(step) or step < 0 for step in (hsi_step, pan_step)):
            raise ValueError("Step sizes must be finite and nonnegative.")

        self.scale = scale
        self.steps = steps
        self.hsi_step = hsi_step
        self.pan_step = pan_step

    def forward(
        self, lr_hsi, pan, *, srf, kernels, hsi_weights, pan_weights, pan_reliability,
        step_sizes=None,
    ):
        if lr_hsi.ndim != 4 or pan.ndim != 4:
            raise ValueError("Expected NCHW HSI and PAN tensors.")
        batch, _, height, width = lr_hsi.shape
        if pan.shape != (batch, 1, height * self.scale, width * self.scale):
            raise ValueError("PAN must have one channel and match the upsampled HSI grid.")

        hsi_step, pan_step = (self.hsi_step, self.pan_step) if step_sizes is None else step_sizes
        estimate = bicubic_initialization(lr_hsi, self.scale)
        for _ in range(self.steps):
            estimate = data_consistency_step(
                estimate, lr_hsi, pan,
                scale=self.scale, srf=srf, kernels=kernels,
                hsi_weights=hsi_weights, pan_weights=pan_weights,
                pan_reliability=pan_reliability,
                hsi_step=hsi_step, pan_step=pan_step,
            )
        return estimate
