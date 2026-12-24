"""Dual-channel observations and their data-consistency update."""

from torch.nn import functional as F

from .optics import spatially_varying_blur


def bicubic_initialization(lr_hsi, scale):
    """Upsample an NCHW HSI to the PAN grid."""
    return F.interpolate(lr_hsi, scale_factor=scale, mode="bicubic", align_corners=False)


def project_observations(estimate, *, scale, srf, kernels, hsi_weights, pan_weights):
    """Project an NCHW estimate into its LR-HSI and PAN observation grids.

    Pass a normalized spectral response of shape (N, C). HSI weights
    can be shared or band-dependent, while PAN weights have one channel.
    """
    if estimate.ndim != 4:
        raise ValueError("Expected an NCHW estimate.")
    batch, bands, height, width = estimate.shape
    if not isinstance(scale, int) or scale < 1 or height % scale or width % scale:
        raise ValueError("The HR grid must be divisible by a positive integer scale.")
    if srf.shape != (batch, bands):
        raise ValueError("The spectral response must have shape (N, C).")

    blurred_hsi = spatially_varying_blur(estimate, kernels, hsi_weights)
    lr_hsi = F.avg_pool2d(blurred_hsi, scale)
    projected_pan = (estimate * srf[:, :, None, None]).sum(dim=1, keepdim=True)
    pan = spatially_varying_blur(projected_pan, kernels, pan_weights)
    return lr_hsi, pan


def data_consistency_step(
    estimate,
    lr_hsi,
    pan,
    *,
    scale,
    srf,
    kernels,
    hsi_weights,
    pan_weights,
    pan_reliability,
    hsi_step,
    pan_step,
):
    """Apply the fixed-coefficient SV-DCU update in Eq. 4 with area sampling.

    estimate, lr_hsi and pan are NCHW. srf is a normalized (N, C) spectral
    response. pan_reliability is (N, 1, H, W) and multiplies the PAN residual
    once. Step sizes are supplied by the caller.
    """
    hsi_prediction, pan_prediction = project_observations(
        estimate, scale=scale, srf=srf, kernels=kernels,
        hsi_weights=hsi_weights, pan_weights=pan_weights,
    )
    if lr_hsi.shape != hsi_prediction.shape:
        raise ValueError("The LR-HSI and estimate must match the supplied scale.")
    if pan.shape != pan_prediction.shape or pan_reliability.shape != pan.shape:
        raise ValueError("PAN and reliability must be one-channel maps on the HR grid.")

    hsi_residual = hsi_prediction - lr_hsi
    hsi_backprojection = (
        hsi_residual.repeat_interleave(scale, -1).repeat_interleave(scale, -2) / scale**2
    )
    hsi_gradient = spatially_varying_blur(hsi_backprojection, kernels, hsi_weights, adjoint=True)

    response = srf[:, :, None, None]
    pan_residual = pan_prediction - pan
    pan_gradient = response * spatially_varying_blur(
        pan_reliability * pan_residual, kernels, pan_weights, adjoint=True
    )
    return estimate - hsi_step * hsi_gradient - pan_step * pan_gradient
