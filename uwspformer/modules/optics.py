"""Spatially varying PSF operators with reflecting boundaries."""

import torch
from torch.nn import functional as F


def _fold_reflection(image, height, width, pad_y, pad_x):
    def fold_last(x, size, pad):
        if pad == 0:
            return x
        return (
            x[..., pad:pad + size]
            + F.pad(x[..., :pad].flip(-1), (1, size - pad - 1))
            + F.pad(x[..., -pad:].flip(-1), (size - pad - 1, 1))
        )

    horizontal = fold_last(image, width, pad_x)
    return fold_last(horizontal.transpose(-2, -1), height, pad_y).transpose(-2, -1)


def spatially_varying_blur(image, kernels, weights, *, adjoint=False):
    """Apply a reflecting PSF mixture or its exact transpose (Eqs. 2 and 6).

    image is (N, C, H, W). kernels is (M, kH, kW) with odd support.
    weights is (N, M, 1, H, W) or (N, M, C, H, W).
    Pass nonnegative, unit-sum PSFs and mixture weights on the image's device
    and dtype. The transpose treats the supplied coefficients as fixed.
    """
    if image.ndim != 4 or kernels.ndim != 3 or weights.ndim != 5:
        raise ValueError("Expected NCHW image, MHW kernels and NMCHW weights.")
    batch, channels, height, width = image.shape
    count, kernel_height, kernel_width = kernels.shape
    if count == 0 or kernel_height % 2 == 0 or kernel_width % 2 == 0:
        raise ValueError("Supply at least one kernel with odd spatial dimensions.")
    if weights.shape not in ((batch, count, 1, height, width), (batch, count, channels, height, width)):
        raise ValueError("Mixture weights must match the image and kernel bank.")
    pad_y, pad_x = kernel_height // 2, kernel_width // 2
    if pad_y >= height or pad_x >= width:
        raise ValueError("Reflection padding must be smaller than the image.")
    result = torch.zeros_like(image)
    if not adjoint:
        padded = F.pad(image, (pad_x, pad_x, pad_y, pad_y), mode="reflect")
        for kernel, weight in zip(kernels, weights.unbind(1)):
            # conv2d performs correlation, so flip the physical convolution kernel.
            filt = kernel.flip((-2, -1)).expand(channels, 1, -1, -1).contiguous()
            result = result + weight * F.conv2d(padded, filt, groups=channels)
        return result

    for kernel, weight in zip(kernels, weights.unbind(1)):
        filt = kernel.flip((-2, -1)).expand(channels, 1, -1, -1).contiguous()
        padded = F.conv_transpose2d(weight * image, filt, groups=channels)
        result = result + _fold_reflection(padded, height, width, pad_y, pad_x)
    return result
