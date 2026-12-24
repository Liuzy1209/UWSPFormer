"""Generate paired tensors for examples and training checks."""

import torch

from .modules.observation import project_observations


def make_pair(*, generator, scale=4):
    """Return reference HSI, LR-HSI, PAN, and the observation coefficients."""
    bands, height, width = 4, 4 * scale, 6 * scale
    reference = torch.rand((1, bands, height, width), generator=generator)
    identity_psf = torch.zeros((3, 3))
    identity_psf[1, 1] = 1
    kernels = torch.stack((identity_psf, torch.full((3, 3), 1 / 9)))
    weights = torch.rand((1, 2, 1, height, width), generator=generator).softmax(dim=1)
    optics = {
        "srf": torch.full((1, bands), 1 / bands),
        "kernels": kernels,
        "hsi_weights": weights,
        "pan_weights": weights,
    }
    lr_hsi, pan = project_observations(reference, scale=scale, **optics)
    return reference, lr_hsi, pan, optics
