from typing import Callable

import numpy as np
from numpy.typing import NDArray


def latent_scale(first_batch: NDArray):
    """Return the standard deviation of every entry of the first batch of latents."""

    return np.std(first_batch)


def ldm_loss(
    z: NDArray,
    sigma_hat: float,
    t: NDArray,
    eps: NDArray,
    alpha_bars: NDArray,
    eps_model: Callable[[NDArray, NDArray], NDArray],
    cond: NDArray | None = None,
):
    """Return (z_t, loss) for one evaluation of the latent diffusion objective."""

    if cond is not None and (z.shape[0] != cond.shape[0] or z.shape[2:] != cond.shape[2:]):
        raise ValueError

    alpha_bars_t = alpha_bars[t - 1][:, None, None, None]
    z_t = np.sqrt(alpha_bars_t) * (z / sigma_hat) + np.sqrt(1 - alpha_bars_t) * eps

    net_in = z_t if cond is None else np.concat([z_t, cond], axis=1)
    loss = np.mean(np.sum((eps_model(net_in, t) - eps) ** 2, axis=(1, 2, 3))).item()

    return z_t, loss
