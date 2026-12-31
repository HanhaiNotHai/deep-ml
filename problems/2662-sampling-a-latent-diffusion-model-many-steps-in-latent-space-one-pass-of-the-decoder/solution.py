from typing import Callable

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray


def ldm_sample(
    latent_shape: tuple[int],
    timesteps: list[int],
    eps_model: Callable[[NDArray, int, str | None], NDArray],
    update: Callable[[NDArray, NDArray, int], NDArray],
    decode: Callable[[NDArray], NDArray],
    sigma_hat: float,
    rng: Generator,
    cond: str | None = None,
    null_cond: str | None = None,
    scale: float = 1.0,
):
    """Run the sampler in latent space and decode once; return (x, unet_calls, decoder_calls)."""

    z = rng.standard_normal(latent_shape)

    for t in timesteps:
        if cond is None:
            eps_hat = eps_model(z, t, None)
        elif scale == 1:
            eps_hat = eps_model(z, t, cond)
        else:
            eps_c = eps_model(z, t, cond)
            eps_u = eps_model(z, t, null_cond)
            eps_hat = eps_u + scale * (eps_c - eps_u)

        z = update(z, eps_hat, t)

    x = decode(z * sigma_hat)

    unet_calls = len(timesteps)
    if cond is not None and scale != 1:
        unet_calls *= 2

    return x, unet_calls, 1
