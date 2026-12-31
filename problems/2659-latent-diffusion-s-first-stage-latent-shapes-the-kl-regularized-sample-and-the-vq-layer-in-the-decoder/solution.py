import numpy as np
from numpy.typing import NDArray


def latent_shape(H: int, W: int, f: int, c: int):
    """Return (c, H // f, W // f), or raise ValueError for an invalid factor."""

    if f <= 0 or (f & (f - 1) != 0) or H % f or W % f:
        raise ValueError

    return c, H // f, W // f


def kl_latent(mu: NDArray, logvar: NDArray, eps: NDArray, kl_weight: float = 1e-6):
    """Return the sampled latent and the weighted KL regularization term."""

    sigma = np.exp(logvar / 2)
    z = mu + sigma * eps

    reg = kl_weight * np.mean(np.sum((mu**2 + sigma**2 - 1 - logvar) / 2, axis=(1, 2, 3)))

    return z, reg.item()


def vq_first_layer(z: NDArray, codebook: NDArray):
    """Quantize every spatial position of z to its nearest codebook row; return (z_q, idx)."""

    B, c, h, w = z.shape

    z = np.moveaxis(z, 1, -1).reshape(-1, c)

    z_sq = np.sum(z * z, axis=1, keepdims=True)
    cb_sq = np.sum(codebook * codebook, axis=1, keepdims=True).T
    d = z_sq + cb_sq - 2 * (z @ codebook.T)

    idx = np.argmin(d, axis=1)
    z_q = codebook[idx]

    idx = idx.reshape(B, h, w)
    z_q = np.moveaxis(z_q.reshape(B, h, w, c), -1, 1)

    return z_q, idx
