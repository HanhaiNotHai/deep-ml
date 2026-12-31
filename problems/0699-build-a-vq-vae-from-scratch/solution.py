import numpy as np


def vq_vae_loss(
    x: np.ndarray, z_e: np.ndarray, x_recon: np.ndarray, codebook: np.ndarray, beta: float
) -> float:
    """
    Compute the VQ-VAE training loss.

    Args:
        x: Original inputs, shape (N, input_dim).
        z_e: Encoder outputs, shape (N, D).
        x_recon: Decoder reconstructions, shape (N, input_dim).
        codebook: Codebook embeddings, shape (K, D).
        beta: Commitment loss weight.

    Returns:
        Total VQ-VAE loss as a single float scalar.
    """

    d = (
        np.sum(z_e * z_e, axis=1)[:, None]
        - 2.0 * (z_e @ codebook.T)
        + np.sum(codebook * codebook, axis=1)[None, :]
    )

    idx = np.argmin(d, axis=1)
    z_q = codebook[idx]

    rec = np.mean((x - x_recon) ** 2)
    vq = np.mean((z_e - z_q) ** 2)
    return float(rec + vq + beta * vq)
