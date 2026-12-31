import numpy as np


def dae_loss_and_grads(
    X: list[list[float]],
    U: list[list[float]],
    W_enc: list[list[float]],
    b_enc: list[float],
    W_dec: list[list[float]],
    b_dec: list[float],
    p: float = 0.25,
):
    """Masking-noise denoising auto-encoder with a rectifier encoder and a softplus reconstruction layer."""

    x, u, we, be, wd, bd = map(np.array, (X, U, W_enc, b_enc, W_dec, b_dec))

    B, d = x.shape

    X_tilde = np.where(u < p, 0, x)

    z = X_tilde @ we.T + be
    h = np.maximum(z, 0)
    f = h @ wd.T + bd

    sp_f = np.logaddexp(0, f)
    l = (x - sp_f) ** 2
    loss = np.mean(np.sum(l, axis=1))

    df = 2 * (sp_f - x) * np.exp(-np.logaddexp(0, -f)) / B

    dW_dec = (h.T @ df).T
    db_dec = np.sum(df, axis=0)
    dh = df @ wd

    dz = np.where(z > 0, dh, 0)

    dW_enc = (X_tilde.T @ dz).T
    db_enc = np.sum(dz, axis=0)

    return {
        'loss': loss.item(),
        'X_tilde': X_tilde.tolist(),
        'grads': {
            'W_enc': dW_enc.tolist(),
            'b_enc': db_enc.tolist(),
            'W_dec': dW_dec.tolist(),
            'b_dec': db_dec.tolist(),
        },
    }
