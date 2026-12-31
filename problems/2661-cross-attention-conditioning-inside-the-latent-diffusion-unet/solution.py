import numpy as np
from numpy.typing import NDArray


def softmax(x: NDArray):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def spatial_cross_attention(
    feat: NDArray, ctx: NDArray, Wq: NDArray, Wk: NDArray, Wv: NDArray, Wo: NDArray, n_heads: int
):
    """Let every position of feat (C, h, w) attend to the condition tokens ctx (M, d_tau)."""

    C, h, w = feat.shape
    N = h * w
    M, d = ctx.shape

    f = feat.reshape(C, N).swapaxes(0, 1)

    q = f @ Wq
    k = ctx @ Wk
    v = ctx @ Wv

    q, k, v = map(lambda x: x.reshape(*x.shape[:-1], n_heads, -1), (q, k, v))
    q, k, v = map(lambda x: x.swapaxes(-2, -3), (q, k, v))

    weights = softmax(q @ k.swapaxes(-1, -2) / np.sqrt(k.shape[-1]))
    o = weights @ v

    o = o.swapaxes(-2, -3)
    o = o.reshape(*o.shape[:-2], -1)

    out = o @ Wo

    out = out.swapaxes(0, 1).reshape(C, h, w)

    return out, weights
