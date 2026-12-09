import numpy as np

_lat = np.deg2rad(np.arange(90, -91, -1.0))
WEIGHT = np.clip(np.cos(_lat), 0, None)[:, None]
WEIGHT = WEIGHT / WEIGHT.mean()


def wmean(x):
    return (x * WEIGHT).mean(axis=(-2, -1))


def mse(a, b):
    return wmean((a - b) ** 2)


def acc(fc_anom, tr_anom):
    return wmean(fc_anom * tr_anom) / np.sqrt(wmean(fc_anom ** 2) * wmean(tr_anom ** 2))


def retention(S_fc, S_tr, k0, k1):
    """Power in wavenumbers k0..k1-1, forecast over truth: 1 ideal, <1 blurred, >1 too rough.

    A ratio of summed power, so near-empty bins cannot dominate."""
    return S_fc[..., k0:k1].sum(-1) / S_tr[..., k0:k1].sum(-1)


def spectral_error(S_fc, S_tr, k0, k1):
    """Mean |log power ratio| over small scales: 0 is perfect."""
    return np.abs(np.log(S_fc[..., k0:k1 + 1] / S_tr[..., k0:k1 + 1])).mean(-1)


def block_indices(n, n_boot, block, seed):
    """Moving-block bootstrap indices, shape (n_boot, n)."""
    rng = np.random.default_rng(seed)
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, (n_boot, -(-n // block)))
    return (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
