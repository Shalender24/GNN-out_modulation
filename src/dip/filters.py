"""DIP filters. Each is a radial gain W(k) applied with a 2D-DFT.

Fields are (..., 181, 360): latitude 90..-90, longitude 0..359. Latitude is not
periodic, so a field is first continued over the poles (shifted 180 degrees in
longitude), giving a doubly periodic 360x360 image. Valid for scalars only:
wind components would also need a sign flip.
"""
import numpy as np

NLAT, NLON = 181, 360
_f = np.fft.fftfreq(360) * 360
RADIUS = np.hypot(_f[:, None], np.arange(181)[None, :])   # rfft2 layout
NK = int(RADIUS.max()) + 2
_BIN = np.rint(RADIUS).astype(int)
# rfft2 stores half the plane; interior columns stand for two coefficients
_MULT = np.broadcast_to(np.where(np.isin(np.arange(181), (0, 180)), 1.0, 2.0), RADIUS.shape)
_NORM = np.bincount(_BIN.ravel(), _MULT.ravel(), NK)


def extend(x):
    over = np.roll(x[..., 1:-1, :][..., ::-1, :], NLON // 2, axis=-1)
    return np.concatenate([x, over], axis=-2)


def dft(x):
    return np.fft.rfft2(extend(x))


def idft(F):
    return np.fft.irfft2(F, s=(360, 360))[..., :NLAT, :]


def radial_mean(P):
    """Average a real rfft2-plane quantity over rings of constant wavenumber."""
    flat = np.reshape(P, (-1, P.shape[-2] * P.shape[-1])) * _MULT.ravel()
    out = np.stack([np.bincount(_BIN.ravel(), p, NK) for p in flat]) / np.maximum(_NORM, 1)
    return out.reshape(P.shape[:-2] + (NK,))


def spectrum(F):
    return radial_mean(np.abs(F) ** 2)


def apply_gain(x, W, F=None):
    """Apply a radial gain W[0..NK-1]. The global mean (k=0) is never changed.

    Pass F=dft(x) to skip the forward transform (x is then ignored).
    """
    W = np.array(W, dtype=float)
    W[0] = 1.0
    F = dft(x) if F is None else F
    return idft(F * np.interp(RADIUS, np.arange(NK), W))


# ---- gains ----------------------------------------------------------------
def unsharp_gain(lam, sigma):
    """P1: f + lam*(f - Gaussian_sigma(f)); sigma in grid cells."""
    k = np.arange(NK)
    return 1 + lam * (1 - np.exp(-2 * (np.pi * sigma * k / 360) ** 2))


def blur_estimate(S_fc, S_truth):
    """H(k) = sqrt(S_forecast / S_truth), lightly smoothed over wavenumber."""
    return _smooth(np.sqrt(S_fc / np.maximum(S_truth, 1e-300)))


def wiener_gain(H, K, cap=3.0):
    """P2: H/(H^2+K), scaled by (1+K) so unblurred scales (H=1) keep gain 1.

    K=0 is full inverse filtering (spectral matching); larger K restores less.
    """
    H = np.maximum(H, 1e-6)
    return np.clip((1 + K) * H / (H ** 2 + K), 0, cap)


def mse_gain(cross, S_fc, cap=3.0):
    """Reference: MSE-optimal radial gain Re<F T*> / <|F|^2>."""
    return np.clip(_smooth(cross / np.maximum(S_fc, 1e-300)), 0, cap)


def _smooth(a, n=5):
    p = np.pad(a, n // 2, mode="edge")
    return np.convolve(p, np.ones(n) / n, mode="valid")
