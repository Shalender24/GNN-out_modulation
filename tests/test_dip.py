import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dip import filters as Fl, metrics as M


def field(seed, slope=3.0):
    """Random red-spectrum image, symmetric under the over-the-pole mapping like a global field."""
    rng = np.random.default_rng(seed)
    F = np.fft.rfft2(rng.standard_normal((360, 360))) / np.maximum(Fl.RADIUS, 1) ** (slope / 2)
    x = np.fft.irfft2(F, s=(360, 360))
    mirrored = np.roll(x[(-np.arange(360)) % 360], 180, axis=1)
    return (x + mirrored)[:181] * 100


def test_mirror_roundtrip_and_symmetry():
    x = np.random.default_rng(0).standard_normal((181, 360))
    np.testing.assert_allclose(Fl.idft(Fl.dft(x)), x, atol=1e-10)
    e = Fl.extend(x)
    assert e.shape == (360, 360)
    assert e[181, 190] == x[179, 10]      # one step past the south pole
    assert e[359, 190] == x[1, 10]        # one step before the north pole


def test_zero_strength_is_identity():
    x = field(1)
    for W in (np.ones(Fl.NK), Fl.unsharp_gain(0, 2), Fl.wiener_gain(np.ones(Fl.NK), 0.3)):
        np.testing.assert_allclose(Fl.apply_gain(x, W), x, atol=1e-9)


def test_unsharp_matches_definition():
    x = field(2)
    blur = Fl.apply_gain(x, 2 - Fl.unsharp_gain(1, 1.5))
    np.testing.assert_allclose(Fl.apply_gain(x, Fl.unsharp_gain(0.7, 1.5)),
                               x + 0.7 * (x - blur), atol=1e-8)


def test_gaussian_matches_scipy():
    nd = pytest.importorskip("scipy.ndimage")
    x = field(2)
    blur = Fl.apply_gain(x, 2 - Fl.unsharp_gain(1, 2.0))
    ref = nd.gaussian_filter(Fl.extend(x), 2.0, mode="wrap", truncate=8)[:181]
    # the gain is interpolated in wavenumber, so agreement is close, not exact
    assert np.abs(blur - ref).max() < 1e-2 * x.std()


def test_spectrum_parseval():
    x = field(3)
    S = Fl.spectrum(Fl.dft(x))
    np.testing.assert_allclose((S * Fl._NORM).sum() / 360**2, (Fl.extend(x) ** 2).sum(), rtol=1e-10)


def test_wiener_restores_blurred_field():
    k = np.arange(Fl.NK)
    blur = np.exp(-(k / 60) ** 2 / 2)
    xs = [field(s) for s in range(6)]
    power = lambda fs: np.mean([Fl.spectrum(Fl.dft(f)) for f in fs], 0)
    H = Fl.blur_estimate(power([Fl.apply_gain(x, blur) for x in xs]), power(xs))
    truth = field(99)
    fuzzy = Fl.apply_gain(truth, blur)
    fixed = Fl.apply_gain(fuzzy, Fl.wiener_gain(H, 0.0))
    assert M.mse(fixed, truth) < 0.5 * M.mse(fuzzy, truth)
    ret = lambda x: M.retention(Fl.spectrum(Fl.dft(x)), Fl.spectrum(Fl.dft(truth)), 60, 120)
    assert ret(fuzzy) < 0.3 and abs(ret(fixed) - 1) < 0.15   # one random field: allow sampling noise


def test_mse_gain_recovers_analytic_wiener():
    S = C = 0
    for s in range(20):
        t = field(s)
        f = t + field(1000 + s)      # noise with the same spectrum -> optimal gain 1/2
        F, T = Fl.dft(f), Fl.dft(t)
        S = S + Fl.spectrum(F)
        C = C + Fl.radial_mean((F * T.conj()).real)
    assert np.abs(Fl.mse_gain(C, S)[10:170] - 0.5).max() < 0.08


def test_metrics_of_truth_with_itself():
    x = field(5)
    S = Fl.spectrum(Fl.dft(x))
    assert M.mse(x, x) == 0
    assert M.acc(x, x) == pytest.approx(1)
    assert M.retention(S, S, 40, 180) == pytest.approx(1)
    assert M.spectral_error(S, S, 40, 180) == 0
    assert M.wmean(np.ones((181, 360))) == pytest.approx(1)


def test_block_bootstrap():
    i = M.block_indices(20, 50, 5, 0)
    assert i.shape == (50, 20) and i.min() >= 0 and i.max() < 20
    assert (np.diff(i[:, :5], axis=1) == 1).all()


def test_pipeline_end_to_end(tmp_path):
    """Tune -> evaluate -> figures on synthetic data with a known blur."""
    data, out = tmp_path / "data", tmp_path / "out"
    cfg = yaml.safe_load((REPO / "configs/full.yaml").read_text())
    cfg.update(leads_days=[1, 3], unsharp_lambda=[0, 1.0], unsharp_sigma=[1.0], wiener_K=[0, 0.3])
    cfg["bootstrap"]["n"] = 200
    cfg["tune"]["every_days"] = cfg["test"]["every_days"] = 73
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    for d in ("truth", "clim", "fc_tune", "fc_test"):
        (data / d).mkdir(parents=True)
    k, seed = np.arange(Fl.NK), 0
    for doy in range(1, 367):
        np.save(data / "clim" / f"{doy:03d}.npy", np.full((3, 181, 360), 5, "f4"))
    for kind in ("tune", "test"):
        y = cfg[kind]["year"]
        for t in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="73D"):
            fc = []
            for lead in (1, 3):
                x = np.stack([field(seed + i) for i in range(3)])
                seed += 3
                valid = t + pd.Timedelta(days=lead)
                np.save(data / "truth" / f"{valid:%Y%m%d%H}.npy", (x + 5).astype("f4"))
                fc.append(5 + Fl.apply_gain(x, np.exp(-(k / 100) ** 2 / 2)))
            np.save(data / f"fc_{kind}" / f"{t:%Y%m%d%H}.npy", np.array(fc, "f4"))
    env = dict(os.environ, DIP_DATA=str(data), DIP_OUT=str(out))
    c, f = ["--config", str(tmp_path / "c.yaml")], str(tmp_path / "final.json")
    for s, x in (("2_tune", ["--out", f]), ("3_evaluate", ["--final", f]), ("4_figures", ["--final", f])):
        r = subprocess.run([sys.executable, str(REPO / "scripts" / f"{s}.py"), *c, *x],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    sc = pd.read_csv(out / "scores.csv").fillna({"versus": ""})
    get = lambda m, q: sc[(sc.method == m) & (sc.versus != "P1") & (sc.metric == q)].value.mean()
    assert get("P2", "rmse") < get("P0", "rmse")
    assert get("P2", "spectral_error") < get("P0", "spectral_error")
    for name in ("spectra", "accuracy_2020", "tradeoff_2016", "maps_Q700_day03"):
        assert (out / "figures" / f"{name}.png").exists()
