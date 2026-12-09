"""Diagnostics on the 2016 tuning set only (never touches 2020).

Where does the forecast's fine-scale power differ from ERA5: at all latitudes
(a real model property) or mainly near the poles (an artifact of the grid)?
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dip import data as D, filters as Fl

LAT = np.arange(90, -91, -1)


def zonal_spectrum(x, band):
    """Mean power by zonal wavenumber over rows with |lat| <= band (cos-weighted)."""
    rows = np.abs(LAT) <= band
    w = np.cos(np.deg2rad(LAT[rows]))
    P = np.abs(np.fft.rfft(x[..., rows, :], axis=-1)) ** 2
    return (P * w[:, None]).sum(-2) / w.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--limit", type=int, default=30)
    a = p.parse_args()
    cfg = D.load_config(a.config)
    leads, k0, kg = cfg["leads_days"], cfg["k_fine"], cfg["k_grid"]
    dates = D.init_dates(cfg["tune"], a.limit)
    out = D.OUT / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    hp = (np.arange(Fl.NK) >= k0).astype(float)      # keep wavenumbers >= k_fine only
    hp[0] = 0

    fig, ax = plt.subplots(3, 3, figsize=(15, 11))
    for v, n in enumerate(D.NAMES):
        print(f"\n{n}: fine-scale power, forecast / ERA5")
        print(f"  mean ratio in bands: fine (k {k0}-{kg - 1}) and grid (k >= {kg})")
        print("  lead  global fine/grid  |lat|<=60 fine/grid  |lat|<=30 fine/grid  |lat|>80 all")
        for li, d in enumerate(leads):
            fc, tr = D.load_anomalies("tune", dates, li, d, v)
            rad = Fl.spectrum(Fl.dft(fc)).mean(0) / Fl.spectrum(Fl.dft(tr)).mean(0)
            z60 = zonal_spectrum(fc, 60).mean(0) / zonal_spectrum(tr, 60).mean(0)
            z30 = zonal_spectrum(fc, 30).mean(0) / zonal_spectrum(tr, 30).mean(0)
            # high-pass variance by latitude row
            hf, ht = Fl.apply_gain(fc, hp), Fl.apply_gain(tr, hp)
            hp_ratio = (hf ** 2).mean((0, 2)) / (ht ** 2).mean((0, 2))
            polar = np.abs(LAT) > 80
            polar_r = (hf[:, polar] ** 2).mean() / (ht[:, polar] ** 2).mean()
            print(f"  {d:4d}  {rad[k0:kg].mean():6.2f} {rad[kg:181].mean():6.1f}"
                  f"  {z60[k0:kg].mean():6.2f} {z60[kg:181].mean():6.1f}"
                  f"  {z30[k0:kg].mean():6.2f} {z30[kg:181].mean():6.1f}  {polar_r:8.2f}")
            ax[v, 0].semilogy(np.arange(1, 181), rad[1:181], label=f"day {d}")
            ax[v, 1].semilogy(np.arange(1, 181), z60[1:181], label=f"day {d}")
            ax[v, 2].semilogy(LAT, hp_ratio, label=f"day {d}")
            if li == 0:
                fig2, ax2 = plt.subplots(1, 3, figsize=(17, 4))
                for c, (title, z) in zip(ax2, (("forecast, fine scales", hf[0]),
                                               ("ERA5, fine scales", ht[0]),
                                               ("full forecast anomaly", fc[0]))):
                    lim = np.abs(np.percentile(z, [.5, 99.5])).max()
                    im = c.imshow(z, extent=(0, 360, -90, 90), aspect="auto", cmap="RdBu_r",
                                  vmin=-lim, vmax=lim, interpolation="nearest")
                    c.set_title(f"{n} day {d}: {title}")
                    fig2.colorbar(im, ax=c)
                fig2.tight_layout()
                fig2.savefig(out / f"highpass_map_{n}.png", dpi=150)
                plt.close(fig2)
        for c, t in zip(ax[v], ("radial (whole globe)", "zonal, |lat| <= 60", "fine-scale variance by latitude")):
            c.axhline(1, c="k", lw=.6)
            c.set_title(f"{n}: {t}")
            c.set_ylabel("forecast / ERA5")
        ax[v, 0].axvline(k0, c="k", ls=":", lw=.6)
        ax[v, 1].axvline(k0, c="k", ls=":", lw=.6)
        ax[v, 2].set_xlabel("latitude")
        ax[v, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fine_scale_power_2016.png", dpi=150)
    print("\nfigures ->", out)


if __name__ == "__main__":
    main()
