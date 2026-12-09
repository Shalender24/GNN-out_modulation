"""Make all figures from saved results."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dip import data as D, filters as Fl

# file names starting with a digit cannot be imported the normal way
_spec = importlib.util.spec_from_file_location("ev", Path(__file__).with_name("3_evaluate.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

LABEL = {"P0": "P0 none", "P1": "P1 unsharp", "P2": "P2 Wiener", "REF": "MSE-optimal"}
COLOR = {"P0": "#555555", "P1": "#0072B2", "P2": "#D55E00", "REF": "#009E73"}
STYLE = {"P0": "-", "P1": "--", "P2": "-.", "REF": ":"}


def finish(fig, path, dpi=200):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_spectra(cfg, sp, out):
    leads, k = cfg["leads_days"], np.arange(1, cfg["k_max"] + 1)
    fig, ax = plt.subplots(3, len(leads), figsize=(3.2 * len(leads), 8),
                           sharex=True, sharey="row", squeeze=False)
    for i, n in enumerate(D.NAMES):
        for j, d in enumerate(leads):
            c = ax[i, j]
            for m in ev.METHODS:
                c.plot(k, sp[f"{n}_{d}_{m}"][k] / sp[f"{n}_{d}_truth"][k], STYLE[m],
                       c=COLOR[m], label=LABEL[m])
            c.axhline(1, c="k", lw=.6)
            c.axvline(cfg["k_fine"], c="k", lw=.6, ls=":")
            c.axvline(cfg["k_grid"], c="k", lw=.6, ls=":")
            c.set(xscale="log", title=f"{n}, day {d}")
            if i == 2:
                c.set_xlabel("radial wavenumber")
        ax[i, 0].set_ylabel("power / ERA5 power")
    ax[0, 0].legend(fontsize=7)
    finish(fig, out / "spectra.png")


def fig_accuracy(sc, out):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    for i, (q, lab) in enumerate((("rmse", "RMSE change (%)"), ("acc", "ACC change"))):
        for j, n in enumerate(D.NAMES):
            s = sc[(sc.field == n) & (sc.metric == q)]
            base = s[s.method == "P0"].set_index("lead").value
            f = 100 / base if q == "rmse" else 1
            for o, m in enumerate(("P1", "P2", "REF")):
                r = s[(s.method == m) & (s.versus == "P0")].set_index("lead")
                y, lo, hi = r["diff"] * f, r.ci_low * f, r.ci_high * f
                err = np.clip([y - lo, hi - y], 0, None)
                ax[i, j].errorbar(r.index + .12 * (o - 1), y, err, fmt="o" + STYLE[m],
                                  c=COLOR[m], label=LABEL[m], capsize=2, ms=4)
            ax[i, j].axhline(0, c="k", lw=.6)
            ax[i, j].set(title=n, xlabel="lead (days)")
        ax[i, 0].set_ylabel(lab)
    ax[0, 0].legend(fontsize=8)
    finish(fig, out / "accuracy_2020.png")


def fig_tradeoff(cfg, sweep, out):
    leads = cfg["leads_days"]
    mark = {"P0": "s", "REF": "^", "P1": ".", "P2": "o-"}
    fig, ax = plt.subplots(3, len(leads), figsize=(3.2 * len(leads), 8), squeeze=False)
    for i, n in enumerate(D.NAMES):
        for j, d in enumerate(leads):
            c = ax[i, j]
            s = sweep[(sweep.field == n) & (sweep.lead == d)]
            r0 = s[s.method == "P0"].rmse.iloc[0]
            for m in ev.METHODS:
                q = s[s.method == m].sort_values("retention")
                c.plot(q.retention, 100 * (q.rmse / r0 - 1), mark[m], c=COLOR[m],
                       label=LABEL[m], ms=5)
            c.axhline(100 * cfg["rmse_budget"], c="k", lw=.6, ls=":")
            c.axvline(1, c="k", lw=.6)
            c.set_title(f"{n}, day {d}")
            if i == 2:
                c.set_xlabel(f"fine-scale power retained (k {cfg['k_fine']}-{cfg['k_grid'] - 1})")
        ax[i, 0].set_ylabel("RMSE change (%)")
    ax[0, 0].legend(fontsize=7)
    finish(fig, out / "tradeoff_2016.png")


def fig_maps(cfg, frozen, t, out):
    for v, n in enumerate(D.NAMES):
        for li, d in enumerate(cfg["leads_days"]):
            valid = t + pd.Timedelta(days=d)
            clim = np.load(D.clim_path(valid))[v].astype(float)
            tr = np.load(D.truth_path(valid))[v]
            anom = np.load(D.fc_path("test", t))[li, v] - clim
            g = ev.gains(frozen["settings"][f"{n}_{d}"], frozen["gain_cap"])
            x = {m: clim + Fl.apply_gain(anom, g[m]) for m in ("P0", "P1", "P2")}
            panels = [("ERA5", tr, 0)] + [(LABEL[m], x[m], 0) for m in x]
            panels += [("P0 - ERA5", x["P0"] - tr, 1), ("P1 - P0", x["P1"] - x["P0"], 1),
                       ("P2 - P0", x["P2"] - x["P0"], 1)]
            fig, ax = plt.subplots(2, 4, figsize=(17, 5))
            for c, (title, z, diff) in zip(ax.flat, panels):
                if diff:
                    lim = max(np.abs(np.percentile(z, [.5, 99.5])).max(), 1e-12)
                    kw = dict(cmap="RdBu_r", vmin=-lim, vmax=lim)
                else:
                    kw = dict(cmap="viridis", vmin=tr.min(), vmax=tr.max())
                im = c.imshow(z, extent=(0, 360, -90, 90), aspect="auto",
                              interpolation="nearest", **kw)
                c.set_title(title)
                fig.colorbar(im, ax=c)
            ax.flat[-1].axis("off")
            fig.suptitle(f"{n} ({D.UNITS[v]}), init {t:%Y-%m-%d}, day {d}")
            finish(fig, out / f"maps_{n}_day{d:02d}.png", 150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--final", default="configs/final.json")
    p.add_argument("--date", help="2020 init date for the maps (default: first)")
    a = p.parse_args()
    cfg = D.load_config(a.config)
    out = D.OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(Path(a.final).read_text())
    sc = pd.read_csv(D.OUT / "scores.csv").fillna({"versus": ""})

    fig_spectra(cfg, np.load(D.OUT / "spectra.npz"), out)
    fig_accuracy(sc, out)
    fig_tradeoff(cfg, pd.read_csv(D.OUT / "tune_sweep.csv"), out)
    fig_maps(cfg, frozen, pd.Timestamp(a.date) if a.date else D.init_dates(cfg["test"])[0], out)
    (sc[sc.versus.isin(["", "P0"])]
     .pivot_table(index=["field", "lead", "method"], columns="metric", values="value")
     .to_csv(D.OUT / "table.csv"))
    print("figures ->", out)


if __name__ == "__main__":
    main()
