"""Choose P1/P2 settings on 2016 only and freeze them in configs/final.json.

For each field and lead: among settings within the RMSE budget, take the one whose
small-scale spectrum is closest to ERA5. P1 and P2 get the same budget and criterion.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dip import data as D, filters as Fl, metrics as M


def score(W, F, tr, S_tr, cfg):
    e, S = [], 0.0
    for i in range(len(tr)):
        x = Fl.apply_gain(None, W, F=F[i])
        e.append(M.mse(x, tr[i]))
        S = S + Fl.spectrum(Fl.dft(x)) / len(tr)
    return (float(np.sqrt(np.mean(e))),
            float(M.spectral_error(S, S_tr, cfg["k_fine"], cfg["k_max"])),
            float(M.retention(S, S_tr, cfg["k_fine"], cfg["k_grid"])),
            float(M.retention(S, S_tr, cfg["k_grid"], cfg["k_max"] + 1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--out", default="configs/final.json")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    cfg = D.load_config(a.config)
    dates = D.init_dates(cfg["tune"], a.limit)
    cap, final, sweep = cfg["gain_cap"], {}, []

    for v, name in enumerate(D.NAMES):
        for li, d in enumerate(cfg["leads_days"]):
            fc, tr = D.load_anomalies("tune", dates, li, d, v)
            F, T = Fl.dft(fc), Fl.dft(tr)
            S_fc, S_tr = Fl.spectrum(F).mean(0), Fl.spectrum(T).mean(0)
            cross = Fl.radial_mean((F * T.conj()).real).mean(0)
            del T
            H = Fl.blur_estimate(S_fc, S_tr)
            ref = Fl.mse_gain(cross, S_fc, cap)
            cand = [("P0", {}, np.ones(Fl.NK))]
            cand += [("P1", dict(lam=lam, sigma=s), Fl.unsharp_gain(lam, s))
                     for lam in cfg["unsharp_lambda"] for s in cfg["unsharp_sigma"]
                     if lam > 0 or s == cfg["unsharp_sigma"][0]]
            cand += [("P2", dict(K=K), Fl.wiener_gain(H, K, cap)) for K in cfg["wiener_K"]]
            cand += [("REF", {}, ref)]
            rows = []
            for m, par, W in cand:
                r, se, ret, grid = score(W, F, tr, S_tr, cfg)
                rows.append(dict(field=name, lead=d, method=m, **par, rmse=r,
                                 spectral_error=se, retention=ret, retention_grid=grid))
            sweep += rows
            limit = rows[0]["rmse"] * (1 + cfg["rmse_budget"])
            entry = dict(H=H.tolist(), ref_gain=ref.tolist())
            for m, keys in (("P1", ("lam", "sigma")), ("P2", ("K",))):
                ok = [r for r in rows if r["method"] == m and r["rmse"] <= limit]
                if not ok:      # no setting fits the budget: leave the forecast unchanged
                    entry[m] = None
                    print(f"{name} day {d}: no {m} setting within the RMSE budget")
                    continue
                best = min(ok, key=lambda r: r["spectral_error"])
                entry[m] = {k: best[k] for k in keys}
                print(f"{name} day {d:2d} {m} {entry[m]}"
                      f"  RMSE {100 * (best['rmse'] / rows[0]['rmse'] - 1):+.1f}%"
                      f"  fine-scale power {rows[0]['retention']:.2f} -> {best['retention']:.2f}"
                      f"  grid-scale {rows[0]['retention_grid']:.1f} -> {best['retention_grid']:.1f}",
                      flush=True)
            final[f"{name}_{d}"] = entry
    D.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sweep).to_csv(D.OUT / "tune_sweep.csv", index=False)
    Path(a.out).write_text(json.dumps(dict(n_tune=len(dates), gain_cap=cap, settings=final)))
    print("frozen settings ->", a.out)


if __name__ == "__main__":
    main()
