"""Score P0/P1/P2/REF on 2020 using the frozen settings. Run once, after tuning."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dip import data as D, filters as Fl, metrics as M

METHODS = ["P0", "P1", "P2", "REF"]


def gains(entry, cap):
    one = np.ones(Fl.NK)
    return {"P0": one,
            "P1": Fl.unsharp_gain(**entry["P1"]) if entry["P1"] else one,
            "P2": Fl.wiener_gain(np.array(entry["H"]), entry["P2"]["K"], cap) if entry["P2"] else one,
            "REF": np.array(entry["ref_gain"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--final", default="configs/final.json")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    cfg = D.load_config(a.config)
    frozen = json.loads(Path(a.final).read_text())
    dates = D.init_dates(cfg["test"], a.limit)
    n = len(dates)
    k0, kg, k1, b = cfg["k_fine"], cfg["k_grid"], cfg["k_max"], cfg["bootstrap"]
    idx = M.block_indices(n, b["n"], b["block"], b["seed"])
    # each row: how often each init date appears in that resample, as a weight
    sel = np.stack([np.bincount(i, minlength=n) for i in idx]) / n
    rows, spectra = [], {}

    for v, name in enumerate(D.NAMES):
        for li, d in enumerate(cfg["leads_days"]):
            fc, tr = D.load_anomalies("test", dates, li, d, v)
            S_tr = Fl.spectrum(Fl.dft(tr))
            spectra[f"{name}_{d}_truth"] = S_tr.mean(0)
            point, boot = {}, {}
            for m, W in gains(frozen["settings"][f"{name}_{d}"], frozen["gain_cap"]).items():
                x = Fl.apply_gain(fc, W)
                S = Fl.spectrum(Fl.dft(x))
                spectra[f"{name}_{d}_{m}"] = S.mean(0)
                e, c = M.mse(x, tr), M.acc(x, tr)
                for w, out in ((np.full((1, n), 1 / n), point), (sel, boot)):
                    Sf, St = w @ S, w @ S_tr
                    out[m] = dict(rmse=np.sqrt(w @ e), acc=w @ c,
                                  retention=M.retention(Sf, St, k0, kg),
                                  retention_grid=M.retention(Sf, St, kg, k1 + 1),
                                  spectral_error=M.spectral_error(Sf, St, k0, k1))
            # the P2-vs-P1 rows test hypothesis H2 directly
            for m, base in (("P0", ""), ("P1", "P0"), ("P2", "P0"), ("REF", "P0"), ("P2", "P1")):
                for q in ("rmse", "acc", "retention", "retention_grid", "spectral_error"):
                    row = dict(field=name, lead=d, method=m, versus=base, metric=q,
                               value=point[m][q][0])
                    if base:
                        lo, hi = np.percentile(boot[m][q] - boot[base][q], [2.5, 97.5])
                        row.update(diff=point[m][q][0] - point[base][q][0], ci_low=lo, ci_high=hi,
                                   significant=bool(lo > 0 or hi < 0))
                    rows.append(row)
            print(name, "day", d, *(f"| {m} RMSE {point[m]['rmse'][0]:.4g} "
                                    f"retention {point[m]['retention'][0]:.2f}" for m in METHODS),
                  flush=True)
    D.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(D.OUT / "scores.csv", index=False)
    np.savez(D.OUT / "spectra.npz", **spectra)


if __name__ == "__main__":
    main()
