"""Run the frozen GNN (GPU job). Skips dates already done.

--check  re-runs a few 2020 dates and compares with Keisler's published forecasts.
"""
import argparse
import sys
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dip import data as D
from dip import metrics as M
from dip.forecast import Forecaster, load_state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--limit", type=int)
    p.add_argument("--check", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args()
    cfg = D.load_config(a.config)
    leads = cfg["leads_days"]
    print("devices:", jax.devices(), flush=True)
    if jax.default_backend() != "gpu" and not a.allow_cpu:
        sys.exit("No GPU visible to JAX. Stopping.")
    if a.check:
        kind, dates = "check", pd.to_datetime(cfg["check_dates"])[:a.limit]
    else:
        kind, dates = "tune", D.init_dates(cfg["tune"], a.limit)

    f = Forecaster()
    for t in dates:
        if D.fc_path(kind, t).exists():
            continue
        t0 = time.time()
        D.save(D.fc_path(kind, t), f.run(load_state(t), leads))
        print(D.stamp(t), f"{time.time() - t0:.1f}s", flush=True)
    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        print(f"peak GPU memory: {stats['peak_bytes_in_use'] / 2**30:.2f} GB")

    if a.check:
        print("\nOur forecast vs published: difference as % of forecast RMSE. Judge by day 1;\n"
              "tiny input differences grow chaotically with lead time.")
        for t in dates:
            ours, pub = np.load(D.fc_path("check", t)), np.load(D.fc_path("test", t))
            for li, d in enumerate(leads):
                tr = np.load(D.truth_path(t + pd.Timedelta(days=d)))
                pct = 100 * np.sqrt(M.mse(ours[li], pub[li]) / M.mse(pub[li], tr))
                print(D.stamp(t), f"day {d:2d}", *(f"{n} {x:6.1f}%" for n, x in zip(D.NAMES, pct)))


if __name__ == "__main__":
    main()
