"""Download everything needed (login node: needs internet). Safe to re-run.

ERA5 is the 0.25-degree WeatherBench-2 store sampled every 4th point. That equals
the GNN's own loader and matches Keisler's published hour-0 fields. Do NOT use WB2's
ready-made 1-degree ERA5: its conservative regridding removes about 2/3 of the
finest-scale power, which is the quantity this project measures.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dip import data as D

B = "gs://weatherbench2/datasets/"


def open_store(name):
    return xr.open_zarr(B + name, storage_options={"token": "anon"}, chunks=None,
                        consolidated=True, decode_timedelta=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    cfg = D.load_config(a.config)
    leads = cfg["leads_days"]
    tune, test = D.init_dates(cfg["tune"], a.limit), D.init_dates(cfg["test"], a.limit)
    check = pd.to_datetime(cfg["check_dates"])[:a.limit]

    era = open_store("era5/1959-2023_01_10-wb13-6h-1440x721.zarr")
    clim = open_store("era5-hourly-climatology/1990-2019_6h_1440x721.zarr")
    kei = open_store("keisler/2020-360x181.zarr")
    for ds in (era, clim, kei):
        assert ds.latitude.values[0] == 90 and ds.longitude.values[0] == 0
    thin = dict(latitude=slice(None, None, 4), longitude=slice(None, None, 4))

    def get_init(t, v):
        x = era[v].sel(time=t, level=D.LEVELS).isel(**thin)
        D.save(D.init_path(t, v), x.transpose("level", "latitude", "longitude").values)

    def get_truth(t):
        D.save(D.truth_path(t), np.stack([
            era[v].sel(time=t, level=p).isel(**thin).transpose("latitude", "longitude").values
            for v, p in D.FIELDS]))

    def get_clim(doys):
        # source chunks hold 3 days each, so fetch 3 at once
        x = np.stack([clim[v].sel(hour=0, level=p, dayofyear=doys).isel(**thin)
                      .transpose("dayofyear", "latitude", "longitude").values
                      for v, p in D.FIELDS], axis=1)
        for d, f in zip(doys, x):
            D.save(D.ROOT / "clim" / f"{d:03d}.npy", f)

    def get_published(t):
        x = np.stack([kei[v].sel(time=t, level=p)
                      .sel(prediction_timedelta=[24 * d for d in leads])
                      .transpose("prediction_timedelta", "latitude", "longitude").values
                      for v, p in D.FIELDS], axis=1)
        D.save(D.fc_path("test", t), x)

    jobs = []
    for t in tune.append(check):
        jobs += [(get_init, (t, v)) for v in D.INPUT_VARS if not D.init_path(t, v).exists()]
    all_inits = tune.append(test).append(check)
    valid = sorted({t + pd.Timedelta(days=d) for t in all_inits for d in leads})
    jobs += [(get_truth, (t,)) for t in valid if not D.truth_path(t).exists()]
    doys = {t.day_of_year for t in valid}
    for s in range(1, 367, 3):
        chunk = [s, s + 1, s + 2]
        if any(d in doys and not (D.ROOT / "clim" / f"{d:03d}.npy").exists() for d in chunk):
            jobs.append((get_clim, (chunk,)))
    jobs += [(get_published, (t,)) for t in sorted(set(test) | set(check))
             if not D.fc_path("test", t).exists()]

    print(f"{len(jobs)} downloads to do -> {D.ROOT}", flush=True)

    def attempt(fn, args):
        for k in range(4):
            try:
                return fn(*args)
            except Exception:
                if k == 3:
                    raise
                time.sleep(5 * 2 ** k)

    failed = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(attempt, f, x): (f.__name__, x) for f, x in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            if fu.exception():
                failed += 1
                print("FAILED", futs[fu], repr(fu.exception()), flush=True)
            if i % 25 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("done" if not failed else f"{failed} failed; run the same command again")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
