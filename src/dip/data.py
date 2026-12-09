"""Cache layout and loading. All inits are 00Z and all leads are whole days.

$DIP_DATA/
  init/2016010100/<var>.npy      GNN input, (13,181,360) per variable
  truth/2016010200.npy           ERA5, (3,181,360)
  clim/001.npy                   00Z climatology by day of year, (3,181,360)
  fc_tune/, fc_test/, fc_check/  forecasts by init date, (lead,3,181,360)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FIELDS = [("geopotential", 500), ("temperature", 850), ("specific_humidity", 700)]
NAMES = ["Z500", "T850", "Q700"]
UNITS = ["m2/s2", "K", "kg/kg"]
INPUT_VARS = ["geopotential", "temperature", "specific_humidity",
              "u_component_of_wind", "v_component_of_wind", "vertical_velocity"]
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
ROOT = Path(os.environ.get("DIP_DATA", "data_cache"))
OUT = Path(os.environ.get("DIP_OUT", "outputs"))


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def init_dates(split, limit=None):
    d = pd.date_range(f"{split['year']}-01-01", f"{split['year']}-12-31",
                      freq=f"{split['every_days']}D")
    return d[:limit]


def stamp(t):
    return pd.Timestamp(t).strftime("%Y%m%d%H")


def truth_path(t):
    return ROOT / "truth" / f"{stamp(t)}.npy"


def clim_path(t):
    return ROOT / "clim" / f"{pd.Timestamp(t).day_of_year:03d}.npy"


def fc_path(kind, t):
    return ROOT / f"fc_{kind}" / f"{stamp(t)}.npy"


def init_path(t, var):
    return ROOT / "init" / stamp(t) / f"{var}.npy"


def save(path, arr):
    """Atomic write, so an interrupted job never leaves a half-written file."""
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite values for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def load_anomalies(kind, dates, lead_index, lead_days, field):
    """Forecast and truth anomalies, each (n_init, 181, 360), float64."""
    fc, tr = [], []
    for t in dates:
        valid = t + pd.Timedelta(days=lead_days)
        c = np.load(clim_path(valid), mmap_mode="r")[field].astype(float)
        fc.append(np.load(fc_path(kind, t), mmap_mode="r")[lead_index, field] - c)
        tr.append(np.load(truth_path(valid), mmap_mode="r")[field] - c)
    return np.array(fc), np.array(tr)
