"""Run the frozen Keisler (2022) GNN for many dates, compiling only once."""
import jax
import numpy as np
import pandas as pd
import xarray as xr
from keisler_2022.runner import Runner, levels, varnames

from dip.data import FIELDS, INPUT_VARS, LEVELS, init_path


def load_state(t):
    return xr.Dataset(
        {v: (("time", "level", "latitude", "longitude"), np.load(init_path(t, v))[None])
         for v in INPUT_VARS},
        coords={"time": [pd.Timestamp(t)], "level": LEVELS,
                "latitude": np.arange(90, -90.1, -1.0), "longitude": np.arange(0, 360, 1.0)})


class Forecaster:
    def __init__(self):
        self.runner = Runner(verbose=False)
        self.step = self.params = None
        self.channels = [varnames.index(v) * len(levels) + levels.index(p) for v, p in FIELDS]

    def run(self, ds, leads_days):
        """Returns (lead, field, 181, 360) in physical units."""
        r = self.runner
        n_steps = 4 * max(leads_days)
        prep = r.prepare(ds, n_steps)
        if self.step is None:   # Runner.run re-jits on every call; we keep the first
            self.step = jax.jit(prep.transformed.apply)
            self.params = jax.device_put(prep.params)
        graphs, out = prep.graphs, {}
        for i in range(n_steps):
            graphs, _ = self.step(self.params, graphs, i)
            if (i + 1) % 4 == 0 and (i + 1) // 4 in leads_days:
                x = np.asarray(graphs["e"].nodes["data"])[: r.n_node_era5, self.channels]
                x = x * r.normalizer["stds"][self.channels] + r.normalizer["means"][self.channels]
                out[(i + 1) // 4] = np.moveaxis(x.reshape(181, 360, -1), -1, 0)
        return np.stack([out[d] for d in leads_days])
