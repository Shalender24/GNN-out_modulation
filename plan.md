# Paper 1 — Spectral Post-Processing of a Pre-trained GNN Weather Model

**Working title:** *Retrain-free spectral post-processing for GNN weather forecasts: the accuracy–sharpness trade-off*

**One-sentence claim (to be tested, not assumed):** Spectral filters fitted on validation forecasts improve the RMSE/ACC of the published Keisler (2022) GNN without retraining, and a single-parameter filter family traces the full trade-off between accuracy and realistic small-scale detail.

This file is written so Claude Code can execute it phase by phase. Each phase has tasks, outputs and a **"Done when"** check. Items marked **🔶 DISCUSS** need a decision from the author before or during that phase — stop and ask instead of guessing.

---

## 0. Ground rules for Claude Code

1. Work one phase at a time. At the end of each phase, summarize results (numbers + figures) and wait for the author before starting the next.
2. Never change files inside the upstream `keisler-2022` package. Wrap it from our own code.
3. All randomness seeded; every script takes a YAML config and writes outputs under `outputs/<run_name>/` with the config copied next to them.
4. **Test data (2020) is locked.** Nothing — filter fitting, hyperparameter choice, figure tweaking — may look at 2020 until Phase 6. Fitting uses 2017–2018 only; 2019 is a gap year (optional extra validation).
5. Small first: every script supports `--limit N` (first N init dates) so the full pipeline can be smoke-tested in minutes before large runs.
6. Write unit tests for the filters and metrics (Phase 3/4) — they are the paper's core and must be provably correct.

---

## 1. Facts about the upstream model (verified from the repo)

- Repo: `https://github.com/rkeisler/keisler-2022`, pin commit `d46ba88e49ed5f90f3247e3c39f3fdc1e6f6b78a`.
- JAX + dm-haiku + jraph; installed with `uv`. GPU: `uv sync --extra cuda12` (Linux/WSL2 only; macOS runs on CPU).
- **No training code** — inference only, with shipped weights (`src/keisler_2022/data/*.pkl`).
- Input contract (`src/keisler_2022/io.py`): `xr.Dataset`, vars `geopotential, temperature, specific_humidity, u_component_of_wind, v_component_of_wind, vertical_velocity`; dims `(time=1, level=13, latitude=181, longitude=360)`; **1.0° grid**, latitude 90→-90, longitude 0..359.
- Levels: 50,100,150,200,250,300,400,500,600,700,850,925,1000 hPa → 78 channels.
- **Single input state** (not two), 6-hour step, autoregressive rollout.
- ERA5 loader `load_arco_era5()` reads Google ARCO ERA5 at 0.25° (`gs://gcp-public-data-arco-era5/...`) and linearly interpolates to 1°. Geopotential is in m²/s² (divide by g=9.80665 for gpm).
- `Runner.run(ds, n_steps)` returns an `xr.Dataset` with `n_steps+1` times (index 0 = initial state). It calls `prepare()` and creates a new `jax.jit` on **every call** → recompiles per forecast. Must be fixed for batch runs (Phase 2).
- README: 10-day forecast ≈ 1 min on GPU, ≈ 2 min on an 8-vCPU CPU.

---

## 2. Project layout (new repo, e.g. `gnn-spectral-postproc/`)

```
gnn-spectral-postproc/
  pyproject.toml          # uv project; depends on keisler-2022 @ git+https://github.com/rkeisler/keisler-2022@d46ba88
  configs/
    smoke.yaml            # 3 init dates, 4 steps
    fit_2017_2018.yaml
    test_2020.yaml
  src/specpp/
    data/era5.py          # cached ERA5 loading at 1° (truth + initial conditions)
    data/climatology.py   # climatology for ACC / anomalies
    forecast/run_keisler.py   # batch forecasting, compile-once
    spectral/fft_lon.py       # per-latitude longitude FFT (baseline transform)
    spectral/sht.py           # spherical harmonic transform (main transform)
    filters/base.py           # Filter interface: fit(forecasts, truth, clim) / apply(forecast)
    filters/gaussian.py       # tuned isotropic blur (critical baseline)
    filters/unsharp.py
    filters/wiener.py         # empirical Wiener W = <Re F T*> / <|F|^2>
    filters/match.py          # spectral matching W = sqrt(S_T / S_F)
    filters/family.py         # W_alpha interpolating Wiener <-> matching
    metrics/scores.py         # RMSE, ACC, bias (lat-weighted)
    metrics/spectra.py        # power spectra, retention, effective resolution
    metrics/ssim.py
    stats/bootstrap.py        # paired block bootstrap
    plots/                    # one module per paper figure
  scripts/
    00_env_check.py
    01_build_cache.py
    02_run_forecasts.py
    03_fit_filters.py
    04_apply_and_score.py
    05_inloop_experiment.py
    06_make_figures.py
  tests/
  outputs/                # gitignored
  data_cache/             # gitignored
```

---

## Phase 0 — Environment and sanity run (½ day)

**Tasks**
1. `scripts/00_env_check.py`: print OS, Python, JAX version, `jax.devices()`, free disk, free RAM. Warn if no GPU.
2. Clone/install `keisler-2022` via `uv`, run its test suite (`uv run pytest -m "not network"`).
3. Run upstream example: `uv run forecast.py --init 2020-01-01T00 --steps 20 --out outputs/sanity/f.nc`. Record wall time and download time separately.
4. Measure ERA5 load time for one init state (this tells us whether data or compute is the bottleneck).

**Done when:** a 5-day forecast file exists; we know seconds-per-forecast (compute) and seconds-per-state (download).

🔶 **DISCUSS after Phase 0:** local hardware (GPU? disk?) → decides sample sizes in Phase 1/2 and whether to use a cloud GPU.

---

## Phase 1 — Data cache (1–3 days, mostly download time)

Downloading 0.25° ARCO fields for every state is the main cost (~300 MB read per state before interpolation). Build a **local 1° cache once**.

**What to cache**
- **Initial conditions (all 78 channels)** at every init time we forecast from.
- **Truth (evaluation channels only)** at every valid time needed: init + 6h … init + 120h.
  Evaluation channels (WeatherBench-2 headline set available in this model): `Z500, T850, Q700, U850, V850`; optional extras `Z1000, T500, U250`.
- Storage: one zarr store per year, chunked by time, float32.

**Init-time sampling (default, 🔶 DISCUSS)**
- Fit set: 2017–2018, 00Z and 12Z every **2nd** day → ~730 forecasts.
- Test set: 2020, 00Z and 12Z **every day** → ~732 forecasts (matches the standard WeatherBench-2 test year).
- Lead times: 6 h … 120 h (20 steps). 🔶 extend to 240 h (40 steps) if compute allows — Keisler's model runs 10 days and longer leads show the blur problem more strongly.

**Climatology (for ACC and anomalies)**
- Preferred: WeatherBench-2 ERA5 climatology (1990–2019, 6-hourly, by day-of-year and hour), regridded to 1°. Verify the exact GCS path in the WB2 docs before use.
- Fallback: compute a smoothed day-of-year climatology from the cached data (weaker; mention in paper).

**Consistency rule:** use the **same** loader/interpolation (`load_arco_era5` logic) for initial conditions and truth, so the model is evaluated against the data it was built for.

**Done when:** `01_build_cache.py --config ...` is resumable (skips existing times), and a check script confirms no missing/NaN times.

---

## Phase 2 — Batch forecasts (1–2 days runtime)

**Tasks**
1. `forecast/run_keisler.py`: wrap `Runner` so graphs, params and the jitted step are built **once**, then loop over init dates feeding new initial states. (Read `Runner.prepare()`; reuse its pieces rather than calling `run()` per date.) Verify the wrapped output is bit-identical (or within 1e-5) to `Runner.run()` for 2 dates.
2. Save only evaluation channels for every lead time: dims `(init_time, lead, channel, lat, lon)`, zarr, float32.
3. Run on fit set and test set. Log seconds per forecast.

**Sanity checks (must pass before Phase 3)**
- Z500 RMSE vs lead on 2020 should be close to Keisler's published curve and to WeatherBench-2's listed Keisler scores (WB2 evaluates at 1.5°; also compute our scores after regridding to 1.5° for a like-for-like check). 🔶 If off by >10%, stop and debug (units, lat order, weights, interpolation).
- Plot one Q700 forecast vs truth at 1, 3, 5 days — expect visible smoothing with lead time.

**Done when:** forecast stores for both sets exist and the baseline matches published numbers.

---

## Phase 3 — Spectral tools and filters (3–5 days)

All filters act on **anomalies** `A = forecast − climatology(valid time)`, are fitted **per variable and per lead time**, and are applied to the field then climatology is added back.

### 3.1 Transforms
- `fft_lon.py`: real FFT along longitude per latitude row (what the course project used). Kept as an ablation.
- `sht.py`: **spherical harmonic transform** on the 181×360 equiangular grid (main method; fixes polar distortion). Candidate libraries: `torch-harmonics`, `ducc0`, `shtns`, `pyshtools`. 🔶 pick by install ease on the author's OS + speed. Unit test: forward→inverse round-trip error < 1e-5 relative on a random band-limited field; Parseval holds with area weights.
- Total wavenumber `l` up to the grid limit (≈179 for 1°).

### 3.2 Filters (each implements `fit()` and `apply()`)
| ID | Filter | Definition (in spectral space, per `l`) | Purpose |
|----|--------|-----------------------------------------|---------|
| F0 | None | `W = 1` | baseline |
| F1 | Gaussian blur | `W = exp(-l(l+1) σ²/2)`, σ tuned for min RMSE | **critical baseline**: is Wiener just a blur? |
| F2 | Unsharp mask | `A + λ(A − G_σ*A)`, (λ, σ) tuned with RMSE-increase cap | detail restoration (classical DIP) |
| F3 | Empirical Wiener | `W(l) = Σ Re(F_lm T*_lm) / Σ |F_lm|²` (sums over m and fitting samples) | MSE-optimal linear spectral filter |
| F4 | Spectral matching | `W(l) = sqrt(S_T(l) / S_F(l))` | restores realistic power, ignores accuracy |
| F5 | Family | `W_α = W_wiener^(1−α) · W_match^α`, α ∈ [0,1] | traces accuracy ↔ realism frontier |

Notes:
- F3 is derived directly from data (cross-spectrum / forecast power) — no assumed blur kernel or noise model. Clamp `W` to [0, 3] and smooth across `l` (e.g. running mean over 3–5 wavenumbers) to avoid noisy gains; report the clamp.
- Variants to compare (ablations): (a) one global `W(l)` vs (b) per-latitude-band (FFT version only) vs (c) seasonal (fit per season).
- Unit tests: Wiener on synthetic data (truth + known blur + noise) recovers the analytic Wiener gain within tolerance; F0 returns input unchanged; all filters preserve the global mean of the anomaly (l = 0) unless intended.

**Done when:** all filters fit on the 2017–2018 forecasts, tests pass, and fitted `W(l)` vs lead time is plotted for each variable (this is itself a paper figure).

---

## Phase 4 — Metrics and statistics (2–3 days, parallel with Phase 3)

All latitude-weighted with `w = cos(lat)`, normalized.
- **RMSE**, **bias**.
- **ACC** (anomaly correlation, WB2 definition).
- **Power spectrum** `S(l)` (SH-based) for forecast and truth; **retention** `R = mean_{l > l0} S_F/S_T` (ideal 1; <1 blurred, >1 noisy). 🔶 choose `l0` (e.g. wavelength < ~1000 km).
- **Effective resolution**: smallest wavelength where `S_F/S_T ≥ 0.5`.
- **SSIM** on all test forecasts (fix from course project: not just 10).
- Optional: **energy/score per wavenumber band** (large / synoptic / small scales) to show *where* each filter helps.
- **Significance:** paired differences (filter − baseline) per init date, **moving-block bootstrap** over init dates (block ≈ 5 days to handle autocorrelation; cite Künsch 1989), 10,000 resamples, 95% CI. Report a gain as significant only if the CI excludes 0.

**Done when:** `metrics/` has tests (e.g. RMSE of identical fields = 0, ACC of truth with itself = 1, retention of truth = 1) and a scoring script produces a tidy table `(filter, variable, lead, metric, value, ci_low, ci_high)`.

---

## Phase 5 — Validation experiments (fit set only, 2–3 days)

Run everything on 2017–2018 with **cross-validation** (fit on 2017, evaluate on 2018 and vice versa) to choose settings without touching 2020:
1. Tune σ (F1), (λ, σ) (F2), smoothing/clamp (F3).
2. Pick transform: SHT vs longitude FFT.
3. Pick global vs seasonal Wiener.
4. **E-inloop (novel, retrain-free):** apply the filter **inside** the rollout — filter each 6-h state before feeding it back — vs applying it only to outputs. Requires a gain fitted for the 6-h step on full 78-channel states (needs all channels for the fit; 🔶 check storage). Hypothesis: damping noise early stops error growth. Risk: model sees out-of-distribution inputs; may get worse — either result is reportable.

**Freeze all choices** in `configs/test_2020.yaml` and commit it **before** Phase 6.

---

## Phase 6 — Test-set evaluation (1 day)

Fit final filters on all of 2017–2018, apply to 2020 forecasts, score with Phase 4 metrics. Produce:

**Tables**
- T1: RMSE / ACC at 1, 3, 5 (, 10) days for F0–F5, all evaluation variables, with bootstrap CIs and % change vs F0.
- T2: retention, effective resolution, SSIM at the same leads.
- T3: ablations (SHT vs FFT, global vs seasonal, output-only vs in-loop).

**Figures**
1. Pipeline schematic.
2. Baseline blur: Q700 truth vs forecast at 1/3/5 days + spectra.
3. Fitted Wiener gain `W(l)` vs lead time per variable.
4. RMSE / ACC vs lead time, all filters, with CI bands.
5. **Accuracy–realism frontier:** x = retention (or effective resolution), y = RMSE, one curve per lead time from F5 sweeping α; mark F0–F4. *(Likely the paper's key figure.)*
6. Error by wavenumber band: where each filter helps.
7. Case study (e.g. a 2020 tropical cyclone or atmospheric river) — maps.
8. In-loop vs output-only.

**Done when:** all tables/figures regenerate from one command (`06_make_figures.py`) from stored outputs.

---

## Phase 7 — Robustness (optional, strengthens the paper)

- 🔶 **Second backbone** to show generality: WeatherBench-2 publishes forecasts from other models (e.g. GraphCast, Pangu, IFS HRES) for 2020 — apply the same filters to one of them at its native/1.5° grid. Strongly recommended: reviewers will ask "does this only work for one model?"
- Sensitivity to fit-set size (fit on 3, 6, 12, 24 months).
- Per-region results (tropics vs extratropics).

---

## 8. Risks and what we do about them

| Risk | Mitigation |
|------|-----------|
| Baseline doesn't match published Keisler scores | Stop at Phase 2; check units (m²/s² vs gpm), lat order, weights, interpolation. |
| Wiener gain ≈ Gaussian blur gain → "it's just a blur" | That's why F1 exists. Report honestly; contribution then shifts to the frontier (F5) and the analysis of *which scales* are unpredictable at each lead. |
| Gains small / not significant | Report with CIs anyway; add longer leads (10 days) where blur dominates; add second backbone. |
| ERA5 download too slow | Reduce fit set to every 4th day; run download on a cloud VM near the GCS bucket (us-central1). |
| In-loop filtering destabilizes rollout | Report as negative result; keep output-only as the main method. |
| SHT library install problems on author's OS | Fall back to `torch-harmonics` (pure PyTorch) or run under WSL2/Linux. |

---

## 9. Paper outline (target: letter-style journal or workshop → see discussion)

1. Introduction — blurring in ML weather models; double-penalty; why retrain-free matters.
2. Related work — ML NWP (Keisler, GraphCast, GenCast…), spectral bias, spectral losses, statistical post-processing in NWP.
3. Data and model — ERA5, Keisler 2022 (frozen), 2017–18 fit / 2020 test.
4. Methods — SHT, filter family F0–F5, in-loop variant, metrics, bootstrap.
5. Results — T1–T3, Figs 4–8.
6. Discussion — what is predictable at which scale and lead; limits of linear filters; link to training-time losses (→ Paper 2).
7. Conclusion.

---

## 10. Open decisions to discuss before starting 🔶

1. **Local hardware:** GPU model / VRAM, OS (JAX GPU needs Linux or WSL2), free disk (plan ~100–200 GB for cache), internet speed.
2. **Lead time:** 5 days only, or 10 days?
3. **Fit-set density:** every 2nd day (default) vs every day.
4. **Evaluation variables:** headline 5 (Z500, T850, Q700, U850, V850) or more?
5. **Retention threshold `l0`** (definition of "fine scale").
6. **Second backbone** (Phase 7): in scope for paper 1 or not?
7. **Target venue** — sets the page budget and how many ablations to include.
8. **Supervisor involvement / authorship** before submission.

---

## 11. First command for Claude Code on the local machine

> Read `PAPER1_PLAN.md`. Do Phase 0 only: create the project skeleton from Section 2, install `keisler-2022` pinned to the commit in Section 1, run the environment check and the 5-day sanity forecast, measure download vs compute time, then stop and report back with the numbers and the answers you need from Section 10.
