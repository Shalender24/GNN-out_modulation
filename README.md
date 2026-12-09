# DIP post-processing of GNN weather forecasts

Can classical image processing sharpen the blurred forecasts of a pre-trained GNN
([Keisler 2022](https://github.com/rkeisler/keisler-2022)), and what does it cost in accuracy?
The GNN is frozen: nothing is trained.

| Method | What it does |
|---|---|
| P0 | unprocessed forecast |
| P1 | unsharp masking |
| P2 | Wiener-style restoration, `W = (1+K) H / (H^2 + K)` |
| REF | MSE-optimal Wiener gain (accuracy end of the trade-off) |

Z500, T850 and Q700 at days 1, 3, 5, 10. Settings are tuned on 2016 and tested on 2020;
the GNN was trained on neither year. Filters act on anomalies from climatology.

## Run on Alliance Canada (from the repo root)

```bash
# 1. Setup, on the login node
cp slurm/env.example.sh slurm/env.sh && nano slurm/env.sh     # account, GPU name
bash slurm/setup.sh

# 2. Quick test: one date. Then read the file in logs/ (GPU found? peak memory? match?)
bash slurm/download.sh --limit 1
bash slurm/submit.sh forecast --check --limit 1

# 3. Everything. Downloads roughly 100 GB (about 4 GB is kept), so use tmux. Re-run to resume.
tmux
bash slurm/download.sh
bash slurm/submit.sh forecast --check
bash slurm/submit.sh forecast

# 4. Analysis. Wait for each job to finish before starting the next.
bash slurm/submit.sh analyze 2_tune
git add configs/final.json && git commit -m "Freeze settings before 2020 test"
bash slurm/submit.sh analyze 3_evaluate
bash slurm/submit.sh analyze 4_figures
cp -r $SCRATCH/dip/outputs ~/projects/def-CHANGEME/$USER/     # scratch gets purged
```

In the `--check` log, day-1 differences should be far below 100%.
If they are not, stop: something in the setup differs from the published model.

## Local tests (no GPU or data needed)

`pip install -r requirements.txt && pytest`
