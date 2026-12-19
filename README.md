# Residual dispersion for unsupervised anomaly detection in drifting multi-sensor streams

Code and per-run results for

> Haneul Kim and Seunghwan Song. Residual Dispersion as a Label-Free Second Score for Unsupervised Anomaly Detection in Drifting Multi-Sensor Streams. Submitted to *Applied Intelligence*, 2026.

Reconstruction-based detectors score a window by its mean squared residual. Residual dispersion, the standard deviation of the element-wise squared residual within the window, is added as a second score: it is fused with the mean error into the alarm score and can gate online model updates. It needs the same single reconstruction and no labels.

## Contents

| Path | Content |
|---|---|
| `mvd_revision.py` | All experiments: reconstruction network, label-free calibration, residual-dispersion detector, masked-view disagreement (MVD) and its controls, online adaptation, metrics |
| `run_experiments.ipynb` | Runs every campaign of the paper in order |
| `scripts/prepare_data.py` | Builds `data/` for SMD, MSL, SMAP, the gas sensor array drift splits and SWaT (see `data/README.md`) |
| `scripts/gas_baselines.py` | Per-sample baselines for the gas splits |
| `scripts/make_figures.py` | Redraws Figs. 2-4 from `results/` |
| `baseline_worker.py`, `baselines_parallel.ipynb`, `baselines_official.ipynb` | Run the official implementations of LSTM-AD, OmniAnomaly, USAD, TranAD, MTAD-GAT, THOC and M2N2 under the same protocol |
| `results/` | One row per run for every experiment reported in the paper, plus summary tables |
| `figures/` | Figs. 1-4 of the paper |

## Protocol

Every method is evaluated point-wise without point adjustment. Its alarm threshold is the 99th percentile of its own point-wise scores on the last 10% of the data it was trained on; no test label is used. All entities of SMD (28), MSL (27) and SMAP (54) are evaluated with 10 seeds; the 25 cross-machine SMD pairs use 5 seeds and SWaT 3.

## Reproducing the results

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --smd --msl SML__MSL.zip --smap SML__MSL.zip --gas "gas+sensor+array+drift+dataset.zip"
python scripts/prepare_data.py --swat SWaT_Dataset_Normal_v1.csv SWaT_Dataset_Attack_v0.csv      # optional, data from iTrust

python mvd_revision.py --campaign DISP_SMD DISP_MSL DISP_SMAP DISP_shift      # proposed detector, benchmarks and shift
python mvd_revision.py --campaign SMD MSL SMAP                               # MVD and its controls
python mvd_revision.py --campaign DISP_GAS DISP_GAS_NH3 DISP_SWaT51         # stress tests
python scripts/gas_baselines.py
python -c "import mvd_revision as M; M.check_and_collect()"                 # writes results_rev/runs_*.csv
python scripts/make_figures.py results_rev
```

Run all commands from the repository root and one experiment process per GPU. Finished runs are skipped, so an interrupted campaign can be restarted. The baselines are run with `baselines_official.ipynb` (fetches the official repositories into `repos/`) and `baselines_parallel.ipynb` (CPU workers running `baseline_worker.py`); they write `results_gpu/baselines/`.

## Result files

| File | Content | Used in |
|---|---|---|
| `results/runs_DISP_SMD.csv`, `runs_DISP_MSL.csv`, `runs_DISP_SMAP.csv` | Proposed detector, one row per entity, seed, backbone and online mode | Tables 3-6, Figs. 2 and 4 |
| `results/runs_DISP_shift.csv` | Proposed detector on 25 cross-machine SMD pairs | Table 6, Fig. 4(b) |
| `results/runs_DISP_GAS.csv`, `runs_DISP_GAS_NH3.csv` | Gas sensor array drift, toluene and ammonia novel | Table 7 |
| `results/runs_DISP_SWaT51.csv` | SWaT | Section 4.9 |
| `results/runs_SMD.csv`, `runs_MSL.csv`, `runs_SMAP.csv` | MVD and its control signals on the masked-trained network | Fig. 3, Table 5, MVD row of Table 3 |
| `results/runs_baselines_*.csv` | Baselines | Tables 3, 4, 7 and A1 |
| `results/tables/` | Summary tables computed from the files above | |

In `runs_DISP_*.csv` the `tag` column is `disp<B>_<mode>`: backbone `P` (plain training) or `M` (masked training); mode `noTTA` (no adaptation), `gate_s` (updates on windows below the fixed source threshold) or `gate_d` (dispersion-gated updates). Column prefixes: `rec_` reconstruction error, `d_` dispersion alone, `fd_` fused score with weight 2 (`fd0.5_`, `fd1.0_` for weights 0.5 and 1), `u_` MVD. Metrics with `_in_` use the common threshold rule above (F1@tau in the paper); the same metrics without `_in_` use a threshold calibrated on the held-out slice. Update statistics: `anomaly_leak_rate`, `update_precision`, `normal_kept_rate`; `win_fpr_last3` is the late false-positive rate of Table 6; `f1_allpos` is the F1 of flagging every point. In `runs_baselines_*.csv`, `f1_unsup_tau` is F1@tau and `f1_best` the oracle F1.

## Earlier version

The earlier version of this repository, with masked-view disagreement as the main signal, remains in the commit history.

## License

MIT. Third-party baseline code keeps its own licence. No SWaT data are included.
