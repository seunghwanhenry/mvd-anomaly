# Residual dispersion for unsupervised multivariate time-series anomaly detection

Code and per-run results for

> Haneul Kim and Seunghwan Song. Residual Dispersion for Unsupervised Multivariate Time-Series Anomaly Detection. Submitted to *Applied Intelligence*, 2026.

Reconstruction-based detectors score a window by its mean squared residual or by the error at its last time step. Residual dispersion, the standard deviation of the element-wise squared residual within the window, is added as a window score. It is fused with the last-step error into the alarm score and can restrict online model updates. It needs the same single reconstruction and no labels.

## Contents

| Path | Content |
|---|---|
| `mvd_revision.py` | All experiments: reconstruction network, label-free calibration, residual summaries, masked-view disagreement (MVD) and its controls, online update rules, metrics. The `DISP2_*` campaigns produce the results of the paper |
| `run_rev2_campaign.ipynb` | Smoke test and full `DISP2` campaign (one process) |
| `run_experiments.ipynb` | Earlier campaigns; the MVD controls (`SMD`, `MSL`, `SMAP`) and the masked-trained backbone (`DISP_*`) are still used |
| `scripts/rev2_common_window.py` | Re-evaluates every saved baseline and MVD score on the common evaluation window |
| `scripts/rev2_tables.py` | Builds every table of the paper from the `DISP2` runs and the common-window files, with Holm-adjusted tests |
| `scripts/rev2_figures.py` | Draws Figs. 1-4 from `results/rev2/` |
| `scripts/prepare_data.py` | Builds `data/` for SMD, MSL, SMAP, the gas sensor array drift splits and SWaT (see `data/README.md`) |
| `scripts/gas_baselines.py` | Per-sample baselines for the gas splits |
| `baseline_worker.py`, `baselines_parallel.ipynb`, `baselines_official.ipynb` | Run the official or reference implementations of LSTM-AD, OmniAnomaly, USAD, TranAD, MTAD-GAT, THOC and M2N2 under the same protocol |
| `results/rev2/` | Result tables of the paper and the per-run and per-entity files they are computed from |
| `results/earlier_protocol/` | Results of the first submission (scores back-filled over the first window, no Holm adjustment), kept for reference |
| `figures/` | Figs. 1-4 of the paper |

## Protocol

- Every method is evaluated point-wise without point adjustment on a common evaluation window, test points `T > 100` of each entity. The proposed detector has no complete window before `T = L = 100`, and MTAD-GAT forecasts each point from the preceding 100.
- The score of point `T` is the score of the window that ends at `T`.
- Alarm threshold: the 99th percentile of each method's own point-wise scores on the last part of the data it was fitted on (the last 10% of the training data for the baselines, `D_cal` for the proposed detector). No test label is used.
- Calibration slices of the proposed detector: `D_val` is the last `max(10%, L + 20)` points of the training stream, held out from fitting; `D_cal` is the last `max(10%, L + 20)` points of the fitted part. Only windows that lie entirely inside a slice are scored, so the shortest MSL and SMAP entities have 21 windows per slice. Quantiles are `numpy.quantile` with linear interpolation.
- Fused score: `f = a / tau0 + 2 d / d_thr`, with `a` the channel-mean squared residual at the window's last step, `tau0 = Q0.99(s on D_val)` and `d_thr = Q0.95(d on D_val)`.
- Seeds: 10 on SMD (28 entities), MSL (27) and SMAP (54) for the proposed detector and the baselines; 5 on the 25 cross-machine SMD pairs; 3 on SWaT; 10 on the gas splits for the proposed variants and the isolation forest, one run for the deterministic gas baselines.
- Paired comparisons: two-sided Wilcoxon signed-rank test over entities on seed-averaged metrics, Holm-adjusted within each metric family, using unrounded p-values.

## Reproducing the results

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --smd --msl SML__MSL.zip --smap SML__MSL.zip --gas "gas+sensor+array+drift+dataset.zip"
python scripts/prepare_data.py --swat SWaT_Dataset_Normal_v1.csv SWaT_Dataset_Attack_v0.csv      # optional, data from iTrust

python mvd_revision.py --campaign SMD MSL SMAP                    # MVD and its controls (masked-trained network)
python mvd_revision.py --campaign DISP_SMD DISP_MSL DISP_SMAP     # masked-trained backbone with dispersion
python mvd_revision.py --campaign DISP2_MSL DISP2_SMAP DISP2_SMD DISP2_shift DISP2_GAS DISP2_GAS_NH3 DISP2_SWaT51
python scripts/gas_baselines.py
python -c "import mvd_revision as M; M.check_and_collect()"

python scripts/rev2_common_window.py .                            # writes results_rev/rev2_analysis/*_common.csv
python scripts/rev2_tables.py .                                   # writes results_rev/rev2_analysis/T_*.csv
python scripts/rev2_figures.py results_rev/rev2_analysis figures
```

Run all commands from the repository root and one experiment process per GPU. Finished runs are skipped, so an interrupted campaign can be restarted. The baselines are run with `baselines_official.ipynb` (fetches the official repositories into `repos/`) and `baselines_parallel.ipynb` (CPU workers running `baseline_worker.py`); they write `results_gpu/baselines/`, from which `rev2_common_window.py` reads their test scores and thresholds. The `DISP2` campaign took 2.3 hours on one RTX 5090.

## Result files (`results/rev2/`)

| File | Content | Used in |
|---|---|---|
| `T3_main.csv` | Main comparison per benchmark, with precision, recall, FPR and oracle F1 | Table 3, Table A1 |
| `T4_pooled_vs_baselines.csv` | Fused score versus each baseline, pooled, Holm-adjusted | Table 4 |
| `T_summaries_by_dataset.csv` | Residual summaries `a, s, d, mx, top1, rel` and their fusions with `a` | Table 5 |
| `T_summaries_pooled_vs_fused.csv` | `a + d` versus each alternative summary, Holm-adjusted | Table 6 |
| `T_calibration.csv`, `T_calibration_windows.csv` | Alarm statistics under `D_cal` and `D_val`; window counts of the slices | Table 7, Section 3.4 |
| `F3_signals.csv`, `T_mvd_rho.csv`, `T5_ablations.csv` | MVD control signals with t-based 95% CI, within-entity Spearman correlations, paired tests | Fig. 3, Table 8 |
| `T_adaptation.csv`, `T_adaptation_tests.csv` | Four update rules in distribution and under cross-machine shift; paired tests | Table 9, Fig. 4 |
| `T_lambda.csv` | Fusion weight 0.5-8 | Section 4.9 |
| `T_gas_swat_raw.csv`, `T_swat_attack28.csv` | Gas sensor drift and SWaT; the frozen-process attack | Table 10, Section 4.11 |
| `per_run_proposed.csv` | One row per run (campaign, entity, seed, update rule, score) of the proposed detector | all tables |
| `per_entity_proposed.csv` | Seed-averaged per-entity values of the benchmark runs | all tables, Figs. 2 and 4 |
| `baselines_common.csv`, `mvd_controls_common.csv`, `common_window.csv` | Baselines and MVD controls on the common window; window bounds per entity | Tables 3, 4, 8, Figs. 2 and 3 |

Score names: `a` last-step error, `s` window mean, `d` dispersion, `mx` maximum, `top1` mean of the largest 1% of the window's squared residuals, `rel` = `d / (s + 1e-12)`; `a+g` is `a / tau0 + 2 g / Q0.95(g on D_val)`, and `a+d` is the proposed score. Update rules (`mode`): `noTTA`, `gate_s` (fixed `tau0`), `gate_sd` (fixed `tau0` and the dispersion condition), `gate_d` (running `tau_k` and the dispersion condition). Columns with the `val_` prefix use the threshold calibrated on `D_val`. `late_fpr`, `late_recall`: final alarms over the last three of ten test segments; `sel_fpr_last3`: share of normal windows above the selection threshold in the same segments.

## License

MIT. Third-party baseline code keeps its own licence. No SWaT data are included.
