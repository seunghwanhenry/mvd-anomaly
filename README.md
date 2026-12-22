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
| `scripts/rev2_figures.py` | Draws Figs. 2-4 from `results/rev2/` (its Fig. 1 is the first-revision version) |
| `rev3_baselines_heldout.py` | Retrains USAD, OmniAnomaly and M2N2 (offline and online) on `D_fit` and thresholds every method on the same held-out calibration points |
| `run_rev3.py` | Second-revision campaign in one process: LSTM network (`DISP3_LSTM_*`, 5 seeds), then the held-out baselines (3 seeds) |
| `scripts/rev3_alarm_failure.py` | Missed segments by length and first-alarm delay; failure entities and the SMAP A-7 case |
| `scripts/rev3_tables.py` | Held-out comparison of baselines and proposed scores; residual summaries on the LSTM network; Holm-adjusted tests |
| `scripts/rev3_figures.py` | Draws Fig. 5 |
| `scripts/make_fig1_drawio.py`, `figures/Fig1.drawio` | Fig. 1 as a draw.io diagram (export: `drawio -x -f pdf --crop -o Fig1.pdf Fig1.drawio`) |
| `scripts/rev3_mvd_alarm.py` | Precision, recall and FPR of the fused MVD score for Table 3 |
| `scripts/rev3_r3_checks.py` | Alarm crossings on SMAP A-7 per seed and threshold rule, AUROC and AP of both M2N2 online runs, smallest `tau0` per campaign |
| `scripts/prepare_data.py` | Builds `data/` for SMD, MSL, SMAP, the gas sensor array drift splits and SWaT (see `data/README.md`) |
| `scripts/gas_baselines.py` | Per-sample baselines for the gas splits |
| `baseline_worker.py`, `baselines_parallel.ipynb`, `baselines_official.ipynb` | Run the official or reference implementations of LSTM-AD, OmniAnomaly, USAD, TranAD, MTAD-GAT, THOC and M2N2 under the same protocol |
| `results/rev2/` | Result tables of the paper and the per-run and per-entity files they are computed from |
| `results/rev3/` | Second-revision tables: held-out calibration of the baselines, LSTM network, missed segments, failure cases |
| `results/earlier_protocol/` | Results of the first submission (scores back-filled over the first window, no Holm adjustment), kept for reference |
| `figures/` | Figs. 1-5 of the paper |

## Protocol

- Every method is evaluated point-wise without point adjustment on a common evaluation window, test points `T > 100` of each entity. The proposed detector has no complete window before `T = L = 100`, and MTAD-GAT forecasts each point from the preceding 100.
- The score of point `T` is the score of the window that ends at `T`.
- Alarm threshold: the 99th percentile of each method's own point-wise scores on the last part of the data it was fitted on (the last 10% of the training data for the baselines, `D_cal` for the proposed detector). No test label is used.
- Calibration slices of the proposed detector: `D_val` is the last `max(10%, L + 20)` points of the training stream, held out from fitting; `D_cal` is the last `max(10%, L + 20)` points of the fitted part. Only windows that lie entirely inside a slice are scored, so the shortest MSL and SMAP entities have 21 windows per slice. Quantiles are `numpy.quantile` with linear interpolation.
- Fused score: `f = a / tau0 + 2 d / d_thr`, with `a` the channel-mean squared residual at the window's last step, `tau0 = Q0.99(s on D_val)` and `d_thr = Q0.95(d on D_val)`.
- Held-out comparison (Section 4.8): USAD, OmniAnomaly and M2N2 are retrained on `D_fit` with the split of the proposed detector. Every method takes the 99th percentile of its own scores at the calibration points at least 100 steps after the start of `D_cal` or `D_val`. M2N2 online is run once with each threshold.
- Calibration indices: within a calibration slice (`D_cal` or `D_val`), points are counted from 1. The proposed detector scores every window that lies inside the slice, so window ends start at point 100 (Tables 5, 8 and 9 use all of them; a slice of 120 points gives 21 windows). In the held-out comparison of Tables 10 and 11 every method is thresholded on its scores at points 101 onward of the slice (20 points in a slice of 120); the normalizers `tau0` and `d_thr` of the proposed scores still use all `D_val` windows. `tau0` has no floor; `results/rev3/tau0_min.csv` lists the smallest value per campaign (all positive).
- M2N2 online is run once with each threshold. F1 under `D_cal` and under `D_val` each come from the run with that threshold; `M2N2_online_two_runs.csv` gives AUROC and AP of both runs.
- Second reconstruction network (Section 4.6): one-layer LSTM encoder and decoder with 128 hidden units, RevIN, otherwise the training and calibration of the FC network.
- Seeds: 10 on SMD (28 entities), MSL (27) and SMAP (54) for the proposed detector and the baselines; 5 for the LSTM network; 3 for the held-out baseline comparison; 5 on the 25 cross-machine SMD pairs; 3 on SWaT; 10 on the gas splits for the proposed variants and the isolation forest, one run for the deterministic gas baselines.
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

python run_rev3.py                                               # LSTM network and held-out baselines (about 21 h, one process)
python scripts/rev3_alarm_failure.py .                           # writes results_rev/rev3_analysis/
python scripts/rev3_tables.py . all                              # writes results_rev/rev3_analysis/T_heldout_*, T_lstm_*
python scripts/rev3_r3_checks.py .                               # writes A7_crossings.csv, M2N2_online_two_runs.csv, tau0_min.csv
python scripts/rev3_figures.py . figures
python scripts/rev3_mvd_alarm.py .                               # writes mvd_fused_alarm.csv
```

Run all commands from the repository root and one experiment process per GPU. Finished runs are skipped, so an interrupted campaign can be restarted. The baselines are run with `baselines_official.ipynb` (fetches the official repositories into `repos/`) and `baselines_parallel.ipynb` (CPU workers running `baseline_worker.py`); they write `results_gpu/baselines/`, from which `rev2_common_window.py` reads their test scores and thresholds. The `DISP2` campaign took 2.3 hours on one RTX 5090. `run_rev3.py` took 20.9 hours: 2.6 for the LSTM network, 3.6 for M2N2 and 14.7 for USAD and OmniAnomaly on the CPU.

## Result files (`results/rev2/`)

| File | Content | Used in |
|---|---|---|
| `T3_main.csv` | Main comparison per benchmark, with precision, recall, FPR and oracle F1 (baseline precision and recall: `baselines_common.csv`) | Table 3, Table A1 |
| `T4_pooled_vs_baselines.csv` | Fused score versus each baseline, pooled, Holm-adjusted | Table 4 |
| `T_summaries_by_dataset.csv` | Residual summaries `a, s, d, mx, top1, rel` and their fusions with `a` | Table 5 |
| `T_summaries_pooled_vs_fused.csv` | `a + d` versus each alternative summary, Holm-adjusted | Table 6 |
| `T_calibration.csv`, `T_calibration_windows.csv` | Alarm statistics under `D_cal` and `D_val`; window counts of the slices | Table 8, Section 3.4 |
| `F3_signals.csv`, `T_mvd_rho.csv`, `T5_ablations.csv` | MVD control signals with t-based 95% CI, within-entity Spearman correlations, paired tests | Fig. 3, Table 12 |
| `T_adaptation.csv`, `T_adaptation_tests.csv` | Four update rules in distribution and under cross-machine shift; paired tests | Tables 13 and 14, Fig. 4 |
| `T_lambda.csv` | Fusion weight 0.5-8 | Section 4.11 |
| `T_gas_swat_raw.csv`, `T_swat_attack28.csv` | Gas sensor drift and SWaT; the frozen-process attack | Table 15, Section 4.13 |
| `per_run_proposed.csv` | One row per run (campaign, entity, seed, update rule, score) of the proposed detector | all tables |
| `per_entity_proposed.csv` | Seed-averaged per-entity values of the benchmark runs | all tables, Figs. 2 and 4 |
| `baselines_common.csv`, `mvd_controls_common.csv`, `common_window.csv` | Baselines and MVD controls on the common window; window bounds per entity | Tables 3, 4, 12, Figs. 2 and 3 |

## Result files (`results/rev3/`)

| File | Content | Used in |
|---|---|---|
| `T_lstm_by_dataset.csv`, `T_lstm_pooled_vs_fused.csv`, `T_lstm_vs_fc.csv`, `per_entity_lstm.csv` | Residual summaries on the LSTM network; `a + d` versus each alternative; LSTM versus FC network | Table 7, Section 4.6 |
| `T_alarm_segments.csv`, `per_entity_segments.csv` | Missed short (< 100 points) and long segments, first-alarm delay, under `D_cal` and `D_val` | Table 9 |
| `T_heldout_by_dataset.csv`, `T_heldout_tests.csv`, `per_entity_heldout.csv` | Refitted baselines and proposed scores on the same calibration points; paired tests | Tables 10 and 11 |
| `T_failure_entities.csv`, `A7_case.csv`, `A7_segments.csv`, `A7_crossings.csv` | Entities with fused AUROC below 0.5; SMAP channel A-7 and its threshold crossings | Section 4.14, Fig. 5 |
| `M2N2_online_two_runs.csv`, `tau0_min.csv` | AUROC and AP of both M2N2 online runs; smallest `tau0` per campaign | Section 4.8, Section 3.4 |
| `mvd_fused_alarm.csv` | Precision, recall and FPR of the fused MVD score per entity and seed | Table 3 |

Score names: `a` last-step error, `s` window mean, `d` dispersion, `mx` maximum, `top1` mean of the largest 1% of the window's squared residuals, `rel` = `d / (s + 1e-12)`; `a+g` is `a / tau0 + 2 g / Q0.95(g on D_val)`, and `a+d` is the proposed score. Update rules (`mode`): `noTTA`, `gate_s` (fixed `tau0`), `gate_sd` (fixed `tau0` and the dispersion condition), `gate_d` (running `tau_k` and the dispersion condition). Columns with the `val_` prefix use the threshold calibrated on `D_val`. AUPRC (`auprc`) is the non-interpolated average precision of `sklearn.metrics.average_precision_score`. Every metric is averaged over seeds within an entity and then over entities with equal weight. `late_fpr`, `late_recall`: final alarms over the last three of ten test segments; `sel_fpr_last3`: share of normal windows above the selection threshold in the same segments.

## License

MIT. Third-party baseline code keeps its own licence. No SWaT data are included.
