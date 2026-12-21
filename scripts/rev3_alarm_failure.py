"""Second review R2, steps 2-3: alarm usefulness of a, d and a+d under both calibration slices, and the SMAP failure cases.

    python rev3_alarm_failure.py <MTTA root>
Inputs : results_rev/DISP2_{SMD,MSL,SMAP}/scores/dispP_noTTA__*.npz, results_rev/rev2_analysis/common_window.csv, data/SMAP/*_test*.npy
Outputs: results_rev/rev3_analysis/T_alarm_segments.csv     segment recall, missed short/long segments, first-alarm delay per score and slice
         results_rev/rev3_analysis/per_entity_segments.csv  the same per entity (seed-averaged)
         results_rev/rev3_analysis/T_failure_entities.csv    entities whose magnitude scores rank below chance, with relative dispersion
         results_rev/rev3_analysis/A7_case.csv              SMAP A-7: telemetry and residual statistics inside and outside the anomaly
Rules  : common evaluation window T > 100; thresholds = 99th percentile of the score on D_cal or D_val window ends; normalizers from D_val.
         A segment is short when it has fewer than L = 100 points.
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(R, "results_rev", "rev3_analysis"); os.makedirs(OUT, exist_ok=True)
L, START, EPS, LAM, QA, QN = 100, 100, 1e-12, 2.0, 0.99, 0.95
DS = ["SMD", "MSL", "SMAP"]
cw = pd.read_csv(os.path.join(R, "results_rev", "rev2_analysis", "common_window.csv")).set_index(["dataset", "entity"])


def window_slice(ds, ent, n):
    end = int(cw.loc[(ds, ent), "end"]) if (ds, ent) in cw.index else n + L - 1
    return slice(START - (L - 1), end - (L - 1))


def three(z, pre):
    g = lambda k: z[pre + k].astype(np.float64)
    tau0 = float(np.quantile(z["val_s"], QA)); dn = max(float(np.quantile(z["val_d"], QN)), 1e-12)
    return {"a": g("a"), "d": g("d"), "a+d": g("a") / tau0 + LAM * g("d") / dn, "rel": g("d") / (g("s") + EPS), "s": g("s")}


def segments(lab):
    e = np.flatnonzero(np.diff(np.r_[0, lab, 0])); return list(zip(e[::2], e[1::2]))


rows = []
for ds in DS:
    for f in sorted(glob.glob(os.path.join(R, "results_rev", f"DISP2_{ds}", "scores", "dispP_noTTA__*.npz"))):
        m = re.match(r"dispP_noTTA__(.+?)__(.+?)__s(\d+)\.npz", os.path.basename(f)); ent, seed = m.group(1), int(m.group(3))
        z = np.load(f); sl = window_slice(ds, ent, len(z["lab"])); y = z["lab"][sl].astype(int)
        te, va, ca = three(z, ""), three(z, "val_"), three(z, "cal_")
        segs = segments(y); lens = np.array([b - a for a, b in segs])
        for sc in ("a", "d", "a+d"):
            x = te[sc][sl]
            for slc, ref in (("D_cal", ca), ("D_val", va)):
                pred = x > float(np.quantile(ref[sc], QA)); det = []; dl = []
                for a, b in segs:
                    h = np.flatnonzero(pred[a:b]); det.append(len(h) > 0)
                    if len(h): dl.append(h[0])
                det = np.array(det, bool); short = lens < L
                rows.append(dict(dataset=ds, entity=ent, seed=seed, score=sc, slice=slc, n_seg=len(segs), n_short=int(short.sum()), n_long=int((~short).sum()),
                                 seg_recall=det.mean() if len(segs) else np.nan,
                                 missed_short=int((~det & short).sum()), missed_long=int((~det & ~short).sum()),
                                 recall_short=det[short].mean() if short.any() else np.nan, recall_long=det[~short].mean() if (~short).any() else np.nan,
                                 delay_median=float(np.median(dl)) if dl else np.nan,
                                 fpr=float((pred & (y == 0)).sum() / max(1, (y == 0).sum())), alarm_rate=float(pred.mean())))
per_run = pd.DataFrame(rows)
pe = per_run.groupby(["dataset", "entity", "score", "slice"]).mean(numeric_only=True).reset_index()
pe.to_csv(os.path.join(OUT, "per_entity_segments.csv"), index=False)
agg = pe.groupby(["dataset", "score", "slice"]).agg(n_seg=("n_seg", "sum"), n_short=("n_short", "sum"), n_long=("n_long", "sum"),
                                                    seg_recall=("seg_recall", "mean"), recall_short=("recall_short", "mean"), recall_long=("recall_long", "mean"),
                                                    missed_short=("missed_short", "sum"), missed_long=("missed_long", "sum"),
                                                    delay_median=("delay_median", "median"), fpr=("fpr", "mean")).reset_index()
agg.to_csv(os.path.join(OUT, "T_alarm_segments.csv"), index=False)
print(agg.round(3).to_string())

# failure cases: entities whose magnitude scores rank below chance
pe2 = pd.read_csv(os.path.join(R, "results_rev", "rev2_analysis", "per_entity_proposed.csv"))
w = pe2[(pe2["mode"] == "noTTA") & pe2.dataset.isin(DS)].pivot_table(index=["dataset", "entity"], columns="score", values="auroc")
mag = ["a", "s", "d", "mx", "top1", "a+d"]
w["all_magnitude_below_half"] = (w[mag] < 0.5).all(1); w["rel_above_half"] = w["rel"] >= 0.5
fail = w[w["a+d"] < 0.5][mag + ["rel", "all_magnitude_below_half", "rel_above_half"]].sort_values("a+d")
fail.to_csv(os.path.join(OUT, "T_failure_entities.csv"))
print("fused < 0.5:", int((w["a+d"] < 0.5).sum()), "| all magnitude < 0.5:", int(w.all_magnitude_below_half.sum()),
      "| of those rel >= 0.5:", int((w.all_magnitude_below_half & w.rel_above_half).sum()), "| by dataset:",
      (w.all_magnitude_below_half & w.rel_above_half).groupby(level=0).sum().to_dict())

# SMAP A-7: telemetry (channel 0) and residual statistics inside and outside the labeled anomaly
te_x = np.load(os.path.join(R, "data", "SMAP", "A-7_test.npy")).astype(np.float64); lab_full = np.load(os.path.join(R, "data", "SMAP", "A-7_test_label.npy")).reshape(-1)
recs = []
for f in sorted(glob.glob(os.path.join(R, "results_rev", "DISP2_SMAP", "scores", "dispP_noTTA__A-7__A-7__s*.npz"))):
    z = np.load(f); sl = window_slice("SMAP", "A-7", len(z["lab"])); y = z["lab"][sl].astype(int); te = three(z, "")
    for k in ("a", "s", "d", "rel"):
        x = te[k][sl]; recs.append(dict(seed=int(re.search(r"s(\d+)\.npz", f).group(1)), stat=k, median_normal=float(np.median(x[y == 0])), median_anomaly=float(np.median(x[y == 1])),
                                       auroc=float(roc_auc_score(y, x))))
case = pd.DataFrame(recs).groupby("stat").mean(numeric_only=True).drop(columns="seed")
segs = segments(lab_full.astype(int)); t0 = te_x[:, 0]
win = lambda a, b: t0[a:b]
seg_info = [dict(start=int(a), end=int(b), length=int(b - a), ch0_std_in=float(np.std(win(a, b))), ch0_unique_in=int(len(np.unique(np.round(win(a, b), 6)))),
                 ch0_std_before=float(np.std(win(max(0, a - (b - a)), a)))) for a, b in segs]
active = (np.abs(te_x[:, 1:]).sum(0) > 0).sum()
print("A-7 segments:", seg_info, "| test length", len(t0), "| command channels ever non-zero in test:", int(active), "of", te_x.shape[1] - 1)
print("channel-0 std normal vs anomaly:", round(float(np.std(t0[lab_full == 0])), 4), round(float(np.std(t0[lab_full == 1])), 4))
print(case.round(5).to_string())
case.to_csv(os.path.join(OUT, "A7_case.csv"))
pd.DataFrame(seg_info).to_csv(os.path.join(OUT, "A7_segments.csv"), index=False)
