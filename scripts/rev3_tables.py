"""R2 review tables: (1) baselines and the proposed scores under held-out calibration, (2) residual summaries on the LSTM network.

    python rev3_tables.py <MTTA root> [all|heldout|lstm]
Inputs : results_rev/rev3_baselines/<DS>/*.json                    baselines refitted on D_fit (rev3_baselines_heldout.py)
         results_rev/DISP2_<DS>/scores/dispP_noTTA__*.npz           FC network, seeds 0-2 (same seeds as the refitted baselines)
         results_rev/DISP3_LSTM_<DS>/scores/dispL_noTTA__*.npz      LSTM network, seeds 0-4
         results_rev/rev2_analysis/common_window.csv
Outputs: results_rev/rev3_analysis/T_heldout_by_dataset.csv, T_heldout_tests.csv, per_entity_heldout.csv,
         T_lstm_by_dataset.csv, T_lstm_pooled_vs_fused.csv, T_lstm_vs_fc.csv, per_entity_lstm.csv
Rules  : common evaluation window t >= 100; calibration points at least 100 steps after the slice start for every method
         (proposed: window ends from index 1 of the saved D_cal / D_val arrays); 99th percentile thresholds; normalizers from D_val.
         Paired tests: two-sided Wilcoxon signed-rank over entities on seed-averaged values, Holm-adjusted within each family
         (F1: the four baselines; AUROC and AP: the four baselines and the second M2N2 online run).
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

R = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(R, "results_rev", "rev3_analysis"); os.makedirs(OUT, exist_ok=True)
PART = sys.argv[2] if len(sys.argv) > 2 else "all"
L, START, EPS, LAM, QA, QN = 100, 100, 1e-12, 2.0, 0.99, 0.95
DS = ["SMD", "MSL", "SMAP"]
cw = pd.read_csv(os.path.join(R, "results_rev", "rev2_analysis", "common_window.csv")).set_index(["dataset", "entity"])
NAMES = {"USAD": "USAD", "OmniAnomaly": "OmniAnomaly", "M2N2_offline": "M2N2 offline", "M2N2": "M2N2 online", "LSTM_AD": "LSTM-AD", "TranAD": "TranAD"}


def window_slice(ds, ent, n):
    end = int(cw.loc[(ds, ent), "end"]) if (ds, ent) in cw.index else n + L - 1
    return slice(START - (L - 1), end - (L - 1))


def scores_of(z, pre=""):
    g = lambda k: z[pre + k].astype(np.float64)
    tau0 = float(np.quantile(z["val_s"], QA))
    nrm = {k: max(float(np.quantile(z["val_" + k] if k != "rel" else z["val_d"] / (z["val_s"] + EPS), QN)), 1e-12) for k in ("s", "d", "mx", "top1", "rel")}
    out = {"a": g("a"), "s": g("s"), "d": g("d"), "mx": g("mx"), "top1": g("top1"), "rel": g("d") / (g("s") + EPS)}
    for k in ("s", "d", "mx", "top1", "rel"): out[f"a+{k}"] = out["a"] / tau0 + LAM * out[k] / nrm[k]
    return out


def alarm(x, y, tau):
    pred = x > tau; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    e = np.flatnonzero(np.diff(np.r_[0, y, 0])); segs = list(zip(e[::2], e[1::2]))
    return {"f1": 2 * pr * rc / max(1e-12, pr + rc), "precision": pr, "recall": rc, "fpr": fp / max(1, int((y == 0).sum())),
            "seg_recall": float(np.mean([pred[a:b].any() for a, b in segs])) if segs else np.nan}


def proposed_rows(camp, prefix, seeds, keys, drop_first):
    rows = []
    for ds in DS:
        for f in sorted(glob.glob(os.path.join(R, "results_rev", f"{camp}_{ds}", "scores", f"{prefix}_noTTA__*.npz"))):
            m = re.match(rf"{prefix}_noTTA__(.+?)__(.+?)__s(\d+)\.npz", os.path.basename(f)); ent, seed = m.group(1), int(m.group(3))
            if seed not in seeds: continue
            z = np.load(f); sl = window_slice(ds, ent, len(z["lab"])); y = z["lab"][sl].astype(int)
            if not (0 < y.sum() < len(y)): continue
            te, va, ca = scores_of(z), scores_of(z, "val_"), scores_of(z, "cal_")
            k0 = 1 if drop_first else 0
            for k in keys:
                x = te[k][sl]; r = {"dataset": ds, "entity": ent, "seed": seed, "method": k, "auroc": roc_auc_score(y, x), "auprc": average_precision_score(y, x)}
                r.update({f"cal_{a}": b for a, b in alarm(x, y, float(np.quantile(ca[k][k0:], QA))).items()})
                r.update({f"val_{a}": b for a, b in alarm(x, y, float(np.quantile(va[k][k0:], QA))).items()})
                rows.append(r)
    return pd.DataFrame(rows)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def paired(pe, a, b, col):
    x = pe[pe.method == a].set_index(["dataset", "entity"])[col]; y = pe[pe.method == b].set_index(["dataset", "entity"])[col]
    j = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna(); d = j.x - j.y
    return dict(delta=float(d.mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()), n=len(d), p=float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0)


# ------------------------------------------------------------------ (1) held-out calibration of baselines and proposed scores
bl = [json.load(open(f)) for ds in DS for f in glob.glob(os.path.join(R, "results_rev", "rev3_baselines", ds, "*.json"))] if PART in ("all", "heldout") else []
if bl:
    b = pd.DataFrame(bl).rename(columns={"entity": "entity"})
    b["method"] = b["method"].map(NAMES)
    # M2N2 online runs once per threshold. Its AUROC and AP above come from the run with the D_cal threshold;
    # the run with the D_val threshold is added as its own row for the ranking metrics.
    if "auroc_val_run" in b:
        x = b[b.method == "M2N2 online"].copy(); x["method"] = "M2N2 online, D_val run"
        x["auroc"], x["auprc"] = x["auroc_val_run"], x["auprc_val_run"]
        for c in [c for c in x.columns if c.startswith(("cal_", "val_"))]: x[c] = np.nan
        b = pd.concat([b, x], ignore_index=True)
    prop = proposed_rows("DISP2", "dispP", (0, 1, 2), ["a", "d", "top1", "a+d"], drop_first=True)
    prop["method"] = prop["method"].map({"a": "Last-step error a", "d": "Dispersion d", "top1": "Largest 1%", "a+d": "Fused a+d"})
    cols = ["auroc", "auprc"] + [f"{s}_{k}" for s in ("cal", "val") for k in ("f1", "precision", "recall", "fpr", "seg_recall")]
    allr = pd.concat([b[["dataset", "entity", "seed", "method"] + cols], prop[["dataset", "entity", "seed", "method"] + cols]], ignore_index=True)
    pe = allr.groupby(["dataset", "entity", "method"])[cols].mean().reset_index()
    pe.to_csv(os.path.join(OUT, "per_entity_heldout.csv"), index=False)
    t = pe.groupby(["method", "dataset"])[cols].mean().reset_index()
    t["n_entities"] = pe.groupby(["method", "dataset"]).size().values
    pooled = pe.groupby("method")[cols].mean().reset_index(); pooled["dataset"] = "pooled"; pooled["n_entities"] = pe.groupby("method").size().values
    pd.concat([t, pooled]).to_csv(os.path.join(OUT, "T_heldout_by_dataset.csv"), index=False)
    print(pd.concat([t, pooled]).pivot_table(index="method", columns="dataset", values=["val_f1", "cal_f1"]).round(3).to_string())
    tests = []
    base_methods = [m for m in NAMES.values() if m in set(pe.method)]
    for prop_m in ("Fused a+d", "Dispersion d"):
        for col in ("val_f1", "cal_f1", "auroc", "auprc", "val_fpr", "val_recall"):
            fam = [(bm, paired(pe, prop_m, bm, col)) for bm in base_methods + (["M2N2 online, D_val run"] if col in ("auroc", "auprc") and "M2N2 online, D_val run" in set(pe.method) else [])]
            adj = holm([r["p"] for _, r in fam])
            for (bm, r), pa in zip(fam, adj): tests.append({"proposed": prop_m, "baseline": bm, "metric": col, **r, "p_holm": pa})
    # proposed variants against each other under D_val
    for a_, b_ in (("Dispersion d", "Fused a+d"), ("Largest 1%", "Fused a+d"), ("Fused a+d", "Last-step error a")):
        for col in ("val_f1", "val_fpr", "val_recall"):
            tests.append({"proposed": a_, "baseline": b_, "metric": col, **paired(pe, a_, b_, col), "p_holm": np.nan})
    tt = pd.DataFrame(tests); tt.to_csv(os.path.join(OUT, "T_heldout_tests.csv"), index=False)
    print(tt[tt.metric.isin(["val_f1", "cal_f1"])].round(4).to_string())

# ------------------------------------------------------------------ (2) residual summaries on the LSTM network
keys = ["a", "s", "d", "mx", "top1", "rel", "a+s", "a+d", "a+mx", "a+top1", "a+rel"]
lst = proposed_rows("DISP3_LSTM", "dispL", (0, 1, 2, 3, 4), keys, drop_first=False) if PART in ("all", "lstm") else pd.DataFrame()
if len(lst):
    cols = ["auroc", "auprc", "cal_f1", "val_f1", "val_fpr", "val_recall", "cal_seg_recall", "val_seg_recall"]
    pel = lst.groupby(["dataset", "entity", "method"])[cols].mean().reset_index(); pel.to_csv(os.path.join(OUT, "per_entity_lstm.csv"), index=False)
    t = pel.groupby(["method", "dataset"])[cols].mean().reset_index(); pooled = pel.groupby("method")[cols].mean().reset_index(); pooled["dataset"] = "pooled"
    pd.concat([t, pooled]).to_csv(os.path.join(OUT, "T_lstm_by_dataset.csv"), index=False)
    print(pd.concat([t, pooled]).pivot_table(index="method", columns="dataset", values="auroc").round(3).to_string())
    rows = []
    for col in ("auroc", "auprc", "cal_f1", "val_f1"):
        fam = [(k, paired(pel, "a+d", k, col)) for k in keys if k != "a+d"]
        adj = holm([r["p"] for _, r in fam])
        for (k, r), pa in zip(fam, adj): rows.append({"metric": col, "score": k, **r, "p_holm": pa})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "T_lstm_pooled_vs_fused.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string())
    fc = proposed_rows("DISP2", "dispP", (0, 1, 2, 3, 4), keys, drop_first=False)
    pef = fc.groupby(["dataset", "entity", "method"])[cols].mean().reset_index()
    rows = []
    for col in ("auroc", "val_f1"):
        fam = []
        for k in keys:
            x = pel[pel.method == k].set_index(["dataset", "entity"])[col]; y = pef[pef.method == k].set_index(["dataset", "entity"])[col]
            j = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna(); d = j.x - j.y
            fam.append((k, dict(delta=float(d.mean()), wins=int((d > 0).sum()), n=len(d), p=float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0,
                                lstm=float(j.x.mean()), fc=float(j.y.mean()))))
        adj = holm([r["p"] for _, r in fam])
        for (k, r), pa in zip(fam, adj): rows.append({"metric": col, "score": k, **r, "p_holm": pa})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "T_lstm_vs_fc.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string())
