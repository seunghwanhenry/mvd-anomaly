"""Second review, step 2: all tables of the revised manuscript from the DISP2 campaign and the common-window files.

    python rev2_tables.py <MTTA root>
Inputs : results_rev/DISP2_*/ (JSON + scores/*.npz), results_rev/rev2_analysis/{common_window,baselines_common,mvd_controls_common}.csv,
         results_gpu/baselines/{GAS,GAS_NH3}/*.json
Outputs: results_rev/rev2_analysis/T_*.csv (one file per manuscript table) and per_entity_*.csv
Rules  : each run's metric is averaged over seeds per entity, then over entities; paired tests are two-sided Wilcoxon
         signed-rank tests over entities on the seed-averaged values, Holm-adjusted within each metric family.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

R = sys.argv[1] if len(sys.argv) > 1 else "."
A = os.path.join(R, "results_rev", "rev2_analysis"); os.makedirs(A, exist_ok=True)
L, START, EPS, LAM, Q_ALARM, Q_NORM = 100, 100, 1e-12, 2.0, 0.99, 0.95
DS = ["SMD", "MSL", "SMAP"]
BASE_NAMES = {"LSTM_AD": "LSTM-AD", "OmniAnomaly": "OmniAnomaly", "USAD": "USAD", "THOC": "THOC", "TranAD": "TranAD",
              "MTAD_GAT": "MTAD-GAT", "M2N2_offline": "M2N2 offline", "M2N2": "M2N2 online"}
SINGLE = ["a", "s", "d", "mx", "top1", "rel"]
FUSED = ["a+s", "a+d", "a+mx", "a+top1", "a+rel"]
LAMS = [0.5, 1, 2, 4, 8]


def prf(score, lab, tau):
    pred = score > tau; tp = int((pred & (lab == 1)).sum()); fp = int((pred & (lab == 0)).sum()); fn = int((~pred & (lab == 1)).sum())
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"f1": 2 * pr * rc / max(1e-12, pr + rc), "precision": pr, "recall": rc, "fpr": fp / max(1, int((lab == 0).sum())), "pred": pred}


def events(pred, lab):
    """anomalous segments: count, share with >= 1 alarm, median delay (points) from segment start to first alarm"""
    e = np.flatnonzero(np.diff(np.r_[0, lab, 0])); segs = list(zip(e[::2], e[1::2])); det, dl = 0, []
    for a, b in segs:
        hit = np.flatnonzero(pred[a:b])
        if len(hit): det += 1; dl.append(hit[0])
    return {"n_events": len(segs), "event_recall": det / max(1, len(segs)), "delay_median": float(np.median(dl)) if dl else np.nan}


def late(pred, lab, k=10):
    ix = np.array_split(np.arange(len(lab)), k)[-3:]
    nr = [((pred[i]) & (lab[i] == 0)).sum() / max(1, (lab[i] == 0).sum()) for i in ix]
    rc = [((pred[i]) & (lab[i] == 1)).sum() / (lab[i] == 1).sum() for i in ix if (lab[i] == 1).sum()]
    return {"late_fpr": float(np.mean(nr)), "late_recall": float(np.mean(rc)) if rc else np.nan}


def scores_of(z, pre=""):
    """all candidate scores from one npz block (pre = '' test, 'val_', 'cal_'); normalizers always from D_val"""
    g = lambda k: z[pre + k].astype(np.float64)
    tau0 = float(np.quantile(z["val_s"], Q_ALARM)); nrm = {k: max(float(np.quantile(z["val_" + k] if k != "rel" else z["val_d"] / (z["val_s"] + EPS), Q_NORM)), 1e-12)
                                                         for k in ("s", "d", "mx", "top1", "rel")}
    out = {"a": g("a"), "s": g("s"), "d": g("d"), "mx": g("mx"), "top1": g("top1"), "rel": g("d") / (g("s") + EPS)}
    for k in ("s", "d", "mx", "top1", "rel"): out[f"a+{k}"] = out["a"] / tau0 + LAM * out[k] / nrm[k]
    for lm in LAMS: out[f"lam{lm}"] = out["a"] / tau0 + lm * out["d"] / nrm["d"]
    return out


def metric_block(x, y, thr_cal, thr_val=None, with_events=False):
    o = {}
    if 0 < y.sum() < len(y):
        p, r, _ = precision_recall_curve(y, x)
        o.update(auroc=float(roc_auc_score(y, x)), auprc=float(average_precision_score(y, x)), f1_best=float(np.max(2 * p * r / np.maximum(p + r, 1e-12))))
        c = prf(x, y, thr_cal); o.update({k: c[k] for k in ("f1", "precision", "recall", "fpr")})
        if with_events: o.update(events(c["pred"], y)); o.update(late(c["pred"], y))
        if thr_val is not None:
            v = prf(x, y, thr_val); o.update({f"val_{k}": v[k] for k in ("f1", "precision", "recall", "fpr")})
            if with_events: o.update({f"val_{k}": w for k, w in events(v["pred"], y).items()})
    return o


cw = pd.read_csv(os.path.join(A, "common_window.csv")).set_index(["dataset", "entity"])


def window_slice(ds, ent, n):
    """array index range of the common window for window-end arrays (array index 0 = time L-1)"""
    if (ds, ent) in cw.index:
        end = int(cw.loc[(ds, ent), "end"]); return slice(START - (L - 1), end - (L - 1))
    return slice(START - (L - 1), n)


# ---------- proposed detector: every score, every mode ----------
rows = []
for camp in ["DISP2_SMD", "DISP2_MSL", "DISP2_SMAP", "DISP2_shift", "DISP2_GAS", "DISP2_GAS_NH3", "DISP2_SWaT51"]:
    d = os.path.join(R, "results_rev", camp)
    if not os.path.isdir(d): print("missing", camp); continue
    ds = camp.split("_", 1)[1]
    for f in sorted(glob.glob(os.path.join(d, "scores", "dispP_noTTA__*.npz"))):
        tr_e, te_e, seed = os.path.basename(f)[:-4].split("__")[1:]; seed = int(seed[1:])
        z = np.load(f); Lc = 1 if ds.startswith("GAS") else L
        ms0 = json.load(open(f.replace(os.sep + "scores", "").replace(".npz", ".json")))["ms_per_window"]
        sl = slice(0, len(z["lab"])) if Lc == 1 else window_slice(ds if ds in DS else "none", te_e, len(z["lab"]))
        y = z["lab"][sl].astype(int)
        te, va, ca = scores_of(z, ""), scores_of(z, "val_"), scores_of(z, "cal_")
        for k in SINGLE + FUSED + [f"lam{lm}" for lm in LAMS]:
            thr_c, thr_v = float(np.quantile(ca[k], Q_ALARM)), float(np.quantile(va[k], Q_ALARM))
            rows.append({"campaign": camp, "dataset": ds, "entity": tr_e, "test_entity": te_e, "seed": seed, "mode": "noTTA", "score": k,
                         "n_eval": int(sl.stop - sl.start) if Lc > 1 else len(y), "n_val_windows": len(z["val_s"]), "n_cal_windows": len(z["cal_s"]),
                         "f1_allpos": float(2 * y.mean() / (1 + y.mean())), "ms_per_window": ms0,
                         **metric_block(te[k][sl], y, thr_c, thr_v, with_events=(k in ("a", "a+d")))})
        for mode in ("gate_s", "gate_sd", "gate_d"):
            fm = f.replace("dispP_noTTA__", f"dispP_{mode}__"); j = json.load(open(fm.replace(os.sep + "scores", "").replace(".npz", ".json")))
            zm = np.load(fm); tau0 = float(np.quantile(z["val_s"], Q_ALARM)); dthr = float(np.quantile(z["val_d"], Q_NORM))
            x = zm["a"] / tau0 + LAM * zm["d"] / dthr
            rows.append({"campaign": camp, "dataset": ds, "entity": tr_e, "test_entity": te_e, "seed": seed, "mode": mode, "score": "a+d",
                         "n_eval": len(y), "f1_allpos": float(2 * y.mean() / (1 + y.mean())),
                         **metric_block(x[sl], y, float(np.quantile(ca["a+d"], Q_ALARM)), float(np.quantile(va["a+d"], Q_ALARM)), with_events=True),
                         **{k: j[k] for k in ("n_selected", "n_updates", "anomaly_leak_rate", "update_precision", "normal_kept_rate", "sel_fpr_last3", "ms_per_window")}})
    print(camp, "done", flush=True)
P = pd.DataFrame(rows); P.to_csv(os.path.join(A, "per_run_proposed.csv"), index=False)
print("proposed runs:", len(P))


# ---------- aggregation helpers ----------
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def ent(df, keys, cols):
    return df.groupby(keys)[cols].mean().reset_index()


def paired(a, b, on=("dataset", "entity")):
    """a, b: Series indexed by entity key -> mean difference, wins, n, two-sided Wilcoxon p (unrounded)"""
    j = pd.concat([a.rename("x"), b.rename("y")], axis=1).dropna(); dlt = j.x - j.y
    p = wilcoxon(dlt).pvalue if (dlt != 0).any() else 1.0
    return {"delta": float(dlt.mean()), "wins": int((dlt > 0).sum()), "losses": int((dlt < 0).sum()), "n": int(len(dlt)), "p": float(p)}


def tci(x):
    from scipy.stats import t as tdist
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    return float(x.mean()), float(tdist.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))


K = ["dataset", "entity"]
bench = P[P.dataset.isin(DS)]
pe = ent(bench, K + ["mode", "score"], ["auroc", "auprc", "f1", "val_f1", "precision", "recall", "fpr", "val_precision", "val_recall", "val_fpr",
                                        "f1_best", "f1_allpos", "event_recall", "val_event_recall", "delay_median", "n_events", "late_fpr", "late_recall",
                                        "anomaly_leak_rate", "update_precision", "normal_kept_rate", "sel_fpr_last3", "n_selected", "ms_per_window"])
pe.to_csv(os.path.join(A, "per_entity_proposed.csv"), index=False)
ser = lambda mode, score, col: pe[(pe["mode"] == mode) & (pe.score == score)].set_index(K)[col]

B = pd.read_csv(os.path.join(A, "baselines_common.csv")); be = ent(B, K + ["method"], ["auroc", "auprc", "f1", "f1_best", "precision", "recall", "fpr"])
M = pd.read_csv(os.path.join(A, "mvd_controls_common.csv"))
mcols = [c for c in M.columns if c not in ("dataset", "entity", "seed")]; me = ent(M, K, mcols)

# ---------- Table 3: main comparison ----------
t3 = []
for m in BASE_NAMES:
    x = be[be.method == m]
    for ds in DS:
        y = x[x.dataset == ds]; t3.append({"method": BASE_NAMES[m], "dataset": ds, "auroc": y.auroc.mean(), "auprc": y.auprc.mean(), "f1": y.f1.mean(), "f1_best": y.f1_best.mean()})
for ds in DS:
    y = me[me.dataset == ds]; t3.append({"method": "MVD fused (8 views)", "dataset": ds, "auroc": y.fused_u_auroc.mean(), "auprc": y.fused_u_auprc.mean(), "f1": y.fused_u_f1.mean()})
for lab_, mode, score in [("Reconstruction error a (lambda=0)", "noTTA", "a"), ("Dispersion d alone", "noTTA", "d"), ("Fused f (proposed)", "noTTA", "a+d"), ("Fused f + gated adaptation", "gate_d", "a+d")]:
    for ds in DS:
        y = pe[(pe["mode"] == mode) & (pe.score == score) & (pe.dataset == ds)]
        t3.append({"method": lab_, "dataset": ds, "auroc": y.auroc.mean(), "auprc": y.auprc.mean(), "f1": y.f1.mean(), "f1_best": y.f1_best.mean(),
                   "precision": y.precision.mean(), "recall": y.recall.mean(), "fpr": y.fpr.mean()})
for ds in DS:
    y = pe[(pe["mode"] == "noTTA") & (pe.score == "a") & (pe.dataset == ds)]; t3.append({"method": "All points flagged", "dataset": ds, "f1": y.f1_allpos.mean()})
pd.DataFrame(t3).to_csv(os.path.join(A, "T3_main.csv"), index=False)

# ---------- Table 4: pooled fused score vs each baseline (Holm within each metric) ----------
t4 = []
for col in ("f1", "auroc", "auprc"):
    rr = []
    for m in BASE_NAMES:
        rr.append({"metric": col, "baseline": BASE_NAMES[m], **paired(ser("noTTA", "a+d", col), be[be.method == m].set_index(K)[col])})
    adj = holm([r["p"] for r in rr])
    for r, h in zip(rr, adj): r["p_holm"] = float(h); t4.append(r)
pd.DataFrame(t4).to_csv(os.path.join(A, "T4_pooled_vs_baselines.csv"), index=False)

# ---------- residual-summary comparison (same network, same rules) ----------
ts, tp_ = [], []
for sc in SINGLE + FUSED:
    for ds in DS:
        y = pe[(pe["mode"] == "noTTA") & (pe.score == sc) & (pe.dataset == ds)]
        ts.append({"score": sc, "dataset": ds, "auroc": y.auroc.mean(), "auprc": y.auprc.mean(), "f1": y.f1.mean(), "val_f1": y.val_f1.mean()})
for col in ("auroc", "auprc", "f1", "val_f1"):
    rr = [{"metric": col, "score": sc, **paired(ser("noTTA", "a+d", col), ser("noTTA", sc, col))} for sc in SINGLE + FUSED if sc != "a+d"]
    for r, h in zip(rr, holm([r["p"] for r in rr])): r["p_holm"] = float(h); tp_.append(r)
pd.DataFrame(ts).to_csv(os.path.join(A, "T_summaries_by_dataset.csv"), index=False)
pd.DataFrame(tp_).to_csv(os.path.join(A, "T_summaries_pooled_vs_fused.csv"), index=False)

# ---------- calibration slice: D_cal vs D_val ----------
tc = []
for sc in ("a", "d", "a+d"):
    for ds in DS:
        y = pe[(pe["mode"] == "noTTA") & (pe.score == sc) & (pe.dataset == ds)]
        tc.append({"score": sc, "dataset": ds, **{c: y[c].mean() for c in ("f1", "precision", "recall", "fpr", "event_recall", "val_f1", "val_precision", "val_recall", "val_fpr", "val_event_recall")}})
nw = bench[(bench["mode"] == "noTTA") & (bench.score == "a")].groupby("dataset")[["n_val_windows", "n_cal_windows"]].agg(["min", "median"])
pd.DataFrame(tc).to_csv(os.path.join(A, "T_calibration.csv"), index=False); nw.to_csv(os.path.join(A, "T_calibration_windows.csv"))

# ---------- adaptation: four update rules ----------
ta, tpa = [], []
pa = P[(P.score == "a+d")].copy(); pa["setting"] = np.where(pa.campaign == "DISP2_shift", "shift", pa.dataset)
pae = pa.groupby(["setting", "entity", "test_entity", "mode"])[["auroc", "f1", "anomaly_leak_rate", "update_precision", "normal_kept_rate", "late_fpr", "late_recall",
                                                                 "delay_median", "sel_fpr_last3", "n_selected"]].mean().reset_index()
zero_upd = pa[pa["mode"] != "noTTA"].groupby(["setting", "mode"]).apply(lambda g: int((g.n_selected == 0).sum()), include_groups=False)
for st in ["SMD", "MSL", "SMAP", "shift"]:
    for mode in ("noTTA", "gate_s", "gate_sd", "gate_d"):
        y = pae[(pae.setting == st) & (pae["mode"] == mode)]
        ta.append({"setting": st, "mode": mode, **{c: y[c].mean() for c in ("auroc", "f1", "anomaly_leak_rate", "update_precision", "normal_kept_rate", "late_fpr", "late_recall", "delay_median", "sel_fpr_last3")},
                   "runs_without_updates": int(zero_upd.get((st, mode), 0)) if mode != "noTTA" else None})
pd.DataFrame(ta).to_csv(os.path.join(A, "T_adaptation.csv"), index=False)
KA = ["setting", "entity", "test_entity"]
sa = lambda mode, col, sts: pae[(pae["mode"] == mode) & pae.setting.isin(sts)].set_index(KA)[col]
for sts, nm in [(DS, "benchmarks"), (["shift"], "shift")]:
    for a_, b_, col in [("gate_sd", "gate_s", "anomaly_leak_rate"), ("gate_d", "gate_sd", "anomaly_leak_rate"), ("gate_d", "gate_s", "anomaly_leak_rate"),
                        ("gate_sd", "gate_s", "update_precision"), ("gate_d", "gate_s", "update_precision"), ("gate_sd", "gate_s", "normal_kept_rate"),
                        ("gate_d", "noTTA", "auroc"), ("gate_d", "noTTA", "f1"), ("gate_s", "noTTA", "auroc"), ("gate_d", "gate_s", "auroc"),
                        ("gate_d", "noTTA", "late_fpr"), ("gate_d", "noTTA", "late_recall"), ("gate_d", "gate_s", "sel_fpr_last3")]:
        tpa.append({"set": nm, "a": a_, "b": b_, "metric": col, **paired(sa(a_, col, sts), sa(b_, col, sts), on=KA)})
pd.DataFrame(tpa).to_csv(os.path.join(A, "T_adaptation_tests.csv"), index=False)

# ---------- ablations (Table 5) ----------
mi = me.set_index(K); t5 = []
t5.append({"comparison": "d vs u (masked network)", "metric": "auroc", **paired(mi.d_auroc, mi.u_disp_auroc)})
t5.append({"comparison": "fused-d vs fused-u (masked)", "metric": "auroc", **paired(mi.fused_d_auroc, mi.fused_u_auroc)})
t5.append({"comparison": "fused-d vs fused-u (masked)", "metric": "f1", **paired(mi.fused_d_f1, mi.fused_u_f1)})
t5.append({"comparison": "u_fix vs u (masked)", "metric": "auroc", **paired(mi.u_fix_auroc, mi.u_auroc)})
for col in ("auroc", "f1"):
    t5.append({"comparison": "fused vs a (plain)", "metric": col, **paired(ser("noTTA", "a+d", col), ser("noTTA", "a", col))})
    t5.append({"comparison": "d alone vs fused (plain)", "metric": col, **paired(ser("noTTA", "d", col), ser("noTTA", "a+d", col))})
    t5.append({"comparison": "plain vs masked training (fused)", "metric": col, **paired(ser("noTTA", "a+d", col), mi[f"fused_d_{col}"])})
pd.DataFrame(t5).to_csv(os.path.join(A, "T5_ablations.csv"), index=False)

# ---------- lambda sweep, MVD correlations, Fig. 3 data ----------
tl = []
for sc in ["a"] + [f"lam{lm}" for lm in LAMS] + ["d"]:
    for ds in DS:
        y = pe[(pe["mode"] == "noTTA") & (pe.score == sc) & (pe.dataset == ds)]; tl.append({"score": sc, "dataset": ds, "auroc": y.auroc.mean(), "f1": y.f1.mean()})
pd.DataFrame(tl).to_csv(os.path.join(A, "T_lambda.csv"), index=False)
me.groupby("dataset")[["rho_u_ufix", "rho_u_d", "rho_u_usame"]].agg(["median", "min", "max"]).to_csv(os.path.join(A, "T_mvd_rho.csv"))
f3 = []
for sig, col in [("d", "d_auroc"), ("u_fix", "u_fix_auroc"), ("u", "u_auroc"), ("m_mask", "m_mask_auroc"), ("a", "a_auroc"), ("u_same", "u_same_auroc"), ("v_pred", "v_pred_auroc")]:
    for ds in DS:
        m_, h = tci(me[me.dataset == ds][col]); f3.append({"signal": sig, "dataset": ds, "mean": m_, "ci95": h, "n": int((me.dataset == ds).sum())})
pd.DataFrame(f3).to_csv(os.path.join(A, "F3_signals.csv"), index=False)

# ---------- gas and SWaT ----------
tg = []
for camp in ["DISP2_GAS", "DISP2_GAS_NH3", "DISP2_SWaT51"]:
    y = P[P.campaign == camp]
    for (mode, sc), g in y.groupby(["mode", "score"]):
        if sc in SINGLE + FUSED:
            tg.append({"campaign": camp, "mode": mode, "score": sc, "n": len(g), **{c: g[c].mean() for c in ("auroc", "auprc", "f1", "fpr", "event_recall", "anomaly_leak_rate", "f1_allpos")},
                       "auroc_sd": g.auroc.std(), "f1_sd": g.f1.std(), "auroc_below_half": int((g.auroc < 0.5).sum()),
                       "n_selected": g.n_selected.mean() if "n_selected" in g else np.nan})
for sp in ("GAS", "GAS_NH3"):
    for f in glob.glob(os.path.join(R, "results_gpu", "baselines", sp, "*.json")):
        j = json.load(open(f)); tg.append({"campaign": "baseline_" + sp, "mode": j["tag"], "score": j["tag"], "seed": j["seed"], "auroc": j["auroc"], "auprc": j["auprc"], "f1": j["f1_unsup_tau"]})
G = pd.DataFrame(tg); G.to_csv(os.path.join(A, "T_gas_swat_raw.csv"), index=False)
z = sorted(glob.glob(os.path.join(R, "results_rev", "DISP2_SWaT51", "scores", "dispP_noTTA__*s0.npz")))
if z:
    z = np.load(z[0]); y = z["lab"][1:].astype(int); a_, d_ = z["a"][1:], z["d"][1:]
    e = np.flatnonzero(np.diff(np.r_[0, y, 0])); seg = list(zip(e[::2], e[1::2])); k = int(np.argmax([b - s for s, b in seg])); s0, s1 = seg[k]
    atk = np.zeros(len(y), bool); atk[s0:s1] = True; nrm = y == 0; oth = (y == 1) & ~atk
    def au(v, m): return float(roc_auc_score(np.r_[np.ones(m.sum()), np.zeros(nrm.sum())], np.r_[v[m], v[nrm]]))
    pd.DataFrame([{"segments": len(seg), "longest": s1 - s0, "share": (s1 - s0) / y.sum(),
                   "med_a_normal": float(np.median(a_[nrm])), "med_a_longest": float(np.median(a_[atk])), "med_d_normal": float(np.median(d_[nrm])), "med_d_longest": float(np.median(d_[atk])),
                   "auroc_a_longest": au(a_, atk), "auroc_d_longest": au(d_, atk), "auroc_a_others": au(a_, oth), "auroc_d_others": au(d_, oth)}]).to_csv(os.path.join(A, "T_swat_attack28.csv"), index=False)
print("tables written to", A)
