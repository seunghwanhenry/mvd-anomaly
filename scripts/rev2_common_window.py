"""Second review, step 1: every saved score re-evaluated on one common evaluation window per entity.

The window starts at t = 100 (the first point at which every method, MTAD-GAT included, has a score computed from
past observations only) and ends at the shortest scored length among the methods. Thresholds are unchanged:
each baseline keeps its training-derived threshold (tau0 in its JSON); the MVD fused scores of the masked-trained
network use the window-end values of their calibration slices.
Writes results_rev/rev2_analysis/{common_window,baselines_common,mvd_controls_common}.csv
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

R = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(R, "results_rev", "rev2_analysis"); os.makedirs(OUT, exist_ok=True)
L, START = 100, 100
METHODS = ["LSTM_AD", "OmniAnomaly", "USAD", "THOC", "TranAD", "MTAD_GAT", "M2N2_offline", "M2N2"]
OFFSET = {"MTAD_GAT": 100}                 # MTAD-GAT scores points window_size: ; every other method scores all points


def labels(ds, ent):
    if ds == "SMD":
        return np.loadtxt(os.path.join(R, "data", "SMD", f"test_label_{ent}.txt"), delimiter=",").astype(int).ravel()
    return np.load(os.path.join(R, "data", ds, f"{ent}_test_label.npy")).astype(int).ravel()


def metrics(score, lab, tau=None):
    out = {"n_eval": int(len(lab)), "n_pos": int(lab.sum())}
    if not (0 < lab.sum() < len(lab)): return out
    p, r, _ = precision_recall_curve(lab, score)
    out.update(auroc=float(roc_auc_score(lab, score)), auprc=float(average_precision_score(lab, score)),
               f1_best=float(np.max(2 * p * r / np.maximum(p + r, 1e-12))))
    if tau is not None:
        pred = score > tau; tp = int((pred & (lab == 1)).sum()); fp = int((pred & (lab == 0)).sum()); fn = int((~pred & (lab == 1)).sum())
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        out.update(f1=2 * pr * rc / max(1e-12, pr + rc), precision=pr, recall=rc, fpr=fp / max(1, int((lab == 0).sum())))
    return out


win, base_rows, mvd_rows = [], [], []
for ds in ["SMD", "MSL", "SMAP"]:
    bdir = os.path.join(R, "results_gpu", "baselines", ds)
    ents = sorted({os.path.basename(f).split("__")[1] for f in glob.glob(os.path.join(R, "results_rev", f"DISP_{ds}", "scores", "dispM_noTTA__*.npz"))})
    for ent in ents:
        lab = labels(ds, ent); T = len(lab); end = T
        sc = {}
        for m in METHODS:
            for f in glob.glob(os.path.join(bdir, f"{m}__{ent}__s*_scores.npy")):
                seed = int(f.rsplit("__s", 1)[1].split("_")[0]); s = np.load(f).astype(float)
                sc[(m, seed)] = s; end = min(end, OFFSET.get(m, 0) + len(s))
        win.append({"dataset": ds, "entity": ent, "T": T, "start": START, "end": end, "n_eval": end - START})
        y = lab[START:end]
        for (m, seed), s in sc.items():
            j = json.load(open(os.path.join(bdir, f"{m}__{ent}__{ent}__s{seed}.json")))
            o = OFFSET.get(m, 0); x = s[START - o:end - o]
            base_rows.append({"dataset": ds, "entity": ent, "method": m, "seed": seed, "tau0": j["tau0"], **metrics(x, y, j["tau0"]),
                              "orig_auroc": j.get("auroc"), "orig_f1": j.get("f1_unsup_tau")})
        for seed in range(10):
            fm = os.path.join(R, "results_rev", ds, "scores", f"gate_noTTA__{ent}__{ent}__s{seed}.npz")
            fd = os.path.join(R, "results_rev", f"DISP_{ds}", "scores", f"dispM_noTTA__{ent}__{ent}__s{seed}.npz")
            if not (os.path.exists(fm) and os.path.exists(fd)): continue
            zm, zd = np.load(fm), np.load(fd); sl = slice(START, end)
            tau0 = float(np.quantile(zd["val_s_val"], 0.99)); d_thr = float(np.quantile(zd["val_d_val"], 0.95)); u_thr = float(np.quantile(zd["val_u_val"], 0.95))
            fd_ = zd["a"] / tau0 + 2 * zd["d"] / d_thr; fu_ = zd["a"] / tau0 + 2 * zd["u"] / u_thr
            ins = lambda k: zd[f"ins_{k}_val_pt"][L - 1:]                       # window ends of D_cal
            thr_fd = float(np.quantile(ins("a") / tau0 + 2 * ins("d") / d_thr, 0.99)); thr_fu = float(np.quantile(ins("a") / tau0 + 2 * ins("u") / u_thr, 0.99))
            row = {"dataset": ds, "entity": ent, "seed": seed}
            for k in ("a", "u", "m_mask", "u_fix", "u_same", "v_pred"): row[f"{k}_auroc"] = metrics(zm[k][sl], y).get("auroc")
            row["d_auroc"] = metrics(zd["d"][sl], y).get("auroc"); row["u_disp_auroc"] = metrics(zd["u"][sl], y).get("auroc")
            mf, mu = metrics(fd_[sl], y, thr_fd), metrics(fu_[sl], y, thr_fu)
            row.update({f"fused_d_{k}": mf.get(k) for k in ("auroc", "auprc", "f1")}); row.update({f"fused_u_{k}": mu.get(k) for k in ("auroc", "auprc", "f1")})
            row["rho_u_ufix"] = float(spearmanr(zm["u"][sl], zm["u_fix"][sl]).statistic)
            row["rho_u_d"] = float(spearmanr(zd["u"][sl], zd["d"][sl]).statistic)
            row["rho_u_usame"] = float(spearmanr(zm["u"][sl], zm["u_same"][sl]).statistic)
            mvd_rows.append(row)
    print(ds, "done", flush=True)

pd.DataFrame(win).to_csv(os.path.join(OUT, "common_window.csv"), index=False)
pd.DataFrame(base_rows).to_csv(os.path.join(OUT, "baselines_common.csv"), index=False)
pd.DataFrame(mvd_rows).to_csv(os.path.join(OUT, "mvd_controls_common.csv"), index=False)
print("written to", OUT)
