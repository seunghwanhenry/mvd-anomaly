"""Precision, recall and FPR of the fused MVD score at its D_cal threshold, for the main results table (Table 3).

    python rev3_mvd_alarm.py <MTTA root>
Same scores, thresholds and evaluation window as scripts/rev2_common_window.py (fused MVD: a/tau0 + 2 u/u_thr, threshold =
0.99-quantile on the D_cal window ends of the masked-trained network). Output: results_rev/rev3_analysis/mvd_fused_alarm.csv
"""
import glob, os, sys
import numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(R, "results_rev", "rev3_analysis"); os.makedirs(OUT, exist_ok=True)
L, START = 100, 100
cw = pd.read_csv(os.path.join(R, "results_rev", "rev2_analysis", "common_window.csv")).set_index(["dataset", "entity"])


def labels(ds, ent):
    if ds == "SMD":
        return np.loadtxt(os.path.join(R, "data", "SMD", f"test_label_{ent}.txt"), delimiter=",").astype(int).ravel()
    return np.load(os.path.join(R, "data", ds, f"{ent}_test_label.npy")).astype(int).ravel()


rows = []
for ds in ("SMD", "MSL", "SMAP"):
    for ent in sorted({os.path.basename(f).split("__")[1] for f in glob.glob(os.path.join(R, "results_rev", f"DISP_{ds}", "scores", "dispM_noTTA__*.npz"))}):
        lab = labels(ds, ent); end = int(cw.loc[(ds, ent), "end"]); y = lab[START:end]; sl = slice(START, end)
        for seed in range(10):
            fd = os.path.join(R, "results_rev", f"DISP_{ds}", "scores", f"dispM_noTTA__{ent}__{ent}__s{seed}.npz")
            if not os.path.exists(fd): continue
            zd = np.load(fd)
            tau0 = float(np.quantile(zd["val_s_val"], 0.99)); u_thr = float(np.quantile(zd["val_u_val"], 0.95))
            fu = zd["a"] / tau0 + 2 * zd["u"] / u_thr
            ins = lambda k: zd[f"ins_{k}_val_pt"][L - 1:]
            thr = float(np.quantile(ins("a") / tau0 + 2 * ins("u") / u_thr, 0.99))
            x = fu[sl]; pred = x > thr
            tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
            pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
            rows.append(dict(dataset=ds, entity=ent, seed=seed, precision=pr, recall=rc, f1=2 * pr * rc / max(1e-12, pr + rc),
                             fpr=fp / max(1, int((y == 0).sum()))))
d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "mvd_fused_alarm.csv"), index=False)
print(d.groupby(["dataset", "entity"]).mean(numeric_only=True).groupby("dataset")[["precision", "recall", "f1", "fpr"]].mean().round(4))
