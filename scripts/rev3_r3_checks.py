"""Third review: alarm crossings on SMAP A-7, the two M2N2 online runs, and the smallest tau0 of every campaign.

    python rev3_r3_checks.py <MTTA root>
Inputs : results_rev/DISP2_SMAP/scores/dispP_noTTA__A-7__A-7__s*.npz, results_rev/rev2_analysis/common_window.csv,
         results_rev/rev3_baselines/<DS>/M2N2__*.json, results_rev/DISP*/scores/*.npz
Outputs: results_rev/rev3_analysis/A7_crossings.csv          per seed and threshold rule: points of the labeled anomaly above the
                                                              alarm threshold, first and last such point, false alarms
         results_rev/rev3_analysis/M2N2_online_two_runs.csv  AUROC and AP of M2N2 online with the D_cal threshold and with the D_val threshold
         results_rev/rev3_analysis/tau0_min.csv              smallest tau0 per campaign and the number of runs scanned
Rules  : fused score a/tau0 + 2 d/d_thr with tau0 = Q0.99(s on D_val) and d_thr = Q0.95(d on D_val); alarm threshold = Q0.99 of the fused
         score over all windows of D_cal or D_val. Saved array index i is the window that ends at test point i + 99 (0-based); points from 100 on.
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "."
RR = os.path.join(R, "results_rev"); OUT = os.path.join(RR, "rev3_analysis"); os.makedirs(OUT, exist_ok=True)
cw = pd.read_csv(os.path.join(RR, "rev2_analysis", "common_window.csv")).set_index(["dataset", "entity"])

rows = []
end = int(cw.loc[("SMAP", "A-7"), "end"])
for f in sorted(glob.glob(os.path.join(RR, "DISP2_SMAP", "scores", "dispP_noTTA__A-7__A-7__s*.npz"))):
    seed = int(re.search(r"__s(\d+)\.npz", f).group(1)); z = np.load(f)
    tau0 = float(np.quantile(z["val_s"], 0.99)); dn = max(float(np.quantile(z["val_d"], 0.95)), 1e-12)
    F = lambda p: z[p + "a"] / tau0 + 2 * z[p + "d"] / dn
    f_te = F(""); t = np.arange(len(f_te)) + 99; lab = z["lab"].astype(int)
    keep = (t >= 100) & (t < end); x, y, tt = f_te[keep], lab[keep], t[keep]
    for rule, ref in (("D_cal", F("cal_")), ("D_val", F("val_"))):
        thr = float(np.quantile(ref, 0.99)); hit = (x > thr) & (y == 1); a0 = int(tt[y == 1][0])
        ht = tt[hit]
        rows.append(dict(seed=seed, rule=rule, thr=thr, a_start=a0, a_end=int(tt[y == 1][-1]), n_anom=int(y.sum()), n_hit=int(hit.sum()),
                         n_episodes=int(np.sum(np.diff(np.r_[0, hit.astype(int)]) == 1)), first_hit=int(ht[0]) if len(ht) else -1,
                         last_hit=int(ht[-1]) if len(ht) else -1, hit_first100=int((hit & (tt < a0 + 100)).sum()),
                         hit_after100=int((hit & (tt >= a0 + 100)).sum()), fp=int(((x > thr) & (y == 0)).sum()), n_norm=int((y == 0).sum()),
                         max_in=float(x[y == 1].max()), t_max_in=int(tt[y == 1][np.argmax(x[y == 1])])))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "A7_crossings.csv"), index=False)

m = []
for ds in ("SMD", "MSL", "SMAP"):
    for f in glob.glob(os.path.join(RR, "rev3_baselines", ds, "M2N2__*.json")):
        j = json.load(open(f)); m.append({k: j.get(k) for k in ("dataset", "entity", "seed", "auroc", "auprc", "auroc_val_run", "auprc_val_run")})
m = pd.DataFrame(m); m.to_csv(os.path.join(OUT, "M2N2_online_two_runs.csv"), index=False)
print("M2N2 online: score streams differ in", int((~(np.isclose(m.auroc, m.auroc_val_run) & np.isclose(m.auprc, m.auprc_val_run))).sum()), "of", len(m))

t0 = {}
for f in glob.glob(os.path.join(RR, "DISP*", "scores", "*.npz")):
    camp = os.path.basename(os.path.dirname(os.path.dirname(f))); z = np.load(f)
    v = float(np.asarray(z["tau0"]).ravel()[0]) if "tau0" in z.files else (float(np.quantile(z["val_s"], 0.99)) if "val_s" in z.files else None)
    if v is None: continue
    c = t0.setdefault(camp, dict(campaign=camp, n_runs=0, tau0_min=np.inf, file=""))
    c["n_runs"] += 1
    if v < c["tau0_min"]: c["tau0_min"], c["file"] = v, os.path.basename(f)
tm = pd.DataFrame(sorted(t0.values(), key=lambda r: r["campaign"])); tm.to_csv(os.path.join(OUT, "tau0_min.csv"), index=False)
print(tm.to_string()); print("runs scanned:", int(tm.n_runs.sum()), "| all positive:", bool((tm.tau0_min > 0).all()))
