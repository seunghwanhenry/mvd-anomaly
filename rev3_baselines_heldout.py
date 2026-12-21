"""R2 review: baselines retrained on D_fit only, thresholds from the held-out D_val and from D_cal, under the proposed split.

    python rev3_baselines_heldout.py --group tranad --methods USAD,OmniAnomaly --datasets MSL,SMAP,SMD --seeds 0-2 [--workers 1]
    python rev3_baselines_heldout.py --group m2n2 --datasets MSL,SMAP,SMD --seeds 0-2
    python rev3_baselines_heldout.py --pilot          # one MSL and one SMAP channel, seed 0, every method; prints seconds per job

Split (identical to the proposed detector, mvd_revision.py): n_val = max(int(0.1 n), L + 20) last training points form D_val and
are never used for fitting; the model is fitted on D_fit. D_cal = the last max(int(0.1 |D_fit|), L + 20) points of D_fit.
Common calibration points: in each slice only points at least L = 100 steps after the slice start are used, so every method
(window length 5-100) scores them from data inside the slice. Thresholds: 99th percentile of the method's own scores there.
Test metrics on the common evaluation window t >= 100 (0-based), as in the manuscript.
Outputs: results_rev/rev3_baselines/<DS>/<method>__<entity>__s<seed>.json and _scores.npz (test, cal and val scores).
"""
import os, sys, json, time, argparse, shutil, subprocess, traceback, glob, zipfile
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

ROOT = os.path.abspath(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results_rev", "rev3_baselines")
L, START, Q = 100, 100, 0.99
sys.path.insert(0, ROOT)


def split(tr):
    n = len(tr); n_val = max(int(0.1 * n), L + 20)
    fit, val = tr[:-n_val], tr[-n_val:]
    n_cal = max(int(0.1 * len(fit)), L + 20)
    return fit, val, n_cal


def thresholds(fit_s, val_s, n_cal):
    cal = np.asarray(fit_s, float)[len(fit_s) - n_cal + START:]; v = np.asarray(val_s, float)[START:]
    return float(np.quantile(cal, Q)), float(np.quantile(v, Q)), cal, v


def alarm(score, lab, tau):
    pred = score > tau; tp = int((pred & (lab == 1)).sum()); fp = int((pred & (lab == 0)).sum()); fn = int((~pred & (lab == 1)).sum())
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    e = np.flatnonzero(np.diff(np.r_[0, lab, 0])); segs = list(zip(e[::2], e[1::2]))
    det = [bool(pred[a:b].any()) for a, b in segs]
    return {"f1": 2 * pr * rc / max(1e-12, pr + rc), "precision": pr, "recall": rc, "fpr": fp / max(1, int((lab == 0).sum())),
            "seg_recall": float(np.mean(det)) if segs else float("nan")}


def evaluate(te_s, lb, tau_cal, tau_val):
    from sklearn.metrics import roc_auc_score, average_precision_score
    n = min(len(te_s), len(lb)); x = np.asarray(te_s[:n], float)[START:]; y = np.asarray(lb[:n], int)[START:]
    r = {"n_eval": int(len(y))}
    if 0 < y.sum() < len(y):
        r.update(auroc=float(roc_auc_score(y, x)), auprc=float(average_precision_score(y, x)))
        r.update({f"cal_{k}": v for k, v in alarm(x, y, tau_cal).items()}); r.update({f"val_{k}": v for k, v in alarm(x, y, tau_val).items()})
    return r


def save(ds, method, ent, seed, info, te_s, cal, val, lb, tau_cal, tau_val, te_s_val=None):
    """te_s_val: test scores of a run whose own behaviour depends on the threshold (M2N2 online under the D_val threshold)."""
    os.makedirs(f"{OUT}/{ds}", exist_ok=True)
    r = {"method": method, "dataset": ds, "entity": ent, "seed": seed, "tau_cal": tau_cal, "tau_val": tau_val,
         "n_cal_scores": int(len(cal)), "n_val_scores": int(len(val)), **info}
    ev_c = evaluate(te_s, lb, tau_cal, tau_val)
    if te_s_val is not None:                                   # D_val metrics from the run that used tau_val online
        ev_v = evaluate(te_s_val, lb, tau_cal, tau_val)
        ev_c.update({k: ev_v[k] for k in ev_v if k.startswith("val_")}); ev_c["auroc_val_run"] = ev_v.get("auroc"); ev_c["auprc_val_run"] = ev_v.get("auprc")
    r.update(ev_c)
    json.dump(r, open(f"{OUT}/{ds}/{method}__{ent}__s{seed}.json", "w"))
    np.savez_compressed(f"{OUT}/{ds}/{method}__{ent}__s{seed}_scores.npz", test=np.asarray(te_s, np.float32), cal=np.asarray(cal, np.float32),
                        val=np.asarray(val, np.float32), **({"test_valrun": np.asarray(te_s_val, np.float32)} if te_s_val is not None else {}))
    return r


def done(ds, method, ent, seed): return os.path.exists(f"{OUT}/{ds}/{method}__{ent}__s{seed}.json")


# ---------------------------------------------------------------- TranAD code base (USAD, OmniAnomaly, LSTM-AD, TranAD), CPU
def run_tranad_ho(ds, ent, method, seed, epochs=5):
    import torch
    import baseline_worker as BW
    tm = BW.tranad_harness(); torch.manual_seed(seed); np.random.seed(seed)
    tr, te, lb = BW.load_entity(ds, ent); fit, val, n_cal = split(tr)
    mn, mx = fit.min(0), fit.max(0); d = np.where(mx - mn == 0, 1.0, mx - mn)
    nz = lambda a: ((a - mn) / d).astype(np.float32)
    fit_n, val_n, te_n = nz(fit), nz(val), nz(te); dims = fit.shape[1]
    cwd = os.getcwd(); os.chdir(f"{BW.REPOS}/TranAD")
    try:
        model, optimizer, scheduler, _, _ = tm.load_model(method, dims)
    finally:
        os.chdir(cwd)
    dt = torch.float64 if next(model.parameters()).dtype == torch.float64 else torch.float32
    tm.args.model = method
    def prep(a):
        D = torch.tensor(a, dtype=dt)
        if model.name in ["Attention", "DAGMM", "USAD", "MSCRED", "CAE_M", "GDN", "MTAD_GAT", "MAD_GAN"] or "TranAD" in model.name:
            return tm.convert_to_windows(D, model), D
        return D, D
    fitD, fitO = prep(fit_n)
    t0 = time.time()
    for e in range(epochs):
        tm.backprop(e, model, fitD, fitO, optimizer, scheduler, training=True)
    t_train = time.time() - t0
    def score(a):
        D, O = prep(a); loss, _ = tm.backprop(0, model, D, O, optimizer, scheduler, training=False)
        return np.asarray(loss).reshape(len(a), -1).mean(1)
    fit_s, val_s, te_s = score(fit_n), score(val_n), score(te_n)
    tau_cal, tau_val, cal, v = thresholds(fit_s, val_s, n_cal)
    return save(ds, method, ent, seed, {"n_fit": int(len(fit)), "n_val": int(len(val)), "n_cal": int(n_cal), "epochs": epochs, "train_time_s": t_train},
                te_s, cal, v, lb, tau_cal, tau_val)


# ---------------------------------------------------------------- M2N2 (official code, GPU): fitted on D_fit in a copy of the repo
M2 = os.path.join(ROOT, "repos", "M2N2"); M2H = os.path.join(ROOT, "repos", "M2N2_heldout")


def m2n2_prepare(ds, ents):
    if not os.path.isdir(M2H):
        shutil.copytree(M2, M2H, ignore=shutil.ignore_patterns("data", "checkpoints", "logs", "outputs", "plots", "results", "figures", "notebooks", "__pycache__"))
        os.makedirs(f"{M2H}/data", exist_ok=True)
        if os.path.isdir(f"{M2}/data"):
            for f in glob.glob(f"{M2}/data/*.py"): shutil.copy(f, f"{M2H}/data/")
        open(f"{M2H}/utils/secret.py", "w").write('WANDB_API_KEY = "0" * 40\nWANDB_PROJECT_NAME = "m2n2_local"\nWANDB_ENTITY = "local"\n')
    import baseline_worker as BW
    if ds == "SMD":
        for sub in ("train", "test", "test_label"): os.makedirs(f"{M2H}/data/SMD/{sub}", exist_ok=True)
        for m in ents:
            tr, te, lb = BW.load_entity("SMD", m); fit, _, _ = split(tr)
            lines = open(f"{ROOT}/data/SMD/train_{m}.txt").read().splitlines()[:len(fit)]       # exact rows of D_fit
            open(f"{M2H}/data/SMD/train/{m}.txt", "w").write("\n".join(lines) + "\n")
            shutil.copy(f"{ROOT}/data/SMD/test_{m}.txt", f"{M2H}/data/SMD/test/{m}.txt"); shutil.copy(f"{ROOT}/data/SMD/test_label_{m}.txt", f"{M2H}/data/SMD/test_label/{m}.txt")
    else:
        for sub in ("train", "test"): os.makedirs(f"{M2H}/data/{ds}/{sub}", exist_ok=True)
        for cid in ents:
            tr = np.load(f"{ROOT}/data/{ds}/{cid}_train.npy"); fit, _, _ = split(tr)
            np.save(f"{M2H}/data/{ds}/train/{cid}.npy", fit.astype(np.float32)); shutil.copy(f"{ROOT}/data/{ds}/{cid}_test.npy", f"{M2H}/data/{ds}/test/{cid}.npy")
        with zipfile.ZipFile(f"{ROOT}/SML__MSL.zip") as z: open(f"{M2H}/data/{ds}/labeled_anomalies.csv", "wb").write(z.read("labeled_anomalies.csv"))


def align(s, T, W=5):
    """M2N2 scores non-overlapping windows of W points and repeats the last W observations for a remainder r = T mod W
    (data/load_data.py, TSADStandardDataset). Map its (d + 1) W scores back to the T time points."""
    s = np.asarray(s, float).reshape(-1); d = (T - W) // W + 1; r = T - d * W
    return s[:T] if r == 0 else np.r_[s[:d * W], s[-r:]]


def run_m2n2_ho(ds, ent, seed):
    import baseline_worker as BW
    ov = [f"SEED={seed}", f"dataset={ds}", f"+dataset_id={ent}", "window_size=5", "stride=5", "eval_stride=5", "batch_size=8", "log_freq=1",
          "normalization=Detrend", "model=MLP", "model.latent_dim=16"]
    t0 = time.time()
    subprocess.run([sys.executable, "train.py"] + ov, cwd=M2H, check=True, env={**os.environ, "WANDB_MODE": "disabled"},
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t_train = time.time() - t0
    cwd = os.getcwd(); os.chdir(M2H); sys.path.insert(0, M2H)
    try:
        import torch
        from torch.utils.data import DataLoader
        from hydra import initialize_config_dir, compose
        from hydra.core.global_hydra import GlobalHydra
        from utils.argpass import prepare_arguments; from utils.logger import make_logger; from utils.tools import SEED_everything
        from data.load_data import DataFactory, TSADStandardDataset
        from Exp import MLP_Tester
        import wandb; wandb.init(mode="disabled")
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=f"{M2H}/cfgs", version_base=None):
            cfg = compose(config_name="test_defaults", overrides=ov)
        args = prepare_arguments(cfg); logger = make_logger(os.path.join(args.log_path, f"{args.exp_id}_heldout.log"))
        SEED_everything(args.SEED)
        train_dataset, train_loader, test_dataset, test_loader = DataFactory(args, logger)()
        args.num_channels = train_dataset.X.shape[1]
        tr, te, lb = BW.load_entity(ds, ent); fit, val, n_cal = split(tr)
        mk = lambda a: DataLoader(TSADStandardDataset(a.astype(np.float32), np.zeros(len(a), int), flag="test", transform=train_dataset.transform,
                                                      window_size=5, stride=5), batch_size=1, shuffle=False)
        tester = MLP_Tester(args=args, logger=logger, train_loader=train_loader, test_loader=test_loader, load=False)
        tester.load_trained_model()
        fit_s = align(tester.calculate_anomaly_scores(mk(fit)), len(fit))
        val_s = align(tester.calculate_anomaly_scores(mk(val)), len(val))
        te_off = align(tester.calculate_anomaly_scores(test_loader), len(te))
        tau_cal, tau_val, cal, v = thresholds(fit_s, val_s, n_cal)
        on = lambda thr: align((lambda o: o[0] if isinstance(o, (tuple, list)) else o)(tester.online(test_loader, thr, normalization="Detrend")), len(te))
        te_on_cal, te_on_val = on(tau_cal), on(tau_val)
    finally:
        os.chdir(cwd)
        for k in [k for k in sys.modules if k.split(".")[0] in ("utils", "data", "Exp", "models")]: del sys.modules[k]
        sys.path.remove(M2H)
    info = {"n_fit": int(len(fit)), "n_val": int(len(val)), "n_cal": int(n_cal), "train_time_s": t_train}
    save(ds, "M2N2_offline", ent, seed, info, te_off, cal, v, lb, tau_cal, tau_val)
    return save(ds, "M2N2", ent, seed, info, te_on_cal, cal, v, lb, tau_cal, tau_val, te_s_val=te_on_val)


# ---------------------------------------------------------------- jobs
def entities(ds):
    import baseline_worker as BW
    return BW.ENTITIES[ds]


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part: a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else: out.append(int(part))
    return out


def run_group(group, methods, datasets, seeds, worker=(0, 1)):
    jobs = [(seed, ds, ent, m) for seed in seeds for ds in datasets for ent in entities(ds) for m in methods]
    jobs = jobs[worker[0]::worker[1]]
    prepared = set()
    for seed, ds, ent, m in jobs:
        key = "M2N2" if group == "m2n2" else m
        if done(ds, key, ent, seed): continue
        t0 = time.time()
        try:
            if group == "m2n2":
                if ds not in prepared: m2n2_prepare(ds, entities(ds)); prepared.add(ds)
                r = run_m2n2_ho(ds, ent, seed)
            else:
                r = run_tranad_ho(ds, ent, m, seed)
            print(f"{time.strftime('%H:%M:%S')} {ds} {ent:12s} {key:12s} s{seed} AUROC={r.get('auroc', float('nan')):.3f} "
                  f"F1cal={r.get('cal_f1', float('nan')):.3f} F1val={r.get('val_f1', float('nan')):.3f} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"FAILED {ds} {ent} {key} s{seed}: {e!r}", flush=True); traceback.print_exc()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="tranad", choices=("tranad", "m2n2"))
    ap.add_argument("--methods", default="USAD,OmniAnomaly"); ap.add_argument("--datasets", default="MSL,SMAP,SMD")
    ap.add_argument("--seeds", default="0-2"); ap.add_argument("--worker", type=int, nargs=2, default=(0, 1))
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        import baseline_worker as BW
        pick = {"MSL": "T-9", "SMAP": BW.ENTITIES["SMAP"][0]}
        for ds, ent in pick.items():
            for m in ("USAD", "OmniAnomaly"):
                t0 = time.time(); r = run_tranad_ho(ds, ent, m, 0); print(f"PILOT {ds} {ent} {m}: {time.time() - t0:.0f}s AUROC={r.get('auroc'):.3f} n_val_scores={r['n_val_scores']}", flush=True)
            m2n2_prepare(ds, [ent]); t0 = time.time(); r = run_m2n2_ho(ds, ent, 0)
            print(f"PILOT {ds} {ent} M2N2: {time.time() - t0:.0f}s AUROC={r.get('auroc'):.3f} n_val_scores={r['n_val_scores']}", flush=True)
    else:
        run_group(a.group, a.methods.split(","), a.datasets.split(","), parse_seeds(a.seeds), tuple(a.worker))
