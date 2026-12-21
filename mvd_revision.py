"""MVD revision code (Applied Intelligence resubmission).
Sections 0-7 are the original experiment code (mvd_experiments.ipynb), unchanged except two new Config fields.
The revision code follows; run campaigns with:  python mvd_revision.py --campaign SMD MSL SMAP [--worker K N]
"""
# --- 0. environment -----------------------------------------------------------------------------
# pip install torch numpy pandas scikit-learn tqdm matplotlib   # uncomment on first use
import os, io, json, time, glob, ast, math, zipfile, collections, subprocess, urllib.request, dataclasses
from dataclasses import dataclass, asdict, field
import numpy as np, pandas as pd, torch, torch.nn as nn
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda": torch.backends.cuda.matmul.allow_tf32 = True
print("device:", DEVICE, "| torch", torch.__version__, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
ROOT = "."                       # project root (data/, results_*/ will be created here)
os.makedirs(f"{ROOT}/data", exist_ok=True)

# --- 1. configuration ----------------------------------------------------------------------------
@dataclass
class Config:
    dataset: str = "smd"          # "smd" (txt files) or "npy" (<entity>_train.npy / _test.npy / _test_label.npy)
    data_root: str = "data/SMD"
    train_entity: str = "machine-1-1"
    test_entity: str = ""         # set to a different entity for cross-entity (natural shift) evaluation
    tag: str = "M-TTA"
    # model / offline training (Sec. III-B, III-C)
    L: int = 100; hidden: int = 256; latent: int = 128; p_m: float = 0.15
    epochs: int = 50; batch: int = 64; lr: float = 1e-3; train_stride: int = 1
    mask: int = 1; revin: int = 1
    # online stage (Sec. III-D)  — NOTE: Adam is required; plain SGD as written in Eq.(21) is inert
    tta: int = 1; lr_online: float = 1e-3; online_opt: str = "adam"
    # threshold / gate (v2-v3)
    val_frac: float = 0.1; tau_quantile: float = 0.99
    tau_mode: str = "adaptive"    # "fixed" | "adaptive"
    tau_buffer: str = "gated"     # "all" | "gated"   (only used when tau_mode == "adaptive")
    buf_size: int = 5000
    gate: str = "unc"             # "none" | "unc"
    views: int = 8; unc_quantile: float = 0.95
    fuse_lams: tuple = (0.5, 1.0, 2.0)
    alarm_tau: str = "fixed"       # "fixed": tau_f from calibration | "adaptive": gated running quantile of the FUSED score (same rule as tau_t)
    alarm_lam: float = 2.0
    adapt_scope: str = "last"     # "last": final decoder layer only (paper default) | "all": every parameter (strong drift)
    # preprocessing
    global_norm: int = 0          # per-channel z-score with TRAINING statistics (use 1 for SWaT / heterogeneous sensors)
    drop_head: int = 0            # rows to drop from the start of training (SWaT: 21600 = 6 h warm-up)
    segments: int = 10; seed: int = 0
    controls: int = 0             # revision R3: diagnostic control signals (MAIN variants only)
    save_scores: int = 0          # revision: save point scores (.npz) for re-thresholding without retraining
    arch: str = "fc"              # R2 review: "fc" (MTTA) or "lstm" (LSTM encoder-decoder, whole-window reconstruction)
    lstm_hidden: int = 128

# variant presets (Table VI-style ablations + v3 mechanisms)
VARIANTS = {
    "fixed":        dict(mask=1, tta=1, tau_mode="fixed",    gate="none"),                                   # manuscript method (Adam online)
    "noMask_fixed": dict(mask=0, tta=1, tau_mode="fixed",    gate="none"),                                   # Base + RevIN + TTA
    "gate_gbuf5k":  dict(mask=1, tta=1, tau_mode="adaptive", gate="unc", tau_buffer="gated", buf_size=5000), # v3 full mechanism
    "gate_noTTA":   dict(mask=1, tta=0, tau_mode="fixed",    gate="unc", tau_buffer="gated", buf_size=5000), # u-score without adaptation
    "base_noTTA":   dict(mask=0, tta=0, tau_mode="fixed",    gate="none"),                                   # Base + RevIN
    "mask_noTTA":   dict(mask=1, tta=0, tau_mode="fixed",    gate="none"),                                   # Base + Masking + RevIN
    "gate_adaptAll": dict(mask=1, tta=1, tau_mode="adaptive", gate="unc", tau_buffer="gated", buf_size=5000, alarm_tau="adaptive", adapt_scope="all", lr_online=1e-4),  # full-parameter adaptation
    "gate_adaptAlarm": dict(mask=1, tta=1, tau_mode="adaptive", gate="unc", tau_buffer="gated", buf_size=5000, alarm_tau="adaptive"),  # v3 + adaptive alarm threshold on the fused score
}

# --- 3. loaders & windowing ------------------------------------------------------------------------
def load_smd(root, machine):
    tr = np.loadtxt(f"{root}/train_{machine}.txt", delimiter=",", dtype=np.float32)
    te = np.loadtxt(f"{root}/test_{machine}.txt", delimiter=",", dtype=np.float32)
    lb = np.loadtxt(f"{root}/test_label_{machine}.txt", dtype=np.int64)
    return tr, te, lb

def load_npy(root, name):
    tr = np.load(f"{root}/{name}_train.npy").astype(np.float32)
    te = np.load(f"{root}/{name}_test.npy").astype(np.float32)
    lb = np.load(f"{root}/{name}_test_label.npy").astype(np.int64).reshape(-1)
    return tr, te, lb

def make_windows(x, L, stride):
    """x: (T, C) CPU tensor -> (N, L, C) strided VIEW (no copy)."""
    T, C = x.shape; n = (T - L) // stride + 1
    return x.as_strided(size=(n, L, C), stride=(stride * C, C, 1))

# --- 4. model (Sec. III-B/C): mask-aware RevIN, mask token, FC encoder-decoder ---------------------
class MaskAwareRevIN(nn.Module):
    def __init__(self, C, eps=1e-5):
        super().__init__(); self.eps = eps
        self.gamma = nn.Parameter(torch.ones(C)); self.beta = nn.Parameter(torch.zeros(C))
    def stats(self, x, m):                                   # Eq. (7)-(8): observed values only
        n = m.sum(1, keepdim=True)
        mu = (m * x).sum(1, keepdim=True) / (n + self.eps)
        var = (m * (x - mu) ** 2).sum(1, keepdim=True) / (n + self.eps)
        return mu, torch.sqrt(var + self.eps)
    def normalize(self, x, mu, sigma):   return self.gamma * ((x - mu) / sigma) + self.beta          # Eq. (9)
    def denormalize(self, xb, mu, sigma): return sigma * ((xb - self.beta) / self.gamma) + mu        # Eq. (12)

class MTTA(nn.Module):
    def __init__(self, L, C, hidden=256, latent=128, use_revin=True, use_mask_token=True):
        super().__init__()
        self.L, self.C, self.use_revin, self.use_mask_token = L, C, use_revin, use_mask_token
        self.revin = MaskAwareRevIN(C) if use_revin else None
        self.omega = nn.Parameter(torch.zeros(C)) if use_mask_token else None                 # mask token omega_c
        D = L * C
        self.enc1, self.enc2 = nn.Linear(D, hidden), nn.Linear(hidden, latent)
        self.dec1, self.dec2 = nn.Linear(latent, hidden), nn.Linear(hidden, D)                 # dec2 = final decoder layer (online-updated)
        self.act = nn.GELU()
    def final_layer_params(self): return list(self.dec2.parameters())
    def forward(self, x, m=None):
        B = x.shape[0]
        if m is None: m = torch.ones_like(x)
        if self.use_revin:
            mu, sigma = self.revin.stats(x, m); xb = self.revin.normalize(x, mu, sigma)
        else: xb = x
        xt = m * xb + (1 - m) * self.omega if self.use_mask_token else m * xb                # Eq. (10)
        h = self.act(self.enc1(xt.reshape(B, -1))); z = self.act(self.enc2(h)); h = self.act(self.dec1(z))
        xb_hat = self.dec2(h).reshape(B, self.L, self.C)                                       # Eq. (11)
        return self.revin.denormalize(xb_hat, mu, sigma) if self.use_revin else xb_hat

class LSTMAE(nn.Module):
    """R2 review: LSTM encoder-decoder that reconstructs the whole window. The encoder reads the RevIN-normalized window;
    its final state initializes the decoder, which receives the final hidden state at every step; a linear layer maps
    each decoder output to the C channels. Same RevIN, loss, residual summaries and calibration as the FC network."""
    def __init__(self, L, C, hidden=128, use_revin=True):
        super().__init__()
        self.L, self.C, self.use_revin, self.use_mask_token = L, C, use_revin, False
        self.revin = MaskAwareRevIN(C) if use_revin else None
        self.enc = nn.LSTM(C, hidden, 1, batch_first=True)
        self.dec = nn.LSTM(hidden, hidden, 1, batch_first=True)
        self.out = nn.Linear(hidden, C)                                                        # final layer (online-updated)
    def final_layer_params(self): return list(self.out.parameters())
    def forward(self, x, m=None):
        if m is None: m = torch.ones_like(x)
        if self.use_revin:
            mu, sigma = self.revin.stats(x, m); xb = self.revin.normalize(x, mu, sigma)
        else: xb = x
        _, (h, c) = self.enc(xb * m)
        y, _ = self.dec(h[-1].unsqueeze(1).expand(-1, self.L, -1).contiguous(), (h, c))
        xb_hat = self.out(y)
        return self.revin.denormalize(xb_hat, mu, sigma) if self.use_revin else xb_hat


def make_model(cfg, C):
    if getattr(cfg, "arch", "fc") == "lstm":
        return LSTMAE(cfg.L, C, cfg.lstm_hidden, bool(cfg.revin)).to(DEVICE)
    return MTTA(cfg.L, C, cfg.hidden, cfg.latent, bool(cfg.revin), bool(cfg.mask)).to(DEVICE)


def offline_loss(x, x_hat, m, p_m, eps=1e-8):                                                  # Eqs. (13)-(15)
    se = (x - x_hat) ** 2
    l_obs = (m * se).sum() / (m.sum() + eps); l_mask = ((1 - m) * se).sum() / ((1 - m).sum() + eps)
    return (1 - p_m) * l_obs + p_m * l_mask

def online_loss(x, x_hat, q, eps=1e-8):                                                        # Eq. (20)
    se = ((x - x_hat) ** 2).sum(dim=(1, 2)); L, C = x.shape[1], x.shape[2]
    return (q * se).sum() / (q.sum() * L * C + eps)

@torch.no_grad()
def scores(model, x):                                                                          # Eqs. (16)-(18), (22)
    e = (x - model(x, None)) ** 2
    return e.mean(2), e.mean(2).mean(1), e.mean(1)                                             # a_{i,t}, s_i, r_{i,c}

# --- 5. offline training, uncertainty, calibration (GPU-resident: no per-batch host<->device traffic) -----
def _gen(seed):
    g = torch.Generator(device=DEVICE); g.manual_seed(seed); return g

def train_offline(model, x_train, cfg, log=None):
    x_train = x_train.to(DEVICE)                                   # whole series on device; windows are strided views
    g = _gen(cfg.seed)
    W = make_windows(x_train, cfg.L, cfg.train_stride); N = W.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr); model.train()
    for ep in range(cfg.epochs):
        perm = torch.randperm(N, generator=g, device=DEVICE); tot = torch.zeros((), device=DEVICE)
        for i in range(0, N, cfg.batch):
            xb = W[perm[i:i + cfg.batch]]
            m = (torch.rand(xb.shape, generator=g, device=DEVICE) >= cfg.p_m).float() if cfg.mask else torch.ones_like(xb)
            loss = offline_loss(xb, model(xb, m), m, cfg.p_m if cfg.mask else 0.0)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.detach() * xb.shape[0]
        if log and ((ep + 1) % max(1, cfg.epochs // 5) == 0): log(f"  epoch {ep+1}/{cfg.epochs} loss {tot.item()/N:.5f}")
    model.eval(); return model

@torch.no_grad()
def mask_view_uncertainty(model, x, p_m, views, gen):
    """u_i = std over V masked views of the mean reconstruction error on MASKED cells. All on device."""
    errs = []
    for _ in range(views):
        m = (torch.rand(x.shape, generator=gen, device=x.device) >= p_m).float()
        se = (x - model(x, m)) ** 2
        errs.append(((1 - m) * se).sum(dim=(1, 2)) / ((1 - m).sum(dim=(1, 2)) + 1e-8))
    E = torch.stack(errs, 0); return E.std(0), E.mean(0)

@torch.no_grad()
def calibrate(model, x_val, cfg, views):
    """tau0 = q-quantile of window scores on the held-out TRAINING slice; u_thr = q_u-quantile of uncertainty. No test labels."""
    gen = _gen(cfg.seed + 1000); x_val = x_val.to(DEVICE)
    W = make_windows(x_val, cfg.L, 1); ss, uu = [], []
    for i in range(0, W.shape[0], 512):
        xb = W[i:i + 512]
        _, s, _ = scores(model, xb); ss.append(s)
        if views > 0: uu.append(mask_view_uncertainty(model, xb, cfg.p_m, views, gen)[0])
    s_all = torch.cat(ss); u_all = torch.cat(uu) if views else None
    u_thr = torch.quantile(u_all, cfg.unc_quantile).item() if views else float("inf")
    return torch.quantile(s_all, cfg.tau_quantile).item(), u_thr, s_all, u_all

# --- 6. online stage (Sec. III-D + v2/v3) and metrics — GPU-resident, single host sync at the end ---------
def online_test(model, x_test, y_test, cfg, tau0, s_init, u_thr, views, u_init=None):
    x_test = x_test.to(DEVICE); T, C = x_test.shape; L = cfg.L
    W = make_windows(x_test, L, 1); N = W.shape[0]
    Wlab = make_windows(torch.as_tensor(y_test, dtype=torch.float32).unsqueeze(1), L, 1).squeeze(-1)
    win_has_anom = (Wlab.max(1).values > 0).to(DEVICE)                          # EVALUATION ONLY
    gen = _gen(cfg.seed + 2000)
    params = model.final_layer_params() if cfg.adapt_scope == "last" else list(model.parameters())
    opt = (torch.optim.Adam if cfg.online_opt == "adam" else torch.optim.SGD)(params, lr=cfg.lr_online)
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    # running-quantile buffer as a device ring buffer
    K = cfg.buf_size; init = s_init[-K:].to(DEVICE)
    buf = torch.empty(K, device=DEVICE); buf[:len(init)] = init; nbuf = len(init); ptr = nbuf % K
    # fused-score buffer for the adaptive ALARM threshold (initialized from validation fused scores)
    lam = cfg.alarm_lam; use_af = (cfg.alarm_tau == "adaptive" and views > 0 and u_init is not None and np.isfinite(u_thr) and u_thr > 0)
    if use_af:
        finit = (s_init[-K:] / max(tau0, 1e-12) + lam * u_init[-K:].to(s_init.device) / u_thr).to(DEVICE)
        buf_f = torch.empty(K, device=DEVICE); buf_f[:len(finit)] = finit; nbuf_f = len(finit); ptr_f = nbuf_f % K
    point_tau_f = torch.full((T,), float("nan"), device=DEVICE)
    dev = DEVICE
    point_score = torch.zeros(T, device=dev); point_tau = torch.full((T,), tau0, device=dev); point_u = torch.zeros(T, device=dev)
    win_score = torch.zeros(N, device=dev); win_tau = torch.zeros(N, device=dev); q_all = torch.zeros(N, device=dev); u_all = torch.zeros(N, device=dev)
    n_updates = 0; t0 = time.time()
    for i in range(0, N, cfg.batch):
        xb = W[i:i + cfg.batch]; B = xb.shape[0]
        tau = tau0 if cfg.tau_mode == "fixed" else torch.quantile(buf[:nbuf], cfg.tau_quantile)
        a, s, _ = scores(model, xb)
        win_score[i:i + B] = s; win_tau[i:i + B] = tau
        idx = torch.arange(i, i + B, device=dev) + L - 1
        point_score[idx] = a[:, -1]; point_tau[idx] = tau
        if i == 0: point_score[:L - 1] = a[0, :L - 1]; point_tau[:L - 1] = tau
        q = (s <= tau).float(); u = None
        if views > 0:
            u, _ = mask_view_uncertainty(model, xb, cfg.p_m, views, gen)
            u_all[i:i + B] = u; point_u[idx] = u
            if i == 0: point_u[:L - 1] = u[0]
            if cfg.gate == "unc": q = q * (u <= u_thr).float()
            if use_af:                                                   # adaptive alarm threshold on the fused score
                tau_f_t = torch.quantile(buf_f[:nbuf_f], cfg.tau_quantile)
                point_tau_f[idx] = tau_f_t
                if i == 0: point_tau_f[:L - 1] = tau_f_t
                f_win = (s / max(tau0, 1e-12) + lam * u / u_thr)[u <= u_thr]
                n_new = f_win.numel()
                if n_new:
                    pos = (ptr_f + torch.arange(n_new, device=dev)) % K; buf_f[pos] = f_win
                    ptr_f = (ptr_f + n_new) % K; nbuf_f = min(K, nbuf_f + n_new)
        q_all[i:i + B] = q
        if cfg.tta and bool(q.sum() > 0):
            loss = online_loss(xb, model(xb, None), q); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); n_updates += 1
        if cfg.tau_mode == "adaptive":
            new = s[u <= u_thr] if (cfg.tau_buffer == "gated" and u is not None) else s
            n_new = new.numel()
            if n_new:
                pos = (ptr + torch.arange(n_new, device=dev)) % K; buf[pos] = new
                ptr = (ptr + n_new) % K; nbuf = min(K, nbuf + n_new)
    if dev.type == "cuda": torch.cuda.synchronize()
    elapsed = time.time() - t0
    for p in model.parameters(): p.requires_grad_(True)
    point_score, point_tau, point_u, point_tau_f = point_score.cpu(), point_tau.cpu(), point_u.cpu(), point_tau_f.cpu()
    win_score, win_tau, q_all, win_has_anom = win_score.cpu(), win_tau.cpu(), q_all.cpu(), win_has_anom.cpu()
    # ---- fused-score diagnostics
    fused = {}
    if views > 0 and np.isfinite(u_thr) and u_thr > 0:
        from sklearn.metrics import roc_auc_score, average_precision_score
        lab = np.asarray(y_test)
        if 0 < lab.sum() < len(lab):
            for lam in cfg.fuse_lams:
                f = (point_score / max(tau0, 1e-12) + lam * point_u / u_thr).numpy()
                fused[f"auroc_fused_{lam}"] = float(roc_auc_score(lab, f)); fused[f"auprc_fused_{lam}"] = float(average_precision_score(lab, f))
                if use_af and lam == cfg.alarm_lam and abs(lam - cfg.alarm_lam) < 1e-9:
                    ma = point_metrics(f, lab, point_tau_f.numpy()); fused["f1_unsup_tau_fused_adaptive"] = ma["f1_unsup_tau"]
                    fused["precision_unsup_tau_fused_adaptive"] = ma["precision_unsup_tau"]; fused["recall_unsup_tau_fused_adaptive"] = ma["recall_unsup_tau"]
                if u_init is not None:                                   # unsupervised tau for the FUSED score (validation-slice quantile)
                    f_val = (s_init.detach().cpu() / max(tau0, 1e-12) + lam * u_init.detach().cpu() / u_thr)
                    tau_f = torch.quantile(f_val, cfg.tau_quantile).item()
                    mf = point_metrics(f, lab, tau_f)
                    fused[f"tau_fused_{lam}"] = tau_f; fused[f"f1_unsup_tau_fused_{lam}"] = mf["f1_unsup_tau"]
                    fused[f"precision_unsup_tau_fused_{lam}"] = mf["precision_unsup_tau"]; fused[f"recall_unsup_tau_fused_{lam}"] = mf["recall_unsup_tau"]
            fused["auroc_u_only"] = float(roc_auc_score(lab, point_u.numpy())); fused["auprc_u_only"] = float(average_precision_score(lab, point_u.numpy()))
    sel = q_all.bool()
    st = {"n_windows": int(N), "n_selected": int(sel.sum()), "n_updates": n_updates,
          "n_anomalous_windows": int(win_has_anom.sum()), "n_anomalous_selected": int((sel & win_has_anom).sum()),
          "update_precision": float((sel & ~win_has_anom).sum() / max(1, sel.sum())),
          "anomaly_leak_rate": float((sel & win_has_anom).sum() / max(1, win_has_anom.sum())),
          "normal_kept_rate": float((sel & ~win_has_anom).sum() / max(1, (~win_has_anom).sum())),
          "ms_per_window": 1000.0 * elapsed / N, "segments": [], **fused}
    for k, ix in enumerate(np.array_split(np.arange(N), cfg.segments)):
        it = torch.as_tensor(ix); sk, lk, qk, tk = win_score[it], win_has_anom[it], sel[it], win_tau[it]; normal = ~lk
        st["segments"].append({"segment": k + 1, "fpr": float(((sk > tk) & normal).sum() / max(1, normal.sum())),
                               "update_precision": float((qk & normal).sum() / max(1, qk.sum())),
                               "n_anomalous_selected": int((qk & lk).sum()), "tau": float(tk.mean())})
    st["alarm_tau"] = cfg.alarm_tau
    return point_score.numpy(), point_tau.numpy(), point_u.numpy(), st, point_tau_f.numpy()

def point_metrics(score, label, tau_arr):
    """Point-wise metrics WITHOUT point adjustment. F1@tau uses the (possibly time-varying) unsupervised threshold."""
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
    if not (0 < label.sum() < len(label)): return {k: float("nan") for k in ("auroc", "auprc", "f1_unsup_tau", "f1_best")}
    pred = (score > tau_arr).astype(int)
    tp = int(((pred == 1) & (label == 1)).sum()); fp = int(((pred == 1) & (label == 0)).sum()); fn = int(((pred == 0) & (label == 1)).sum())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    p, r, _ = precision_recall_curve(label, score)
    return {"auroc": float(roc_auc_score(label, score)), "auprc": float(average_precision_score(label, score)),
            "f1_unsup_tau": 2 * prec * rec / max(1e-12, prec + rec), "precision_unsup_tau": prec, "recall_unsup_tau": rec,
            "f1_best": float(np.max(2 * p * r / np.maximum(p + r, 1e-12)))}

# --- 7. one experiment --------------------------------------------------------------------------------
def run_experiment(cfg: Config, log=print, return_scores=False):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    loader = load_smd if cfg.dataset == "smd" else load_npy
    tr, te, lb = loader(cfg.data_root, cfg.train_entity)
    if cfg.test_entity and cfg.test_entity != cfg.train_entity: _, te, lb = loader(cfg.data_root, cfg.test_entity)
    if cfg.drop_head > 0: tr = tr[cfg.drop_head:]
    if cfg.global_norm:
        mu_g, sd_g = tr.mean(0, keepdims=True), tr.std(0, keepdims=True); sd_g = np.where(sd_g < 1e-6, 1.0, sd_g)
        tr = ((tr - mu_g) / sd_g).astype(np.float32); te = ((te - mu_g) / sd_g).astype(np.float32)
    C = tr.shape[1]; n_val = max(int(len(tr) * cfg.val_frac), cfg.L + 20)
    if len(tr) - n_val >= cfg.L + 20: x_tr, x_val = torch.as_tensor(tr[:-n_val]), torch.as_tensor(tr[-n_val:])
    else: x_tr, x_val = torch.as_tensor(tr), torch.as_tensor(tr[-(cfg.L + 20):])      # very short entity
    x_te = torch.as_tensor(te)
    model = MTTA(cfg.L, C, cfg.hidden, cfg.latent, bool(cfg.revin), bool(cfg.mask)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.time(); train_offline(model, x_tr, cfg, log=None); train_time = time.time() - t0
    views = cfg.views if ((cfg.gate == "unc" or cfg.tau_buffer == "gated") and cfg.mask) else 0
    tau0, u_thr, s_val, u_val = calibrate(model, x_val, cfg, views)
    score, tau_arr, u_arr, st, tau_f_arr = online_test(model, x_te, lb, cfg, tau0, s_val, u_thr, views, u_init=u_val)
    met = point_metrics(score, lb, tau_arr)
    res = {**asdict(cfg), "test_entity": cfg.test_entity or cfg.train_entity, "C": C, "params_M": n_params / 1e6,
           "views_used": views, "tau0": tau0, "u_thr": u_thr, "train_time_s": train_time, **met,
           **{k: v for k, v in st.items() if k != "segments"}, "segments": st["segments"]}
    res["fuse_lams"] = list(cfg.fuse_lams)
    if log: log(f"{cfg.tag:16s} {cfg.train_entity}->{res['test_entity']}  F1@tau={met['f1_unsup_tau']:.3f} AUROC={met['auroc']:.3f} "
                f"AUPRC={met['auprc']:.3f} leak={st['anomaly_leak_rate']:.3f} prec={st['update_precision']:.3f}"
                + (f" | u-AUROC={st['auroc_u_only']:.3f} fused2={st.get('auroc_fused_2.0', float('nan')):.3f}" if views else ""))
    return (res, score, u_arr, lb, tau_f_arr) if return_scores else res

def run_campaign(cfgs, out_dir, worker=None):
    """Run a list of Configs; skip runs whose JSON already exists (resumable).
    worker=(k, n): this kernel handles every n-th config starting at k -> run n notebook copies in parallel on one GPU."""
    worker = worker or WORKER
    if worker: cfgs = cfgs[worker[0]::worker[1]]
    os.makedirs(out_dir, exist_ok=True); done = 0
    for cfg in tqdm(cfgs, desc=f"{out_dir} w{worker[0]}/{worker[1]}" if worker else out_dir):
        fn = f"{out_dir}/{cfg.tag}__{cfg.train_entity}__{cfg.test_entity or cfg.train_entity}__s{cfg.seed}.json"
        if os.path.exists(fn): done += 1; continue
        try:
            r = run_experiment(cfg, log=tqdm.write); json.dump(r, open(fn, "w")); done += 1
        except Exception as e:
            tqdm.write(f"FAILED {cfg.tag} {cfg.train_entity}: {e!r}")
    print(f"{done}/{len(cfgs)} runs available in {out_dir}")

def make_cfgs(dataset, data_root, entities, variants, seeds, **overrides):
    return [Config(dataset=dataset, data_root=data_root, train_entity=e, tag=v, seed=s, **VARIANTS[v], **overrides)
            for s in seeds for e in entities for v in variants]

# ======================================================================================================
# REVISION CODE (Applied Intelligence resubmission). Everything above this line is the original code, unchanged.
#   R1  Point-level calibration. Every ALARM threshold is now a quantile of POINT scores of the same kind
#       (the last time step of each validation window, assigned exactly as on the test stream), never of
#       window means. The update gate (window-level s, tau_k, u_thr) is unchanged, so the adaptation itself
#       behaves as before. The old (window-level) thresholds are still evaluated and stored as *_legacy.
#   R3  Diagnostic controls for the disagreement signal (they never influence the updates):
#         m_mask  mean over views of the masked-cell error (mean instead of dispersion)
#         u_fix   dispersion of the residual of ONE unmasked reconstruction, averaged over the SAME random masks
#                 (pure position-sampling effect: the predictions do not change across views)
#         u_same  dispersion across views of the error on FIXED target cells under different context masks
#                 (no change of position: only the prediction changes)
#         v_pred  variance across views of the predictions on those fixed target cells
#   R4  Fused-score metrics for every variant that computes u, including the variants without adaptation.
#   R5  Precision, recall, FPR, oracle F1, early/late FPR, event recall, detection delay and false-alarm
#       episodes for the final (fused) alarm, with the fixed threshold and with a gate-filtered adaptive one.
#   Every alarm metric is reported under two calibration slices: the held-out last 10% of training (rec_*/fus_*) and,
#   identical to the baselines' rule, the last 10% of the data the model was trained on (rec_in_*/fus_in_*).
#   Scores of the main variants are saved (float32 .npz) so that thresholds can be re-derived without retraining.
# ======================================================================================================
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

CTRL = ("m_mask", "u_fix", "u_same", "v_pred")


@torch.no_grad()
def mvd_views(model, x, p_m, views, gen, e0=None):
    """MVD (Eq. 9-10): u = std over V random masks of the mean squared error on the masked cells.
    Draws its masks from `gen` exactly as mask_view_uncertainty(), so u is identical to the original code."""
    errs, errs_fix = [], []
    for _ in range(views):
        m = (torch.rand(x.shape, generator=gen, device=x.device) >= p_m).float()
        se = (x - model(x, m)) ** 2
        den = (1 - m).sum(dim=(1, 2)) + 1e-8
        errs.append(((1 - m) * se).sum(dim=(1, 2)) / den)
        if e0 is not None:
            errs_fix.append(((1 - m) * e0).sum(dim=(1, 2)) / den)
    E = torch.stack(errs, 0)
    out = {"u": E.std(0), "m_mask": E.mean(0)}
    if e0 is not None:
        out["u_fix"] = torch.stack(errs_fix, 0).std(0)
    return out


@torch.no_grad()
def fixed_target_views(model, x, p_m, views, gen):
    """Same target cells S (p_m/2 of the cells) in every view, different context masks R_v (another p_m/2)."""
    S = (torch.rand(x.shape, generator=gen, device=x.device) < p_m / 2).float()
    nS = S.sum(dim=(1, 2)) + 1e-8
    preds, errs = [], []
    for _ in range(views):
        R = (torch.rand(x.shape, generator=gen, device=x.device) < p_m / 2).float()
        m = 1.0 - torch.clamp(S + R, max=1.0)                     # 0 = masked
        xh = model(x, m)
        preds.append(xh)
        errs.append((S * (x - xh) ** 2).sum(dim=(1, 2)) / nS)
    P = torch.stack(preds, 0)
    return {"u_same": torch.stack(errs, 0).std(0), "v_pred": (S * P.var(0)).sum(dim=(1, 2)) / nS}


@torch.no_grad()
def _signals(model, xb, cfg, views, gen, gen_c):
    """All test-time signals of one batch of windows: a (B,L), s (B,), and, if views>0, u (+ controls)."""
    e = (xb - model(xb, None)) ** 2
    a, s = e.mean(2), e.mean(2).mean(1)
    sig = {}
    if views > 0:
        if cfg.controls:
            sig = mvd_views(model, xb, cfg.p_m, views, gen, e0=e)
            sig.update(fixed_target_views(model, xb, cfg.p_m, views, gen_c))
        else:
            sig = mvd_views(model, xb, cfg.p_m, views, gen)
    return a, s, sig


def _to_points(win, first):
    """window values (N,) -> point series (N+L-1,): the first L-1 points take window 0, point t>=L-1 takes window t-L+1."""
    return torch.cat([first, win])


@torch.no_grad()
def calibrate_rev(model, x_val, cfg, views):
    """Held-out training slice -> window-level tau0/u_thr (gate, normalization; as before) and POINT-level alarm thresholds."""
    gen, gen_c = _gen(cfg.seed + 1000), _gen(cfg.seed + 3000)
    x_val = x_val.to(DEVICE)
    W = make_windows(x_val, cfg.L, 1)
    acc = collections.defaultdict(list)
    first_a = None
    for i in range(0, W.shape[0], 512):
        xb = W[i:i + 512]
        a, s, sig = _signals(model, xb, cfg, views, gen, gen_c)
        if first_a is None:
            first_a = a[0, :cfg.L - 1]
        acc["s"].append(s); acc["a"].append(a[:, -1])
        for k, v in sig.items():
            acc[k].append(v)
    cat = {k: torch.cat(v) for k, v in acc.items()}
    q = cfg.tau_quantile
    a_pt = _to_points(cat["a"], first_a)
    cal = {"tau0": torch.quantile(cat["s"], q).item(), "tau0_pt": torch.quantile(a_pt, q).item(),
           "s_val": cat["s"], "a_val_pt": a_pt, "n_val_windows": int(W.shape[0])}
    if views > 0:
        u_win = cat["u"]
        u_thr = max(torch.quantile(u_win, cfg.unc_quantile).item(), 1e-12)
        u_pt = _to_points(u_win, u_win[:1].expand(cfg.L - 1))
        cal.update(u_thr=u_thr, u_val=u_win, u_val_pt=u_pt)
        for lam in cfg.fuse_lams:
            cal[f"tau_f_pt_{lam}"] = torch.quantile(a_pt / cal["tau0"] + lam * u_pt / u_thr, q).item()
            cal[f"tau_f_win_{lam}"] = torch.quantile(cat["s"] / cal["tau0"] + lam * u_win / u_thr, q).item()   # legacy rule
        if cfg.controls:
            for k in CTRL:
                c_win = cat[k]
                thr = max(torch.quantile(c_win, cfg.unc_quantile).item(), 1e-12)
                c_pt = _to_points(c_win, c_win[:1].expand(cfg.L - 1))
                cal[f"thr_{k}"] = thr
                cal[f"val_{k}_pt"] = c_pt
                cal[f"tau_fc_pt_{k}"] = torch.quantile(a_pt / cal["tau0"] + cfg.alarm_lam * c_pt / thr, q).item()
    else:
        cal.update(u_thr=float("inf"), u_val=None, u_val_pt=None)
    return cal


def _runs(b):
    d = np.diff(np.r_[0, b.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def event_metrics(pred, lab):
    ev = _runs(lab)
    delays = []
    for a, b in ev:
        hit = np.flatnonzero(pred[a:b])
        if hit.size:
            delays.append(int(hit[0]))
    fa = sum(1 for a, b in _runs(pred) if lab[a:b].sum() == 0)
    return {"event_recall": len(delays) / max(1, len(ev)), "n_events": len(ev),
            "delay_mean": float(np.mean(delays)) if delays else float("nan"),
            "delay_median": float(np.median(delays)) if delays else float("nan"),
            "fa_episodes_per_10k": 1e4 * fa / max(1, int((lab == 0).sum()))}


def alarm_metrics(score, lab, tau, prefix, segments=10, with_curve=True):
    """Point-wise metrics WITHOUT point adjustment for alarms score > tau (tau scalar or per point)."""
    pred = score > tau
    tp = int((pred & (lab == 1)).sum()); fp = int((pred & (lab == 0)).sum()); fn = int((~pred & (lab == 1)).sum())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    out = {"f1": 2 * prec * rec / max(1e-12, prec + rec), "precision": prec, "recall": rec,
           "fpr": fp / max(1, int((lab == 0).sum())), "alarm_rate": float(pred.mean())}
    seg = []
    for ix in np.array_split(np.arange(len(lab)), segments):
        nrm = lab[ix] == 0
        seg.append(float((pred[ix] & nrm).sum() / max(1, nrm.sum())))
    out["fpr_first3"], out["fpr_last3"] = float(np.mean(seg[:3])), float(np.mean(seg[-3:]))
    out.update(event_metrics(pred, lab))
    if with_curve:
        p, r, _ = precision_recall_curve(lab, score)
        out.update(auroc=float(roc_auc_score(lab, score)), auprc=float(average_precision_score(lab, score)),
                   f1_best=float(np.max(2 * p * r / np.maximum(p + r, 1e-12))))
    return {f"{prefix}{k}": v for k, v in out.items()}


def online_test_rev(model, x_test, y_test, cfg, cal, views):
    """Online stage. Scoring, gating and updating are those of online_test(); only the alarm thresholds and the
    reported metrics change (see R1-R5)."""
    x_test = x_test.to(DEVICE); T, C = x_test.shape; L = cfg.L
    W = make_windows(x_test, L, 1); N = W.shape[0]
    lab = np.asarray(y_test).astype(np.int64)
    Wlab = make_windows(torch.as_tensor(lab, dtype=torch.float32).unsqueeze(1), L, 1).squeeze(-1)
    win_has_anom = (Wlab.max(1).values > 0)                                         # EVALUATION ONLY
    gen, gen_c = _gen(cfg.seed + 2000), _gen(cfg.seed + 4000)
    params = model.final_layer_params() if cfg.adapt_scope == "last" else list(model.parameters())
    opt = (torch.optim.Adam if cfg.online_opt == "adam" else torch.optim.SGD)(params, lr=cfg.lr_online)
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    tau0, u_thr, lam = cal["tau0"], cal["u_thr"], cfg.alarm_lam
    K, qq = cfg.buf_size, cfg.tau_quantile
    use_u = views > 0 and np.isfinite(u_thr)

    class Ring:                                                                     # device ring buffer + running quantile
        def __init__(self, init):
            self.b = torch.empty(K, device=DEVICE); init = init[-K:].to(DEVICE)
            self.b[:len(init)] = init; self.n = len(init); self.p = self.n % K
        def q(self): return torch.quantile(self.b[:self.n], qq)
        def add(self, v):
            k = v.numel()
            if k:
                self.b[(self.p + torch.arange(k, device=DEVICE)) % K] = v; self.p = (self.p + k) % K; self.n = min(K, self.n + k)

    buf_s = Ring(cal["s_val"])                                                      # window-level: update gate tau_k (as before)
    buf_a = Ring(cal["a_val_pt"])                                                   # point-level: adaptive alarm for s (R1)
    if use_u:
        buf_f = Ring(cal["a_val_pt"] / tau0 + lam * cal["u_val_pt"] / u_thr)       # point-level: adaptive alarm for f (R5)
    z = lambda: torch.zeros(T, device=DEVICE)
    pt = {"a": z(), "tau_legacy": torch.full((T,), tau0, device=DEVICE), "tau_a": torch.full((T,), cal["tau0_pt"], device=DEVICE)}
    if use_u:
        pt["tau_f_ad"] = z()
        for k in ("u",) + (CTRL if cfg.controls else ()):
            pt[k] = z()
    win_s, win_tau, q_all = torch.zeros(N, device=DEVICE), torch.zeros(N, device=DEVICE), torch.zeros(N, device=DEVICE)
    n_updates = 0; t0 = time.time()
    for i in range(0, N, cfg.batch):
        xb = W[i:i + cfg.batch]; B = xb.shape[0]
        idx = torch.arange(i, i + B, device=DEVICE) + L - 1
        head = slice(0, L - 1) if i == 0 else None
        tau = tau0 if cfg.tau_mode == "fixed" else buf_s.q()                        # window-level, gates the update
        tau_a = cal["tau0_pt"] if cfg.tau_mode == "fixed" else buf_a.q()            # point-level alarm for s
        a, s, sig = _signals(model, xb, cfg, views, gen, gen_c)
        win_s[i:i + B] = s; win_tau[i:i + B] = tau
        pt["a"][idx] = a[:, -1]; pt["tau_legacy"][idx] = tau; pt["tau_a"][idx] = tau_a
        if head: pt["a"][head] = a[0, :L - 1]; pt["tau_legacy"][head] = tau; pt["tau_a"][head] = tau_a
        q = (s <= tau).float()
        if use_u:
            u = sig["u"]
            tf = buf_f.q(); pt["tau_f_ad"][idx] = tf
            if head: pt["tau_f_ad"][head] = tf
            for k in [k for k in pt if k in sig]:
                pt[k][idx] = sig[k]
                if head: pt[k][head] = sig[k][0]
            if cfg.gate == "unc": q = q * (u <= u_thr).float()
            buf_f.add((a[:, -1] / tau0 + lam * u / u_thr)[u <= u_thr])
        q_all[i:i + B] = q
        if cfg.tta and bool(q.sum() > 0):
            loss = online_loss(xb, model(xb, None), q); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); n_updates += 1
        if cfg.tau_mode == "adaptive":
            keep = (sig["u"] <= u_thr) if (cfg.tau_buffer == "gated" and use_u) else torch.ones_like(s, dtype=torch.bool)
            buf_s.add(s[keep]); buf_a.add(a[:, -1][keep])
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    elapsed = time.time() - t0
    for p in model.parameters(): p.requires_grad_(True)
    pt = {k: v.cpu().numpy() for k, v in pt.items()}
    win_s, win_tau, sel, wa = win_s.cpu(), win_tau.cpu(), q_all.cpu().bool(), win_has_anom.cpu()

    r = {"anomaly_ratio": float(lab.mean()), "f1_allpos": float(2 * lab.mean() / (1 + lab.mean()))}
    r.update(alarm_metrics(pt["a"], lab, pt["tau_a"], "rec_"))                                       # R1: corrected
    r.update(alarm_metrics(pt["a"], lab, pt["tau_legacy"], "rec_legacy_", with_curve=False))         # original rule
    if "tau0_pt_in" in cal:
        r.update(alarm_metrics(pt["a"], lab, cal["tau0_pt_in"], "rec_in_", with_curve=False))         # baselines' rule (in-sample)
    if use_u:
        for lm in cfg.fuse_lams:
            f = pt["a"] / tau0 + lm * pt["u"] / u_thr
            if lm == lam:
                r.update(alarm_metrics(f, lab, cal[f"tau_f_pt_{lm}"], "fus_"))                         # final alarm, fixed tau_f
                r.update(alarm_metrics(f, lab, pt["tau_f_ad"], "fus_ad_", with_curve=False))           # gated adaptive tau_f
                r.update(alarm_metrics(f, lab, cal[f"tau_f_win_{lm}"], "fus_legacy_", with_curve=False))
                if "tau_f_pt_in" in cal:
                    r.update(alarm_metrics(f, lab, cal["tau_f_pt_in"], "fus_in_", with_curve=False))  # baselines' rule (in-sample)
            else:
                r.update({f"fus{lm}_{k}": v for k, v in alarm_metrics(f, lab, cal[f"tau_f_pt_{lm}"], "").items()
                          if k in ("f1", "precision", "recall", "fpr", "auroc", "auprc")})
        r["u_auroc"] = float(roc_auc_score(lab, pt["u"])); r["u_auprc"] = float(average_precision_score(lab, pt["u"]))
        if cfg.controls:
            for k in CTRL:
                r[f"{k}_auroc"] = float(roc_auc_score(lab, pt[k])); r[f"{k}_auprc"] = float(average_precision_score(lab, pt[k]))
                fc = pt["a"] / tau0 + lam * pt[k] / cal[f"thr_{k}"]
                r.update({f"fus_{k}_{kk}": v for kk, v in alarm_metrics(fc, lab, cal[f"tau_fc_pt_{k}"], "").items()
                          if kk in ("f1", "auroc", "auprc", "precision", "recall")})
    nrm = ~wa
    segs = []
    for ix in np.array_split(np.arange(N), cfg.segments):
        it = torch.as_tensor(ix); n_ = nrm[it]
        segs.append(float(((win_s[it] > win_tau[it]) & n_).sum() / max(1, n_.sum())))
    r.update({"n_windows": int(N), "n_selected": int(sel.sum()), "n_updates": n_updates,
              "n_anomalous_windows": int(wa.sum()), "n_anomalous_selected": int((sel & wa).sum()),
              "update_precision": float((sel & nrm).sum() / max(1, sel.sum())),
              "anomaly_leak_rate": float((sel & wa).sum() / max(1, wa.sum())),
              "normal_kept_rate": float((sel & nrm).sum() / max(1, nrm.sum())),
              "win_fpr_first3": float(np.mean(segs[:3])), "win_fpr_last3": float(np.mean(segs[-3:])),
              "ms_per_window": 1000.0 * elapsed / N})
    return r, pt


def run_experiment_rev(cfg, log=print, score_path=None):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    loader = load_smd if cfg.dataset == "smd" else load_npy
    tr, te, lb = loader(cfg.data_root, cfg.train_entity)
    if cfg.test_entity and cfg.test_entity != cfg.train_entity: _, te, lb = loader(cfg.data_root, cfg.test_entity)
    if cfg.drop_head > 0: tr = tr[cfg.drop_head:]
    if cfg.global_norm:
        mu_g, sd_g = tr.mean(0, keepdims=True), tr.std(0, keepdims=True); sd_g = np.where(sd_g < 1e-6, 1.0, sd_g)
        tr = ((tr - mu_g) / sd_g).astype(np.float32); te = ((te - mu_g) / sd_g).astype(np.float32)
    C = tr.shape[1]; n_val = max(int(len(tr) * cfg.val_frac), cfg.L + 20)
    if len(tr) - n_val >= cfg.L + 20: x_tr, x_val = torch.as_tensor(tr[:-n_val]), torch.as_tensor(tr[-n_val:])
    else: x_tr, x_val = torch.as_tensor(tr), torch.as_tensor(tr[-(cfg.L + 20):])      # very short entity
    x_te = torch.as_tensor(te)
    model = MTTA(cfg.L, C, cfg.hidden, cfg.latent, bool(cfg.revin), bool(cfg.mask)).to(DEVICE)
    t0 = time.time(); train_offline(model, x_tr, cfg, log=None); train_time = time.time() - t0
    views = cfg.views if ((cfg.gate == "unc" or cfg.tau_buffer == "gated") and cfg.mask) else 0
    cal = calibrate_rev(model, x_val, cfg, views)
    # Identical rule to the baselines: 99th percentile of point scores on the last 10% of the data the model was TRAINED on
    n_in = max(int(len(x_tr) * cfg.val_frac), cfg.L + 20)
    cal_in = calibrate_rev(model, x_tr[-n_in:], dataclasses.replace(cfg, controls=0), views)
    cal["tau0_pt_in"] = cal_in["tau0_pt"]; cal["ins_a_pt"] = cal_in["a_val_pt"]
    if views > 0:
        cal["tau_f_pt_in"] = torch.quantile(cal_in["a_val_pt"] / cal["tau0"] + cfg.alarm_lam * cal_in["u_val_pt"] / cal["u_thr"],
                                            cfg.tau_quantile).item()
        cal["ins_u_pt"] = cal_in["u_val_pt"]
    st, pt = online_test_rev(model, x_te, lb, cfg, cal, views)
    res = {**asdict(cfg), "test_entity": cfg.test_entity or cfg.train_entity, "C": C, "views_used": views,
           "n_train": int(len(x_tr)), "n_val": int(len(x_val)), "train_time_s": train_time,
           **{k: v for k, v in cal.items() if np.isscalar(v)}, **st}
    res["fuse_lams"] = list(cfg.fuse_lams)
    if score_path and cfg.save_scores:
        keep = {k: v.astype(np.float32) for k, v in pt.items() if k in ("a", "u") + CTRL}
        keep.update({k: v.cpu().numpy().astype(np.float32) for k, v in cal.items() if torch.is_tensor(v)})
        np.savez_compressed(score_path, **keep, **{k: np.float64(v) for k, v in cal.items() if np.isscalar(v)})
    if log:
        log(f"{cfg.tag:14s} {cfg.train_entity}->{res['test_entity']} s{cfg.seed}  recF1={res['rec_f1']:.3f} (legacy {res['rec_legacy_f1']:.3f})"
            + (f"  fusF1={res['fus_f1']:.3f} (in-sample {res['fus_in_f1']:.3f}, legacy {res['fus_legacy_f1']:.3f}) fusAUROC={res['fus_auroc']:.3f}" if views else ""))
    return res


# ------------------------------------------------------------------------------------------------------ campaigns
REV = "results_rev"                       # all revision outputs go to ./results_rev/<campaign>/
MAIN_U = ("gate_gbuf5k", "gate_noTTA")    # variants that get the controls and saved scores
SEEDS = list(range(10)); EPOCHS = 50; STRIDE = 1
SMD_MACHINES = [f"machine-1-{i}" for i in range(1, 9)] + [f"machine-2-{i}" for i in range(1, 10)] + [f"machine-3-{i}" for i in range(1, 12)]
MSL_IDS = ["P-15", "M-6", "M-1", "M-2", "S-2", "P-10", "T-4", "T-5", "F-7", "M-3", "M-4", "M-5", "C-1", "C-2", "T-12", "T-13",
           "F-4", "F-5", "D-14", "T-9", "P-14", "T-8", "P-11", "D-15", "D-16", "M-7", "F-8"]
CORE = ["gate_gbuf5k", "gate_noTTA", "fixed", "noMask_fixed", "base_noTTA", "mask_noTTA"]


def smap_ids(root=None):
    root = root or f"{ROOT}/data/SMAP"
    return sorted(os.path.basename(f)[:-len("_train.npy")] for f in glob.glob(f"{root}/*_train.npy"))


def cfg_rev(**kw):
    tag = kw["tag"]; base = tag.replace("shift_", "")
    extra = dict(controls=int(base in MAIN_U), save_scores=int(base in MAIN_U))
    extra.update({k: kw.pop(k) for k in list(kw) if k in ("controls", "save_scores")})
    return Config(**{**VARIANTS[base], **extra, **kw})


def campaign(name):
    """Config lists of every campaign, in priority order."""
    if name == "SMD":
        return [cfg_rev(dataset="smd", data_root=f"{ROOT}/data/SMD", train_entity=e, tag=v, seed=s, epochs=EPOCHS, train_stride=STRIDE)
                for s in SEEDS for e in SMD_MACHINES for v in CORE]
    if name in ("MSL", "SMAP"):
        ids = MSL_IDS if name == "MSL" else smap_ids()
        return [cfg_rev(dataset="npy", data_root=f"{ROOT}/data/{name}", train_entity=e, tag=v, seed=s, epochs=EPOCHS, train_stride=STRIDE)
                for s in SEEDS for e in ids for v in CORE]
    if name == "SMD_shift":
        pairs = []
        for g, n in (("1", 8), ("2", 9), ("3", 11)):
            pairs += [(f"machine-{g}-{i}", f"machine-{g}-{i + 1}") for i in range(1, n)]
        return [cfg_rev(dataset="smd", data_root=f"{ROOT}/data/SMD", train_entity=a, test_entity=b, tag=f"shift_{v}", seed=s,
                        epochs=EPOCHS, train_stride=STRIDE, controls=0, save_scores=0)
                for s in range(5) for a, b in pairs for v in ("fixed", "gate_gbuf5k", "gate_noTTA", "noMask_fixed")]
    if name == "sensitivity":
        ents = [("smd", "SMD", e) for e in ("machine-1-1", "machine-1-4", "machine-1-7", "machine-2-1", "machine-2-5", "machine-3-2",
                                            "machine-3-7", "machine-3-10")] + \
               [("npy", "MSL", e) for e in ("C-1", "D-14", "F-7", "M-1", "M-6", "P-10", "P-15", "T-4")]
        sets = [("ref_V8_pm0.15", 8, 0.15), ("sens_V2", 2, 0.15), ("sens_V4", 4, 0.15), ("sens_V16", 16, 0.15),
                ("sens_pm0.05", 8, 0.05), ("sens_pm0.3", 8, 0.3), ("sens_pm0.5", 8, 0.5)]
        out = []
        for s in range(3):
            for ds, root, e in ents:
                for tag, V, pm in sets:
                    c = cfg_rev(dataset=ds, data_root=f"{ROOT}/data/{root}", train_entity=e, tag="gate_gbuf5k", seed=s, epochs=EPOCHS,
                                train_stride=STRIDE, views=V, p_m=pm, controls=0, save_scores=0)
                    c.tag = tag; out.append(c)
        return out
    if name == "SWaT51":
        return [cfg_rev(dataset="npy", data_root=f"{ROOT}/data/SWaT51", train_entity="SWaT", tag=v, seed=s, epochs=EPOCHS, train_stride=STRIDE,
                        global_norm=1, drop_head=21600, controls=0, save_scores=int(v in MAIN_U))
                for s in (0, 1, 2) for v in ("gate_gbuf5k", "gate_noTTA", "fixed", "noMask_fixed")]
    raise ValueError(name)


def run_campaign_rev(name, worker=None, log=None):
    """Resumable: one JSON per run in ./results_rev/<name>/, scores in ./results_rev/<name>/scores/.
    worker=(k, n): this process runs every n-th config starting at k (run n processes in parallel on one GPU)."""
    base = name[:-len("_quick")] if name.endswith("_quick") else name
    cfgs = campaign(base)
    if base != name:                       # quick decision run: the two main variants, seeds 0-2 (a subset of the full campaign,
        cfgs = [c for c in cfgs if c.tag in MAIN_U and c.seed < 3]   # written to the same folder, so the full run skips them later)
    if worker: cfgs = cfgs[worker[0]::worker[1]]
    out = f"{ROOT}/{REV}/{base}"; os.makedirs(f"{out}/scores", exist_ok=True)
    done = failed = 0
    for cfg in tqdm(cfgs, desc=f"{name} {worker or ''}"):
        stem = f"{cfg.tag}__{cfg.train_entity}__{cfg.test_entity or cfg.train_entity}__s{cfg.seed}"
        fn = f"{out}/{stem}.json"
        if os.path.exists(fn): done += 1; continue
        try:
            r = run_experiment_rev(cfg, log=log or tqdm.write, score_path=f"{out}/scores/{stem}.npz")
            json.dump(r, open(fn, "w")); done += 1
        except Exception as e:
            failed += 1; tqdm.write(f"FAILED {stem}: {e!r}")
    print(f"{name}: {done}/{len(cfgs)} runs available, {failed} failed")


def collect(name):
    """All JSONs of a campaign -> one CSV (results_rev/runs_<name>.csv)."""
    rows = [json.load(open(f)) for f in glob.glob(f"{ROOT}/{REV}/{name}/*.json")]
    df = pd.DataFrame(rows); fn = f"{ROOT}/{REV}/runs_{name}.csv"; df.to_csv(fn, index=False)
    print(f"{fn}: {len(df)} runs, {df.train_entity.nunique() if len(df) else 0} entities"); return df


def quick_summary(name):
    df = collect(name)
    cols = [c for c in ["rec_f1", "rec_in_f1", "rec_legacy_f1", "rec_auroc", "fus_f1", "fus_legacy_f1", "fus_precision", "fus_recall", "fus_fpr",
                        "fus_auroc", "fus_in_f1", "fus_in_precision", "fus_in_recall", "fus_f1_best", "fus_ad_f1", "fus_ad_fpr_last3", "u_auroc", "m_mask_auroc", "u_fix_auroc",
                        "u_same_auroc", "v_pred_auroc", "f1_allpos"] if c in df.columns]
    print(df.groupby(["tag", "train_entity"])[cols].mean().groupby("tag").mean().round(3).T.to_string())
    return df


# ======================================================================================================
# REVISION, PLAN A: residual-dispersion score and gate
#   The controls above showed that the masked-view disagreement u carries the information of the SPREAD of the
#   reconstruction residual over the cells of a window (fixed residual + random masks matches or beats u), not of
#   disagreement between completions. Plan A uses that spread directly, from ONE unmasked reconstruction:
#       d_i = standard deviation of the squared residual over the L x C cells of window i
#   as (1) a second score fused with the reconstruction error and (2) the second condition of the update gate.
#   One trained model is evaluated in three online modes, so training is not repeated:
#       noTTA   no updates                       (score only)
#       gate_d  updates gated by s <= tau_k and d <= d_thr, tau_k from a d-gated buffer   (the method)
#       gate_s  updates gated by s <= tau0 only   (reconstruction-threshold selection, M2N2-like)
#   Two backbones: "M" = masked training with mask token (as before), "P" = plain reconstruction (no masking).
#   For backbone M the masked-view disagreement u is also computed, so u and d are compared on the same model.
# ======================================================================================================
DISP_MODES = ("noTTA", "gate_d", "gate_s")
DISP_BACKBONES = {"M": dict(mask=1, revin=1), "P": dict(mask=0, revin=1)}


@torch.no_grad()
def disp_signals(model, xb, with_u=False, cfg=None, gen=None):
    e = (xb - model(xb, None)) ** 2
    a = e.mean(2)
    out = {"a": a, "s": a.mean(1), "d": e.flatten(1).std(1)}
    if with_u:
        out["u"] = mvd_views(model, xb, cfg.p_m, cfg.views, gen)["u"]
    return out


@torch.no_grad()
def calibrate_disp(model, x_val, cfg, with_u):
    gen = _gen(cfg.seed + 1000)
    W = make_windows(x_val.to(DEVICE), cfg.L, 1)
    acc = collections.defaultdict(list); first_a = None
    for i in range(0, W.shape[0], 512):
        o = disp_signals(model, W[i:i + 512], with_u, cfg, gen)
        if first_a is None: first_a = o["a"][0, :cfg.L - 1]
        acc["s"].append(o["s"]); acc["a"].append(o["a"][:, -1]); acc["d"].append(o["d"])
        if with_u: acc["u"].append(o["u"])
    c = {k: torch.cat(v) for k, v in acc.items()}
    q = cfg.tau_quantile
    a_pt = torch.cat([first_a, c["a"]])
    cal = {"tau0": torch.quantile(c["s"], q).item(), "tau0_pt": torch.quantile(a_pt, q).item(), "s_val": c["s"], "a_val_pt": a_pt}
    for k in ("d", "u") if with_u else ("d",):
        w = c[k]; cal[f"{k}_thr"] = max(torch.quantile(w, cfg.unc_quantile).item(), 1e-12)
        cal[f"{k}_val"] = w; cal[f"{k}_val_pt"] = torch.cat([w[:1].expand(cfg.L - 1), w])
    return cal


def _fused_thr(cal_slice, cal_norm, k, lam, q):
    """alarm threshold for f = a/tau0 + lam*k/k_thr: quantile of point scores of `cal_slice`, normalized by `cal_norm`"""
    f = cal_slice["a_val_pt"] / cal_norm["tau0"] + lam * cal_slice[f"{k}_val_pt"] / cal_norm[f"{k}_thr"]
    return torch.quantile(f, q).item()


def online_disp(model, x_test, y_test, cfg, cal, cal_in, mode, with_u):
    x_test = x_test.to(DEVICE); T = x_test.shape[0]; L = cfg.L
    W = make_windows(x_test, L, 1); N = W.shape[0]
    lab = np.asarray(y_test).astype(np.int64)
    Wlab = make_windows(torch.as_tensor(lab, dtype=torch.float32).unsqueeze(1), L, 1).squeeze(-1)
    wa = (Wlab.max(1).values > 0)                                                   # EVALUATION ONLY
    gen = _gen(cfg.seed + 2000)
    params = model.final_layer_params() if cfg.adapt_scope == "last" else list(model.parameters())
    opt = (torch.optim.Adam if cfg.online_opt == "adam" else torch.optim.SGD)(params, lr=cfg.lr_online)
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    tau0, d_thr, lam, K, qq = cal["tau0"], cal["d_thr"], cfg.alarm_lam, cfg.buf_size, cfg.tau_quantile

    class Ring:
        def __init__(self, init):
            self.b = torch.empty(K, device=DEVICE); init = init[-K:].to(DEVICE)
            self.b[:len(init)] = init; self.n = len(init); self.p = self.n % K
        def q(self): return torch.quantile(self.b[:self.n], qq)
        def add(self, v):
            k = v.numel()
            if k: self.b[(self.p + torch.arange(k, device=DEVICE)) % K] = v; self.p = (self.p + k) % K; self.n = min(K, self.n + k)

    adaptive = mode == "gate_d"
    buf_s, buf_a = Ring(cal["s_val"]), Ring(cal["a_val_pt"])
    buf_f = Ring(cal["a_val_pt"] / tau0 + lam * cal["d_val_pt"] / d_thr)
    z = lambda: torch.zeros(T, device=DEVICE)
    pt = {"a": z(), "d": z(), "tau_a": torch.full((T,), cal["tau0_pt"], device=DEVICE), "tau_f_ad": z()}
    if with_u: pt["u"] = z()
    win_s, win_tau, q_all = torch.zeros(N, device=DEVICE), torch.zeros(N, device=DEVICE), torch.zeros(N, device=DEVICE)
    n_updates = 0; t0 = time.time()
    for i in range(0, N, cfg.batch):
        xb = W[i:i + cfg.batch]; B = xb.shape[0]
        idx = torch.arange(i, i + B, device=DEVICE) + L - 1
        tau = buf_s.q() if adaptive else tau0
        tau_a = buf_a.q() if adaptive else cal["tau0_pt"]
        tf = buf_f.q()
        o = disp_signals(model, xb, with_u, cfg, gen)
        a_last, s, d = o["a"][:, -1], o["s"], o["d"]
        win_s[i:i + B] = s; win_tau[i:i + B] = tau
        pt["a"][idx] = a_last; pt["d"][idx] = d; pt["tau_a"][idx] = tau_a; pt["tau_f_ad"][idx] = tf
        if with_u: pt["u"][idx] = o["u"]
        if i == 0 and L > 1:
            pt["a"][:L - 1] = o["a"][0, :L - 1]; pt["d"][:L - 1] = d[0]; pt["tau_a"][:L - 1] = tau_a; pt["tau_f_ad"][:L - 1] = tf
            if with_u: pt["u"][:L - 1] = o["u"][0]
        keep_d = d <= d_thr
        if mode == "gate_d":   q = ((s <= tau) & keep_d).float()
        elif mode == "gate_s": q = (s <= tau0).float()
        else:                  q = torch.zeros_like(s)
        q_all[i:i + B] = q
        if mode != "noTTA" and bool(q.sum() > 0):
            loss = online_loss(xb, model(xb, None), q); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); n_updates += 1
        buf_f.add((a_last / tau0 + lam * d / d_thr)[keep_d])                          # gate-filtered adaptive alarm (all modes)
        if adaptive: buf_s.add(s[keep_d]); buf_a.add(a_last[keep_d])
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    elapsed = time.time() - t0
    for p in model.parameters(): p.requires_grad_(True)
    pt = {k: v.cpu().numpy() for k, v in pt.items()}
    win_s, win_tau, sel, wa = win_s.cpu(), win_tau.cpu(), q_all.cpu().bool(), wa.cpu()

    r = {"anomaly_ratio": float(lab.mean()), "f1_allpos": float(2 * lab.mean() / (1 + lab.mean()))}
    r.update(alarm_metrics(pt["a"], lab, pt["tau_a"], "rec_"))
    r.update(alarm_metrics(pt["a"], lab, cal_in["tau0_pt"], "rec_in_", with_curve=False))
    r["d_auroc"] = float(roc_auc_score(lab, pt["d"])); r["d_auprc"] = float(average_precision_score(lab, pt["d"]))
    for lm in cfg.fuse_lams:
        f = pt["a"] / tau0 + lm * pt["d"] / d_thr
        if lm == lam:
            r.update(alarm_metrics(f, lab, _fused_thr(cal, cal, "d", lm, qq), "fd_"))
            r.update(alarm_metrics(f, lab, _fused_thr(cal_in, cal, "d", lm, qq), "fd_in_", with_curve=False))
            r.update(alarm_metrics(f, lab, pt["tau_f_ad"], "fd_ad_", with_curve=False))
        else:
            r.update({f"fd{lm}_{k}": v for k, v in alarm_metrics(f, lab, _fused_thr(cal, cal, "d", lm, qq), "").items()
                      if k in ("f1", "precision", "recall", "fpr", "auroc", "auprc")})
            r[f"fd{lm}_in_f1"] = alarm_metrics(f, lab, _fused_thr(cal_in, cal, "d", lm, qq), "", with_curve=False)["f1"]
    if with_u:
        r["u_auroc"] = float(roc_auc_score(lab, pt["u"])); r["u_auprc"] = float(average_precision_score(lab, pt["u"]))
        fu = pt["a"] / tau0 + lam * pt["u"] / cal["u_thr"]
        r.update({f"fu_{k}": v for k, v in alarm_metrics(fu, lab, _fused_thr(cal, cal, "u", lam, qq), "").items()
                  if k in ("f1", "precision", "recall", "fpr", "auroc", "auprc")})
        r["fu_in_f1"] = alarm_metrics(fu, lab, _fused_thr(cal_in, cal, "u", lam, qq), "", with_curve=False)["f1"]
    nrm = ~wa; segs = []
    for ix in np.array_split(np.arange(N), cfg.segments):
        it = torch.as_tensor(ix); n_ = nrm[it]
        segs.append(float(((win_s[it] > win_tau[it]) & n_).sum() / max(1, n_.sum())))
    r.update({"n_windows": int(N), "n_selected": int(sel.sum()), "n_updates": n_updates,
              "n_anomalous_windows": int(wa.sum()), "n_anomalous_selected": int((sel & wa).sum()),
              "update_precision": float((sel & nrm).sum() / max(1, sel.sum())),
              "anomaly_leak_rate": float((sel & wa).sum() / max(1, wa.sum())),
              "normal_kept_rate": float((sel & nrm).sum() / max(1, nrm.sum())),
              "win_fpr_first3": float(np.mean(segs[:3])), "win_fpr_last3": float(np.mean(segs[-3:])),
              "ms_per_window": 1000.0 * elapsed / N})
    return r, pt


def run_experiment_disp(cfg, out_dir, log=print, save_scores=True):
    """Train ONE model, then evaluate it in every online mode (each from a copy of the trained model)."""
    import copy
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    loader = load_smd if cfg.dataset == "smd" else load_npy
    tr, te, lb = loader(cfg.data_root, cfg.train_entity)
    if cfg.test_entity and cfg.test_entity != cfg.train_entity: _, te, lb = loader(cfg.data_root, cfg.test_entity)
    if cfg.drop_head > 0: tr = tr[cfg.drop_head:]
    if cfg.global_norm:
        mu_g, sd_g = tr.mean(0, keepdims=True), tr.std(0, keepdims=True); sd_g = np.where(sd_g < 1e-6, 1.0, sd_g)
        tr = ((tr - mu_g) / sd_g).astype(np.float32); te = ((te - mu_g) / sd_g).astype(np.float32)
    C = tr.shape[1]; n_val = max(int(len(tr) * cfg.val_frac), cfg.L + 20)
    if len(tr) - n_val >= cfg.L + 20: x_tr, x_val = torch.as_tensor(tr[:-n_val]), torch.as_tensor(tr[-n_val:])
    else: x_tr, x_val = torch.as_tensor(tr), torch.as_tensor(tr[-(cfg.L + 20):])
    model = MTTA(cfg.L, C, cfg.hidden, cfg.latent, bool(cfg.revin), bool(cfg.mask)).to(DEVICE)
    t0 = time.time(); train_offline(model, x_tr, cfg, log=None); train_time = time.time() - t0
    with_u = bool(cfg.mask) and cfg.L > 1
    cal = calibrate_disp(model, x_val, cfg, with_u)
    n_in = max(int(len(x_tr) * cfg.val_frac), cfg.L + 20)
    cal_in = calibrate_disp(model, x_tr[-n_in:], cfg, with_u)
    te_name = cfg.test_entity or cfg.train_entity
    for mode in DISP_MODES:
        stem = f"{cfg.tag}_{mode}__{cfg.train_entity}__{te_name}__s{cfg.seed}"
        r, pt = online_disp(copy.deepcopy(model), torch.as_tensor(te), lb, cfg, cal, cal_in, mode, with_u)
        res = {**asdict(cfg), "tag": f"{cfg.tag}_{mode}", "backbone": cfg.tag.split("_")[-1], "mode": mode, "test_entity": te_name, "C": C,
               "n_train": int(len(x_tr)), "n_val": int(len(x_val)), "train_time_s": train_time,
               **{k: v for k, v in cal.items() if np.isscalar(v)}, "tau0_pt_in": cal_in["tau0_pt"], **r}
        res["fuse_lams"] = list(cfg.fuse_lams)
        if save_scores and mode in ("noTTA", "gate_d") and not cfg.test_entity:
            np.savez_compressed(f"{out_dir}/scores/{stem}.npz", **{k: v.astype(np.float32) for k, v in pt.items() if k in ("a", "d", "u")},
                                **{f"val_{k}": v.cpu().numpy().astype(np.float32) for k, v in cal.items() if torch.is_tensor(v)},
                                **{f"ins_{k}": v.cpu().numpy().astype(np.float32) for k, v in cal_in.items() if torch.is_tensor(v)})
        json.dump(res, open(f"{out_dir}/{stem}.json", "w"))
        if log:
            log(f"{res['tag']:16s} {cfg.train_entity}->{te_name} s{cfg.seed}  fdF1={r['fd_f1']:.3f} (in {r['fd_in_f1']:.3f})  "
                f"fdAUROC={r['fd_auroc']:.3f}  dAUROC={r['d_auroc']:.3f}" + (f"  uAUROC={r['u_auroc']:.3f}" if with_u else "")
                + f"  upd={r['n_updates']}")


def disp_cfgs(name):
    """name: DISP_SMD | DISP_MSL | DISP_SMAP | DISP_shift  (+ '_quick' = seeds 0-2 / 0-1 for the shift)"""
    quick = name.endswith("_quick"); base = name[:-len("_quick")] if quick else name
    common = dict(epochs=EPOCHS, train_stride=STRIDE, tta=1, tau_mode="adaptive", gate="none", tau_buffer="gated", buf_size=5000, views=8)
    out = []
    if base in ("DISP_SMD", "DISP_MSL", "DISP_SMAP"):
        ds = base.split("_")[1]
        ents = SMD_MACHINES if ds == "SMD" else MSL_IDS if ds == "MSL" else smap_ids()
        seeds = range(3) if quick else SEEDS
        for s in seeds:
            for e in ents:
                for bk, bkv in DISP_BACKBONES.items():
                    out.append(Config(dataset="smd" if ds == "SMD" else "npy", data_root=f"{ROOT}/data/{ds}", train_entity=e,
                                      tag=f"disp{bk}", seed=s, **{**common, **bkv}))
    elif base == "DISP_shift":
        pairs = []
        for g, n in (("1", 8), ("2", 9), ("3", 11)):
            pairs += [(f"machine-{g}-{i}", f"machine-{g}-{i + 1}") for i in range(1, n)]
        for s in (range(2) if quick else range(5)):
            for a, b in pairs:
                for bk, bkv in DISP_BACKBONES.items():
                    out.append(Config(dataset="smd", data_root=f"{ROOT}/data/SMD", train_entity=a, test_entity=b, tag=f"disp{bk}", seed=s,
                                      **{**common, **bkv}))
    elif base in ("DISP_GAS", "DISP_GAS_NH3"):                 # gas-sensor drift stress test (36 months; L = 1, as before)
        root = f"{ROOT}/data/{base[len('DISP_'):]}"
        gas = dict(dataset="npy", data_root=root, train_entity="gas", L=1, global_norm=1, train_stride=1, batch=64, buf_size=2000,
                   segments=8, views=8, epochs=EPOCHS, tta=1, tau_mode="adaptive", gate="none", tau_buffer="gated")
        for s in (range(3) if quick else SEEDS):
            for bk, bkv in DISP_BACKBONES.items():
                out.append(Config(tag=f"disp{bk}", seed=s, **{**gas, **bkv, "revin": 0}))
    elif base == "DISP_SWaT51":                                # SWaT (official release), as before
        for s in (range(1) if quick else range(3)):
            for bk, bkv in DISP_BACKBONES.items():
                out.append(Config(dataset="npy", data_root=f"{ROOT}/data/SWaT51", train_entity="SWaT", tag=f"disp{bk}", seed=s,
                                  global_norm=1, drop_head=21600, **{**common, **bkv}))
    else:
        raise ValueError(name)
    return base, out


def run_campaign_disp(name, worker=None, log=None):
    base, cfgs = disp_cfgs(name)
    if worker: cfgs = cfgs[worker[0]::worker[1]]
    out = f"{ROOT}/{REV}/{base}"; os.makedirs(f"{out}/scores", exist_ok=True)
    done = failed = 0
    for cfg in tqdm(cfgs, desc=f"{name} {worker or ''}"):
        te = cfg.test_entity or cfg.train_entity
        fns = [f"{out}/{cfg.tag}_{m}__{cfg.train_entity}__{te}__s{cfg.seed}.json" for m in DISP_MODES]
        if all(os.path.exists(f) for f in fns): done += 1; continue
        try:
            run_experiment_disp(cfg, out, log=log or tqdm.write); done += 1
        except Exception as e:
            failed += 1; tqdm.write(f"FAILED {cfg.tag} {cfg.train_entity}->{te} s{cfg.seed}: {e!r}")
    print(f"{name}: {done}/{len(cfgs)} trained models evaluated, {failed} failed")


def check_and_collect(names=("MSL", "SMAP", "SMD", "SMD_shift", "DISP_MSL", "DISP_SMAP", "DISP_SMD", "DISP_shift", "DISP_GAS", "DISP_GAS_NH3", "DISP_SWaT51",
                            "DISP2_MSL", "DISP2_SMAP", "DISP2_SMD", "DISP2_shift", "DISP2_GAS", "DISP2_GAS_NH3", "DISP2_SWaT51")):
    """Remove result files cut short by a crash, then write results_rev/runs_<name>.csv for every campaign folder present."""
    bad = 0
    for f in glob.glob(f"{ROOT}/{REV}/*/*.json"):
        try: json.load(open(f))
        except Exception: print("removed broken file:", f); os.remove(f); bad += 1
    print("broken files removed:", bad)
    for nm in names:
        if os.path.isdir(f"{ROOT}/{REV}/{nm}"): collect(nm)


# --- Revision 2 (second review): causal window-end scores, residual summaries, update-rule control ----------------
# Each score belongs to the time T at which its window ends (T >= L-1); nothing is back-filled to t < L-1.
# Calibration slices: D_val = held-out last max(10%, L+20) training points; D_cal = last max(10%, L+20) points of D_fit.
# Each slice contributes the windows that lie entirely inside it, one score per window end (no context from before it).
DISP2_MODES = ("noTTA", "gate_s", "gate_sd", "gate_d")
SUM_KEYS = ("a", "s", "d", "mx", "top1")


def resid_summaries(model, xb):
    """Squared residual e (B, L, C) of one unmasked reconstruction -> summaries of each window, at its end:
    a = channel mean at the last step, s = window mean, d = SD over the L*C entries (Eq. 4), mx = maximum,
    top1 = mean of the largest ceil(1%) entries."""
    e = (xb - model(xb, None)) ** 2
    ef = e.flatten(1); k = max(1, math.ceil(0.01 * ef.shape[1]))
    return {"a": e[:, -1, :].mean(1), "s": ef.mean(1), "d": ef.std(1), "mx": ef.max(1).values,
            "top1": ef.topk(k, dim=1).values.mean(1)}


@torch.no_grad()
def slice_summaries(model, x, L, bs=1024):
    W = make_windows(x.to(DEVICE), L, 1); acc = collections.defaultdict(list)
    for i in range(0, W.shape[0], bs):
        for k, v in resid_summaries(model, W[i:i + bs]).items(): acc[k].append(v)
    return {k: torch.cat(v) for k, v in acc.items()}


def online_disp2(model, x_test, y_test, cfg, cal, mode):
    """Online stage on window ends. mode: noTTA | gate_s (s <= tau0) | gate_sd (s <= tau0 and d <= d_thr) |
    gate_d (s <= tau_k and d <= d_thr, tau_k = Q(B_{k-1}); B_k = B_{k-1} + {s_i : d_i <= d_thr})."""
    x_test = x_test.to(DEVICE); L = cfg.L
    W = make_windows(x_test, L, 1); N = W.shape[0]
    lab = np.asarray(y_test).astype(np.int64)
    Wlab = make_windows(torch.as_tensor(lab, dtype=torch.float32).unsqueeze(1), L, 1).squeeze(-1)
    wa = (Wlab.max(1).values > 0).numpy()                                   # EVALUATION ONLY: window holds an anomalous point
    params = model.final_layer_params() if cfg.adapt_scope == "last" else list(model.parameters())
    opt = (torch.optim.Adam if cfg.online_opt == "adam" else torch.optim.SGD)(params, lr=cfg.lr_online)
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    tau0, d_thr, K, qq = cal["tau0"], cal["d_thr"], cfg.buf_size, cfg.tau_quantile

    class Ring:
        def __init__(self, init):
            self.b = torch.empty(K, device=DEVICE); init = init[-K:].to(DEVICE)
            self.b[:len(init)] = init; self.n = len(init); self.p = self.n % K
        def q(self): return torch.quantile(self.b[:self.n], qq)
        def add(self, v):
            k = v.numel()
            if k: self.b[(self.p + torch.arange(k, device=DEVICE)) % K] = v; self.p = (self.p + k) % K; self.n = min(K, self.n + k)

    ring = Ring(cal["s"])
    keep = {k: torch.zeros(N, device=DEVICE) for k in SUM_KEYS}
    q_all = torch.zeros(N, dtype=torch.bool, device=DEVICE); tau_all = torch.zeros(N, device=DEVICE)
    n_updates = 0; t0 = time.time()
    for i in range(0, N, cfg.batch):
        xb = W[i:i + cfg.batch]; B = xb.shape[0]
        tau = ring.q() if mode == "gate_d" else torch.tensor(tau0, device=DEVICE)
        with torch.no_grad(): o = resid_summaries(model, xb)
        for k in SUM_KEYS: keep[k][i:i + B] = o[k]
        keep_d = o["d"] <= d_thr
        if mode == "gate_d":    q = (o["s"] <= tau) & keep_d
        elif mode == "gate_sd": q = (o["s"] <= tau0) & keep_d
        elif mode == "gate_s":  q = o["s"] <= tau0
        else:                   q = torch.zeros(B, dtype=torch.bool, device=DEVICE)
        q_all[i:i + B] = q; tau_all[i:i + B] = tau
        if mode != "noTTA" and bool(q.any()):
            loss = online_loss(xb, model(xb, None), q.float()); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); n_updates += 1
        if mode == "gate_d": ring.add(o["s"][keep_d])
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / max(1, N)
    for p in model.parameters(): p.requires_grad_(True)
    sc = {k: v.cpu().numpy() for k, v in keep.items()}; sel = q_all.cpu().numpy(); tau_w = tau_all.cpu().numpy(); nrm = ~wa
    st = {"n_windows": int(N), "n_selected": int(sel.sum()), "n_updates": n_updates, "n_anomalous_windows": int(wa.sum()),
          "n_anomalous_selected": int((sel & wa).sum()),
          "anomaly_leak_rate": float((sel & wa).sum() / wa.sum()) if wa.sum() else float("nan"),
          "normal_kept_rate": float((sel & nrm).sum() / max(1, nrm.sum())),
          "update_precision": float((sel & nrm).sum() / sel.sum()) if sel.sum() else float("nan"), "ms_per_window": ms}
    segs = np.array_split(np.arange(N), cfg.segments)
    st["sel_fpr_last3"] = float(np.mean([((sc["s"][ix] > tau_w[ix]) & nrm[ix]).sum() / max(1, nrm[ix].sum()) for ix in segs[-3:]]))
    return sc, sel, st


def run_experiment_disp2(cfg, out_dir, log=print, modes=None):
    """Train ONE plain model, calibrate on D_val and D_cal window ends, evaluate every online mode from a copy."""
    import copy
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    loader = load_smd if cfg.dataset == "smd" else load_npy
    tr, te, lb = loader(cfg.data_root, cfg.train_entity)
    if cfg.test_entity and cfg.test_entity != cfg.train_entity: _, te, lb = loader(cfg.data_root, cfg.test_entity)
    if cfg.drop_head > 0: tr = tr[cfg.drop_head:]
    if cfg.global_norm:
        mu_g, sd_g = tr.mean(0, keepdims=True), tr.std(0, keepdims=True); sd_g = np.where(sd_g < 1e-6, 1.0, sd_g)
        tr = ((tr - mu_g) / sd_g).astype(np.float32); te = ((te - mu_g) / sd_g).astype(np.float32)
    C = tr.shape[1]; n_val = max(int(len(tr) * cfg.val_frac), cfg.L + 20)
    if len(tr) - n_val >= cfg.L + 20: x_tr, x_val = torch.as_tensor(tr[:-n_val]), torch.as_tensor(tr[-n_val:])
    else: x_tr, x_val = torch.as_tensor(tr), torch.as_tensor(tr[-(cfg.L + 20):])
    model = make_model(cfg, C)
    t0 = time.time(); train_offline(model, x_tr, cfg, log=None); train_time = time.time() - t0
    n_in = max(int(len(x_tr) * cfg.val_frac), cfg.L + 20)
    cal, cal_in = slice_summaries(model, x_val, cfg.L), slice_summaries(model, x_tr[-n_in:], cfg.L)
    qq, lam = cfg.tau_quantile, cfg.alarm_lam
    tau0 = torch.quantile(cal["s"], qq).item(); d_thr = max(torch.quantile(cal["d"], cfg.unc_quantile).item(), 1e-12)
    fz = lambda o: o["a"] / tau0 + lam * o["d"] / d_thr
    thr_val, thr_cal = torch.quantile(fz(cal), qq).item(), torch.quantile(fz(cal_in), qq).item()
    te_name = cfg.test_entity or cfg.train_entity
    lab_end = np.asarray(lb).astype(np.int64)[cfg.L - 1:]
    for mode in (modes or DISP2_MODES):
        stem = f"{cfg.tag}_{mode}__{cfg.train_entity}__{te_name}__s{cfg.seed}"
        sc, sel, st = online_disp2(copy.deepcopy(model), torch.as_tensor(te), lb, cfg, {"s": cal["s"], "tau0": tau0, "d_thr": d_thr}, mode)
        f = sc["a"] / tau0 + lam * sc["d"] / d_thr
        r = {**asdict(cfg), "tag": f"{cfg.tag}_{mode}", "mode": mode, "test_entity": te_name, "C": C,
             "n_train": int(len(x_tr)), "n_val": int(len(x_val)), "n_cal": int(n_in), "n_val_windows": int(cal["s"].numel()),
             "n_cal_windows": int(cal_in["s"].numel()), "train_time_s": train_time, "tau0": tau0, "d_thr": d_thr,
             "thr_f_val": thr_val, "thr_f_cal": thr_cal, "n_points_eval": int(len(lab_end)),
             "anomaly_ratio": float(lab_end.mean()), "f1_allpos": float(2 * lab_end.mean() / (1 + lab_end.mean())), **st}
        if 0 < lab_end.sum() < len(lab_end):
            r.update(alarm_metrics(f, lab_end, thr_cal, "fd_in_"))
            r.update(alarm_metrics(f, lab_end, thr_val, "fd_val_", with_curve=False))
            if mode == "noTTA":
                for k in SUM_KEYS:
                    r[f"{k}_auroc"] = float(roc_auc_score(lab_end, sc[k])); r[f"{k}_auprc"] = float(average_precision_score(lab_end, sc[k]))
        arrays = {"lab": lab_end.astype(np.uint8), "q": sel.astype(np.uint8), "tau0": np.float64(tau0), "d_thr": np.float64(d_thr),
                  **{k: sc[k].astype(np.float32) for k in (SUM_KEYS if mode == "noTTA" else ("a", "s", "d"))}}
        if mode == "noTTA":
            arrays.update({f"val_{k}": v.cpu().numpy().astype(np.float32) for k, v in cal.items()})
            arrays.update({f"cal_{k}": v.cpu().numpy().astype(np.float32) for k, v in cal_in.items()})
        np.savez_compressed(f"{out_dir}/scores/{stem}.npz", **arrays)
        json.dump(r, open(f"{out_dir}/{stem}.json", "w"))
        if log:
            log(f"{r['tag']:14s} {cfg.train_entity}->{te_name} s{cfg.seed}  fdAUROC={r.get('fd_in_auroc', float('nan')):.3f}  "
                f"fdF1={r.get('fd_in_f1', float('nan')):.3f}  upd={st['n_updates']}  leak={st['anomaly_leak_rate']:.3f}")


def disp2_cfgs(name):
    """DISP2_<X>[_quick]: the plain-backbone configurations of DISP_<X>."""
    base, cfgs = disp_cfgs(name.replace("DISP2_", "DISP_", 1))
    return "DISP2_" + base[len("DISP_"):], [c for c in cfgs if c.tag == "dispP"]


def run_campaign_disp2(name, worker=None, log=None):
    base, cfgs = disp2_cfgs(name)
    if worker: cfgs = cfgs[worker[0]::worker[1]]
    out = f"{ROOT}/{REV}/{base}"; os.makedirs(f"{out}/scores", exist_ok=True)
    done = failed = 0
    for cfg in tqdm(cfgs, desc=f"{name} {worker or ''}"):
        te = cfg.test_entity or cfg.train_entity
        fns = [f"{out}/{cfg.tag}_{m}__{cfg.train_entity}__{te}__s{cfg.seed}.json" for m in DISP2_MODES]
        if all(os.path.exists(f) for f in fns): done += 1; continue
        try:
            run_experiment_disp2(cfg, out, log=log or tqdm.write); done += 1
        except Exception as e:
            failed += 1; tqdm.write(f"FAILED {cfg.tag} {cfg.train_entity}->{te} s{cfg.seed}: {e!r}")
    print(f"{name}: {done}/{len(cfgs)} trained models evaluated, {failed} failed")


DISP2_ALL = ("DISP2_MSL", "DISP2_SMAP", "DISP2_SMD", "DISP2_shift", "DISP2_GAS", "DISP2_GAS_NH3", "DISP2_SWaT51")


# --- R2 review: the same residual summaries on a second reconstruction network --------------------------------------
DISP3_SEEDS = (0, 1, 2, 3, 4)
DISP3_ALL = ("DISP3_LSTM_MSL", "DISP3_LSTM_SMAP", "DISP3_LSTM_SMD")


def disp3_cfgs(name):
    """DISP3_LSTM_<X>: the DISP2_<X> configurations with the LSTM encoder-decoder, seeds 0-4."""
    ds = name.split("_")[-1]
    base, cfgs = disp2_cfgs(f"DISP2_{ds}")
    out = []
    for c in cfgs:
        if c.seed in DISP3_SEEDS:
            c.arch = "lstm"; c.tag = "dispL"; c.mask = 0; out.append(c)
    return f"DISP3_LSTM_{ds}", out


def run_campaign_disp3(name, worker=None, log=None):
    base, cfgs = disp3_cfgs(name)
    if worker: cfgs = cfgs[worker[0]::worker[1]]
    out = f"{ROOT}/{REV}/{base}"; os.makedirs(f"{out}/scores", exist_ok=True)
    done = failed = 0
    for cfg in tqdm(cfgs, desc=f"{name} {worker or ''}"):
        te = cfg.test_entity or cfg.train_entity
        if os.path.exists(f"{out}/{cfg.tag}_noTTA__{cfg.train_entity}__{te}__s{cfg.seed}.json"): done += 1; continue
        try:
            run_experiment_disp2(cfg, out, log=log or tqdm.write, modes=("noTTA",)); done += 1
        except Exception as e:
            failed += 1; tqdm.write(f"FAILED {cfg.tag} {cfg.train_entity}->{te} s{cfg.seed}: {e!r}")
    print(f"{name}: {done}/{len(cfgs)} trained models evaluated, {failed} failed")


def pilot_disp3(ds="SMD", entity=None, epochs=None):
    """Time one LSTM model (seed 0) on one entity; written to results_rev/pilot3/."""
    out = f"{ROOT}/{REV}/pilot3"; os.makedirs(f"{out}/scores", exist_ok=True)
    cfgs = disp3_cfgs(f"DISP3_LSTM_{ds}")[1]
    cfg = [c for c in cfgs if c.seed == 0 and (entity is None or c.train_entity == entity)][0]
    if epochs: cfg.epochs = epochs
    t0 = time.time(); run_experiment_disp2(cfg, out, modes=("noTTA",)); return cfg.train_entity, time.time() - t0


def smoke_disp2(entity="T-9", epochs=2):
    """About a minute: one MSL channel, all four online modes, written to results_rev/smoke2/."""
    out = f"{ROOT}/{REV}/smoke2"; os.makedirs(f"{out}/scores", exist_ok=True)
    cfg = [c for c in disp2_cfgs("DISP2_MSL")[1] if c.train_entity == entity and c.seed == 0][0]
    cfg.epochs = epochs; run_experiment_disp2(cfg, out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="MVD revision campaigns")
    ap.add_argument("--campaign", nargs="+",
                    default=["DISP_GAS", "DISP_GAS_NH3", "DISP_SWaT51"])
    ap.add_argument("--worker", type=int, nargs=2, default=None, metavar=("K", "N"))
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per process (keeps the computer responsive)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for nm in a.campaign:
        fn = run_campaign_disp3 if nm.startswith("DISP3") else run_campaign_disp2 if nm.startswith("DISP2") else run_campaign_disp if nm.startswith("DISP") else run_campaign_rev
        fn(nm, worker=tuple(a.worker) if a.worker else None)
