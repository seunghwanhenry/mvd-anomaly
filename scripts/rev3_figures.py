"""Figs. 1 and 5 of the second revision (Fig. 1 redrawn, Fig. 5 new).

Usage:  python scripts/rev3_figures.py [ROOT] [OUT_DIR]
  ROOT     repository root after a full run (default: this script's parent folder). Fig. 5 reads
           data/SMAP/A-7_test.npy, data/SMAP/A-7_test_label.npy (scripts/prepare_data.py),
           results_rev/DISP2_SMAP/scores/dispP_noTTA__A-7__A-7__s0.npz (DISP2_SMAP campaign) and
           results/rev2/per_entity_proposed.csv.
  OUT_DIR  where Fig1.pdf and Fig5.pdf are written (default: figures/)
Fig. 1 is a schematic with two synthetic residual maps and needs no data.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal", "axes.titlelocation": "left",
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})

# ---------------- Fig. 1: method schematic ----------------
rng = np.random.default_rng(3)
base_map = rng.exponential(1.0, size=(24, 14)); diffuse = base_map / base_map.mean()
conc = rng.exponential(0.25, size=(24, 14)); idx = rng.choice(24 * 14, 10, replace=False)
conc.flat[idx] += rng.uniform(6, 12, 10); conc = conc / conc.mean()
fig = plt.figure(figsize=(5.2, 3.1))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, 1); ov.set_ylim(0, 1); ov.axis("off")


def box(x, y, w, h, text, fc="#f2f2f2", ec="#6B6B6B"):
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=ec, lw=0.8))
    ov.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ov.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#444444", shrinkA=0, shrinkB=0, mutation_scale=7))


Y1, H1, Y2, H2 = 0.80, 0.15, 0.50, 0.17
box(0.01, Y1, 0.15, H1, "Test window\n$\\mathbf{X}_i$ ($L\\times C$)")
box(0.21, Y1, 0.19, H1, "Reconstruction\nnetwork $g_\\theta$ (offline)")
box(0.45, Y1, 0.19, H1, "Residual map\n$e_{i,t,c}=(x-\\hat{x})^2$")
box(0.70, Y1 + 0.08, 0.29, 0.07, "Mean: $s_i$; last step: $a_{i,L}$")
box(0.70, Y1, 0.29, 0.07, "Dispersion: $d_i$ = SD of $e_{i,t,c}$", fc="#dce8f5", ec="#1f5fa8")
arrow(0.16, Y1 + H1 / 2, 0.21, Y1 + H1 / 2); arrow(0.40, Y1 + H1 / 2, 0.45, Y1 + H1 / 2)
arrow(0.64, Y1 + H1 / 2, 0.70, Y1 + 0.115); arrow(0.64, Y1 + H1 / 2, 0.70, Y1 + 0.035)
box(0.17, Y2, 0.38, H2, "Alarm score at the window's last step\n$f_i=a_{i,L}/\\tau_0+\\lambda\\,d_i/d_{\\mathrm{thr}}$\nalarm if $f_i>\\tau_f$")
box(0.60, Y2, 0.39, H2, "Update gate (optional)\n$q_i=1[s_i\\leq\\tau_k]\\cdot 1[d_i\\leq d_{\\mathrm{thr}}]$\nlast-layer step on admitted windows")
arrow(0.80, Y1, 0.40, Y2 + H2); arrow(0.84, Y1, 0.80, Y2 + H2)
ov.text(0.17, Y2 - 0.045, r"$\tau_0,\ d_{\mathrm{thr}},\ \tau_f$: training quantiles", fontsize=7, ha="left", va="center", color="#6B6B6B")
ov.text(0.17, Y2 - 0.095, r"$\tau_k$: running quantile of earlier window means $s$ that passed $d \leq d_{\mathrm{thr}}$", fontsize=7, ha="left", va="center", color="#6B6B6B")
ov.text(0.01, 0.33, "Why the spread matters (synthetic residual maps)", fontsize=8, ha="left", va="center")
for k, (mp, ttl) in enumerate(((diffuse, "Error spread evenly"), (conc, "Error in a few cells"))):
    a = fig.add_axes([0.04 + 0.25 * k, 0.03, 0.13, 0.20]); a.imshow(mp.T, cmap="Greys", vmin=0, vmax=5.0, aspect="auto", interpolation="nearest")
    a.set_xticks([]); a.set_yticks([]); [s.set_visible(True) for s in a.spines.values()]
    ov.text(0.04 + 0.25 * k, 0.265, ttl, fontsize=7, ha="left", va="center")
ov.text(0.56, 0.14, "Both maps have the same mean residual $s_i$.\nDispersion $d_i$ is higher in the map whose\nerror sits in a few cells.", fontsize=7, ha="left", va="center", linespacing=1.35)
fig.savefig(OUT / "Fig1.pdf"); plt.close(fig)

# ---------------- Fig. 5: failure cases ----------------
try:
    x = np.load(root / "data" / "SMAP" / "A-7_test.npy"); lab = np.load(root / "data" / "SMAP" / "A-7_test_label.npy").reshape(-1)
    z = np.load(root / "results_rev" / "DISP2_SMAP" / "scores" / "dispP_noTTA__A-7__A-7__s0.npz")
except FileNotFoundError as e:
    sys.exit(f"Fig. 5 needs the prepared data and the DISP2_SMAP scores: {e}")
tau0 = float(np.quantile(z["val_s"], 0.99)); dn = float(np.quantile(z["val_d"], 0.95))
f = z["a"] / tau0 + 2 * z["d"] / dn; t = np.arange(len(f)) + 99            # array index 0 = window ending at time L - 1
thr = float(np.quantile(z["cal_a"] / tau0 + 2 * z["cal_d"] / dn, 0.99))
keep = t >= 100; t, f = t[keep], f[keep]
pe = pd.read_csv(root / "results" / "rev2" / "per_entity_proposed.csv")
w = pe[pe["mode"] == "noTTA"].pivot_table(index=["dataset", "entity"], columns="score", values="auroc").reset_index()
seg = np.flatnonzero(np.diff(np.r_[0, lab, 0])); a0, b0 = seg[0], seg[1]
COL = {"SMD": "#1f5fa8", "MSL": "#c46a00", "SMAP": "#5a5a5a"}; MK = {"SMD": "o", "MSL": "s", "SMAP": "^"}
fig = plt.figure(figsize=(4.95, 2.75))
gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], hspace=0.14, wspace=0.55)
ax0 = fig.add_subplot(gs[0, 0]); ax1 = fig.add_subplot(gs[1, 0], sharex=ax0); ax2 = fig.add_subplot(gs[:, 1])
for ax in (ax0, ax1): ax.axvspan(a0, b0, color="#e8b4b4", alpha=0.45, lw=0, zorder=0)
ax0.plot(np.arange(len(x)), x[:, 0], color="#333333", lw=0.5); ax0.set_ylabel("Telemetry"); ax0.tick_params(labelbottom=False)
ax0.set_title("A-7: quieter signal, lower score\nin the labeled anomaly (shaded)")
ax1.plot(t, f, color="#1f5fa8", lw=0.5); ax1.axhline(thr, color="#6B6B6B", lw=0.8, ls="--")
ax1.set_yscale("log"); ax1.set_ylabel("Fused score"); ax1.set_xlabel("Test time step"); ax1.set_xticks([0, 4000, 8000])
for ds in ("SMD", "MSL", "SMAP"):
    g = w[w.dataset == ds]
    ax2.scatter(g["a+d"], g["rel"], s=12, marker=MK[ds], facecolor="none" if ds == "SMAP" else COL[ds], edgecolor=COL[ds], lw=0.8, zorder=3)
ax2.axvline(0.5, color="#9a9a9a", lw=0.8, ls="--"); ax2.axhline(0.5, color="#9a9a9a", lw=0.8, ls="--")
ax2.set_xlim(-0.03, 1.03); ax2.set_ylim(-0.03, 1.03); ax2.set_aspect("equal"); ax2.set_xticks([0, 0.5, 1]); ax2.set_yticks([0, 0.5, 1])
ax2.set_xlabel("AUROC, fused score"); ax2.set_ylabel("AUROC, d/(s+ε)")
n_q = int(((w["a+d"] < 0.5) & (w["rel"] >= 0.5)).sum())
ax2.set_title(f"{n_q} entities: fused < 0.5,\nd/(s+ε) ≥ 0.5")
h = [Line2D([], [], ls="", marker=MK[ds], ms=4, mfc="none" if ds == "SMAP" else COL[ds], mec=COL[ds], label=ds) for ds in ("SMD", "MSL", "SMAP")]
fig.legend(handles=h, loc="lower right", ncol=3, bbox_to_anchor=(0.99, -0.06), handletextpad=0.2, columnspacing=0.8)
for ax, letter, dx, dy in ((ax0, "a", -0.2, 1.05), (ax2, "b", -0.45, 1.02)):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
fig.savefig(OUT / "Fig5.pdf"); plt.close(fig)
print("written", OUT / "Fig1.pdf", OUT / "Fig5.pdf")
