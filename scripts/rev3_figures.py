"""Fig. 5 of the manuscript (failure cases). Fig. 1 is a draw.io diagram: figures/Fig1.drawio, made by scripts/make_fig1_drawio.py.

Usage:  python scripts/rev3_figures.py [ROOT] [OUT_DIR]
  ROOT     repository root after a full run (default: this script's parent folder). Fig. 5 reads
           data/SMAP/A-7_test.npy, data/SMAP/A-7_test_label.npy (scripts/prepare_data.py),
           results_rev/DISP2_SMAP/scores/dispP_noTTA__A-7__A-7__s0.npz (DISP2_SMAP campaign) and
           results/rev2/per_entity_proposed.csv.
  OUT_DIR  where Fig5.pdf is written (default: figures/)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal", "axes.titlelocation": "left",
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})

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
inA = (t >= a0) & (t < b0); hit = inA & (f > thr)
w = w[w.dataset.isin(["SMD", "MSL", "SMAP"])]
COL = {"SMD": "#1f5fa8", "MSL": "#c46a00", "SMAP": "#5a5a5a"}; MK = {"SMD": "o", "MSL": "s", "SMAP": "^"}
fig = plt.figure(figsize=(4.95, 3.45))
gs = fig.add_gridspec(3, 2, width_ratios=[1.7, 1], height_ratios=[1, 1, 1.05], hspace=0.62, wspace=0.55)
ax0 = fig.add_subplot(gs[0, 0]); ax1 = fig.add_subplot(gs[1, 0], sharex=ax0); ax3 = fig.add_subplot(gs[2, 0]); ax2 = fig.add_subplot(gs[:, 1])
for ax in (ax0, ax1): ax.axvspan(a0, b0, color="#e8b4b4", alpha=0.45, lw=0, zorder=0)
ax0.plot(np.arange(len(x)), x[:, 0], color="#333333", lw=0.5); ax0.set_ylabel("Telemetry"); ax0.tick_params(labelbottom=False)
ax0.set_title("A-7: quieter signal and lower score\nin the labeled anomaly (shaded)")
ax1.plot(t, f, color="#1f5fa8", lw=0.5); ax1.axhline(thr, color="#6B6B6B", lw=0.8, ls="--")
ax1.set_yscale("log"); ax1.set_ylabel("Fused\nscore"); ax1.set_xticks([0, 4000, 8000]); ax1.set_xlabel("Test time step", labelpad=1)
zm = (t >= 6150) & (t <= 6350)
ax3.axvspan(a0, 6350, color="#e8b4b4", alpha=0.45, lw=0, zorder=0)
ax3.plot(t[zm], f[zm], color="#1f5fa8", lw=0.7); ax3.axhline(thr, color="#6B6B6B", lw=0.8, ls="--")
ax3.plot(t[hit & zm], f[hit & zm], ls="", marker="o", ms=3.2, mfc="#8c1d18", mec="#8c1d18", zorder=4)
ax3.set_xlim(6150, 6350); ax3.set_xticks([6150, 6200, 6250, 6300, 6350]); ax3.set_ylabel("Fused\nscore"); ax3.set_xlabel("Test time step (onset)", labelpad=1)
top = max(4.4, float(f[zm].max()) * 1.25); ax3.set_ylim(0, top)
ax3.text(6153, top * 0.97, f"dashed: threshold {thr:.2f}", ha="left", va="top", fontsize=7, color="#6B6B6B")
for ds in ("SMD", "MSL", "SMAP"):
    g = w[w.dataset == ds]
    ax2.scatter(g["a+d"], g["rel"], s=12, marker=MK[ds], facecolor="none" if ds == "SMAP" else COL[ds], edgecolor=COL[ds], lw=0.8, zorder=3)
ax2.axvline(0.5, color="#9a9a9a", lw=0.8, ls="--"); ax2.axhline(0.5, color="#9a9a9a", lw=0.8, ls="--")
ax2.set_xlim(-0.03, 1.03); ax2.set_ylim(-0.03, 1.03); ax2.set_aspect("equal"); ax2.set_xticks([0, 0.5, 1]); ax2.set_yticks([0, 0.5, 1])
ax2.set_xlabel("AUROC, fused score"); ax2.set_ylabel("AUROC, d/(s+ε)"); ax2.set_title("Per-entity AUROC")
h = [Line2D([], [], ls="", marker=MK[ds], ms=4, mfc="none" if ds == "SMAP" else COL[ds], mec=COL[ds], label=ds) for ds in ("SMD", "MSL", "SMAP")]
fig.legend(handles=h, loc="lower right", ncol=3, bbox_to_anchor=(0.99, -0.02), handletextpad=0.2, columnspacing=0.8)
for ax, letter, dx, dy in ((ax0, "a", -0.2, 1.05), (ax2, "b", -0.45, 1.02)):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
fig.savefig(OUT / "Fig5.pdf"); plt.close(fig)
print("written", OUT / "Fig5.pdf")
