"""Figures 1-4 of the revised manuscript.

Usage:  python scripts/rev2_figures.py [ANALYSIS_DIR] [OUT_DIR]
  ANALYSIS_DIR  folder with per_entity_proposed.csv, per_run_proposed.csv, mvd_controls_common.csv, F3_signals.csv
                (default: results/rev2 beside this script's folder; results_rev/rev2_analysis after a full run)
  OUT_DIR       where Fig1.pdf ... Fig4.pdf are written (default: figures/)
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

root = Path(__file__).resolve().parent.parent
A = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results" / "rev2"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "axes.titleweight": "normal", "xtick.direction": "out", "ytick.direction": "out",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})
DS = ["SMD", "MSL", "SMAP"]
COL = {"SMD": "#1f5fa8", "MSL": "#c46a00", "SMAP": "#5a5a5a"}
MK = {"SMD": "o", "MSL": "s", "SMAP": "^"}
r = lambda f: pd.read_csv(A / f)
pe, mv, f3, pr = r("per_entity_proposed.csv"), r("mvd_controls_common.csv"), r("F3_signals.csv"), r("per_run_proposed.csv")
S = lambda ds, mode, sc, col: pe[(pe.dataset == ds) & (pe["mode"] == mode) & (pe.score == sc)].set_index("entity")[col]
me = mv.groupby(["dataset", "entity"]).mean(numeric_only=True).reset_index()


def letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def scat(ax, xs, ys, lim, ticks):
    for ds in DS:
        ax.scatter(xs[ds], ys[ds].reindex(xs[ds].index), s=12, marker=MK[ds], facecolor="none" if ds == "SMAP" else COL[ds],
                   edgecolor=COL[ds], linewidth=0.8, label=ds, zorder=3)
    ax.plot(lim, lim, color="#9a9a9a", lw=0.8, ls="--", zorder=1)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal"); ax.set_xticks(ticks); ax.set_yticks(ticks)


def cnt(xs, ys):
    d = pd.concat([ys[ds].reindex(xs[ds].index) - xs[ds] for ds in DS])
    return int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()), len(d)


# Figure 1: schematic with two synthetic residual maps of equal mean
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
ov.text(0.17, Y2 - 0.055, r"$\tau_0,\ d_{\mathrm{thr}},\ \tau_f$: training quantiles;  $\tau_k$: quantile of gate-admitted scores", fontsize=7, ha="left", va="center", color="#6B6B6B")
ov.text(0.01, 0.36, "Why the spread matters (synthetic residual maps)", fontsize=8, ha="left", va="center")
for k, (mp, ttl) in enumerate(((diffuse, "Error spread evenly"), (conc, "Error in a few cells"))):
    a = fig.add_axes([0.04 + 0.25 * k, 0.03, 0.13, 0.22]); a.imshow(mp.T, cmap="Greys", vmin=0, vmax=5.0, aspect="auto", interpolation="nearest")
    a.set_xticks([]); a.set_yticks([]); [s.set_visible(True) for s in a.spines.values()]
    ov.text(0.04 + 0.25 * k, 0.29, ttl, fontsize=7, ha="left", va="center")
ov.text(0.56, 0.15, "Both maps have the same mean residual $s_i$.\nOnly the dispersion $d_i$ separates them: it\nis high when the error sits in a few sensors\nor time steps of the window.", fontsize=7, ha="left", va="center", linespacing=1.35)
fig.savefig(OUT / "Fig1.pdf"); plt.close(fig)

# Figure 2: per-entity AUROC
lim, ticks = (-0.03, 1.03), [0, 0.25, 0.5, 0.75, 1.0]
xa = {ds: S(ds, "noTTA", "a", "auroc") for ds in DS}; ya = {ds: S(ds, "noTTA", "a+d", "auroc") for ds in DS}
xb = {ds: me[me.dataset == ds].set_index("entity").u_auroc for ds in DS}; yb = {ds: me[me.dataset == ds].set_index("entity").d_auroc for ds in DS}
na, nb = cnt(xa, ya), cnt(xb, yb)
fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.65))
scat(axs[0], xa, ya, lim, ticks); axs[0].legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)
axs[0].set_xlabel("AUROC, last-step error a"); axs[0].set_ylabel("AUROC, fused score"); axs[0].set_title(f"Fused score higher on\n{na[0]} of {na[3]} entities")
scat(axs[1], xb, yb, lim, ticks)
axs[1].set_xlabel("AUROC, masked-view disagreement"); axs[1].set_ylabel("AUROC, residual dispersion"); axs[1].set_title(f"Dispersion higher than MVD\non {nb[0]} of {nb[3]} entities")
letter(axs[0], "a"); letter(axs[1], "b"); fig.tight_layout(w_pad=2.0); fig.savefig(OUT / "Fig2.pdf"); plt.close(fig)

# Figure 3: AUROC of candidate second scores, mean over entities with t-based 95% CI
SIG = [("d", "Residual dispersion d"), ("u_fix", "Fixed residual, random masks"), ("u", "Masked-view disagreement u"), ("m_mask", "Mean masked-entry error"),
       ("a", "Last-step error a"), ("u_same", "Same entries, varied context"), ("v_pred", "Prediction variance")]
fig, axs = plt.subplots(1, 3, figsize=(5.16, 2.3), sharey=True); ypos = np.arange(len(SIG))[::-1]
for ax, ds in zip(axs, DS):
    g = f3[f3.dataset == ds].set_index("signal"); lo, hi = [], []
    for y, (k, lab) in zip(ypos, SIG):
        m, h = g.loc[k, "mean"], g.loc[k, "ci95"]; lo.append(m - h); hi.append(m + h); foc = k == "d"
        ax.errorbar(m, y, xerr=h, fmt="o", ms=4.5 if foc else 3.5, color="#1f5fa8" if foc else "#6B6B6B", mfc="#1f5fa8" if foc else "white",
                    elinewidth=0.9, capsize=0, zorder=3)
    pad = 0.06 * (max(hi) - min(lo)); ax.set_xlim(min(lo) - pad, max(hi) + pad); ax.set_ylim(-0.6, len(SIG) - 0.4)
    ax.set_title(f"{ds} (n = {int(g['n'].iloc[0])})"); ax.xaxis.set_major_locator(plt.MaxNLocator(3))
axs[0].set_yticks(ypos); axs[0].set_yticklabels([lab for _, lab in SIG])
for ax in axs[1:]:
    ax.tick_params(axis="y", length=0)
fig.tight_layout(w_pad=0.6, rect=(0, 0.045, 1, 1)); fig.text(0.64, 0.01, "AUROC (mean over entities, 95% CI)", ha="center", fontsize=8)
fig.savefig(OUT / "Fig3.pdf"); plt.close(fig)

# Figure 4: leak rate per entity under the three update rules; F1 per cross-machine pair
lim, ticks = (-0.03, 1.03), [0, 0.5, 1.0]
xs = {ds: S(ds, "gate_s", "a+d", "anomaly_leak_rate") for ds in DS}; ysd = {ds: S(ds, "gate_sd", "a+d", "anomaly_leak_rate") for ds in DS}
yd = {ds: S(ds, "gate_d", "a+d", "anomaly_leak_rate") for ds in DS}
c1, c2 = cnt(xs, ysd), cnt(ysd, yd)
sh = pr[(pr.campaign == "DISP2_shift") & (pr.score == "a+d")].groupby(["entity", "test_entity", "mode"]).f1.mean().unstack()
f0, f1 = sh["noTTA"], sh["gate_d"]; dd = f1 - f0; c3 = (int((dd > 0).sum()), int((dd < 0).sum()), int((dd == 0).sum()), len(dd))
fig, axs = plt.subplots(1, 3, figsize=(4.82, 2.3))
scat(axs[0], xs, ysd, lim, ticks); axs[0].set_xlabel("Fixed τ$_0$"); axs[0].set_ylabel("τ$_0$ + dispersion"); axs[0].set_title(f"Leak: lower on {c1[1]},\nhigher on {c1[0]}")
scat(axs[1], ysd, yd, lim, ticks); axs[1].set_xlabel("τ$_0$ + dispersion"); axs[1].set_ylabel("τ$_k$ + dispersion"); axs[1].set_title(f"Leak: lower on {c2[1]},\nhigher on {c2[0]}")
hi2 = 0.78
axs[2].scatter(f0, f1, s=13, color="#1f5fa8", zorder=3); axs[2].plot((0, hi2), (0, hi2), color="#9a9a9a", lw=0.8, ls="--", zorder=1)
axs[2].set_xlim(-0.02, hi2); axs[2].set_ylim(-0.02, hi2); axs[2].set_aspect("equal"); axs[2].set_xticks([0, 0.35, 0.7]); axs[2].set_yticks([0, 0.35, 0.7])
axs[2].set_xlabel("No adaptation"); axs[2].set_ylabel("Gated adaptation"); axs[2].set_title(f"F1@τ: higher on {c3[0]},\nlower on {c3[1]}")
for ax, l in zip(axs, "abc"):
    letter(ax, l, dx=-0.3)
h = [Line2D([], [], ls="", marker=MK[ds], ms=4, mfc="none" if ds == "SMAP" else COL[ds], mec=COL[ds], label=ds) for ds in DS]
fig.tight_layout(w_pad=2.0, rect=(0, 0.06, 1, 1))
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.36, -0.01), handletextpad=0.2, columnspacing=1.2)
fig.savefig(OUT / "Fig4.pdf"); plt.close(fig)
print("written:", OUT, "| counts", na, nb, c1, c2, c3)
