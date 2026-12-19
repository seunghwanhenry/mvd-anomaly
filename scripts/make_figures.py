"""Figures 2-4 of the paper, redrawn from the per-run result tables in results/ (Fig. 1 is a schematic).

Usage:  python scripts/make_figures.py [RESULTS_DIR] [OUT_DIR]
  RESULTS_DIR   folder with runs_DISP_SMD.csv, runs_DISP_MSL.csv, runs_DISP_SMAP.csv, runs_DISP_shift.csv,
                runs_SMD.csv, runs_MSL.csv, runs_SMAP.csv   (default: results/ of this repository)
  OUT_DIR       where fig2.pdf, fig3.pdf, fig4.pdf are written (default: figures/ of this repository)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

here = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else here.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})
DS = ["SMD", "MSL", "SMAP"]
COL = {"SMD": "#1f5fa8", "MSL": "#c46a00", "SMAP": "#5a5a5a"}
MK = {"SMD": "o", "MSL": "s", "SMAP": "^"}
D = {ds: pd.read_csv(R / f"runs_DISP_{ds}.csv") for ds in DS}
MV = {ds: pd.read_csv(R / f"runs_{ds}.csv") for ds in DS}


def ent(d, tag, cols):
    return d[d.tag == tag].groupby("train_entity")[cols].mean()


def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def scatter_panel(ax, src, a, b, lim, ticks):
    for ds in DS:
        ax.scatter(src[ds][a], src[ds][b], s=13, marker=MK[ds], facecolor="none" if ds == "SMAP" else COL[ds],
                   edgecolor=COL[ds], linewidth=0.8, label=ds, zorder=3)
    ax.plot(lim, lim, color="#9a9a9a", lw=0.8, ls="--", zorder=1)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal"); ax.set_xticks(ticks); ax.set_yticks(ticks)


# Figure 2: per-entity AUROC
p2 = {ds: ent(D[ds], "dispP_noTTA", ["rec_auroc", "fd_auroc"]) for ds in DS}
m2 = {ds: ent(D[ds], "dispM_noTTA", ["u_auroc", "d_auroc"]) for ds in DS}
n_a = int(sum((p2[ds].fd_auroc > p2[ds].rec_auroc).sum() for ds in DS))
n_b = int(sum((m2[ds].d_auroc > m2[ds].u_auroc).sum() for ds in DS))
fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.6))
lim, ticks = (-0.03, 1.03), [0, 0.25, 0.5, 0.75, 1.0]
scatter_panel(axs[0], p2, "rec_auroc", "fd_auroc", lim, ticks)
axs[0].set_xlabel("AUROC, reconstruction error"); axs[0].set_ylabel("AUROC, fused score")
axs[0].set_title(f"Fused score higher on\n{n_a} of 109 entities"); axs[0].legend(loc="lower right", handletextpad=0.2)
scatter_panel(axs[1], m2, "u_auroc", "d_auroc", lim, ticks)
axs[1].set_xlabel("AUROC, masked-view disagreement"); axs[1].set_ylabel("AUROC, residual dispersion")
axs[1].set_title(f"Dispersion higher than MVD\non {n_b} of 109 entities")
letter(axs[0], "a"); letter(axs[1], "b"); fig.tight_layout(w_pad=2.0); fig.savefig(OUT / "fig2.pdf"); plt.close(fig)

# Figure 3: AUROC of candidate second scores (mean over entities, t 95% CI)
SIG = [("d", "Residual dispersion d (proposed)"), ("u_fix_auroc", "Fixed residual, random masks"), ("u_auroc", "Masked-view disagreement u"),
       ("m_mask_auroc", "Mean masked-cell error"), ("rec_auroc", "Reconstruction error s"), ("u_same_auroc", "Same cells, varied context"),
       ("v_pred_auroc", "Prediction variance")]
fig, axs = plt.subplots(1, 3, figsize=(5.2, 2.35), sharey=True)
ypos = np.arange(len(SIG))[::-1]
for ax, ds in zip(axs, DS):
    e = ent(MV[ds], "gate_noTTA", [k for k, _ in SIG if k != "d"]).join(ent(D[ds], "dispM_noTTA", ["d_auroc"]).rename(columns={"d_auroc": "d"}))
    n = len(e); lo, hi = [], []
    for y, (k, lab) in zip(ypos, SIG):
        m = e[k].mean(); h = stats.t.ppf(0.975, n - 1) * e[k].std(ddof=1) / np.sqrt(n); lo.append(m - h); hi.append(m + h)
        foc = k == "d"
        ax.errorbar(m, y, xerr=h, fmt="o", ms=4.5 if foc else 3.5, color="#1f5fa8" if foc else "#6B6B6B",
                    mfc="#1f5fa8" if foc else "white", elinewidth=0.9, capsize=0, zorder=3)
    pad = 0.06 * (max(hi) - min(lo)); ax.set_xlim(min(lo) - pad, max(hi) + pad); ax.set_ylim(-0.6, len(SIG) - 0.4)
    ax.set_title(f"{ds} (n = {n})"); ax.xaxis.set_major_locator(plt.MaxNLocator(3))
axs[0].set_yticks(ypos); axs[0].set_yticklabels([lab for _, lab in SIG])
for ax in axs[1:]:
    ax.tick_params(axis="y", length=0)
fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1)); fig.text(0.62, 0.015, "AUROC (mean over entities, 95% CI)", ha="center", fontsize=8)
fig.savefig(OUT / "fig3.pdf"); plt.close(fig)

# Figure 4: leak rate per entity; cross-machine F1 per pair
lk = {ds: ent(D[ds], "dispP_gate_s", ["anomaly_leak_rate"]).join(ent(D[ds], "dispP_gate_d", ["anomaly_leak_rate"]), lsuffix="_s", rsuffix="_d") for ds in DS}
dl = pd.concat([lk[ds].anomaly_leak_rate_d - lk[ds].anomaly_leak_rate_s for ds in DS])
sh = pd.read_csv(R / "runs_DISP_shift.csv").groupby(["tag", "train_entity"])[["fd_in_f1"]].mean()
f0, f1 = sh.loc["dispP_noTTA"].fd_in_f1, sh.loc["dispP_gate_d"].fd_in_f1; df = f1 - f0
fig, axs = plt.subplots(1, 2, figsize=(4.85, 2.6))
for ds in DS:
    axs[0].scatter(lk[ds].anomaly_leak_rate_s, lk[ds].anomaly_leak_rate_d, s=13, marker=MK[ds], facecolor="none" if ds == "SMAP" else COL[ds],
                   edgecolor=COL[ds], linewidth=0.8, label=ds, zorder=3)
axs[0].plot(lim, lim, color="#9a9a9a", lw=0.8, ls="--", zorder=1); axs[0].set_xlim(*lim); axs[0].set_ylim(*lim); axs[0].set_aspect("equal")
axs[0].set_xticks(ticks); axs[0].set_yticks(ticks); axs[0].legend(loc="upper left", handletextpad=0.2)
axs[0].set_xlabel("Leak rate, fixed threshold"); axs[0].set_ylabel("Leak rate, dispersion gate")
axs[0].set_title(f"Lower on {(dl < 0).sum()}, higher on {(dl > 0).sum()},\nequal on {(dl == 0).sum()} of {len(dl)} entities")
hi2 = max(f0.max(), f1.max()) * 1.06
axs[1].scatter(f0, f1, s=16, color="#1f5fa8", zorder=3); axs[1].plot((0, hi2), (0, hi2), color="#9a9a9a", lw=0.8, ls="--", zorder=1)
axs[1].set_xlim(-0.01, hi2); axs[1].set_ylim(-0.01, hi2); axs[1].set_aspect("equal")
axs[1].set_xlabel("F1@τ, no adaptation"); axs[1].set_ylabel("F1@τ, gated adaptation")
axs[1].set_title(f"Higher on {(df > 0).sum()}, equal on {(df == 0).sum()},\nlower on {(df < 0).sum()} of {len(df)} pairs")
letter(axs[0], "a"); letter(axs[1], "b"); fig.tight_layout(w_pad=1.6); fig.savefig(OUT / "fig4.pdf"); plt.close(fig)
print("written:", OUT)
