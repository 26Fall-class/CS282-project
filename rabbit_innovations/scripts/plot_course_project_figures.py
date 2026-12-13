"""Generate 3 publication-quality figures for the RABBiT course project."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EXP1_DIR = Path(__file__).resolve().parent.parent / "outputs/exp1_pt_uds"
EXP2_DIR = Path(__file__).resolve().parent.parent / "outputs/exp2_sr_adafs"
FIG_DIR = Path(__file__).resolve().parent.parent / "outputs/course_project_figures"

ROI_GROUPS = [
    "aud_primary", "aud_belt", "stg_sts", "posterior_temp",
    "angular_gyrus", "supramarginal", "ifg", "mfg_dlpfc", "mpfc_tom",
]
ROI_SHORT = [
    "Aud\nPrim", "Aud\nBelt", "STG/\nSTS", "Post.\nTemp",
    "Ang.\nGyrus", "SMG", "IFG", "MFG/\ndLPFC", "mPFC/\nToM",
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_fig1(exp1: dict) -> Path:
    diag = exp1["phase_diagnostic"]
    sweep = diag["sweep"]
    xs = [d["delta_seconds"] for d in sweep]
    ys = [d["val_lang20"] for d in sweep]
    orig = diag["orig_norm_pe_val_lang20"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel (a): Zero-shot phase diagnostic curve
    ax1.plot(xs, ys, "-o", color="#1f77b4", lw=2.2, ms=5.5, label="Right-aligned PE + $\\Delta\\tau$")
    ax1.axhline(orig, color="#666666", ls="--", lw=1.4, label=f"Original stretched PE ({orig:.4f})")

    idx0 = xs.index(0.0)
    idx_best = int(np.argmax(ys))
    ax1.scatter([xs[idx0]], [ys[idx0]], color="#d62728", s=75, zorder=5, label=f"Fixed $\\Delta\\tau=0$ ({ys[idx0]:.4f})")
    ax1.scatter([xs[idx_best]], [ys[idx_best]], color="#2ca02c", marker="*", s=165, zorder=6,
                label=f"Peak $\\Delta\\tau={xs[idx_best]:+.1f}$s ({ys[idx_best]:.4f}, +10.0%)")

    dt_j8 = exp1["LTPE_Joint8"]["train"]["learned_delta_frames"] / 50.0
    dt_uds = exp1["LTPE_UDS_RABBiT"]["train"]["learned_delta_frames"] / 50.0
    ax1.axvline(dt_j8, color="#ff7f0e", ls=":", lw=1.9, label=f"LTPE_Joint8 learned ({dt_j8:+.2f}s)")
    ax1.axvline(dt_uds, color="#9467bd", ls="-.", lw=1.7, label=f"LTPE_UDS learned ({dt_uds:+.2f}s)")

    ax1.set_xlabel("Physical Time Phase Shift $\\Delta\\tau$ (s)")
    ax1.set_ylabel("Moth VAL Language-20 Pearson $r$")
    ax1.set_title("(a) Zero-Shot Cross-TR Phase Offset Diagnostic (Moth VAL)")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93)

    # Panel (b): Cross-dataset Pareto frontier (non-overlapping label offsets)
    pts = [
        ("Friends_PT", "Friends PT\n(Baseline)", "#555555", "s", (-10, 10)),
        ("Naive_Joint8", "Naive Joint8", "#d62728", "X", (-22, -16)),
        ("PT_Anchor_Joint8", "PT+Anchor", "#e377c2", "^", (-62, 2)),
        ("PT_UDS_RABBiT", "PT+UDS", "#8c564b", "v", (-54, -4)),
        ("LTPE_Joint8", "LTPE_Joint8 (Ours)", "#ff7f0e", "D", (-110, -4)),
        ("LTPE_UDS_RABBiT", "LTPE_UDS (Ours)", "#1f77b4", "o", (-68, 10)),
    ]
    for key, label, col, mk, offset in pts:
        e = exp1[key]
        x = e["moth"]["unseen_moth2"]["lang20_r"]
        y = e["narratives_21styear"]["native_shift2"]["r_group"]["lang20_r"]
        ax2.scatter([x], [y], color=col, marker=mk, s=115 if "Ours" in label else 82, zorder=5, edgecolors="black", linewidths=0.7)
        ax2.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=8.8,
                     fontweight="bold" if "Ours" in label else "normal", color=col)

    x_fr, y_fr = exp1["Friends_PT"]["moth"]["unseen_moth2"]["lang20_r"], exp1["Friends_PT"]["narratives_21styear"]["native_shift2"]["r_group"]["lang20_r"]
    x_nj, y_nj = exp1["Naive_Joint8"]["moth"]["unseen_moth2"]["lang20_r"], exp1["Naive_Joint8"]["narratives_21styear"]["native_shift2"]["r_group"]["lang20_r"]
    x_lu, y_lu = exp1["LTPE_UDS_RABBiT"]["moth"]["unseen_moth2"]["lang20_r"], exp1["LTPE_UDS_RABBiT"]["narratives_21styear"]["native_shift2"]["r_group"]["lang20_r"]
    ax2.annotate("", xy=(x_nj, y_nj), xytext=(x_fr, y_fr), arrowprops=dict(arrowstyle="->", color="#d62728", ls="--", lw=1.4, alpha=0.75))
    ax2.annotate("", xy=(x_lu, y_lu), xytext=(x_nj, y_nj), arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.8, alpha=0.85))

    ax2.axhline(y_fr, color="#888888", ls=":", lw=1.1)
    ax2.set_xlim(0.046, 0.079)
    ax2.set_ylim(0.241, 0.274)
    ax2.set_xlabel("Moth Unseen Subjects (UTS09-10) Language-20 $r$")
    ax2.set_ylabel("Narratives 21styear Native Shift=2 Group $r$")
    ax2.set_title("(b) Cross-Dataset Pareto Frontier (Unseen Subjects & Datasets)")
    ax2.grid(alpha=0.25, ls="--")

    fig.tight_layout(pad=1.5)
    out = FIG_DIR / "fig1_ltpe_cross_dataset.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2(exp2: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    d21 = exp2["narratives_21styear"]
    cal_c = [100, 200, 400, 800, 1200, 1600]
    cal_min = [c * 1.49 / 60.0 for c in cal_c]

    ax1.plot(cal_min, [d21["Friends_PT"]["methods"]["AppE2_Base"][str(c)]["lang20_r"] for c in cal_c],
             "--^", color="#666666", lw=1.6, ms=5.5, label="Friends_PT + AppE2_Base")
    ax1.plot(cal_min, [d21["Naive_Joint8"]["methods"]["AppE2_Base"][str(c)]["lang20_r"] for c in cal_c],
             ":v", color="#d62728", lw=1.6, ms=5.5, label="Naive_Joint8 + AppE2_Base")

    bk = "LTPE_UDS_alpha0.0" if "LTPE_UDS_alpha0.0" in d21 else "LTPE_Joint8"
    ab_styles = [
        ("AppE2_Base", "-s", "#17becf", 1.8, f"{bk} + AppE2_Base"),
        ("+BayesDur", "-D", "#ff7f0e", 1.9, f"{bk} + BayesDur"),
        ("+ISC_Hierarchy", "-P", "#9467bd", 1.9, f"{bk} + ISC_Hierarchy"),
        ("SR_AdaFS_Full", "-o", "#1f77b4", 2.5, f"{bk} + Bayes-SR-AdaFS (Full)"),
    ]
    for m_name, fmt, col, lw, lbl in ab_styles:
        ys = [d21[bk]["methods"][m_name][str(c)]["lang20_r"] for c in cal_c]
        ax1.plot(cal_min, ys, fmt, color=col, lw=lw, ms=6, label=lbl)

    ax1.set_xlabel("Target-Subject Calibration Duration (minutes)")
    ax1.set_ylabel("Unseen Test Language-20 Pearson $r$")
    ax1.set_title("(a) Narratives 21styear Few-Shot Adaptation ($n=5$)")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.3)

    dm = exp2["moth_unseen"]
    cm = [100, 200, 400, 800]
    cm_min = [c * 2.0 / 60.0 for c in cm]
    moth_styles = [
        ("Friends_PT", "AppE2_Base", "--^", "#666666", 1.6, "Friends_PT + AppE2_Base"),
        ("Friends_PT", "SR_AdaFS_Full", "-^", "#2ca02c", 2.0, "Friends_PT + Bayes-SR-AdaFS"),
        ("LTPE_Joint8", "AppE2_Base", "--s", "#ff7f0e", 1.8, "LTPE_Joint8 + AppE2_Base"),
        ("LTPE_Joint8", "SR_AdaFS_Full", "-D", "#d62728", 2.3, "LTPE_Joint8 + Bayes-SR-AdaFS"),
        ("LTPE_UDS_alpha1.0", "AppE2_Base", ":o", "#17becf", 1.8, "LTPE_UDS + AppE2_Base"),
        ("LTPE_UDS_alpha1.0", "SR_AdaFS_Full", "-o", "#1f77b4", 2.5, "LTPE_UDS + Bayes-SR-AdaFS (Full)"),
    ]
    for b_key, m_name, fmt, col, lw, lbl in moth_styles:
        if b_key not in dm:
            continue
        ys = [dm[b_key]["methods"][m_name][str(c)]["lang20_r"] for c in cm]
        ax2.plot(cm_min, ys, fmt, color=col, lw=lw, ms=6, label=lbl)

    ax2.set_xlabel("Target-Subject Calibration Duration (minutes)")
    ax2.set_ylabel("Unseen Test Language-20 Pearson $r$")
    ax2.set_title("(b) Moth Unseen Subjects Few-Shot Adaptation (UTS09-10)")
    ax2.grid(alpha=0.25, ls="--")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout(pad=1.5)
    out = FIG_DIR / "fig2_fewshot_sr_adafs.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3(exp2: dict, isc_info: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    d21 = exp2["narratives_21styear"]
    bk = "LTPE_UDS_alpha0.0" if "LTPE_UDS_alpha0.0" in d21 else "LTPE_Joint8"
    c_key = "200"
    base_g = d21[bk]["methods"]["AppE2_Base"][c_key]["roi_groups"]
    full_g = d21[bk]["methods"]["SR_AdaFS_Full"][c_key]["roi_groups"]
    deltas = [(full_g[g] - base_g[g]) * 1000.0 for g in ROI_GROUPS]
    isc_vals = [0.5 * (isc_info["roi_isc"][f"{g}_lh"] + isc_info["roi_isc"][f"{g}_rh"]) for g in ROI_GROUPS]

    x = np.arange(len(ROI_GROUPS))
    ax1.bar(x, deltas, width=0.56, color="#1f77b4", alpha=0.86, edgecolor="black", linewidth=0.6,
            label="SR-AdaFS Gain $\\Delta r$ ($\\times 10^{-3}$)")
    ax1.axhline(0.0, color="black", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ROI_SHORT)
    ax1.set_ylim(0, 39)
    ax1.set_ylabel("Low-Resource ($C=200$) $\\Delta r$ vs AppE2 ($\\times 10^{-3}$)")
    ax1.set_title(f"(a) Cortical Hierarchy: Gain vs Train-8 ISC ({bk})")
    ax1.grid(axis="y", alpha=0.25, ls="--")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, isc_vals, "-s", color="#ff7f0e", lw=2.0, ms=5.5, label="Train-8 VAL LOO-ISC")
    ax1_r.set_ylim(0.022, 0.105)
    ax1_r.set_ylabel("Training-Cohort LOO-ISC ($r$)", color="#d95f02")
    ax1_r.tick_params(axis="y", labelcolor="#d95f02")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, fontsize=8.5)

    # Panel (b): Coarse (r_mean) vs Fine-grained Within-ROI Topography (r_resid) Decomposition across low-to-mid budgets
    cs = [100, 200, 400, 800, 1600]
    labels_x = ["2.5m\n(C=100)", "5m\n(C=200)", "10m\n(C=400)", "20m\n(C=800)", "40m\n(C=1600)"]
    rm_base = [d21[bk]["methods"]["AppE2_Base"][str(c)]["r_mean"] for c in cs]
    rm_full = [d21[bk]["methods"]["SR_AdaFS_Full"][str(c)]["r_mean"] for c in cs]
    rr_base = [d21[bk]["methods"]["AppE2_Base"][str(c)]["r_resid"] for c in cs]
    rr_full = [d21[bk]["methods"]["SR_AdaFS_Full"][str(c)]["r_resid"] for c in cs]

    xb = np.arange(len(cs))
    w = 0.28
    # Plot ROI-Mean (r_mean) on left axis & Within-ROI Residual (r_resid) on twin axis or stacked subplots? Even cleaner: plot normalized / direct grouped lines!
    ax2.plot(xb, rm_base, "--s", color="#d62728", lw=1.8, ms=5.5, label="ROI-Mean $r_{\\mathrm{mean}}$ (AppE2_Base)")
    ax2.plot(xb, rm_full, "-o", color="#1f77b4", lw=2.4, ms=6.2, label="ROI-Mean $r_{\\mathrm{mean}}$ (SR-AdaFS)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_x)
    ax2.set_xlabel("21styear Calibration Duration ($n=5$)")
    ax2.set_ylabel("ROI-Mean Timecourse $r_{\\mathrm{mean}}$", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(0.215, 0.340)
    ax2.grid(alpha=0.25, ls="--")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xb, rr_base, ":^", color="#ff7f0e", lw=1.8, ms=5.8, label="Within-ROI Spatial $r_{\\mathrm{resid}}$ (AppE2)")
    ax2_r.plot(xb, rr_full, "-D", color="#2ca02c", lw=2.3, ms=5.8, label="Within-ROI Spatial $r_{\\mathrm{resid}}$ (SR-AdaFS)")
    ax2_r.set_ylabel("Within-ROI Residual Pattern $r_{\\mathrm{resid}}$", color="#2ca02c")
    ax2_r.tick_params(axis="y", labelcolor="#2ca02c")
    ax2_r.set_ylim(0.052, 0.108)

    # Annotate C=100 massive dual rescue
    ax2.annotate("+26.8% $r_{\\mathrm{mean}}$\n+22.5% $r_{\\mathrm{resid}}$",
                 xy=(0, rm_full[0]), xytext=(0.45, 0.307),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
                 fontsize=8.6, fontweight="bold", color="#1f77b4",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#f0f6ff", ec="#1f77b4", lw=0.8))

    ha, la = ax2.get_legend_handles_labels()
    hb, lb = ax2_r.get_legend_handles_labels()
    ax2.legend(ha + hb, la + lb, loc="lower right", frameon=True, framealpha=0.94, fontsize=8.1)
    ax2.set_title("(b) Coarse ($r_{\\mathrm{mean}}$) vs Fine-Grained ($r_{\\mathrm{resid}}$) Rescue")

    fig.tight_layout(pad=1.5)
    out = FIG_DIR / "fig3_roi_hierarchy_and_routing.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXP1_DIR / "metrics_all.json") as f:
        exp1 = json.load(f)
    with open(EXP2_DIR / "metrics.json") as f:
        exp2 = json.load(f)
    with open(EXP1_DIR / "roi_isc_train8.json") as f:
        isc_info = json.load(f)

    f1 = plot_fig1(exp1)
    f2 = plot_fig2(exp2)
    f3 = plot_fig3(exp2, isc_info)
    for p in (f1, f2, f3):
        print(f"Generated {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
