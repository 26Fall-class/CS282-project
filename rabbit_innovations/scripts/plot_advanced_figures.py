"""Generate 3 advanced publication-quality figures (fig4, fig5, fig6) for Innovations 1-4."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EXP1_DIR = Path(__file__).resolve().parent.parent / "outputs/exp1_pt_uds"
EXP3_DIR = Path(__file__).resolve().parent.parent / "outputs/exp3_ml_ltpe"
EXP4_DIR = Path(__file__).resolve().parent.parent / "outputs/exp4_bilinear_cf"
EXP5_DIR = Path(__file__).resolve().parent.parent / "outputs/exp5_trw_mechanistic"
EXP6_DIR = Path(__file__).resolve().parent.parent / "outputs/exp6_retrieval"
FIG_DIR = Path(__file__).resolve().parent.parent / "outputs/course_project_figures"

ROI_GROUPS = [
    "aud_primary", "aud_belt", "stg_sts", "posterior_temp",
    "angular_gyrus", "supramarginal", "ifg", "mfg_dlpfc", "mpfc_tom",
]
ROI_LABELS = [
    "Aud Prim", "Aud Belt", "STG/STS", "Post. Temp",
    "Ang. Gyrus", "SMG", "IFG", "MFG/dLPFC", "mPFC/ToM",
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10.2,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_fig4(exp1: dict, exp3: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    # Panel (a): Learned 9 ROI groups x 12 wav2vec2 layers attention weights (ML_LTPE_UDS)
    lw = exp3["ML_LTPE_UDS"]["learned_layer_weights"]
    mat = np.array([0.5 * (np.array(lw[f"{g}_lh"]) + np.array(lw[f"{g}_rh"])) for g in ROI_GROUPS])  # (9, 12)
    # Row-wise deviation from uniform 1/12 or raw weight? Raw weight with peaked colormap makes L03 vs L08 pop clearly!
    im = ax1.imshow(mat, aspect="auto", cmap="viridis", vmin=float(mat.min()), vmax=float(mat.max()))
    ax1.set_xticks(np.arange(12))
    ax1.set_xticklabels([f"L{i+1}" for i in range(12)])
    ax1.set_yticks(np.arange(len(ROI_GROUPS)))
    ax1.set_yticklabels(ROI_LABELS)
    ax1.set_xlabel("Frozen wav2vec2 Transformer Layer (Shallow Acoustic $\\rightarrow$ Deep Linguistic)")
    ax1.set_title("(a) Learned Per-ROI Layer Routing Weights $\\alpha_{i,\\ell}$ (ML_LTPE_UDS)")

    for r_i in range(mat.shape[0]):
        pk = int(np.argmax(mat[r_i]))
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt = f"{val:.3f}" if c_i == pk else f"{val:.2f}"
            ax1.text(
                c_i, r_i, txt, ha="center", va="center",
                fontsize=7.3 if c_i != pk else 7.8,
                fontweight="bold" if c_i == pk else "normal",
                color="black" if val > (mat.min() + 0.55 * (mat.max() - mat.min())) else "white",
            )
            if c_i == pk:
                ax1.add_patch(plt.Rectangle((c_i - 0.5, r_i - 0.5), 1, 1, fill=False, edgecolor="#ff7f0e", lw=1.8))

    cbar = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label("Attention Weight $\\alpha_{i,\\ell}$")

    # Panel (b): Multi-layer vs Single-layer Cross-Dataset Comparison
    models = [
        ("Friends_PT", exp1["Friends_PT"], "#666666"),
        ("Naive_Joint8", exp1["Naive_Joint8"], "#d62728"),
        ("LTPE_UDS", exp1["LTPE_UDS_RABBiT"], "#ff7f0e"),
        ("ML_LTPE_Joint8", exp3["ML_LTPE_Joint8"], "#2ca02c"),
        ("ML_LTPE_UDS", exp3["ML_LTPE_UDS"], "#1f77b4"),
    ]
    metrics_names = ["Moth Unseen2\n(`UTS09-10`)", "21styear Native\n`shift=2` ($r_{\\mathrm{grp}}$)", "21styear Fine-Grain\nSpatial ($r_{\\mathrm{resid}} \\times 2$)"]
    x = np.arange(len(metrics_names))
    w = 0.155
    for idx, (m_name, e, col) in enumerate(models):
        m_un = e["moth"]["unseen_moth2"]["lang20_r"]
        n2_g = e["narratives_21styear"]["native_shift2"]["r_group"]["lang20_r"]
        n2_rr = 2.0 * e["narratives_21styear"]["native_shift2"]["r_resid_indiv"]
        vals = [m_un, n2_g, n2_rr]
        bars = ax2.bar(x + (idx - 2) * w, vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=m_name)
        for b_obj, v in zip(bars, vals):
            if m_name in ("Friends_PT", "ML_LTPE_UDS", "ML_LTPE_Joint8") and not (m_name == "ML_LTPE_Joint8" and v == n2_g):
                ax2.text(b_obj.get_x() + b_obj.get_width() / 2.0, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Moth Unseen\n(UTS09-10)", "21styear Native\nShift=2 ($r_{\\mathrm{grp}}$)", "21styear Within-ROI\n($2\\times r_{\\mathrm{resid}}$)"])
    ax2.set_ylim(0, 0.355)
    ax2.set_ylabel("Zero-Shot Pearson Correlation")
    ax2.set_title("(b) Single-Layer vs Multi-Layer Cross-Dataset Generalization")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, ncol=2)

    fig.tight_layout(pad=1.5)
    out = FIG_DIR / "fig4_multilayer_hierarchy.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig5(exp4: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3))

    bk = "ML_LTPE_UDS" if "ML_LTPE_UDS" in exp4["narratives_21styear"] else "LTPE_UDS"
    d21 = exp4["narratives_21styear"][bk]["methods"]
    cs = [100, 200, 400, 800, 1200, 1600]
    c_min = [c * 1.49 / 60.0 for c in cs]

    styles = [
        ("AppE2_Base", "--s", "#888888", 1.8, "AppE2_Base (250 steps)"),
        ("ClosedForm_BayesMAP", "-^", "#2ca02c", 2.2, "ClosedForm_BayesMAP (~11ms!)"),
        ("Bayes_SR_AdaFS", "-D", "#ff7f0e", 2.0, "Bayes_SR_AdaFS (250 steps)"),
        ("Bilinear_LoRA_Basis", "-o", "#1f77b4", 2.5, "Bilinear_LoRA_Basis (Rank-4 Spatial)"),
    ]
    for m_name, fmt, col, lw, lbl in styles:
        ys = [d21[m_name][str(c)]["lang20_r"] for c in cs]
        ax1.plot(c_min, ys, fmt, color=col, lw=lw, ms=6.2, label=lbl)

    ax1.set_xlabel("Target-Subject Calibration Duration (minutes)")
    ax1.set_ylabel("Unseen Test Language-20 Pearson $r$")
    ax1.set_title(f"(a) Calibration Accuracy Curves on 21styear ({bk})")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93)

    # Panel (b): Speed (ms/subject, log scale) vs Accuracy & Within-ROI r_resid Tradeoff at C=200 & C=1600
    for c_str, mk_size, alpha_v, c_lbl in [("200", 85, 0.78, "C=200 (5m)"), ("1600", 145, 0.96, "C=1600 (40m)")]:
        for m_name, _, col, _, short_lbl in styles:
            e = d21[m_name][c_str]
            ax2.scatter([e["ms_per_sub"]], [e["lang20_r"]], color=col, s=mk_size, alpha=alpha_v,
                        edgecolors="black", linewidths=0.8, marker="o" if c_str == "1600" else "s")
            if c_str == "1600" or m_name in ("ClosedForm_BayesMAP", "Bilinear_LoRA_Basis"):
                tag = f"{m_name.split('_')[0]} ({c_str})"
                offsets_1600 = {
                    "ClosedForm_BayesMAP": (-6, -18),
                    "AppE2_Base": (-84, -3),
                    "Bayes_SR_AdaFS": (-20, -17),
                    "Bilinear_LoRA_Basis": (-86, 5),
                }
                if c_str == "1600":
                    dx, dy = offsets_1600.get(m_name, (-70, 5))
                else:
                    dx, dy = (8, -12) if e["ms_per_sub"] < 200 else (-86, -10)
                ax2.annotate(tag, (e["ms_per_sub"], e["lang20_r"]), xytext=(dx, dy), textcoords="offset points",
                             fontsize=8.2, color=col, fontweight="bold" if "ClosedForm" in m_name or "Bilinear" in m_name else "normal")

    # Draw speedup arrow at C=1600 from AppE2 to ClosedForm
    t_app = d21["AppE2_Base"]["1600"]["ms_per_sub"]
    r_app = d21["AppE2_Base"]["1600"]["lang20_r"]
    t_cf = d21["ClosedForm_BayesMAP"]["1600"]["ms_per_sub"]
    r_cf = d21["ClosedForm_BayesMAP"]["1600"]["lang20_r"]
    ax2.annotate("", xy=(t_cf * 1.15, r_cf + 0.002), xytext=(t_app * 0.85, r_app - 0.002),
                 arrowprops=dict(arrowstyle="->", color="#2ca02c", ls="--", lw=1.5))
    ax2.text(np.sqrt(t_app * t_cf), 0.5 * (r_app + r_cf) + 0.004, f"~{int(t_app/max(t_cf,1))}x Speedup",
             ha="center", color="#2ca02c", fontsize=9.0, fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlabel("Calibration Latency per Subject (ms, log scale)")
    ax2.set_ylabel("Test Language-20 Pearson $r$")
    ax2.set_title("(b) Calibration Speed vs Accuracy Pareto (Squares: 5m, Circles: 40m)")
    ax2.grid(alpha=0.25, which="both", ls="--")

    fig.tight_layout(pad=1.5)
    out = FIG_DIR / "fig5_bilinear_and_closedform.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig6(exp5: dict, exp6: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    # Panel (a): Cortical TRW Center-of-Mass (COM) & Phase Distortion across ROI hierarchy
    x = np.arange(len(ROI_GROUPS))
    trw_models = [
        ("Friends_PT", "--s", "#555555", 1.8, "Friends_PT (Reference)"),
        ("Naive_Joint8", "-X", "#d62728", 2.1, f"Naive_Joint8 (|shift|={exp5['Naive_Joint8']['mean_abs_com_shift_sec']:.2f}s)"),
        ("LTPE_UDS_RABBiT", "-D", "#ff7f0e", 2.0, f"LTPE_UDS (|shift|={exp5['LTPE_UDS_RABBiT']['mean_abs_com_shift_sec']:.2f}s)"),
    ]
    if "ML_LTPE_UDS" in exp5:
        trw_models.append(("ML_LTPE_UDS", "-o", "#1f77b4", 2.4, f"ML_LTPE_UDS (|shift|={exp5['ML_LTPE_UDS']['mean_abs_com_shift_sec']:.2f}s)"))

    for mk, fmt, col, lw, lbl in trw_models:
        coms = [exp5[mk]["roi_groups"][g]["com_sec"] for g in ROI_GROUPS]
        ax1.plot(x, coms, fmt, color=col, lw=lw, ms=5.8, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ROI_LABELS, rotation=22, ha="right")
    ax1.set_ylabel("Cross-Attention Lag Center-of-Mass (s)")
    ax1.set_title("(a) Decoder Cross-Attention Temporal Window (TRW) Shift")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="best", frameon=True, framealpha=0.93)

    # Panel (b): Brain-to-Audio Segment Retrieval Top-1 & Top-5 Accuracy (%)
    ret21 = exp6["21styear"]
    zs_m = ret21["zero_shot"]
    fs_bk = "ML_LTPE_UDS" if "ML_LTPE_UDS" in ret21["few_shot"] else "LTPE_UDS_RABBiT"
    fs_d = ret21["few_shot"][fs_bk]

    cats = [
        "ZS\nFriends",
        "ZS\nNaiveJ8",
        "ZS\nML_LTPE",
        "2.5m\nAppE2",
        "2.5m\nCF-MAP",
        "2.5m\nAdaFS",
        "40m\nAppE2",
        "40m\nBilinear",
    ]
    top1s = [
        zs_m["Friends_PT"]["indiv_mean"]["top1_pct"],
        zs_m["Naive_Joint8"]["indiv_mean"]["top1_pct"],
        zs_m.get("ML_LTPE_UDS", zs_m["LTPE_UDS_RABBiT"])["indiv_mean"]["top1_pct"],
        fs_d["AppE2_Base"]["100"]["top1_pct"],
        fs_d["ClosedForm_BayesMAP"]["100"]["top1_pct"],
        fs_d["Bayes_SR_AdaFS"]["100"]["top1_pct"],
        fs_d["AppE2_Base"]["1600"]["top1_pct"],
        fs_d["Bilinear_LoRA_Basis"]["1600"]["top1_pct"],
    ]
    top5s = [
        zs_m["Friends_PT"]["indiv_mean"]["top5_pct"],
        zs_m["Naive_Joint8"]["indiv_mean"]["top5_pct"],
        zs_m.get("ML_LTPE_UDS", zs_m["LTPE_UDS_RABBiT"])["indiv_mean"]["top5_pct"],
        fs_d["AppE2_Base"]["100"]["top5_pct"],
        fs_d["ClosedForm_BayesMAP"]["100"]["top5_pct"],
        fs_d["Bayes_SR_AdaFS"]["100"]["top5_pct"],
        fs_d["AppE2_Base"]["1600"]["top5_pct"],
        fs_d["Bilinear_LoRA_Basis"]["1600"]["top5_pct"],
    ]

    xb = np.arange(len(cats))
    bw = 0.36
    b1 = ax2.bar(xb - bw / 2, top1s, width=bw, color="#1f77b4", edgecolor="black", linewidth=0.5, label="Top-1 Acc (Chance 2.5%)")
    b5 = ax2.bar(xb + bw / 2, top5s, width=bw, color="#ff7f0e", edgecolor="black", linewidth=0.5, label="Top-5 Acc (Chance 12.5%)")
    ax2.axhline(2.5, color="#1f77b4", ls=":", lw=1.1)
    ax2.axhline(12.5, color="#ff7f0e", ls=":", lw=1.1)
    for bar_obj in list(b1) + list(b5):
        h = bar_obj.get_height()
        ax2.text(bar_obj.get_x() + bar_obj.get_width() / 2.0, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=8.4)
    ax2.set_ylim(0, max(top5s) * 1.18 + 5)
    ax2.set_ylabel("Brain-to-Audio Retrieval Accuracy (%)")
    ax2.set_title(f"(b) 21styear 40-Segment Retrieval Decoding ({fs_bk}, n=5)")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93)

    fig.tight_layout(pad=1.5)
    out = FIG_DIR / "fig6_trw_and_retrieval.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.load(open(EXP1_DIR / "metrics_all.json"))
    exp3 = json.load(open(EXP3_DIR / "metrics.json"))
    exp4 = json.load(open(EXP4_DIR / "metrics.json"))
    exp5 = json.load(open(EXP5_DIR / "metrics.json"))
    exp6 = json.load(open(EXP6_DIR / "metrics.json"))

    for fn in (plot_fig4(exp1, exp3), plot_fig5(exp4), plot_fig6(exp5, exp6)):
        print(f"Generated {fn} ({fn.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
