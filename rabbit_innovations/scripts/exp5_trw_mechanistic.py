"""Experiment 5 (Innovation 3): Decoder Cross-Attention Temporal Receptive Window (TRW) Analysis.

Extracts Layer-2 cross-attention across all 2244 TRs of Narratives 21styear (T=521, 0..10.43s lags)
for Friends_PT, Naive_Joint8, LTPE_UDS_RABBiT, and ML_LTPE_UDS.
Computes per-ROI Center-of-Mass (COM), Temporal Bandwidth (SD), Spearman cortical hierarchy rank,
and cross-dataset phase distortion relative to Friends_PT.
"""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.inference.audio import load_audio
from rabbit.model.roi_layout import FS6_ROI_DIMS, build_flat_roi_layout
from eval_narratives_21styear import AUDIO_PATH as NARR_AUDIO_PATH, FMRI_DIR as NARR_FMRI_DIR, SUBJECTS as NARR_SUBS, build_grid, extract_backbone_feats
from exp1_pt_uds_rabbit import OUT_DIR as EXP1_DIR, ROI_GROUPS
from exp2_sr_adafs import load_model_for_exp2


OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/exp5_trw_mechanistic"
EXP3_DIR = Path(__file__).resolve().parent.parent / "outputs/exp3_ml_ltpe"


@torch.no_grad()
def extract_mean_cross_attn(model, w2v_gpu: torch.Tensor, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    # Set delta=0.0 if LTPE so 21styear runs in Friends reference coordinate frame
    if hasattr(model.position_encoder, "set_eval_delta"):
        model.position_encoder.set_eval_delta(0.0)
    sum_attn = None
    count = 0
    for s in range(0, len(w2v_gpu), batch_size):
        xb = w2v_gpu[s:s + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mem = model.input_norm(model.input_proj(xb))
            mem_pos = model.position_encoder(mem, None)
            _, attn_maps = model.decoder(
                model.query_embed.weight,
                mem,
                memory_pos=mem_pos,
                memory_valid_mask=None,
                return_attn=True,
            )
            # Last decoder layer cross-attention: (B, n_heads, 30, 521) or (B, 30, 521)
            a = attn_maps[-1].float()
            if a.ndim == 4:
                a = a.mean(dim=1)  # average over 8 heads -> (B, 30, 521)
            batch_sum = a.sum(dim=0)
        sum_attn = batch_sum if sum_attn is None else (sum_attn + batch_sum)
        count += len(xb)
    mean_attn = (sum_attn / float(count)).cpu().numpy()  # (30, 521)
    # Normalize each ROI over 521 frames to sum to 1
    mean_attn = mean_attn / np.clip(mean_attn.sum(axis=1, keepdims=True), 1e-12, None)
    return mean_attn


def load_ml_ltpe_base(device: torch.device):
    from exp1_pt_uds_rabbit import build_joint8_model, T_REF
    from exp1b_ltpe_rabbit import LearnableTimeShiftPE
    from eval_narratives_21styear import ONNX_PT_CKPT
    ck = torch.load(EXP3_DIR / "ml_ltpe_uds.pt", map_location="cpu", weights_only=True)
    m = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=False)
    m.position_encoder = LearnableTimeShiftPE(d_model=256, temperature=10_000.0, t_ref=T_REF, init_delta=0.0)
    m.load_state_dict(ck["model"], strict=True)
    return m.to(device).eval()


def analyze_attn(mean_attn: np.ndarray, roi_layout) -> dict:
    # Frame index 0 -> oldest audio (10.43s lag), frame 520 -> current TR (0.0s lag)
    T = mean_attn.shape[1]
    lags = 10.43 * (T - (np.arange(T, dtype=np.float64) + 0.5)) / float(T)
    roi_names = list(roi_layout.roi_names)
    roi_stats = OrderedDict()
    for i, rn in enumerate(roi_names):
        p = mean_attn[i].astype(np.float64)
        com = float((p * lags).sum())
        sd = float(np.sqrt(((lags - com) ** 2 * p).sum()))
        # Downsample into 50 bins (~0.21s per bin, lags high->low)
        prof50 = p.reshape(50, 10)[:, :].mean(axis=1) if T == 500 else np.array([p[int(k * T / 50):int((k + 1) * T / 50)].sum() for k in range(50)])
        roi_stats[rn] = {"com_sec": com, "sd_sec": sd, "prof50": prof50.tolist()}

    grp_stats = OrderedDict()
    coms_grp, sds_grp = [], []
    for g in ROI_GROUPS:
        com = 0.5 * (roi_stats[f"{g}_lh"]["com_sec"] + roi_stats[f"{g}_rh"]["com_sec"])
        sd = 0.5 * (roi_stats[f"{g}_lh"]["sd_sec"] + roi_stats[f"{g}_rh"]["sd_sec"])
        prof50 = (0.5 * (np.array(roi_stats[f"{g}_lh"]["prof50"]) + np.array(roi_stats[f"{g}_rh"]["prof50"]))).tolist()
        grp_stats[g] = {"com_sec": float(com), "sd_sec": float(sd), "prof50": prof50}
        coms_grp.append(com)
        sds_grp.append(sd)

    hier_idx = np.arange(1, len(ROI_GROUPS) + 1)
    rho_com, p_com = spearmanr(hier_idx, coms_grp)
    rho_sd, p_sd = spearmanr(hier_idx, sds_grp)
    return {
        "mean_com_sec": float(np.mean(coms_grp)),
        "mean_sd_sec": float(np.mean(sds_grp)),
        "spearman_hierarchy_com": {"rho": float(rho_com), "p": float(p_com)},
        "spearman_hierarchy_sd": {"rho": float(rho_sd), "p": float(p_sd)},
        "roi_groups": grp_stats,
    }


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    wav = load_audio(NARR_AUDIO_PATH, target_sr=16_000)
    subs_raw = [np.nan_to_num(np.load(NARR_FMRI_DIR / f"{s}_41394.npy")).astype(np.float32) for s in NARR_SUBS]
    delayed_21st, _, _ = build_grid(wav, subs_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends")
    m_tmp, _, _ = load_model_for_exp2("Friends_PT", device)
    w2v_gpu = extract_backbone_feats(m_tmp, delayed_21st, device, batch_size=32).to(device)
    del delayed_21st, m_tmp

    models_to_eval = [
        ("Friends_PT", lambda: load_model_for_exp2("Friends_PT", device)[0]),
        ("Naive_Joint8", lambda: load_model_for_exp2("Naive_Joint8", device)[0]),
        ("LTPE_UDS_RABBiT", lambda: load_model_for_exp2("LTPE_UDS_RABBiT", device, delta_override=0.0)[0]),
    ]
    if (EXP3_DIR / "ml_ltpe_uds.pt").exists():
        models_to_eval.append(("ML_LTPE_UDS", lambda: load_ml_ltpe_base(device)))

    results = OrderedDict()
    results["lag_bins_50_centers_sec"] = [float(10.43 * (1.0 - (k + 0.5) / 50.0)) for k in range(50)]
    for name, loader in models_to_eval:
        m = loader()
        attn = extract_mean_cross_attn(m, w2v_gpu, device)
        results[name] = analyze_attn(attn, roi_layout)
        del m
        torch.cuda.empty_cache()

    fr_coms = {g: results["Friends_PT"]["roi_groups"][g]["com_sec"] for g in ROI_GROUPS}
    for name in [k for k, _ in models_to_eval]:
        diffs = {g: float(results[name]["roi_groups"][g]["com_sec"] - fr_coms[g]) for g in ROI_GROUPS}
        results[name]["com_shift_vs_friends_sec"] = diffs
        results[name]["mean_abs_com_shift_sec"] = float(np.mean([abs(v) for v in diffs.values()]))
        print(
            f"[TRW | {name:16s}] mean_COM={results[name]['mean_com_sec']:.3f}s | "
            f"mean_SD={results[name]['mean_sd_sec']:.3f}s | "
            f"|shift_vs_Friends|={results[name]['mean_abs_com_shift_sec']:.3f}s | "
            f"hier_SD_rho={results[name]['spearman_hierarchy_sd']['rho']:+.3f} (p={results[name]['spearman_hierarchy_sd']['p']:.4f})",
            flush=True,
        )

    results["wall_seconds"] = round(time.time() - t0, 1)
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
