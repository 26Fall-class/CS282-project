"""Paper-aligned Zero-shot & Few-shot evaluation on Narratives 21styear (5 subjects).

Evaluates:
  1. Zero-shot (n=5): LOO ISC, rabbit_from_onnx.pt (Friends), joint10_best.pt (Moth Joint-10, TR=1.49 & 2.0)
  2. Few-shot calibration curve (C in [200, 400, 800, 1200, 1600] TRs, fixed last 400 TRs test):
     - rabbit_from_onnx.pt (coeff_dev only, ~115K params)
     - joint10_best.pt (coeff_dev only, C=400 and C=1600)
  Reports r_group, r_indiv, % change over zero-shot, ROI-mean r_mean, and within-ROI r_resid.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.eval.audio_align import align_wav_to_trs_eval, resample_fmri_to_target_tr
from rabbit.eval.metrics import correlation_4fold, pearson_r_per_voxel, zscore
from rabbit.inference.audio import load_audio, make_delayed
from rabbit.model.roi_layout import FS6_ROI_DIMS, build_flat_roi_layout, flatten_roi_blocks
from rabbit.train.loss import UnscaledCorrelationLoss
from compare_onnx_vs_pt_uts01 import build_pt_model
from finetune_moth_joint10 import build_joint10_model


SUBJECTS = ["sub-249", "sub-254", "sub-255", "sub-256", "sub-257"]
AUDIO_PATH = Path("/data/public/CS282_26Fall/data/21styear_Narratives/stimuli/21styear_audio.wav")
FMRI_DIR = Path(__file__).resolve().parent.parent / "cache/narratives_21styear"
ONNX_PT_CKPT = Path(__file__).resolve().parent.parent / "checkpoints/rabbit_from_onnx.pt"
JOINT10_CKPT = Path(__file__).resolve().parent.parent / "outputs/moth_ft_joint10/joint10_best.pt"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/narratives_21styear_eval"

LANGUAGE_ROIS = [
    "aud_primary_lh", "aud_primary_rh",
    "aud_belt_lh", "aud_belt_rh",
    "stg_sts_lh", "stg_sts_rh",
    "temporal_pole_lh", "temporal_pole_rh",
    "posterior_temp_lh", "posterior_temp_rh",
    "angular_gyrus_lh", "angular_gyrus_rh",
    "supramarginal_lh", "supramarginal_rh",
    "ifg_lh", "ifg_rh",
    "mfg_dlpfc_lh", "mfg_dlpfc_rh",
    "mpfc_tom_lh", "mpfc_tom_rh",
]


def roi_zscore(fmri: np.ndarray, roi_layout) -> np.ndarray:
    out = np.empty_like(fmri, dtype=np.float32)
    for _, slc in roi_layout.roi_slices.items():
        out[:, slc] = zscore(fmri[:, slc].astype(np.float32), axis=0)
    return out


def summarize_corrs(r_vec: np.ndarray, roi_layout) -> dict[str, float]:
    out = OrderedDict()
    for name, slc in roi_layout.roi_slices.items():
        out[name] = float(r_vec[slc].mean())
    out["_all30"] = float(np.mean([out[k] for k in roi_layout.roi_names]))
    out["_lang20"] = float(np.mean([out[k] for k in LANGUAGE_ROIS]))
    return out


def apply_shift(pred: np.ndarray, tgt: np.ndarray, shift: int) -> tuple[np.ndarray, np.ndarray]:
    if shift > 0:
        return pred[:-shift], tgt[shift:]
    if shift < 0:
        return pred[-shift:], tgt[:shift]
    return pred, tgt


@torch.no_grad()
def forward_full(model, delayed_wav: torch.Tensor, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, len(delayed_wav), batch_size):
        xb = delayed_wav[s:s + batch_size].to(device)
        sb = torch.zeros(len(xb), dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs.append(model(xb, subject_indices=sb)["flat_predictions"].float().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def extract_backbone_feats(model, delayed_wav: torch.Tensor, device: torch.device, batch_size: int = 32) -> torch.Tensor:
    model.eval()
    feats = []
    for s in range(0, len(delayed_wav), batch_size):
        xb = delayed_wav[s:s + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs, _ = model.backbone(xb)
        feats.append(hs.to(torch.float16).cpu())
    return torch.cat(feats, dim=0)


def forward_from_hidden(model, hidden_states: torch.Tensor, subject_indices: torch.Tensor) -> torch.Tensor:
    memory = model.input_norm(model.input_proj(hidden_states))
    memory = model.input_dropout(memory)
    memory_pos = model.position_encoder(memory, None)
    roi_tokens, _ = model.decoder(
        model.query_embed.weight,
        memory,
        memory_pos=memory_pos,
        memory_valid_mask=None,
        return_attn=False,
    )
    preds = OrderedDict()
    for i, name in enumerate(model.roi_layout.roi_names):
        preds[name] = model.roi_readouts[name](roi_tokens[:, i, :], subject_indices)
    return flatten_roi_blocks(preds, model.roi_layout)


def compute_mean_and_resid_r(pred: np.ndarray, target: np.ndarray, roi_layout) -> tuple[float, float]:
    """Compute ROI-mean timecourse r and within-ROI residual r across LANGUAGE_ROIS (Table 16)."""
    r_means, r_resids = [], []
    for name in LANGUAGE_ROIS:
        slc = roi_layout.roi_slices[name]
        p = pred[:, slc].astype(np.float64)
        t = target[:, slc].astype(np.float64)
        pm = p.mean(axis=1, keepdims=True)
        tm = t.mean(axis=1, keepdims=True)
        r_means.append(float(pearson_r_per_voxel(pm, tm)[0]))
        pr = p - pm
        tr = t - tm
        r_resids.append(float(pearson_r_per_voxel(pr, tr).mean()))
    return float(np.mean(r_means)), float(np.mean(r_resids))


def load_joint10_avgdev(ckpt_path: Path, device: torch.device):
    model = build_joint10_model(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"], strict=True)
    model.use_avg_deviation(slot=0)
    return model.to(device).eval()


def build_grid(wav: torch.Tensor, sub_fmris_raw: list[np.ndarray], roi_layout, *, tr_len: float, hrf_delay: int, trim_start: int, trim_end: int, convention: str):
    src_tr_times = np.arange(sub_fmris_raw[0].shape[0], dtype=np.float64) * 1.5
    sound_start = 0.0
    mean_raw = np.mean(sub_fmris_raw, axis=0)
    mean_resamp, new_tr_times = resample_fmri_to_target_tr(
        mean_raw, src_tr_times, sound_start, target_tr=tr_len, convention=convention,
    )
    mean_roi = roi_zscore(mean_resamp, roi_layout)

    subs_roi = []
    for raw in sub_fmris_raw:
        resamp, _ = resample_fmri_to_target_tr(
            raw, src_tr_times, sound_start, target_tr=tr_len, convention=convention,
        )
        subs_roi.append(roi_zscore(resamp, roi_layout))

    aligned_wav = align_wav_to_trs_eval(wav, new_tr_times, tr_len=tr_len, convention=convention, sample_rate=16_000)
    delayed = make_delayed(aligned_wav, list(range(0, hrf_delay + 1))).float()

    sl = slice(trim_start, -trim_end if trim_end > 0 else None)
    delayed = delayed[sl]
    mean_trim = mean_roi[sl]
    subs_trim = [s[sl] for s in subs_roi]
    n_trs = min(delayed.shape[0], mean_trim.shape[0])
    delayed = delayed[:n_trs]
    mean_trim = mean_trim[:n_trs]
    subs_trim = [s[:n_trs] for s in subs_trim]
    return delayed, mean_trim, subs_trim


def sweep_zero_shot(preds: np.ndarray, mean_tgt: np.ndarray, subs_tgt: list[np.ndarray], roi_layout, shifts=(0, 1, 2, 3)):
    best_shift = None
    best_lang = -1e9
    best_grp = None
    best_ind = None
    sweep = {}
    for sh in shifts:
        p_s, t_s = apply_shift(preds, mean_tgt, sh)
        r_grp = correlation_4fold(p_s, t_s, n_folds=4)
        m_grp = summarize_corrs(r_grp, roi_layout)
        sweep[int(sh)] = m_grp["_lang20"]
        if m_grp["_lang20"] > best_lang:
            best_lang = m_grp["_lang20"]
            best_shift = int(sh)
            best_grp = m_grp
            ind_rs = []
            for sub_t in subs_tgt:
                ps, ts = apply_shift(preds, sub_t, sh)
                ind_rs.append(correlation_4fold(ps, ts, n_folds=4))
            best_ind = summarize_corrs(np.mean(ind_rs, axis=0), roi_layout)
    return best_shift, sweep, best_grp, best_ind


def run_few_shot(base_model, hidden_gpu: torch.Tensor, subs_tgt: list[np.ndarray], shift: int, roi_layout, device: torch.device, cal_sizes=(200, 400, 800, 1200, 1600), steps: int = 40, lambda_rho: float = 0.05):
    # Align hidden features & targets at shift
    if shift > 0:
        h_al = hidden_gpu[:-shift]
        subs_al = [s[shift:] for s in subs_tgt]
    elif shift < 0:
        h_al = hidden_gpu[-shift:]
        subs_al = [s[:shift] for s in subs_tgt]
    else:
        h_al = hidden_gpu
        subs_al = subs_tgt

    n_total = len(h_al)
    test_len = 400
    h_test = h_al[n_total - test_len:]
    subs_test = [s[n_total - test_len:] for s in subs_al]

    # Zero-shot on the exact 400-TR test segment
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sb0 = torch.zeros(len(h_test), dtype=torch.long, device=device)
        zs_test_pred = forward_from_hidden(base_model, h_test, sb0).float().cpu().numpy()

    zs_lang_per_sub = []
    zs_rmean_per_sub, zs_rresid_per_sub = [], []
    for st in subs_test:
        r_vec = pearson_r_per_voxel(zs_test_pred, st)
        zs_lang_per_sub.append(summarize_corrs(r_vec, roi_layout)["_lang20"])
        rm, rr = compute_mean_and_resid_r(zs_test_pred, st, roi_layout)
        zs_rmean_per_sub.append(rm)
        zs_rresid_per_sub.append(rr)

    # Save initial coeff_dev state
    init_coeff = {}
    for roi_name, head in base_model.roi_readouts.items():
        init_coeff[roi_name] = {k: v.detach().clone() for k, v in head.coeff_dev.state_dict().items()}

    criterion = UnscaledCorrelationLoss(roi_layout.roi_slices, lambda_corr=1.0, lambda_l2=0.0)
    results = OrderedDict()
    results["zero_shot_test"] = {
        "lang20_r": float(np.mean(zs_lang_per_sub)),
        "r_mean": float(np.mean(zs_rmean_per_sub)),
        "r_resid": float(np.mean(zs_rresid_per_sub)),
    }

    for C in cal_sizes:
        assert C <= n_total - test_len, f"C={C} overlaps test segment (n_total={n_total})"
        h_cal = h_al[:C]
        sub_langs, sub_rel_gains, sub_rmeans, sub_rresids = [], [], [], []
        for s_idx, sub_t in enumerate(subs_al):
            y_cal = torch.from_numpy(sub_t[:C]).to(device)
            # Reset coeff_dev to pretrained init
            model = copy.deepcopy(base_model)
            for p in model.parameters():
                p.requires_grad_(False)
            fit_params = []
            for head in model.roi_readouts.values():
                for p in head.coeff_dev.parameters():
                    p.requires_grad_(True)
                    fit_params.append(p)
            opt = torch.optim.AdamW(fit_params, lr=1e-3, weight_decay=0.0)

            model.train()
            sb_cal = torch.zeros(C, dtype=torch.long, device=device)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = forward_from_hidden(model, h_cal, sb_cal)
                    loss = criterion(pred, y_cal)
                    reg = sum(
                        (p - init_coeff[r][k]).pow(2).sum()
                        for r, h in model.roi_readouts.items()
                        for k, p in h.coeff_dev.named_parameters()
                    )
                    loss = loss + lambda_rho * reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fit_params, 1.0)
                opt.step()

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sb_test = torch.zeros(test_len, dtype=torch.long, device=device)
                test_pred = forward_from_hidden(model, h_test, sb_test).float().cpu().numpy()

            r_vec = pearson_r_per_voxel(test_pred, subs_test[s_idx])
            lang_r = summarize_corrs(r_vec, roi_layout)["_lang20"]
            rm, rr = compute_mean_and_resid_r(test_pred, subs_test[s_idx], roi_layout)
            sub_langs.append(lang_r)
            sub_rel_gains.append((lang_r - zs_lang_per_sub[s_idx]) / max(abs(zs_lang_per_sub[s_idx]), 1e-8) * 100.0)
            sub_rmeans.append(rm)
            sub_rresids.append(rr)

        results[str(C)] = {
            "lang20_r": float(np.mean(sub_langs)),
            "rel_gain_pct": float(np.mean(sub_rel_gains)),
            "r_mean": float(np.mean(sub_rmeans)),
            "r_resid": float(np.mean(sub_rresids)),
        }
    return results


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)

    print("Loading 21styear audio & 5-subject fsaverage6 fMRI...", flush=True)
    wav = load_audio(AUDIO_PATH)
    sub_fmris_raw = [np.load(FMRI_DIR / f"{s}_41394.npy").astype(np.float32) for s in SUBJECTS]

    # Build TR=1.49s (Friends/paper grid) & TR=2.0s (Moth grid)
    delayed_149, mean_149, subs_149 = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends"
    )
    delayed_200, mean_200, subs_200 = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=2.0, hrf_delay=4, trim_start=5, trim_end=5, convention="moth"
    )
    print(f"Grids ready: TR=1.49 -> {tuple(delayed_149.shape)}, TR=2.0 -> {tuple(delayed_200.shape)}", flush=True)

    # 5-subject LOO ISC on TR=1.49s
    loo_rs = []
    for i in range(len(subs_149)):
        others = np.mean([subs_149[j] for j in range(len(subs_149)) if j != i], axis=0)
        loo_rs.append(correlation_4fold(subs_149[i], others, n_folds=4))
    isc_summary = summarize_corrs(np.mean(loo_rs, axis=0), roi_layout)

    # Zero-shot: Friends pretrained (rabbit_from_onnx.pt)
    pt_model, _ = build_pt_model(ONNX_PT_CKPT)
    pt_model = pt_model.to(device).eval()
    preds_pt = forward_full(pt_model, delayed_149, device)
    sh_pt, sw_pt, grp_pt, ind_pt = sweep_zero_shot(preds_pt, mean_149, subs_149, roi_layout)
    print(f"[Zero-shot Friends PT] shift_sweep={sw_pt}, best_shift={sh_pt}, r_group lang20={grp_pt['_lang20']:.4f}", flush=True)

    # Zero-shot: Moth Joint-10 at TR=1.49s and TR=2.0s
    j10_model = load_joint10_avgdev(JOINT10_CKPT, device)
    preds_j149 = forward_full(j10_model, delayed_149, device)
    sh_j149, sw_j149, grp_j149, ind_j149 = sweep_zero_shot(preds_j149, mean_149, subs_149, roi_layout)
    preds_j200 = forward_full(j10_model, delayed_200, device)
    sh_j200, sw_j200, grp_j200, ind_j200 = sweep_zero_shot(preds_j200, mean_200, subs_200, roi_layout)
    print(f"[Zero-shot Moth Joint-10 @1.49s] shift={sh_j149}, r_group lang20={grp_j149['_lang20']:.4f}", flush=True)
    print(f"[Zero-shot Moth Joint-10 @2.00s] shift={sh_j200}, r_group lang20={grp_j200['_lang20']:.4f}", flush=True)

    # Part 2: Few-shot calibration curve on TR=1.49s at paper shift (sh_pt)
    print(f"\nCaching wav2vec2 features on 21styear for fast few-shot (shift={sh_pt})...", flush=True)
    hidden_149_gpu = extract_backbone_feats(pt_model, delayed_149, device).to(device)
    fs_pt = run_few_shot(pt_model, hidden_149_gpu, subs_149, sh_pt, roi_layout, device, cal_sizes=(200, 400, 800, 1200, 1600))
    fs_j10 = run_few_shot(j10_model, hidden_149_gpu, subs_149, sh_pt, roi_layout, device, cal_sizes=(400, 1600))

    print("\n=== ZERO-SHOT SUMMARY ON 21styear (n=5) ===")
    for k in ["_all30", "_lang20", "aud_primary_lh", "aud_primary_rh", "aud_belt_lh", "stg_sts_lh", "ifg_lh", "mfg_dlpfc_lh", "mpfc_tom_lh"]:
        print(f"  {k:<16s} | LOO_ISC={isc_summary[k]:.4f} | Friends_PT={grp_pt[k]:.4f} | Joint10_1.49={grp_j149[k]:.4f} | Joint10_2.0={grp_j200[k]:.4f}")

    print("\n=== FEW-SHOT CURVE ON 21styear (n=5, fixed last 400 TRs test) ===")
    print("Friends_PT (rabbit_from_onnx.pt):", json.dumps(fs_pt, indent=2))
    print("Moth_Joint10 (joint10_best.pt):", json.dumps(fs_j10, indent=2))

    out = {
        "subjects": SUBJECTS,
        "elapsed_s": round(time.time() - t0, 2),
        "loo_isc_n5": isc_summary,
        "zero_shot_friends_pt": {"best_shift": sh_pt, "sweep": sw_pt, "r_group": grp_pt, "r_indiv": ind_pt},
        "zero_shot_joint10_149": {"best_shift": sh_j149, "sweep": sw_j149, "r_group": grp_j149, "r_indiv": ind_j149},
        "zero_shot_joint10_200": {"best_shift": sh_j200, "sweep": sw_j200, "r_group": grp_j200, "r_indiv": ind_j200},
        "few_shot_friends_pt": fs_pt,
        "few_shot_joint10": fs_j10,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved metrics to {OUT_DIR / 'metrics.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
