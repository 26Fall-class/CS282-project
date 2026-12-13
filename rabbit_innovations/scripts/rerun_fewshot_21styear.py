"""Exact Appendix E.2 Few-shot calibration curve on 21styear (n=5 subjects).

Matches paper App. E.2:
  - Freeze backbone, TBT, shared bases/coeffs, and avg-dev bases_dev[0]
  - Update only coeff_dev (rho_i, ~115K params across 30 ROIs)
  - Minimize per-ROI vertex-wise temporal correlation loss summed over 30 ROIs
    + Frobenius anchor penalty lambda_rho = 5e-5 * sum ||rho_i - rho_i^(0)||_F^2
  - AdamW, lr=1e-3, 300 steps, C in [200, 400, 800, 1200, 1600], fixed last 400 TRs test
"""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.eval.metrics import pearson_r_per_voxel
from rabbit.inference.audio import load_audio
from rabbit.model.roi_layout import FS6_ROI_DIMS, build_flat_roi_layout
from compare_onnx_vs_pt_uts01 import build_pt_model
from eval_narratives_21styear import (
    AUDIO_PATH,
    FMRI_DIR,
    JOINT10_CKPT,
    LANGUAGE_ROIS,
    ONNX_PT_CKPT,
    SUBJECTS,
    build_grid,
    compute_mean_and_resid_r,
    load_joint10_avgdev,
    summarize_corrs,
)


OUT_PATH = Path(__file__).resolve().parent.parent / "outputs/narratives_21styear_eval/fewshot_appE2.json"
HIGHER_ORDER_ROIS = [
    "angular_gyrus_lh", "angular_gyrus_rh",
    "supramarginal_lh", "supramarginal_rh",
    "ifg_lh", "ifg_rh",
    "mfg_dlpfc_lh", "mfg_dlpfc_rh",
    "mpfc_tom_lh", "mpfc_tom_rh",
]
ROI_GROUPS = ["aud_primary", "aud_belt", "stg_sts", "posterior_temp", "angular_gyrus", "supramarginal", "ifg", "mfg_dlpfc", "mpfc_tom"]


@torch.no_grad()
def precompute_tokens_and_shared(model, delayed_wav: torch.Tensor, device: torch.device, batch_size: int = 32):
    model.eval()
    tokens_list, shared_list = [], []
    for s in range(0, len(delayed_wav), batch_size):
        xb = delayed_wav[s:s + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs, _ = model.backbone(xb)
            mem = model.input_norm(model.input_proj(hs))
            mem_pos = model.position_encoder(mem, None)
            toks, _ = model.decoder(model.query_embed.weight, mem, memory_pos=mem_pos, memory_valid_mask=None, return_attn=False)
            shared_blocks = [
                model.roi_readouts[name].coeff_shared(toks[:, i, :]) @ model.roi_readouts[name].bases_shared
                for i, name in enumerate(model.roi_layout.roi_names)
            ]
            shared_flat = torch.cat(shared_blocks, dim=-1)
        tokens_list.append(toks.float())
        shared_list.append(shared_flat.float())
    return torch.cat(tokens_list, dim=0), torch.cat(shared_list, dim=0)


def fit_and_eval_model(
    tag: str,
    model,
    delayed_wav: torch.Tensor,
    subs_tgt: list[np.ndarray],
    shift: int,
    roi_layout,
    device: torch.device,
    cal_sizes=(200, 400, 800, 1200, 1600),
    steps: int = 300,
    lr: float = 1e-3,
    lambda_rho: float = 5e-5,
):
    t0 = time.time()
    tokens_all, shared_all = precompute_tokens_and_shared(model, delayed_wav, device)
    if shift > 0:
        tok_al = tokens_all[:-shift]
        sh_al = shared_all[:-shift]
        subs_al = [s[shift:] for s in subs_tgt]
    elif shift < 0:
        tok_al = tokens_all[-shift:]
        sh_al = shared_all[-shift:]
        subs_al = [s[:shift] for s in subs_tgt]
    else:
        tok_al = tokens_all
        sh_al = shared_all
        subs_al = subs_tgt

    n_total = len(tok_al)
    test_len = 400
    tok_test = tok_al[n_total - test_len:]
    sh_test = sh_al[n_total - test_len:]
    subs_test = [s[n_total - test_len:] for s in subs_al]

    # Extract frozen dev_bases[0] and pretrained coeff_dev weights/biases per ROI
    roi_names = list(roi_layout.roi_names)
    roi_slices = [roi_layout.roi_slices[n] for n in roi_names]
    dev_bases0 = [model.roi_readouts[n].bases_dev[0].detach().float().to(device) for n in roi_names]  # (R, V)
    init_w = [model.roi_readouts[n].coeff_dev.weight.detach().float().to(device) for n in roi_names]  # (R, 256)
    init_b = [model.roi_readouts[n].coeff_dev.bias.detach().float().to(device) for n in roi_names]    # (R,)

    def predict_with_coeff(toks: torch.Tensor, shared_base: torch.Tensor, w_list, b_list) -> torch.Tensor:
        blocks = []
        for i in range(len(roi_names)):
            c = torch.nn.functional.linear(toks[:, i, :], w_list[i], b_list[i])  # (T, R)
            blocks.append(c @ dev_bases0[i])
        return shared_base + torch.cat(blocks, dim=-1)

    # Zero-shot on the fixed 400-TR test segment
    with torch.no_grad():
        zs_pred_test = predict_with_coeff(tok_test, sh_test, init_w, init_b).cpu().numpy()

    zs_summaries, zs_rmeans, zs_rresids = [], [], []
    for st in subs_test:
        r_vec = pearson_r_per_voxel(zs_pred_test, st)
        zs_summaries.append(summarize_corrs(r_vec, roi_layout))
        rm, rr = compute_mean_and_resid_r(zs_pred_test, st, roi_layout)
        zs_rmeans.append(rm)
        zs_rresids.append(rr)

    results = OrderedDict()
    results["zero_shot_test"] = {
        "lang20_r": float(np.mean([s["_lang20"] for s in zs_summaries])),
        "higher_r": float(np.mean([np.mean([s[k] for k in HIGHER_ORDER_ROIS]) for s in zs_summaries])),
        "r_mean": float(np.mean(zs_rmeans)),
        "r_resid": float(np.mean(zs_rresids)),
        "roi_groups": {g: float(np.mean([0.5 * (s[f"{g}_lh"] + s[f"{g}_rh"]) for s in zs_summaries])) for g in ROI_GROUPS},
    }

    for C in cal_sizes:
        tok_cal = tok_al[:C]
        sh_cal = sh_al[:C]
        sub_summaries, sub_rel_lang, sub_rel_high, sub_rmeans, sub_rresids = [], [], [], [], []
        sub_rel_groups = {g: [] for g in ROI_GROUPS}

        for s_idx, sub_t in enumerate(subs_al):
            y_cal = torch.from_numpy(sub_t[:C]).float().to(device)
            # Pre-center target vertices along time for fast exact temporal Pearson loss
            y_c = y_cal - y_cal.mean(dim=0, keepdim=True)
            y_norm = y_c.norm(dim=0).clamp(min=1e-8)

            w_params = [nn.Parameter(w.clone()) for w in init_w]
            b_params = [nn.Parameter(b.clone()) for b in init_b]
            params = w_params + b_params
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

            loss_start, loss_end = None, None
            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                pred = predict_with_coeff(tok_cal, sh_cal, w_params, b_params)
                p_c = pred - pred.mean(dim=0, keepdim=True)
                p_norm = p_c.norm(dim=0).clamp(min=1e-8)
                v_corr = (p_c * y_c).sum(dim=0) / (p_norm * y_norm)  # (41394,)

                corr_loss = sum((1.0 - v_corr[slc]).mean() for slc in roi_slices)
                anchor_loss = sum(
                    (w_params[i] - init_w[i]).pow(2).sum() + (b_params[i] - init_b[i]).pow(2).sum()
                    for i in range(len(roi_names))
                )
                loss = corr_loss + lambda_rho * anchor_loss
                assert torch.isfinite(loss), f"Non-finite loss at {tag} C={C} sub={s_idx} step={step}"
                if step == 0:
                    loss_start = float(loss.item())
                loss_end = float(loss.item())
                loss.backward()
                opt.step()

            with torch.no_grad():
                test_pred = predict_with_coeff(tok_test, sh_test, w_params, b_params).cpu().numpy()

            r_vec = pearson_r_per_voxel(test_pred, subs_test[s_idx])
            sm = summarize_corrs(r_vec, roi_layout)
            zs_sm = zs_summaries[s_idx]
            rm, rr = compute_mean_and_resid_r(test_pred, subs_test[s_idx], roi_layout)

            sub_summaries.append(sm)
            sub_rmeans.append(rm)
            sub_rresids.append(rr)
            sub_rel_lang.append((sm["_lang20"] - zs_sm["_lang20"]) / max(abs(zs_sm["_lang20"]), 1e-8) * 100.0)
            hi_fs = np.mean([sm[k] for k in HIGHER_ORDER_ROIS])
            hi_zs = np.mean([zs_sm[k] for k in HIGHER_ORDER_ROIS])
            sub_rel_high.append((hi_fs - hi_zs) / max(abs(hi_zs), 1e-8) * 100.0)
            for g in ROI_GROUPS:
                g_fs = 0.5 * (sm[f"{g}_lh"] + sm[f"{g}_rh"])
                g_zs = 0.5 * (zs_sm[f"{g}_lh"] + zs_sm[f"{g}_rh"])
                sub_rel_groups[g].append((g_fs - g_zs) / max(abs(g_zs), 1e-8) * 100.0)

        results[str(C)] = {
            "lang20_r": float(np.mean([s["_lang20"] for s in sub_summaries])),
            "rel_gain_lang20_pct": float(np.mean(sub_rel_lang)),
            "higher_r": float(np.mean([np.mean([s[k] for k in HIGHER_ORDER_ROIS]) for s in sub_summaries])),
            "rel_gain_higher_pct": float(np.mean(sub_rel_high)),
            "r_mean": float(np.mean(sub_rmeans)),
            "r_resid": float(np.mean(sub_rresids)),
            "roi_groups_r": {g: float(np.mean([0.5 * (s[f"{g}_lh"] + s[f"{g}_rh"]) for s in sub_summaries])) for g in ROI_GROUPS},
            "roi_groups_gain_pct": {g: float(np.mean(sub_rel_groups[g])) for g in ROI_GROUPS},
        }
        print(
            f"[{tag}] C={C:4d} | lang20={results[str(C)]['lang20_r']:.4f} ({results[str(C)]['rel_gain_lang20_pct']:+.1f}%) | "
            f"higher={results[str(C)]['higher_r']:.4f} ({results[str(C)]['rel_gain_higher_pct']:+.1f}%) | "
            f"r_mean={results[str(C)]['r_mean']:.4f} | r_resid={results[str(C)]['r_resid']:.4f} | "
            f"last_sub_loss {loss_start:.2f}->{loss_end:.2f}",
            flush=True,
        )

    print(f"[{tag}] finished in {time.time() - t0:.1f}s", flush=True)
    return results


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    wav = load_audio(AUDIO_PATH)
    sub_fmris_raw = [np.load(FMRI_DIR / f"{s}_41394.npy").astype(np.float32) for s in SUBJECTS]
    delayed_149, _, subs_149 = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends"
    )

    pt_model, _ = build_pt_model(ONNX_PT_CKPT)
    pt_model = pt_model.to(device).eval()
    res_pt = fit_and_eval_model("Friends_PT", pt_model, delayed_149, subs_149, shift=2, roi_layout=roi_layout, device=device)

    j10_model = load_joint10_avgdev(JOINT10_CKPT, device)
    res_j10 = fit_and_eval_model("Moth_Joint10", j10_model, delayed_149, subs_149, shift=3, roi_layout=roi_layout, device=device)

    OUT_PATH.write_text(json.dumps({"subjects": SUBJECTS, "friends_pt": res_pt, "moth_joint10": res_j10}, indent=2))
    print(f"\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
