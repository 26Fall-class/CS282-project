"""Experiment 2: Bayes-SR-AdaFS (Duration- & ISC-Aware Bayesian Anchor + Norm-Matched Prior Subspace Routing).

Evaluates a 4-row ablation on top of pretrained/transferred backbones:
  1. AppE2_Base:     fixed cohort-avg dev basis, uniform lambda_0 = 5e-5 (beta=0, gamma=0)
  2. +BayesDur:      duration-scaled precision lambda(C) = 5e-5 * (C_ref / C)^2.0
  3. +ISC_Hierarchy: duration + training-cohort ISC prior exp(0.8 * z_isc_i)
  4. SR_AdaFS_Full:  + norm-matched prior-anchored subspace routing w_i = softmax(u_i)

Supports parallel 4-GPU execution via --group {g0,g1,g2,g3,merge}:
  g0: Friends_PT (21styear + Moth)
  g1: Naive_Joint8 (21styear)
  g2: LTPE_Joint8 (21styear + Moth)
  g3: LTPE_UDS_RABBiT (21styear alpha=0.0 + Moth alpha=1.0)
  merge: combine metrics_g{0..3}.json -> metrics.json and print tables
"""
from __future__ import annotations

import argparse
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
    AUDIO_PATH as NARR_AUDIO_PATH,
    FMRI_DIR as NARR_FMRI_DIR,
    ONNX_PT_CKPT,
    SUBJECTS as NARR_SUBS,
    build_grid,
    compute_mean_and_resid_r,
    extract_backbone_feats,
    summarize_corrs,
)
from exp1_pt_uds_rabbit import (
    DomainAdapterBank,
    HIGHER_ORDER_ROIS,
    OUT_DIR as EXP1_DIR,
    RANK_DOM,
    ROI_GROUPS,
    T_REF,
    UNSEEN_SUBS,
    build_joint8_model,
    encode_tokens,
    load_moth_split_all,
)
from exp1b_ltpe_rabbit import LearnableTimeShiftPE
from finetune_moth_joint10 import (
    FEAT_DIR,
    FMRI_BASE,
    TEST_STORIES,
    TRIM_END,
    TRIM_START,
    VAL_STORIES,
    eval_temporal_r,
)


OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/exp2_sr_adafs"
LAMBDA_0 = 5e-5
BETA_DUR = 2.0
GAMMA_ISC = 0.8
LAM_U0 = 0.1
FIT_STEPS = 250
LR_RHO = 1e-3
LR_U = 1e-2
METHODS = ["AppE2_Base", "+BayesDur", "+ISC_Hierarchy", "SR_AdaFS_Full"]


def load_model_for_exp2(kind: str, device: torch.device, delta_override: float | None = None):
    if kind == "Friends_PT":
        model, _ = build_pt_model(ONNX_PT_CKPT)
        return model.to(device).eval(), None, True
    ckpt_map = {
        "Naive_Joint8": ("naive_joint8.pt", False, False),
        "PT_Anchor_Joint8": ("pt_anchor_joint8.pt", True, False),
        "PT_UDS_RABBiT": ("pt_uds_rabbit.pt", True, False),
        "LTPE_Joint8": ("ltpe_joint8.pt", False, True),
        "LTPE_UDS_RABBiT": ("ltpe_uds_rabbit.pt", False, True),
    }
    fname, use_pt, use_ltpe = ckpt_map[kind]
    ckpt = torch.load(EXP1_DIR / fname, map_location="cpu", weights_only=True)
    model = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=use_pt)
    if use_ltpe:
        model.position_encoder = LearnableTimeShiftPE(d_model=256, temperature=10_000.0, t_ref=T_REF, init_delta=0.0)
    model.load_state_dict(ckpt["model"], strict=True)
    if use_ltpe and delta_override is not None:
        model.position_encoder.set_eval_delta(delta_override)
    model = model.to(device).eval()
    dom_bank = None
    if "dom_bank" in ckpt:
        dom_bank = DomainAdapterBank(model.roi_layout, model, rank=RANK_DOM)
        dom_bank.load_state_dict(ckpt["dom_bank"], strict=True)
        dom_bank = dom_bank.to(device).eval()
    return model, dom_bank, False


@torch.no_grad()
def precompute_tokens_and_fixed(
    model,
    w2v_feats_gpu: torch.Tensor,
    device: torch.device,
    dom_bank: DomainAdapterBank | None = None,
    alpha_dom: float = 0.0,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    if dom_bank is not None:
        dom_bank.eval()
    toks_list, fixed_list = [], []
    roi_names = list(model.roi_layout.roi_names)
    for s in range(0, len(w2v_feats_gpu), batch_size):
        fb = w2v_feats_gpu[s:s + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks = encode_tokens(model, fb)
            dom_blocks = dom_bank.forward_blocks(toks) if (dom_bank is not None and alpha_dom != 0.0) else None
            blocks = []
            for i, name in enumerate(roi_names):
                head = model.roi_readouts[name]
                blk = head.coeff_shared(toks[:, i, :]) @ head.bases_shared
                if dom_blocks is not None:
                    blk = blk + alpha_dom * dom_blocks[name]
                blocks.append(blk)
            fixed_flat = torch.cat(blocks, dim=-1)
        toks_list.append(toks.float())
        fixed_list.append(fixed_flat.float())
    return torch.cat(toks_list, dim=0), torch.cat(fixed_list, dim=0)


def adapt_single_subject(
    tok_cal: torch.Tensor,
    sh_cal: torch.Tensor,
    y_cal: torch.Tensor,
    tok_test: torch.Tensor,
    sh_test: torch.Tensor,
    roi_names: list[str],
    roi_slices: list[slice],
    norm_banks: list[torch.Tensor],
    fixed_dev_bases: list[torch.Tensor],
    init_w: list[torch.Tensor],
    init_b: list[torch.Tensor],
    lambda_per_roi: list[float],
    lam_u: float,
    use_routing: bool,
    is_friends_pt: bool,
    device: torch.device,
) -> tuple[np.ndarray, list[list[float]] | None]:
    y_c = y_cal - y_cal.mean(dim=0, keepdim=True)
    y_norm = y_c.norm(dim=0).clamp(min=1e-8)

    w_params = [nn.Parameter(w.clone()) for w in init_w]
    b_params = [nn.Parameter(b.clone()) for b in init_b]

    if use_routing:
        u0_list, u_params = [], []
        for b_i in norm_banks:
            u0 = torch.zeros(b_i.shape[0], device=device, dtype=torch.float32)
            if is_friends_pt:
                u0[0] = 3.0
            u0_list.append(u0)
            u_params.append(nn.Parameter(u0.clone()))
        opt = torch.optim.AdamW(
            [{"params": w_params + b_params, "lr": LR_RHO}, {"params": u_params, "lr": LR_U}],
            weight_decay=0.0,
        )
    else:
        opt = torch.optim.AdamW(w_params + b_params, lr=LR_RHO, weight_decay=0.0)

    def _forward(toks: torch.Tensor, sh_base: torch.Tensor) -> torch.Tensor:
        blocks = []
        for i in range(len(roi_names)):
            c = torch.nn.functional.linear(toks[:, i, :], w_params[i], b_params[i])
            if use_routing:
                weights = torch.softmax(u_params[i], dim=0)
                basis = torch.einsum("s,srv->rv", weights, norm_banks[i])
            else:
                basis = fixed_dev_bases[i]
            blocks.append(c @ basis)
        return sh_base + torch.cat(blocks, dim=-1)

    for _ in range(FIT_STEPS):
        opt.zero_grad(set_to_none=True)
        pred = _forward(tok_cal, sh_cal)
        p_c = pred - pred.mean(dim=0, keepdim=True)
        p_norm = p_c.norm(dim=0).clamp(min=1e-8)
        r_all = (p_c * y_c).sum(dim=0) / (p_norm * y_norm)
        loss = torch.zeros((), device=device, dtype=torch.float32)
        for slc in roi_slices:
            loss = loss + (1.0 - r_all[slc].mean())
        anchor = torch.zeros((), device=device, dtype=torch.float32)
        for i in range(len(roi_names)):
            diff_sq = (w_params[i] - init_w[i]).pow(2).sum() + (b_params[i] - init_b[i]).pow(2).sum()
            anchor = anchor + lambda_per_roi[i] * diff_sq
        if use_routing:
            u_pen = torch.zeros((), device=device, dtype=torch.float32)
            for i in range(len(roi_names)):
                u_pen = u_pen + (u_params[i] - u0_list[i]).pow(2).sum()
            anchor = anchor + lam_u * u_pen
        (loss + anchor).backward()
        opt.step()

    with torch.no_grad():
        pred_test = _forward(tok_test, sh_test).detach().cpu().numpy()
        routing_w = [torch.softmax(u, dim=0).detach().cpu().tolist() for u in u_params] if use_routing else None
    return pred_test, routing_w


def build_lambdas(roi_names: list[str], roi_isc_map: dict[str, float], C: int, C_ref: float, beta: float, gamma: float) -> list[float]:
    vals = np.array([roi_isc_map[n] for n in roi_names], dtype=np.float64)
    z = np.clip((vals - vals.mean()) / max(float(vals.std()), 1e-8), -2.0, 2.0)
    scale_c = (C_ref / float(C)) ** beta
    return [float(LAMBDA_0 * scale_c * np.exp(gamma * float(z_i))) for z_i in z]


def prepare_norm_banks(model, roi_names: list[str], is_friends_pt: bool, device: torch.device):
    raw_banks = [model.roi_readouts[n].bases_dev.detach().float().to(device) for n in roi_names]
    fixed_dev_bases = [b[0] if is_friends_pt else b.mean(dim=0) for b in raw_banks]
    norm_banks = []
    for b, fb in zip(raw_banks, fixed_dev_bases):
        fn = fb.norm().clamp(min=1e-8)
        bn = b.flatten(1).norm(dim=1).clamp(min=1e-8)[:, None, None]
        norm_banks.append(b * (fn / bn))
    return norm_banks, fixed_dev_bases


def run_benchmark_21styear(
    tag: str,
    model_kind: str,
    alpha_dom: float,
    shift: int,
    w2v_feats_21st_gpu: torch.Tensor,
    subs_tgt: list[np.ndarray],
    roi_layout,
    roi_isc_map: dict[str, float],
    device: torch.device,
    cal_sizes=(100, 200, 400, 800, 1200, 1600),
) -> dict:
    t0 = time.time()
    C_ref = 1600.0
    model, dom_bank, is_friends_pt = load_model_for_exp2(model_kind, device, delta_override=0.0)
    tokens_all, fixed_all = precompute_tokens_and_fixed(
        model, w2v_feats_21st_gpu, device, dom_bank=dom_bank, alpha_dom=alpha_dom, batch_size=64,
    )
    if shift > 0:
        tok_al, sh_al, subs_al = tokens_all[:-shift], fixed_all[:-shift], [s[shift:] for s in subs_tgt]
    elif shift < 0:
        tok_al, sh_al, subs_al = tokens_all[-shift:], fixed_all[-shift:], [s[:shift] for s in subs_tgt]
    else:
        tok_al, sh_al, subs_al = tokens_all, fixed_all, subs_tgt

    n_total = len(tok_al)
    test_len = 400
    tok_test = tok_al[n_total - test_len:]
    sh_test = sh_al[n_total - test_len:]
    subs_test = [s[n_total - test_len:] for s in subs_al]

    roi_names = list(roi_layout.roi_names)
    roi_slices = [roi_layout.roi_slices[n] for n in roi_names]
    norm_banks, fixed_dev_bases = prepare_norm_banks(model, roi_names, is_friends_pt, device)
    init_w = [model.roi_readouts[n].coeff_dev.weight.detach().float().to(device) for n in roi_names]
    init_b = [model.roi_readouts[n].coeff_dev.bias.detach().float().to(device) for n in roi_names]

    with torch.no_grad():
        blocks = [torch.nn.functional.linear(tok_test[:, i, :], init_w[i], init_b[i]) @ fixed_dev_bases[i] for i in range(len(roi_names))]
        zs_pred_test = (sh_test + torch.cat(blocks, dim=-1)).cpu().numpy()

    zs_summs, zs_rms, zs_rrs = [], [], []
    for st in subs_test:
        zs_summs.append(summarize_corrs(pearson_r_per_voxel(zs_pred_test, st), roi_layout))
        rm, rr = compute_mean_and_resid_r(zs_pred_test, st, roi_layout)
        zs_rms.append(rm)
        zs_rrs.append(rr)

    out = OrderedDict()
    out["shift"] = int(shift)
    out["alpha_dom"] = float(alpha_dom)
    out["zero_shot_test"] = {
        "lang20_r": float(np.mean([s["_lang20"] for s in zs_summs])),
        "higher_r": float(np.mean([np.mean([s[k] for k in HIGHER_ORDER_ROIS]) for s in zs_summs])),
        "all30_r": float(np.mean([s["_all30"] for s in zs_summs])),
        "r_mean": float(np.mean(zs_rms)),
        "r_resid": float(np.mean(zs_rrs)),
        "roi_groups": {g: float(np.mean([0.5 * (s[f"{g}_lh"] + s[f"{g}_rh"]) for s in zs_summs])) for g in ROI_GROUPS},
    }

    method_cfg = {
        "AppE2_Base": (0.0, 0.0, False),
        "+BayesDur": (BETA_DUR, 0.0, False),
        "+ISC_Hierarchy": (BETA_DUR, GAMMA_ISC, False),
        "SR_AdaFS_Full": (BETA_DUR, GAMMA_ISC, True),
    }
    out["methods"] = OrderedDict()
    for m_name in METHODS:
        beta, gamma, use_r = method_cfg[m_name]
        m_res = OrderedDict()
        for C in cal_sizes:
            lams = build_lambdas(roi_names, roi_isc_map, C, C_ref, beta, gamma)
            lam_u = LAM_U0 * (C_ref / float(C))
            tok_cal, sh_cal = tok_al[:C], sh_al[:C]
            sub_summs, rel_l, rel_h, rms, rrs = [], [], [], [], []
            rel_groups = {g: [] for g in ROI_GROUPS}
            all_roi_r = {rn: [] for rn in roi_names}
            routing_per_sub = []

            for s_idx, sub_t in enumerate(subs_al):
                y_cal = torch.from_numpy(sub_t[:C]).float().to(device)
                pred_test, rw = adapt_single_subject(
                    tok_cal, sh_cal, y_cal, tok_test, sh_test,
                    roi_names, roi_slices, norm_banks, fixed_dev_bases,
                    init_w, init_b, lams, lam_u, use_r, is_friends_pt, device,
                )
                r_vec = pearson_r_per_voxel(pred_test, subs_test[s_idx])
                summ = summarize_corrs(r_vec, roi_layout)
                sub_summs.append(summ)
                for rn in roi_names:
                    all_roi_r[rn].append(summ[rn])

                zs_s = zs_summs[s_idx]
                rel_l.append((summ["_lang20"] - zs_s["_lang20"]) / max(abs(zs_s["_lang20"]), 1e-6) * 100.0)
                sh_val = float(np.mean([summ[k] for k in HIGHER_ORDER_ROIS]))
                zh_val = float(np.mean([zs_s[k] for k in HIGHER_ORDER_ROIS]))
                rel_h.append((sh_val - zh_val) / max(abs(zh_val), 1e-6) * 100.0)
                for g in ROI_GROUPS:
                    sg = 0.5 * (summ[f"{g}_lh"] + summ[f"{g}_rh"])
                    zg = 0.5 * (zs_s[f"{g}_lh"] + zs_s[f"{g}_rh"])
                    rel_groups[g].append((sg - zg) / max(abs(zg), 1e-6) * 100.0)
                rm, rr = compute_mean_and_resid_r(pred_test, subs_test[s_idx], roi_layout)
                rms.append(rm)
                rrs.append(rr)
                if rw is not None:
                    routing_per_sub.append(rw)

            c_entry = {
                "lang20_r": float(np.mean([s["_lang20"] for s in sub_summs])),
                "higher_r": float(np.mean([np.mean([s[k] for k in HIGHER_ORDER_ROIS]) for s in sub_summs])),
                "all30_r": float(np.mean([s["_all30"] for s in sub_summs])),
                "rel_lang20_pct": float(np.mean(rel_l)),
                "rel_higher_pct": float(np.mean(rel_h)),
                "r_mean": float(np.mean(rms)),
                "r_resid": float(np.mean(rrs)),
                "roi_groups": {g: float(np.mean([0.5 * (s[f"{g}_lh"] + s[f"{g}_rh"]) for s in sub_summs])) for g in ROI_GROUPS},
                "rel_groups_pct": {g: float(np.mean(rel_groups[g])) for g in ROI_GROUPS},
                "per_roi_r": {rn: float(np.mean(all_roi_r[rn])) for rn in roi_names},
            }
            if routing_per_sub and C in (400, 800):
                w_arr = np.mean(np.array(routing_per_sub), axis=0)
                c_entry["mean_routing_weights"] = {roi_names[i]: w_arr[i].tolist() for i in range(len(roi_names))}
            m_res[str(C)] = c_entry
            print(
                f"  [21st | {tag:17s} | {m_name:14s} | C={C:4d}] "
                f"lang20={c_entry['lang20_r']:.4f} ({c_entry['rel_lang20_pct']:+.1f}%) "
                f"high={c_entry['higher_r']:.4f}",
                flush=True,
            )
        out["methods"][m_name] = m_res

    out["seconds"] = round(time.time() - t0, 1)
    del model, dom_bank
    torch.cuda.empty_cache()
    return out


def load_moth_unseen_cal_prefix(sub: str, max_trs: int = 850) -> tuple[torch.Tensor, np.ndarray]:
    held = set(VAL_STORIES) | set(TEST_STORIES)
    sub_dir = FMRI_BASE / sub
    stories = sorted(p.stem for p in sub_dir.glob("*.npy") if not p.name.startswith("_") and p.stem not in held)
    xs, ys, tot = [], [], 0
    for s in stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        y = np.nan_to_num(np.load(sub_dir / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
        L = min(len(x), len(y))
        xt = x[:L][TRIM_START:-TRIM_END]
        yt = y[:L][TRIM_START:-TRIM_END]
        xs.append(torch.from_numpy(xt))
        ys.append(yt)
        tot += len(xt)
        if tot >= max_trs:
            break
    return torch.cat(xs, dim=0)[:max_trs], np.concatenate(ys, axis=0)[:max_trs].astype(np.float32)


def run_benchmark_moth_unseen(
    tag: str,
    model_kind: str,
    alpha_dom: float,
    test_feats_gpu: torch.Tensor,
    test_fmri_by_sub: dict[str, np.ndarray],
    test_spans: list[tuple[str, int, int]],
    cal_by_sub: dict[str, tuple[torch.Tensor, np.ndarray]],
    roi_layout,
    roi_isc_map: dict[str, float],
    device: torch.device,
    cal_sizes=(100, 200, 400, 800),
) -> dict:
    t0 = time.time()
    C_ref = 800.0
    model, dom_bank, is_friends_pt = load_model_for_exp2(model_kind, device, delta_override=None)
    tok_test, sh_test = precompute_tokens_and_fixed(
        model, test_feats_gpu, device, dom_bank=dom_bank, alpha_dom=alpha_dom, batch_size=256,
    )
    cal_cache = {}
    for sub in UNSEEN_SUBS:
        x_cal_gpu = cal_by_sub[sub][0].to(device)
        cal_cache[sub] = precompute_tokens_and_fixed(
            model, x_cal_gpu, device, dom_bank=dom_bank, alpha_dom=alpha_dom, batch_size=256,
        )

    roi_names = list(roi_layout.roi_names)
    roi_slices = [roi_layout.roi_slices[n] for n in roi_names]
    norm_banks, fixed_dev_bases = prepare_norm_banks(model, roi_names, is_friends_pt, device)
    init_w = [model.roi_readouts[n].coeff_dev.weight.detach().float().to(device) for n in roi_names]
    init_b = [model.roi_readouts[n].coeff_dev.bias.detach().float().to(device) for n in roi_names]

    with torch.no_grad():
        blocks = [torch.nn.functional.linear(tok_test[:, i, :], init_w[i], init_b[i]) @ fixed_dev_bases[i] for i in range(len(roi_names))]
        zs_pred_test = (sh_test + torch.cat(blocks, dim=-1)).cpu().numpy()

    zs_by_sub = {
        sub: eval_temporal_r(zs_pred_test, test_fmri_by_sub[sub], test_spans, roi_layout)
        for sub in UNSEEN_SUBS
    }
    out = OrderedDict()
    out["alpha_dom"] = float(alpha_dom)
    out["zero_shot_test"] = {
        "lang20_r": float(np.mean([zs_by_sub[s]["_lang20"] for s in UNSEEN_SUBS])),
        "higher_r": float(np.mean([np.mean([zs_by_sub[s][k] for k in HIGHER_ORDER_ROIS]) for s in UNSEEN_SUBS])),
        "all30_r": float(np.mean([zs_by_sub[s]["_all30"] for s in UNSEEN_SUBS])),
        "roi_groups": {g: float(np.mean([0.5 * (zs_by_sub[s][f"{g}_lh"] + zs_by_sub[s][f"{g}_rh"]) for s in UNSEEN_SUBS])) for g in ROI_GROUPS},
    }

    method_cfg = {
        "AppE2_Base": (0.0, 0.0, False),
        "+BayesDur": (BETA_DUR, 0.0, False),
        "+ISC_Hierarchy": (BETA_DUR, GAMMA_ISC, False),
        "SR_AdaFS_Full": (BETA_DUR, GAMMA_ISC, True),
    }
    out["methods"] = OrderedDict()
    for m_name in METHODS:
        beta, gamma, use_r = method_cfg[m_name]
        m_res = OrderedDict()
        for C in cal_sizes:
            lams = build_lambdas(roi_names, roi_isc_map, C, C_ref, beta, gamma)
            lam_u = LAM_U0 * (C_ref / float(C))
            sub_summs, rel_l, rel_h = [], [], []
            routing_per_sub = []
            for sub in UNSEEN_SUBS:
                tok_cal, sh_cal = cal_cache[sub][0][:C], cal_cache[sub][1][:C]
                y_cal = torch.from_numpy(cal_by_sub[sub][1][:C]).float().to(device)
                pred_test, rw = adapt_single_subject(
                    tok_cal, sh_cal, y_cal, tok_test, sh_test,
                    roi_names, roi_slices, norm_banks, fixed_dev_bases,
                    init_w, init_b, lams, lam_u, use_r, is_friends_pt, device,
                )
                summ = eval_temporal_r(pred_test, test_fmri_by_sub[sub], test_spans, roi_layout)
                sub_summs.append(summ)
                zs_s = zs_by_sub[sub]
                rel_l.append((summ["_lang20"] - zs_s["_lang20"]) / max(abs(zs_s["_lang20"]), 1e-6) * 100.0)
                sh_val = float(np.mean([summ[k] for k in HIGHER_ORDER_ROIS]))
                zh_val = float(np.mean([zs_s[k] for k in HIGHER_ORDER_ROIS]))
                rel_h.append((sh_val - zh_val) / max(abs(zh_val), 1e-6) * 100.0)
                if rw is not None:
                    routing_per_sub.append(rw)

            c_entry = {
                "lang20_r": float(np.mean([s["_lang20"] for s in sub_summs])),
                "higher_r": float(np.mean([np.mean([s[k] for k in HIGHER_ORDER_ROIS]) for s in sub_summs])),
                "all30_r": float(np.mean([s["_all30"] for s in sub_summs])),
                "rel_lang20_pct": float(np.mean(rel_l)),
                "rel_higher_pct": float(np.mean(rel_h)),
                "roi_groups": {g: float(np.mean([0.5 * (s[f"{g}_lh"] + s[f"{g}_rh"]) for s in sub_summs])) for g in ROI_GROUPS},
            }
            if routing_per_sub and C in (200, 400):
                w_arr = np.mean(np.array(routing_per_sub), axis=0)
                c_entry["mean_routing_weights"] = {roi_names[i]: w_arr[i].tolist() for i in range(len(roi_names))}
            m_res[str(C)] = c_entry
            print(
                f"  [Moth | {tag:17s} | {m_name:14s} | C={C:4d}] "
                f"lang20={c_entry['lang20_r']:.4f} ({c_entry['rel_lang20_pct']:+.1f}%) "
                f"high={c_entry['higher_r']:.4f}",
                flush=True,
            )
        out["methods"][m_name] = m_res

    out["seconds"] = round(time.time() - t0, 1)
    del model, dom_bank
    torch.cuda.empty_cache()
    return out


def setup_21st(roi_layout, device):
    wav = load_audio(NARR_AUDIO_PATH, target_sr=16_000)
    sub_fmris_raw = [
        np.nan_to_num(np.load(NARR_FMRI_DIR / f"{sub}_41394.npy"), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for sub in NARR_SUBS
    ]
    delayed_21st, _, subs_21st = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends",
    )
    del wav, sub_fmris_raw
    friends_tmp, _ = build_pt_model(ONNX_PT_CKPT)
    friends_tmp = friends_tmp.to(device).eval()
    w2v_feats_21st_gpu = extract_backbone_feats(friends_tmp, delayed_21st, device, batch_size=32).to(device)
    del delayed_21st, friends_tmp
    torch.cuda.empty_cache()
    return w2v_feats_21st_gpu, subs_21st


def setup_moth(device):
    test_feats_cpu, test_fmri_by_sub, test_spans = load_moth_split_all(TEST_STORIES)
    test_feats_gpu = test_feats_cpu.to(device)
    del test_feats_cpu
    cal_by_sub = {sub: load_moth_unseen_cal_prefix(sub, max_trs=850) for sub in UNSEEN_SUBS}
    return test_feats_gpu, test_fmri_by_sub, test_spans, cal_by_sub


def run_group(group: str) -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(EXP1_DIR / "metrics_all.json") as f:
        exp1_metrics = json.load(f)
    with open(EXP1_DIR / "roi_isc_train8.json") as f:
        roi_isc_map = json.load(f)["roi_isc"]
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)

    group_specs = {
        "g0": ("Friends_PT", "Friends_PT", 0.0, exp1_metrics["Friends_PT"]["narratives_21styear"]["best_shift"], "Friends_PT", 0.0),
        "g1": ("Naive_Joint8", "Naive_Joint8", 0.0, exp1_metrics["Naive_Joint8"]["narratives_21styear"]["best_shift"], None, None),
        "g2": ("LTPE_Joint8", "LTPE_Joint8", 0.0, exp1_metrics["LTPE_Joint8"]["narratives_21styear"]["best_shift"], "LTPE_Joint8", 0.0),
        "g3": ("LTPE_UDS_alpha0.0", "LTPE_UDS_RABBiT", 0.0, exp1_metrics["LTPE_UDS_RABBiT"]["narratives_21styear_alpha_sweep"]["alpha_0.0"]["best_shift"], "LTPE_UDS_alpha1.0", 1.0),
    }
    tag21, kind21, alpha21, sh21, tagm, alpham = group_specs[group]
    payload = OrderedDict()
    payload["narratives_21styear"] = OrderedDict()
    w2v_21st, subs_21st = setup_21st(roi_layout, device)
    payload["narratives_21styear"][tag21] = run_benchmark_21styear(
        tag21, kind21, alpha21, sh21, w2v_21st, subs_21st, roi_layout, roi_isc_map, device,
    )
    del w2v_21st
    torch.cuda.empty_cache()

    payload["moth_unseen"] = OrderedDict()
    if tagm is not None:
        kindm = "Friends_PT" if tagm == "Friends_PT" else ("LTPE_Joint8" if tagm == "LTPE_Joint8" else "LTPE_UDS_RABBiT")
        test_feats_gpu, test_fmri_by_sub, test_spans, cal_by_sub = setup_moth(device)
        payload["moth_unseen"][tagm] = run_benchmark_moth_unseen(
            tagm, kindm, alpham, test_feats_gpu, test_fmri_by_sub, test_spans, cal_by_sub,
            roi_layout, roi_isc_map, device,
        )

    payload["wall_seconds"] = round(time.time() - t0, 1)
    with open(OUT_DIR / f"metrics_{group}.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[{group}] saved metrics_{group}.json in {payload['wall_seconds']}s", flush=True)


def run_merge() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXP1_DIR / "roi_isc_train8.json") as f:
        roi_isc_map = json.load(f)["roi_isc"]
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    roi_names = list(roi_layout.roi_names)

    results = OrderedDict()
    results["hyperparams"] = {
        "lambda_0": LAMBDA_0,
        "beta_dur": BETA_DUR,
        "gamma_isc": GAMMA_ISC,
        "lam_u0": LAM_U0,
        "fit_steps": FIT_STEPS,
        "lr_rho": LR_RHO,
        "lr_u": LR_U,
        "isc_lambdas_C1600": build_lambdas(roi_names, roi_isc_map, 1600, 1600.0, BETA_DUR, GAMMA_ISC),
    }
    results["narratives_21styear"] = OrderedDict()
    results["moth_unseen"] = OrderedDict()
    for g in ("g0", "g1", "g2", "g3"):
        with open(OUT_DIR / f"metrics_{g}.json") as f:
            part = json.load(f)
        for k, v in part["narratives_21styear"].items():
            results["narratives_21styear"][k] = v
        for k, v in part["moth_unseen"].items():
            results["moth_unseen"][k] = v

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== BENCHMARK A (21styear n=5) SUMMARY ===")
    for b_key, b_val in results["narratives_21styear"].items():
        zs = b_val["zero_shot_test"]["lang20_r"]
        print(f"-- {b_key} (ZS={zs:.4f}) --")
        for m in METHODS:
            row = " | ".join(f"C{c}={b_val['methods'][m][str(c)]['lang20_r']:.4f}" for c in (100, 200, 400, 800, 1200, 1600))
            print(f"  {m:15s}: {row}")

    print("\n=== BENCHMARK B (Moth Unseen UTS09-10) SUMMARY ===")
    for b_key, b_val in results["moth_unseen"].items():
        zs = b_val["zero_shot_test"]["lang20_r"]
        print(f"-- {b_key} (ZS={zs:.4f}) --")
        for m in METHODS:
            row = " | ".join(f"C{c}={b_val['methods'][m][str(c)]['lang20_r']:.4f}" for c in (100, 200, 400, 800))
            print(f"  {m:15s}: {row}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["g0", "g1", "g2", "g3", "merge"], required=True)
    args = parser.parse_args()
    if args.group == "merge":
        run_merge()
    else:
        run_group(args.group)


if __name__ == "__main__":
    main()
