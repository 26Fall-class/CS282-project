"""Experiment 4 (Innovation 2): Bilinear LoRA-Basis + Closed-Form Bayesian MAP Few-Shot.

Compares 4 few-shot calibration algorithms across 21styear (n=5) and Moth unseen (UTS09-10):
  1. AppE2_Base:          fixed avg dev basis, uniform lambda=5e-5, 250 steps AdamW
  2. ClosedForm_BayesMAP: exact single-shot closed-form MAP ridge in bases_dev space (~10ms/sub)
  3. Bayes_SR_AdaFS:      duration + ISC anchor + norm-matched subspace routing (250 steps)
  4. Bilinear_LoRA_Basis: Bayes-ISC coeff anchor + duration-gated rank-4 spatial residual U_i V_i

Supports parallel execution via --group {g0,g1,g2,merge}.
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
from rabbit.model.roi_layout import FS6_ROI_DIMS, build_flat_roi_layout
from eval_narratives_21styear import compute_mean_and_resid_r, summarize_corrs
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
)
from exp1b_ltpe_rabbit import LearnableTimeShiftPE
from exp2_sr_adafs import (
    BETA_DUR,
    FIT_STEPS,
    GAMMA_ISC,
    LAMBDA_0,
    LAM_U0,
    LR_RHO,
    LR_U,
    build_lambdas,
    load_model_for_exp2,
    load_moth_unseen_cal_prefix,
    precompute_tokens_and_fixed,
    prepare_norm_banks,
    setup_21st,
    setup_moth,
)
from exp3_ml_ltpe_rabbit import ML_21ST_PATH, ML_FEAT_DIR, MultiLayerROIRouter, extract_ml_tokens
from finetune_moth_joint10 import FEAT_DIR, FMRI_BASE, TEST_STORIES, TRIM_END, TRIM_START, VAL_STORIES, eval_temporal_r
from eval_narratives_21styear import ONNX_PT_CKPT


OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/exp4_bilinear_cf"
EXP3_DIR = Path(__file__).resolve().parent.parent / "outputs/exp3_ml_ltpe"
METHODS = ["AppE2_Base", "ClosedForm_BayesMAP", "Bayes_SR_AdaFS", "Bilinear_LoRA_Basis"]

LAMBDA_CF_BASE = 250.0
LORA_RANK = 4
LR_LORA = 2e-3
LAMBDA_LORA_BASE = 5e-3


def load_ml_for_exp4(device: torch.device, delta_override: float | None = None):
    ck = torch.load(EXP3_DIR / "ml_ltpe_uds.pt", map_location="cpu", weights_only=True)
    model = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=False)
    model.position_encoder = LearnableTimeShiftPE(d_model=256, temperature=10_000.0, t_ref=T_REF, init_delta=0.0)
    model.load_state_dict(ck["model"], strict=True)
    if delta_override is not None:
        model.position_encoder.set_eval_delta(delta_override)
    model = model.to(device).eval()
    ml_router = MultiLayerROIRouter()
    ml_router.load_state_dict(ck["ml_router"], strict=True)
    ml_router = ml_router.to(device).eval()
    dom_bank = DomainAdapterBank(model.roi_layout, model, rank=RANK_DOM)
    dom_bank.load_state_dict(ck["dom_bank"], strict=True)
    dom_bank = dom_bank.to(device).eval()
    return model, ml_router, dom_bank, float(ck["learned_delta_frames"])


@torch.no_grad()
def precompute_tokens_and_fixed_ml(
    model, ml_router: MultiLayerROIRouter, dom_bank: DomainAdapterBank,
    w2v_gpu: torch.Tensor, ml_gpu: torch.Tensor, delta_val: float, alpha_dom: float, device: torch.device, batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    toks = extract_ml_tokens(model, ml_router, w2v_gpu, ml_gpu, delta_val, batch_size=batch_size)
    roi_names = list(model.roi_layout.roi_names)
    fixed_list = []
    for s in range(0, len(toks), batch_size):
        tb = toks[s:s + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dom_blocks = dom_bank.forward_blocks(tb) if alpha_dom != 0.0 else None
            blks = []
            for i, name in enumerate(roi_names):
                head = model.roi_readouts[name]
                blk = head.coeff_shared(tb[:, i, :]) @ head.bases_shared
                if dom_blocks is not None:
                    blk = blk + alpha_dom * dom_blocks[name]
                blks.append(blk)
            fixed_list.append(torch.cat(blks, dim=-1).float())
    return toks.float(), torch.cat(fixed_list, dim=0)


def load_moth_unseen_cal_ml(sub: str, max_trs: int = 850) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    held = set(VAL_STORIES) | set(TEST_STORIES)
    sub_dir = FMRI_BASE / sub
    stories = sorted(p.stem for p in sub_dir.glob("*.npy") if not p.name.startswith("_") and p.stem not in held)
    xs, xmls, ys, tot = [], [], [], 0
    for s in stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        xm = np.load(ML_FEAT_DIR / f"{s}.npy")
        y = np.nan_to_num(np.load(sub_dir / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
        L = min(len(x), len(xm), len(y))
        xt, xmt, yt = x[:L][TRIM_START:-TRIM_END], xm[:L][TRIM_START:-TRIM_END], y[:L][TRIM_START:-TRIM_END]
        xs.append(torch.from_numpy(xt))
        xmls.append(torch.from_numpy(xmt))
        ys.append(yt)
        tot += len(xt)
        if tot >= max_trs:
            break
    return torch.cat(xs, 0)[:max_trs], torch.cat(xmls, 0)[:max_trs], np.concatenate(ys, 0)[:max_trs].astype(np.float32)


def precompute_cf_projectors(fixed_dev_bases: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    # Precompute B^T (B B^T + 1e-4 I)^{-1} of shape (V_i, R) per ROI
    pinvs = []
    for B in fixed_dev_bases:
        r_dim = B.shape[0]
        eye = 1e-4 * torch.eye(r_dim, device=device, dtype=torch.float32)
        gram = B @ B.T + eye
        pinvs.append(torch.linalg.solve(gram, B).T)  # (V_i, R)
    return pinvs


@torch.no_grad()
def adapt_closed_form(
    tok_cal: torch.Tensor, sh_cal: torch.Tensor, y_cal: torch.Tensor,
    tok_test: torch.Tensor, sh_test: torch.Tensor,
    roi_slices: list[slice], fixed_dev_bases: list[torch.Tensor], b_pinvs: list[torch.Tensor],
    init_w: list[torch.Tensor], init_b: list[torch.Tensor], lams_cf: list[float], device: torch.device,
) -> tuple[np.ndarray, float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    C = tok_cal.shape[0]
    ones_cal = torch.ones(C, 1, device=device, dtype=torch.float32)
    ones_test = torch.ones(len(tok_test), 1, device=device, dtype=torch.float32)

    # Batch X_aug over all 30 ROIs: (30, C, 257)
    X_cal = torch.cat([tok_cal.permute(1, 0, 2), ones_cal.unsqueeze(0).expand(30, C, 1)], dim=-1)  # (30, C, 257)
    XtX = torch.bmm(X_cal.transpose(1, 2), X_cal)  # (30, 257, 257)
    lam_t = torch.tensor(lams_cf, device=device, dtype=torch.float32).view(30, 1, 1)
    eye = torch.eye(257, device=device, dtype=torch.float32).unsqueeze(0)
    A = XtX + lam_t * eye  # (30, 257, 257)

    # Prior theta_0: (30, 257, R)
    theta0 = torch.stack([torch.cat([init_w[i].T, init_b[i].unsqueeze(0)], dim=0) for i in range(30)], dim=0)
    res_cal = y_cal - sh_cal
    Z_all = torch.stack([(res_cal[:, roi_slices[i]] @ b_pinvs[i]) - (X_cal[i] @ theta0[i]) for i in range(30)], dim=0)  # (30, C, R)
    rhs = torch.bmm(X_cal.transpose(1, 2), Z_all)  # (30, 257, R)
    delta_theta = torch.linalg.solve(A, rhs)
    theta_map = theta0 + delta_theta  # (30, 257, R)

    X_test = torch.cat([tok_test.permute(1, 0, 2), ones_test.unsqueeze(0).expand(30, len(tok_test), 1)], dim=-1)
    C_test = torch.bmm(X_test, theta_map)  # (30, T_test, R)
    pred_blocks = [C_test[i] @ fixed_dev_bases[i] for i in range(30)]
    pred_test = (sh_test + torch.cat(pred_blocks, dim=-1)).detach().cpu().numpy()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return pred_test, ms


def adapt_iterative(
    method: str,
    tok_cal: torch.Tensor, sh_cal: torch.Tensor, y_cal: torch.Tensor,
    tok_test: torch.Tensor, sh_test: torch.Tensor,
    roi_names: list[str], roi_slices: list[slice],
    norm_banks: list[torch.Tensor], fixed_dev_bases: list[torch.Tensor],
    init_w: list[torch.Tensor], init_b: list[torch.Tensor],
    lams_rho: list[float], lam_u: float, lam_lora: float,
    is_friends_pt: bool, device: torch.device,
) -> tuple[np.ndarray, float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y_c = y_cal - y_cal.mean(dim=0, keepdim=True)
    y_norm = y_c.norm(dim=0).clamp(min=1e-8)

    w_params = [nn.Parameter(w.clone()) for w in init_w]
    b_params = [nn.Parameter(b.clone()) for b in init_b]
    use_routing = (method == "Bayes_SR_AdaFS")
    use_lora = (method == "Bilinear_LoRA_Basis")

    param_groups = [{"params": w_params + b_params, "lr": LR_RHO}]
    if use_routing:
        u0_list, u_params = [], []
        for b_i in norm_banks:
            u0 = torch.zeros(b_i.shape[0], device=device, dtype=torch.float32)
            if is_friends_pt:
                u0[0] = 3.0
            u0_list.append(u0)
            u_params.append(nn.Parameter(u0.clone()))
        param_groups.append({"params": u_params, "lr": LR_U})
    if use_lora:
        rng = torch.Generator(device=device).manual_seed(42)
        u_lora, v_lora = [], []
        for i in range(len(roi_names)):
            r_dim, v_dim = fixed_dev_bases[i].shape
            u_l = nn.Parameter(torch.zeros(r_dim, LORA_RANK, device=device, dtype=torch.float32))
            v_l = nn.Parameter(torch.randn(LORA_RANK, v_dim, generator=rng, device=device, dtype=torch.float32) * 0.02)
            u_lora.append(u_l)
            v_lora.append(v_l)
        param_groups.append({"params": u_lora + v_lora, "lr": LR_LORA})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)

    def _forward(toks: torch.Tensor, sh_base: torch.Tensor) -> torch.Tensor:
        blocks = []
        for i in range(len(roi_names)):
            c = torch.nn.functional.linear(toks[:, i, :], w_params[i], b_params[i])
            if use_routing:
                basis = torch.einsum("s,srv->rv", torch.softmax(u_params[i], dim=0), norm_banks[i])
            elif use_lora:
                basis = fixed_dev_bases[i] + (u_lora[i] @ v_lora[i])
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
            anchor = anchor + lams_rho[i] * ((w_params[i] - init_w[i]).pow(2).sum() + (b_params[i] - init_b[i]).pow(2).sum())
        if use_routing:
            anchor = anchor + lam_u * sum((u_params[i] - u0_list[i]).pow(2).sum() for i in range(len(roi_names)))
        if use_lora:
            anchor = anchor + lam_lora * sum(u_lora[i].pow(2).sum() + v_lora[i].pow(2).sum() for i in range(len(roi_names)))
        (loss + anchor).backward()
        opt.step()

    with torch.no_grad():
        pred_test = _forward(tok_test, sh_test).detach().cpu().numpy()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return pred_test, ms


def run_eval_21st(tag: str, model_kind: str, shift: int, roi_layout, roi_isc_map: dict[str, float], device: torch.device) -> dict:
    w2v_21, subs_tgt = setup_21st(roi_layout, device)
    C_ref = 1600.0
    if model_kind == "ML_LTPE_UDS":
        model, ml_router, dom_bank, _ = load_ml_for_exp4(device, delta_override=0.0)
        ml_21 = torch.from_numpy(np.load(ML_21ST_PATH)).to(device)
        tokens_all, fixed_all = precompute_tokens_and_fixed_ml(model, ml_router, dom_bank, w2v_21, ml_21, 0.0, 0.0, device, batch_size=64)
        is_friends_pt = False
        del ml_router, dom_bank, ml_21
    else:
        model, dom_bank, is_friends_pt = load_model_for_exp2(model_kind, device, delta_override=0.0)
        tokens_all, fixed_all = precompute_tokens_and_fixed(model, w2v_21, device, dom_bank=dom_bank, alpha_dom=0.0, batch_size=64)
        del dom_bank
    del w2v_21

    tok_al, sh_al, subs_al = (tokens_all[:-shift], fixed_all[:-shift], [s[shift:] for s in subs_tgt]) if shift > 0 else (tokens_all, fixed_all, subs_tgt)
    n_tot = len(tok_al)
    tok_test, sh_test, subs_test = tok_al[n_tot - 400:], sh_al[n_tot - 400:], [s[n_tot - 400:] for s in subs_al]

    roi_names = list(roi_layout.roi_names)
    roi_slices = [roi_layout.roi_slices[n] for n in roi_names]
    norm_banks, fixed_dev_bases = prepare_norm_banks(model, roi_names, is_friends_pt, device)
    b_pinvs = precompute_cf_projectors(fixed_dev_bases, device)
    init_w = [model.roi_readouts[n].coeff_dev.weight.detach().float().to(device) for n in roi_names]
    init_b = [model.roi_readouts[n].coeff_dev.bias.detach().float().to(device) for n in roi_names]
    del model
    torch.cuda.empty_cache()

    isc_vals = np.array([roi_isc_map[n] for n in roi_names], dtype=np.float64)
    z_isc = np.clip((isc_vals - isc_vals.mean()) / max(float(isc_vals.std()), 1e-8), -2.0, 2.0)

    out = OrderedDict()
    out["shift"] = int(shift)
    out["methods"] = OrderedDict()
    cal_sizes = (100, 200, 400, 800, 1200, 1600)
    for m_name in METHODS:
        m_res = OrderedDict()
        for C in cal_sizes:
            tok_cal, sh_cal = tok_al[:C], sh_al[:C]
            lams_base = [LAMBDA_0] * 30
            lams_bayes = build_lambdas(roi_names, roi_isc_map, C, C_ref, BETA_DUR, GAMMA_ISC)
            lams_cf = [float(LAMBDA_CF_BASE * (C_ref / float(C)) * np.exp(GAMMA_ISC * float(z_isc[i]))) for i in range(30)]
            lam_u = LAM_U0 * (C_ref / float(C))
            lam_lora = LAMBDA_LORA_BASE * ((C_ref / float(C)) ** BETA_DUR)

            summs, rms, rrs, times = [], [], [], []
            for si in range(len(subs_al)):
                yc = torch.from_numpy(subs_al[si][:C]).float().to(device)
                if m_name == "ClosedForm_BayesMAP":
                    pred_t, ms = adapt_closed_form(tok_cal, sh_cal, yc, tok_test, sh_test, roi_slices, fixed_dev_bases, b_pinvs, init_w, init_b, lams_cf, device)
                else:
                    lr_rho = lams_base if m_name == "AppE2_Base" else lams_bayes
                    pred_t, ms = adapt_iterative(m_name, tok_cal, sh_cal, yc, tok_test, sh_test, roi_names, roi_slices, norm_banks, fixed_dev_bases, init_w, init_b, lr_rho, lam_u, lam_lora, is_friends_pt, device)
                summs.append(summarize_corrs(pearson_r_per_voxel(pred_t, subs_test[si]), roi_layout))
                rm, rr = compute_mean_and_resid_r(pred_t, subs_test[si], roi_layout)
                rms.append(rm)
                rrs.append(rr)
                times.append(ms)

            c_entry = {
                "lang20_r": float(np.mean([s["_lang20"] for s in summs])),
                "higher_r": float(np.mean([np.mean([s[k] for k in HIGHER_ORDER_ROIS]) for s in summs])),
                "r_mean": float(np.mean(rms)),
                "r_resid": float(np.mean(rrs)),
                "ms_per_sub": float(np.mean(times)),
            }
            m_res[str(C)] = c_entry
            print(f"  [Exp4 21st | {tag:11s} | {m_name:19s} | C={C:4d}] lang20={c_entry['lang20_r']:.4f} rr={c_entry['r_resid']:.4f} ({c_entry['ms_per_sub']:.1f}ms)", flush=True)
        out["methods"][m_name] = m_res
    return out


def run_eval_moth(tag: str, model_kind: str, roi_layout, roi_isc_map: dict[str, float], device: torch.device) -> dict:
    test_feats_gpu, test_fmri, test_spans, cal_by_sub = setup_moth(device)
    C_ref = 800.0
    if model_kind == "ML_LTPE_UDS":
        model, ml_router, dom_bank, learned_d = load_ml_for_exp4(device, delta_override=None)
        from exp3_ml_ltpe_rabbit import load_moth_split_ml
        _, test_ml, _, _ = load_moth_split_ml(TEST_STORIES)
        tok_test, sh_test = precompute_tokens_and_fixed_ml(model, ml_router, dom_bank, test_feats_gpu, test_ml.to(device), learned_d, 1.0, device, batch_size=256)
        cal_cache, cal_y = {}, {}
        for sub in UNSEEN_SUBS:
            xc, xcm, yc = load_moth_unseen_cal_ml(sub, max_trs=850)
            cal_cache[sub] = precompute_tokens_and_fixed_ml(model, ml_router, dom_bank, xc.to(device), xcm.to(device), learned_d, 1.0, device, batch_size=256)
            cal_y[sub] = yc
        is_friends_pt = False
        del ml_router, dom_bank, test_ml
    else:
        model, dom_bank, is_friends_pt = load_model_for_exp2(model_kind, device, delta_override=None)
        alpha_m = 1.0 if model_kind == "LTPE_UDS_RABBiT" else 0.0
        tok_test, sh_test = precompute_tokens_and_fixed(model, test_feats_gpu, device, dom_bank=dom_bank, alpha_dom=alpha_m, batch_size=256)
        cal_cache, cal_y = {}, {}
        for sub in UNSEEN_SUBS:
            cal_cache[sub] = precompute_tokens_and_fixed(model, cal_by_sub[sub][0].to(device), device, dom_bank=dom_bank, alpha_dom=alpha_m, batch_size=256)
            cal_y[sub] = cal_by_sub[sub][1]
        del dom_bank
    del test_feats_gpu

    roi_names = list(roi_layout.roi_names)
    roi_slices = [roi_layout.roi_slices[n] for n in roi_names]
    norm_banks, fixed_dev_bases = prepare_norm_banks(model, roi_names, is_friends_pt, device)
    b_pinvs = precompute_cf_projectors(fixed_dev_bases, device)
    init_w = [model.roi_readouts[n].coeff_dev.weight.detach().float().to(device) for n in roi_names]
    init_b = [model.roi_readouts[n].coeff_dev.bias.detach().float().to(device) for n in roi_names]
    del model
    torch.cuda.empty_cache()

    isc_vals = np.array([roi_isc_map[n] for n in roi_names], dtype=np.float64)
    z_isc = np.clip((isc_vals - isc_vals.mean()) / max(float(isc_vals.std()), 1e-8), -2.0, 2.0)

    out = OrderedDict()
    out["methods"] = OrderedDict()
    for m_name in METHODS:
        m_res = OrderedDict()
        for C in (100, 200, 400, 800):
            lams_base = [LAMBDA_0] * 30
            lams_bayes = build_lambdas(roi_names, roi_isc_map, C, C_ref, BETA_DUR, GAMMA_ISC)
            lams_cf = [float(LAMBDA_CF_BASE * (C_ref / float(C)) * np.exp(GAMMA_ISC * float(z_isc[i]))) for i in range(30)]
            lam_u = LAM_U0 * (C_ref / float(C))
            lam_lora = LAMBDA_LORA_BASE * ((C_ref / float(C)) ** BETA_DUR)
            summs, times = [], []
            for sub in UNSEEN_SUBS:
                tok_cal, sh_cal = cal_cache[sub][0][:C], cal_cache[sub][1][:C]
                yc = torch.from_numpy(cal_y[sub][:C]).float().to(device)
                if m_name == "ClosedForm_BayesMAP":
                    pred_t, ms = adapt_closed_form(tok_cal, sh_cal, yc, tok_test, sh_test, roi_slices, fixed_dev_bases, b_pinvs, init_w, init_b, lams_cf, device)
                else:
                    lr_rho = lams_base if m_name == "AppE2_Base" else lams_bayes
                    pred_t, ms = adapt_iterative(m_name, tok_cal, sh_cal, yc, tok_test, sh_test, roi_names, roi_slices, norm_banks, fixed_dev_bases, init_w, init_b, lr_rho, lam_u, lam_lora, is_friends_pt, device)
                summs.append(eval_temporal_r(pred_t, test_fmri[sub], test_spans, roi_layout))
                times.append(ms)
            c_entry = {
                "lang20_r": float(np.mean([s["_lang20"] for s in summs])),
                "higher_r": float(np.mean([np.mean([s[k] for k in HIGHER_ORDER_ROIS]) for s in summs])),
                "ms_per_sub": float(np.mean(times)),
            }
            m_res[str(C)] = c_entry
            print(f"  [Exp4 Moth | {tag:11s} | {m_name:19s} | C={C:4d}] lang20={c_entry['lang20_r']:.4f} ({c_entry['ms_per_sub']:.1f}ms)", flush=True)
        out["methods"][m_name] = m_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["g0", "g1", "g2", "merge"], required=True)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.group == "merge":
        res = OrderedDict({"narratives_21styear": OrderedDict(), "moth_unseen": OrderedDict()})
        for g in ("g0", "g1", "g2"):
            p = OUT_DIR / f"metrics_{g}.json"
            if p.exists():
                part = json.load(open(p))
                res["narratives_21styear"].update(part["narratives_21styear"])
                res["moth_unseen"].update(part["moth_unseen"])
        with open(OUT_DIR / "metrics.json", "w") as f:
            json.dump(res, f, indent=2)
        print("Saved", OUT_DIR / "metrics.json")
        return

    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    roi_isc_map = json.load(open(EXP1_DIR / "roi_isc_train8.json"))["roi_isc"]
    payload = OrderedDict({"narratives_21styear": OrderedDict(), "moth_unseen": OrderedDict()})

    if args.group == "g0":
        payload["narratives_21styear"]["Friends_PT"] = run_eval_21st("Friends_PT", "Friends_PT", 2, roi_layout, roi_isc_map, device)
        payload["moth_unseen"]["Friends_PT"] = run_eval_moth("Friends_PT", "Friends_PT", roi_layout, roi_isc_map, device)
    elif args.group == "g1":
        payload["narratives_21styear"]["LTPE_UDS"] = run_eval_21st("LTPE_UDS", "LTPE_UDS_RABBiT", 2, roi_layout, roi_isc_map, device)
        payload["moth_unseen"]["LTPE_UDS"] = run_eval_moth("LTPE_UDS", "LTPE_UDS_RABBiT", roi_layout, roi_isc_map, device)
    elif args.group == "g2":
        if (EXP3_DIR / "ml_ltpe_uds.pt").exists():
            m3 = json.load(open(EXP3_DIR / "metrics_ml_ltpe_uds.json"))
            sh = m3["narratives_21styear"]["best_shift"]
            payload["narratives_21styear"]["ML_LTPE_UDS"] = run_eval_21st("ML_LTPE_UDS", "ML_LTPE_UDS", sh, roi_layout, roi_isc_map, device)
            payload["moth_unseen"]["ML_LTPE_UDS"] = run_eval_moth("ML_LTPE_UDS", "ML_LTPE_UDS", roi_layout, roi_isc_map, device)

    with open(OUT_DIR / f"metrics_{args.group}.json", "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
