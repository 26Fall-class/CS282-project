"""Experiment 6 (Innovation 4): Brain-to-Audio Segment Retrieval Decoding.

Translates correlation gains into concrete BCI decoding accuracy:
  - Benchmark A (21styear test 400 TRs): M=40 non-overlapping 10-TR (14.9s) segments (chance Top-1=2.5%)
  - Benchmark B (Moth unseen UTS09-10 TEST_STORIES): non-overlapping 15-TR (30.0s) segments (~76 segs)

Evaluates:
  1. Zero-shot decoding: Friends_PT, Naive_Joint8, LTPE_Joint8, LTPE_UDS_RABBiT, ML_LTPE_UDS
  2. Few-shot decoding (AppE2_Base, ClosedForm_BayesMAP, Bayes_SR_AdaFS, Bilinear_LoRA_Basis)
     on LTPE_UDS and ML_LTPE_UDS at C in [100, 200, 400, 1600] (21styear) & [100, 200, 400, 800] (Moth)
"""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.model.roi_layout import FS6_ROI_DIMS, build_flat_roi_layout
from eval_narratives_21styear import LANGUAGE_ROIS, apply_shift
from exp1_pt_uds_rabbit import (
    OUT_DIR as EXP1_DIR,
    UNSEEN_SUBS,
    extract_tokens_batched,
    predict_from_tokens,
)
from exp2_sr_adafs import (
    BETA_DUR,
    GAMMA_ISC,
    LAMBDA_0,
    LAM_U0,
    build_lambdas,
    load_model_for_exp2,
    precompute_tokens_and_fixed,
    prepare_norm_banks,
    setup_21st,
    setup_moth,
)
from exp3_ml_ltpe_rabbit import ML_21ST_PATH, extract_ml_tokens, load_moth_split_ml
from exp4_bilinear_and_closedform import (
    EXP3_DIR,
    LAMBDA_CF_BASE,
    LAMBDA_LORA_BASE,
    METHODS,
    adapt_closed_form,
    adapt_iterative,
    load_ml_for_exp4,
    load_moth_unseen_cal_ml,
    precompute_cf_projectors,
    precompute_tokens_and_fixed_ml,
)
from finetune_moth_joint10 import TEST_STORIES


OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/exp6_retrieval"


def get_lang_idx(roi_layout) -> np.ndarray:
    idx = []
    for rn in LANGUAGE_ROIS:
        slc = roi_layout.roi_slices[rn]
        idx.append(np.arange(slc.start, slc.stop))
    return np.concatenate(idx, axis=0)


def segment_retrieval_metrics(pred: np.ndarray, target: np.ndarray, seg_slices: list[tuple[int, int]], lang_idx: np.ndarray) -> dict:
    p = pred[:, lang_idx].astype(np.float64)
    y = target[:, lang_idx].astype(np.float64)
    # Z-score each vertex across test sequence to equalize ROI variance
    p = (p - p.mean(axis=0, keepdims=True)) / np.clip(p.std(axis=0, keepdims=True), 1e-8, None)
    y = (y - y.mean(axis=0, keepdims=True)) / np.clip(y.std(axis=0, keepdims=True), 1e-8, None)

    P_vecs, Y_vecs = [], []
    for s, e in seg_slices:
        pv = p[s:e].reshape(-1)
        yv = y[s:e].reshape(-1)
        pv = (pv - pv.mean()) / max(float(pv.std()), 1e-8)
        yv = (yv - yv.mean()) / max(float(yv.std()), 1e-8)
        P_vecs.append(pv)
        Y_vecs.append(yv)
    P_mat = np.stack(P_vecs, axis=0)  # (M, D)
    Y_mat = np.stack(Y_vecs, axis=0)  # (M, D)
    # Sim[m, n] = similarity between audio pred seg m and observed brain seg n
    sim = (P_mat @ Y_mat.T) / float(P_mat.shape[1])
    M = len(seg_slices)

    # Brain-to-Audio retrieval: for each brain segment n (col), rank audio segments m (row)
    top1, top5, top10, ranks = 0, 0, 0, []
    for n in range(M):
        order = np.argsort(-sim[:, n])
        rk = int(np.where(order == n)[0][0]) + 1
        ranks.append(rk)
        if rk == 1:
            top1 += 1
        if rk <= 5:
            top5 += 1
        if rk <= 10:
            top10 += 1

    return {
        "num_segments": M,
        "top1_pct": float(100.0 * top1 / M),
        "top5_pct": float(100.0 * top5 / M),
        "top10_pct": float(100.0 * top10 / M),
        "median_rank": float(np.median(ranks)),
        "mean_diag_r": float(np.mean(np.diag(sim))),
    }


def eval_zero_shot_21st(roi_layout, lang_idx, w2v_21, subs_21, seg_slices_21, device):
    res = OrderedDict()
    specs = [
        ("Friends_PT", "Friends_PT", 2, 0.0),
        ("Naive_Joint8", "Naive_Joint8", 2, 0.0),
        ("LTPE_Joint8", "LTPE_Joint8", 2, 0.0),
        ("LTPE_UDS_RABBiT", "LTPE_UDS_RABBiT", 2, 0.0),
        ("ML_LTPE_UDS", "ML_LTPE_UDS", 2, 0.0),
    ]
    ml_21 = torch.from_numpy(np.load(ML_21ST_PATH)).to(device) if (EXP3_DIR / "ml_ltpe_uds.pt").exists() else None
    for name, kind, sh, alpha in specs:
        if kind == "ML_LTPE_UDS":
            if ml_21 is None:
                continue
            m, ml_r, db, _ = load_ml_for_exp4(device, delta_override=0.0)
            toks = extract_ml_tokens(m, ml_r, w2v_21, ml_21, 0.0, batch_size=64)
            preds_full = predict_from_tokens(m, toks, None, dom_bank=db, alpha_dom=alpha, batch_size=64)
            del m, ml_r, db, toks
        else:
            m, db, is_fr = load_model_for_exp2(kind, device, delta_override=0.0)
            toks = extract_tokens_batched(m, w2v_21, batch_size=64)
            preds_full = predict_from_tokens(m, toks, (0 if is_fr else None), dom_bank=db, alpha_dom=alpha, batch_size=64)
            del m, db, toks
        torch.cuda.empty_cache()

        # Align at native shift=2 and extract last 400 TRs
        p_al, _ = apply_shift(preds_full, subs_21[0], sh)
        subs_al = [s[sh:] for s in subs_21]
        p_test = p_al[len(p_al) - 400:]
        subs_test = [s[len(s) - 400:] for s in subs_al]
        grp_test = np.mean(subs_test, axis=0)

        grp_m = segment_retrieval_metrics(p_test, grp_test, seg_slices_21, lang_idx)
        ind_ms = [segment_retrieval_metrics(p_test, st, seg_slices_21, lang_idx) for st in subs_test]
        res[name] = {
            "group": grp_m,
            "indiv_mean": {
                "num_segments": grp_m["num_segments"],
                "top1_pct": float(np.mean([x["top1_pct"] for x in ind_ms])),
                "top5_pct": float(np.mean([x["top5_pct"] for x in ind_ms])),
                "top10_pct": float(np.mean([x["top10_pct"] for x in ind_ms])),
                "median_rank": float(np.mean([x["median_rank"] for x in ind_ms])),
                "mean_diag_r": float(np.mean([x["mean_diag_r"] for x in ind_ms])),
            },
        }
        print(f"[Retr ZS 21st | {name:16s}] Grp Top1={grp_m['top1_pct']:5.1f}% Top5={grp_m['top5_pct']:5.1f}% | Ind Top1={res[name]['indiv_mean']['top1_pct']:5.1f}% Top5={res[name]['indiv_mean']['top5_pct']:5.1f}%", flush=True)
    return res


def eval_zero_shot_moth(roi_layout, lang_idx, test_feats_gpu, test_ml_gpu, test_fmri, seg_slices_m, device):
    res = OrderedDict()
    specs = [
        ("Friends_PT", "Friends_PT", 0.0),
        ("LTPE_Joint8", "LTPE_Joint8", 0.0),
        ("LTPE_UDS_RABBiT", "LTPE_UDS_RABBiT", 1.0),
        ("ML_LTPE_UDS", "ML_LTPE_UDS", 1.0),
    ]
    for name, kind, alpha in specs:
        if kind == "ML_LTPE_UDS":
            if not (EXP3_DIR / "ml_ltpe_uds.pt").exists():
                continue
            m, ml_r, db, ld = load_ml_for_exp4(device, delta_override=None)
            toks = extract_ml_tokens(m, ml_r, test_feats_gpu, test_ml_gpu, ld, batch_size=256)
            pred = predict_from_tokens(m, toks, None, dom_bank=db, alpha_dom=alpha, batch_size=256)
            del m, ml_r, db, toks
        else:
            m, db, is_fr = load_model_for_exp2(kind, device, delta_override=None)
            toks = extract_tokens_batched(m, test_feats_gpu, batch_size=256)
            pred = predict_from_tokens(m, toks, (0 if is_fr else None), dom_bank=db, alpha_dom=alpha, batch_size=256)
            del m, db, toks
        torch.cuda.empty_cache()
        ind_ms = [segment_retrieval_metrics(pred, test_fmri[s], seg_slices_m, lang_idx) for s in UNSEEN_SUBS]
        res[name] = {
            "num_segments": ind_ms[0]["num_segments"],
            "top1_pct": float(np.mean([x["top1_pct"] for x in ind_ms])),
            "top5_pct": float(np.mean([x["top5_pct"] for x in ind_ms])),
            "top10_pct": float(np.mean([x["top10_pct"] for x in ind_ms])),
            "median_rank": float(np.mean([x["median_rank"] for x in ind_ms])),
        }
        print(f"[Retr ZS Moth | {name:16s}] Top1={res[name]['top1_pct']:5.1f}% Top5={res[name]['top5_pct']:5.1f}% Top10={res[name]['top10_pct']:5.1f}%", flush=True)
    return res


def eval_fewshot_21st(model_kind: str, roi_layout, roi_isc_map, lang_idx, w2v_21, subs_21, seg_slices_21, device):
    shift = 2
    C_ref = 1600.0
    if model_kind == "ML_LTPE_UDS":
        m, ml_r, db, _ = load_ml_for_exp4(device, delta_override=0.0)
        ml_21 = torch.from_numpy(np.load(ML_21ST_PATH)).to(device)
        toks_all, fix_all = precompute_tokens_and_fixed_ml(m, ml_r, db, w2v_21, ml_21, 0.0, 0.0, device, batch_size=64)
        is_fr = False
        del ml_r, db, ml_21
    else:
        m, db, is_fr = load_model_for_exp2(model_kind, device, delta_override=0.0)
        toks_all, fix_all = precompute_tokens_and_fixed(m, w2v_21, device, dom_bank=db, alpha_dom=0.0, batch_size=64)
        del db
    tok_al, sh_al, subs_al = toks_all[:-shift], fix_all[:-shift], [s[shift:] for s in subs_21]
    n_tot = len(tok_al)
    tok_test, sh_test, subs_test = tok_al[n_tot - 400:], sh_al[n_tot - 400:], [s[n_tot - 400:] for s in subs_al]

    roi_names = list(roi_layout.roi_names)
    roi_slices = [roi_layout.roi_slices[n] for n in roi_names]
    norm_banks, fixed_dev_bases = prepare_norm_banks(m, roi_names, is_fr, device)
    b_pinvs = precompute_cf_projectors(fixed_dev_bases, device)
    init_w = [m.roi_readouts[n].coeff_dev.weight.detach().float().to(device) for n in roi_names]
    init_b = [m.roi_readouts[n].coeff_dev.bias.detach().float().to(device) for n in roi_names]
    del m
    torch.cuda.empty_cache()

    isc_vals = np.array([roi_isc_map[n] for n in roi_names], dtype=np.float64)
    z_isc = np.clip((isc_vals - isc_vals.mean()) / max(float(isc_vals.std()), 1e-8), -2.0, 2.0)

    out = OrderedDict()
    for m_name in METHODS:
        out[m_name] = OrderedDict()
        for C in (100, 200, 400, 1600):
            lams_base = [LAMBDA_0] * 30
            lams_bayes = build_lambdas(roi_names, roi_isc_map, C, C_ref, BETA_DUR, GAMMA_ISC)
            lams_cf = [float(LAMBDA_CF_BASE * (C_ref / float(C)) * np.exp(GAMMA_ISC * float(z_isc[i]))) for i in range(30)]
            lam_u = LAM_U0 * (C_ref / float(C))
            lam_lora = LAMBDA_LORA_BASE * ((C_ref / float(C)) ** BETA_DUR)
            ind_ms = []
            for si in range(len(subs_al)):
                yc = torch.from_numpy(subs_al[si][:C]).float().to(device)
                if m_name == "ClosedForm_BayesMAP":
                    pred_t, _ = adapt_closed_form(tok_al[:C], sh_al[:C], yc, tok_test, sh_test, roi_slices, fixed_dev_bases, b_pinvs, init_w, init_b, lams_cf, device)
                else:
                    lr_r = lams_base if m_name == "AppE2_Base" else lams_bayes
                    pred_t, _ = adapt_iterative(m_name, tok_al[:C], sh_al[:C], yc, tok_test, sh_test, roi_names, roi_slices, norm_banks, fixed_dev_bases, init_w, init_b, lr_r, lam_u, lam_lora, is_fr, device)
                ind_ms.append(segment_retrieval_metrics(pred_t, subs_test[si], seg_slices_21, lang_idx))
            out[m_name][str(C)] = {
                "top1_pct": float(np.mean([x["top1_pct"] for x in ind_ms])),
                "top5_pct": float(np.mean([x["top5_pct"] for x in ind_ms])),
                "top10_pct": float(np.mean([x["top10_pct"] for x in ind_ms])),
                "median_rank": float(np.mean([x["median_rank"] for x in ind_ms])),
            }
            print(f"[Retr FS 21st | {model_kind:11s} | {m_name:19s} | C={C:4d}] Top1={out[m_name][str(C)]['top1_pct']:5.1f}% Top5={out[m_name][str(C)]['top5_pct']:5.1f}% MedRk={out[m_name][str(C)]['median_rank']:.1f}", flush=True)
    return out


def eval_fewshot_moth(model_kind: str, roi_layout, roi_isc_map, lang_idx, test_feats_gpu, test_ml_gpu, test_fmri, seg_slices_m, cal_by_sub, device):
    C_ref = 800.0
    if model_kind == "ML_LTPE_UDS":
        m, ml_r, db, ld = load_ml_for_exp4(device, delta_override=None)
        tok_test, sh_test = precompute_tokens_and_fixed_ml(m, ml_r, db, test_feats_gpu, test_ml_gpu, ld, 1.0, device, batch_size=256)
        cal_cache, cal_y = {}, {}
        for sub in UNSEEN_SUBS:
            xc, xcm, yc = load_moth_unseen_cal_ml(sub, max_trs=850)
            cal_cache[sub] = precompute_tokens_and_fixed_ml(m, ml_r, db, xc.to(device), xcm.to(device), ld, 1.0, device, batch_size=256)
            cal_y[sub] = yc
        is_fr = False
        del ml_r, db
    else:
        m, db, is_fr = load_model_for_exp2(model_kind, device, delta_override=None)
        tok_test, sh_test = precompute_tokens_and_fixed(m, test_feats_gpu, device, dom_bank=db, alpha_dom=1.0, batch_size=256)
        cal_cache, cal_y = {}, {}
        for sub in UNSEEN_SUBS:
            cal_cache[sub] = precompute_tokens_and_fixed(m, cal_by_sub[sub][0].to(device), device, dom_bank=db, alpha_dom=1.0, batch_size=256)
            cal_y[sub] = cal_by_sub[sub][1]
        del db
    roi_names = list(roi_layout.roi_names)
    roi_slices = [roi_layout.roi_slices[n] for n in roi_names]
    norm_banks, fixed_dev_bases = prepare_norm_banks(m, roi_names, is_fr, device)
    b_pinvs = precompute_cf_projectors(fixed_dev_bases, device)
    init_w = [m.roi_readouts[n].coeff_dev.weight.detach().float().to(device) for n in roi_names]
    init_b = [m.roi_readouts[n].coeff_dev.bias.detach().float().to(device) for n in roi_names]
    del m
    torch.cuda.empty_cache()

    isc_vals = np.array([roi_isc_map[n] for n in roi_names], dtype=np.float64)
    z_isc = np.clip((isc_vals - isc_vals.mean()) / max(float(isc_vals.std()), 1e-8), -2.0, 2.0)

    out = OrderedDict()
    for m_name in METHODS:
        out[m_name] = OrderedDict()
        for C in (100, 200, 400, 800):
            lams_base = [LAMBDA_0] * 30
            lams_bayes = build_lambdas(roi_names, roi_isc_map, C, C_ref, BETA_DUR, GAMMA_ISC)
            lams_cf = [float(LAMBDA_CF_BASE * (C_ref / float(C)) * np.exp(GAMMA_ISC * float(z_isc[i]))) for i in range(30)]
            lam_u = LAM_U0 * (C_ref / float(C))
            lam_lora = LAMBDA_LORA_BASE * ((C_ref / float(C)) ** BETA_DUR)
            ind_ms = []
            for sub in UNSEEN_SUBS:
                yc = torch.from_numpy(cal_y[sub][:C]).float().to(device)
                if m_name == "ClosedForm_BayesMAP":
                    pred_t, _ = adapt_closed_form(cal_cache[sub][0][:C], cal_cache[sub][1][:C], yc, tok_test, sh_test, roi_slices, fixed_dev_bases, b_pinvs, init_w, init_b, lams_cf, device)
                else:
                    lr_r = lams_base if m_name == "AppE2_Base" else lams_bayes
                    pred_t, _ = adapt_iterative(m_name, cal_cache[sub][0][:C], cal_cache[sub][1][:C], yc, tok_test, sh_test, roi_names, roi_slices, norm_banks, fixed_dev_bases, init_w, init_b, lr_r, lam_u, lam_lora, is_fr, device)
                ind_ms.append(segment_retrieval_metrics(pred_t, test_fmri[sub], seg_slices_m, lang_idx))
            out[m_name][str(C)] = {
                "top1_pct": float(np.mean([x["top1_pct"] for x in ind_ms])),
                "top5_pct": float(np.mean([x["top5_pct"] for x in ind_ms])),
                "top10_pct": float(np.mean([x["top10_pct"] for x in ind_ms])),
                "median_rank": float(np.mean([x["median_rank"] for x in ind_ms])),
            }
            print(f"[Retr FS Moth | {model_kind:11s} | {m_name:19s} | C={C:4d}] Top1={out[m_name][str(C)]['top1_pct']:5.1f}% Top5={out[m_name][str(C)]['top5_pct']:5.1f}%", flush=True)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    lang_idx = get_lang_idx(roi_layout)
    roi_isc_map = json.load(open(EXP1_DIR / "roi_isc_train8.json"))["roi_isc"]

    w2v_21, subs_21 = setup_21st(roi_layout, device)
    seg_slices_21 = [(k * 10, (k + 1) * 10) for k in range(40)]  # M=40 non-overlapping 10-TR (14.9s) segments
    zs_21 = eval_zero_shot_21st(roi_layout, lang_idx, w2v_21, subs_21, seg_slices_21, device)

    fs_21 = OrderedDict()
    for mk in ("LTPE_UDS_RABBiT", "ML_LTPE_UDS"):
        if mk == "ML_LTPE_UDS" and not (EXP3_DIR / "ml_ltpe_uds.pt").exists():
            continue
        fs_21[mk] = eval_fewshot_21st(mk, roi_layout, roi_isc_map, lang_idx, w2v_21, subs_21, seg_slices_21, device)
    del w2v_21
    torch.cuda.empty_cache()

    test_feats_gpu, test_fmri, test_spans, cal_by_sub = setup_moth(device)
    _, test_ml, _, _ = load_moth_split_ml(TEST_STORIES)
    test_ml_gpu = test_ml.to(device)
    seg_slices_m = []
    for _, s_tr, e_tr in test_spans:
        for st in range(s_tr, e_tr - 15 + 1, 15):
            seg_slices_m.append((st, st + 15))
    print(f"Moth test retrieval segments: M={len(seg_slices_m)} (15-TR = 30.0s each)", flush=True)

    zs_m = eval_zero_shot_moth(roi_layout, lang_idx, test_feats_gpu, test_ml_gpu, test_fmri, seg_slices_m, device)
    fs_m = OrderedDict()
    for mk in ("LTPE_UDS_RABBiT", "ML_LTPE_UDS"):
        if mk == "ML_LTPE_UDS" and not (EXP3_DIR / "ml_ltpe_uds.pt").exists():
            continue
        fs_m[mk] = eval_fewshot_moth(mk, roi_layout, roi_isc_map, lang_idx, test_feats_gpu, test_ml_gpu, test_fmri, seg_slices_m, cal_by_sub, device)

    res = OrderedDict({
        "21styear": {"zero_shot": zs_21, "few_shot": fs_21, "num_segments": len(seg_slices_21), "seg_seconds": 14.9},
        "moth_unseen": {"zero_shot": zs_m, "few_shot": fs_m, "num_segments": len(seg_slices_m), "seg_seconds": 30.0},
        "wall_seconds": round(time.time() - t0, 1),
    })
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {OUT_DIR / 'metrics.json'} in {res['wall_seconds']}s")


if __name__ == "__main__":
    main()
