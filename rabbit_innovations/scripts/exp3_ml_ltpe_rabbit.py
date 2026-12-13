"""Experiment 3 (Innovation 1): ML-LTPE-RABBiT (ROI-Aware 12-Layer Acoustic-to-Linguistic Fusion).

Augments LTPE-RABBiT with a lightweight MultiLayerROIRouter across all 12 frozen wav2vec2 layers
(10 x 1.0s physical-time bins), learning per-ROI layer weights alpha (30 x 12) and lag weights beta (30 x 10).

Supports:
  --variant ML_LTPE_Joint8  (no UDS / no L2SP)
  --variant ML_LTPE_UDS     (L2SP=1e-5 + DomainAdapterBank rank=15)
  --merge                   Combine metrics_ml_*.json into outputs/exp3_ml_ltpe/metrics.json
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.eval.metrics import correlation_4fold
from rabbit.inference.audio import load_audio
from rabbit.model import build_flat_roi_layout
from rabbit.model.roi_layout import FS6_ROI_DIMS
from rabbit.train.loss import UnscaledCorrelationLoss
from eval_narratives_21styear import (
    AUDIO_PATH as NARR_AUDIO_PATH,
    FMRI_DIR as NARR_FMRI_DIR,
    ONNX_PT_CKPT,
    SUBJECTS as NARR_SUBS,
    apply_shift,
    build_grid,
    compute_mean_and_resid_r,
    extract_backbone_feats,
    summarize_corrs,
    sweep_zero_shot,
)
from exp1_pt_uds_rabbit import (
    ALL_MOTH_SUBS,
    DomainAdapterBank,
    HIGHER_ORDER_ROIS,
    RANK_DOM,
    ROI_GROUPS,
    TRAIN_SUBS,
    T_REF,
    UNIQ_TR_BATCH,
    UNSEEN_SUBS,
    build_joint8_model,
    encode_tokens,
    readout_universal_and_dev,
    summarize_moth_metrics,
)
from exp1b_ltpe_rabbit import (
    LAMBDA_SP,
    LR_TAU_JOINT,
    LR_TAU_WARM,
    LearnableTimeShiftPE,
    NUM_EPOCHS,
    PATIENCE,
    WARM_STEPS_TAU,
    verify_ltpe_exactness,
)
from finetune_moth_joint10 import FEAT_DIR, FMRI_BASE, TEST_STORIES, TRIM_END, TRIM_START, VAL_STORIES, eval_temporal_r


ML_FEAT_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_12l_10bin"
ML_21ST_PATH = Path(__file__).resolve().parent.parent / "cache/narratives_21styear/21styear_w2v_12l_10bin.npy"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/exp3_ml_ltpe"


class MultiLayerROIRouter(nn.Module):
    """Per-ROI attention router over 12 wav2vec2 layers and 10 physical-time 1.0s bins."""

    def __init__(self, num_rois: int = 30, num_layers: int = 12, num_bins: int = 10, in_dim: int = 768, hid_dim: int = 256):
        super().__init__()
        self.num_rois = num_rois
        self.num_layers = num_layers
        self.num_bins = num_bins
        self.layer_norms = nn.ModuleList([nn.LayerNorm(in_dim) for _ in range(num_layers)])
        self.proj = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.GELU())
        self.layer_logits = nn.Parameter(torch.zeros(num_rois, num_layers))
        self.time_logits = nn.Parameter(torch.zeros(num_rois, num_bins))
        self.out_proj = nn.Linear(hid_dim, hid_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, ml_feats: torch.Tensor, delta_frames: float | torch.Tensor = 0.0) -> torch.Tensor:
        # ml_feats: (B, 12, 10, 768)
        b, l, k, d = ml_feats.shape
        normed = [self.layer_norms[li](ml_feats[:, li, :, :]) for li in range(l)]
        h = self.proj(torch.stack(normed, dim=1))  # (B, 12, 10, 256)

        # Differentiable physical-time shift along the 10-bin axis ([-1, 1] spans 9.0s, half-span=4.5s)
        if not (isinstance(delta_frames, (int, float)) and abs(delta_frames) < 1e-7):
            shift_norm = (delta_frames / 50.0) / 4.5
            base_x = torch.linspace(-1.0, 1.0, k, device=h.device, dtype=torch.float32)
            gx = (base_x - shift_norm).view(1, 1, k, 1).expand(b * l, 1, k, 1)
            gy = torch.zeros_like(gx)
            grid = torch.cat([gx, gy], dim=-1)  # (B*12, 1, K, 2)
            h_4d = h.reshape(b * l, k, h.shape[-1]).transpose(1, 2).unsqueeze(2).float()
            h_shifted = F.grid_sample(h_4d, grid, mode="bilinear", padding_mode="border", align_corners=True)
            h = h_shifted.squeeze(2).transpose(1, 2).reshape(b, l, k, -1).to(h.dtype)

        alpha = torch.softmax(self.layer_logits, dim=-1).to(h.dtype)  # (30, 12)
        beta = torch.softmax(self.time_logits, dim=-1).to(h.dtype)    # (30, 10)
        # First mix temporal bins per ROI? Wait: einsum directly
        roi_ctx = torch.einsum("il,ik,blkd->bid", alpha, beta, h)     # (B, 30, 256)
        return self.out_proj(roi_ctx)


def verify_ml_router_identity() -> None:
    r = MultiLayerROIRouter()
    x = torch.randn(2, 12, 10, 768)
    with torch.no_grad():
        y0 = r(x, 0.0)
        assert float(y0.abs().max().item()) == 0.0
        # Also verify grid_sample at delta=0 preserves signal
        h = torch.randn(2, 12, 10, 256)
        base_x = torch.linspace(-1.0, 1.0, 10).view(1, 1, 10, 1).expand(24, 1, 10, 1)
        grid = torch.cat([base_x, torch.zeros_like(base_x)], dim=-1)
        hs = F.grid_sample(h.reshape(24, 10, 256).transpose(1, 2).unsqueeze(2), grid, mode="bilinear", padding_mode="border", align_corners=True)
        diff = float((hs.squeeze(2).transpose(1, 2).reshape(2, 12, 10, 256) - h).abs().max().item())
        assert diff < 1e-5, f"grid_sample diff={diff}"


def load_train8_csr_ml(device: torch.device):
    held = set(VAL_STORIES) | set(TEST_STORIES)
    train_stories = sorted(p.stem for p in FEAT_DIR.glob("*.npy") if not p.name.startswith("_") and p.stem not in held)
    uniq_feats, uniq_ml, story_base_tr, story_max_trs, cur_tr = [], [], {}, {}, 0
    for s in train_stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        xm = np.load(ML_FEAT_DIR / f"{s}.npy")
        assert len(x) == len(xm), f"TR mismatch {s}: {len(x)} vs {len(xm)}"
        story_base_tr[s] = cur_tr
        story_max_trs[s] = len(x)
        uniq_feats.append(torch.from_numpy(x[TRIM_START:-TRIM_END]))
        uniq_ml.append(torch.from_numpy(xm[TRIM_START:-TRIM_END]))
        cur_tr += len(x) - TRIM_START - TRIM_END
    unique_train_feats_gpu = torch.cat(uniq_feats, dim=0).to(device)
    unique_train_ml_gpu = torch.cat(uniq_ml, dim=0).to(device)
    del uniq_feats, uniq_ml
    n_uniq_tr = len(unique_train_feats_gpu)

    rows_fmri = [[] for _ in range(n_uniq_tr)]
    rows_sub = [[] for _ in range(n_uniq_tr)]
    for sub_idx, sub in enumerate(TRAIN_SUBS):
        sub_dir = FMRI_BASE / sub
        sub_avail = sorted(p.stem for p in sub_dir.glob("*.npy") if not p.name.startswith("_") and p.stem not in held)
        for s in sub_avail:
            y = np.nan_to_num(np.load(sub_dir / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
            L = min(len(y), story_max_trs[s])
            y_trim = y[:L][TRIM_START:-TRIM_END]
            base = story_base_tr[s]
            for lt in range(len(y_trim)):
                rows_fmri[base + lt].append(y_trim[lt])
                rows_sub[base + lt].append(sub_idx)

    offsets = np.zeros(n_uniq_tr + 1, dtype=np.int64)
    flat_fmri, flat_sub = [], []
    for t in range(n_uniq_tr):
        offsets[t + 1] = offsets[t] + len(rows_sub[t])
        if rows_sub[t]:
            flat_fmri.extend(rows_fmri[t])
            flat_sub.extend(rows_sub[t])
    del rows_fmri, rows_sub
    sorted_fmri_gpu = torch.from_numpy(np.stack(flat_fmri, axis=0)).to(device)
    sorted_sub_gpu = torch.tensor(flat_sub, dtype=torch.long, device=device)
    del flat_fmri, flat_sub
    print(f"Train8 ML CSR ready: {len(sorted_sub_gpu)} pairs, VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)
    return unique_train_feats_gpu, unique_train_ml_gpu, offsets, sorted_fmri_gpu, sorted_sub_gpu


def load_moth_split_ml(stories: list[str]) -> tuple[torch.Tensor, torch.Tensor, dict[str, np.ndarray], list[tuple[str, int, int]]]:
    feats_list, ml_list, spans = [], [], []
    cur = 0
    story_lens = {}
    for s in stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        xm = np.load(ML_FEAT_DIR / f"{s}.npy")
        min_l = min(len(x), len(xm))
        for sub in ALL_MOTH_SUBS:
            L_sub = np.load(FMRI_BASE / sub / f"{s}.npy", mmap_mode="r").shape[0]
            min_l = min(min_l, L_sub)
        story_lens[s] = min_l
        feats_list.append(torch.from_numpy(x[:min_l][TRIM_START:-TRIM_END]))
        ml_list.append(torch.from_numpy(xm[:min_l][TRIM_START:-TRIM_END]))
        spans.append((s, cur, cur + (min_l - TRIM_START - TRIM_END)))
        cur += (min_l - TRIM_START - TRIM_END)

    fmri_by_sub = {}
    for sub in ALL_MOTH_SUBS:
        ys = []
        for s in stories:
            L = story_lens[s]
            y = np.nan_to_num(np.load(FMRI_BASE / sub / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
            ys.append(y[:L][TRIM_START:-TRIM_END])
        fmri_by_sub[sub] = np.concatenate(ys, axis=0)
    return torch.cat(feats_list, dim=0), torch.cat(ml_list, dim=0), fmri_by_sub, spans


@torch.no_grad()
def extract_ml_tokens(model, ml_router: MultiLayerROIRouter, feats_gpu: torch.Tensor, ml_gpu: torch.Tensor, delta_val: float | torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    ml_router.eval()
    toks = []
    for i in range(0, len(feats_gpu), batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t = encode_tokens(model, feats_gpu[i:i + batch_size]) + ml_router(ml_gpu[i:i + batch_size], delta_val)
            toks.append(t)
    return torch.cat(toks, dim=0)


@torch.no_grad()
def predict_from_ml_tokens(model, toks_gpu: torch.Tensor, sub_idx: int | None, dom_bank: DomainAdapterBank | None = None, alpha_dom: float = 0.0, batch_size: int = 256) -> np.ndarray:
    model.eval()
    if dom_bank is not None:
        dom_bank.eval()
    outs = []
    for i in range(0, len(toks_gpu), batch_size):
        tb = toks_gpu[i:i + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sb = None if sub_idx is None else torch.full((len(tb),), sub_idx, dtype=torch.long, device=tb.device)
            pred = readout_universal_and_dev(model, tb, sb, dom_bank=dom_bank, alpha_dom=alpha_dom)
        outs.append(pred.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def eval_21st_ml(model, ml_router: MultiLayerROIRouter, w2v_gpu: torch.Tensor, ml_21_gpu: torch.Tensor, mean_tgt: np.ndarray, subs_tgt: list[np.ndarray], roi_layout, dom_bank: DomainAdapterBank | None = None, alpha_dom: float = 0.0) -> dict:
    model.position_encoder.set_eval_delta(0.0)
    toks = extract_ml_tokens(model, ml_router, w2v_gpu, ml_21_gpu, delta_val=0.0, batch_size=64)
    preds = predict_from_ml_tokens(model, toks, None, dom_bank=dom_bank, alpha_dom=alpha_dom, batch_size=64)
    model.position_encoder.set_eval_delta(None)

    best_shift, sweep, _, _ = sweep_zero_shot(preds, mean_tgt, subs_tgt, roi_layout, shifts=(0, 1, 2, 3))

    def _eval_at_shift(sh: int) -> dict:
        p_s, t_s = apply_shift(preds, mean_tgt, sh)
        m_grp = summarize_corrs(correlation_4fold(p_s, t_s, n_folds=4), roi_layout)
        ind_rs, rm_list, rr_list = [], [], []
        for sub_t in subs_tgt:
            ps, ts = apply_shift(preds, sub_t, sh)
            ind_rs.append(correlation_4fold(ps, ts, n_folds=4))
            rm, rr = compute_mean_and_resid_r(ps, ts, roi_layout)
            rm_list.append(rm)
            rr_list.append(rr)
        m_ind = summarize_corrs(np.mean(ind_rs, axis=0), roi_layout)

        def _pack(m: dict) -> dict:
            return {
                "lang20_r": float(m["_lang20"]),
                "all30_r": float(m["_all30"]),
                "higher_r": float(np.mean([m[k] for k in HIGHER_ORDER_ROIS])),
                "roi_groups": {g: float(0.5 * (m[f"{g}_lh"] + m[f"{g}_rh"])) for g in ROI_GROUPS},
            }

        return {
            "shift": int(sh),
            "r_group": _pack(m_grp),
            "r_indiv": _pack(m_ind),
            "r_mean_indiv": float(np.mean(rm_list)),
            "r_resid_indiv": float(np.mean(rr_list)),
        }

    del toks
    orc = _eval_at_shift(best_shift)
    nat2 = _eval_at_shift(2) if best_shift != 2 else orc
    return {
        "best_shift": int(best_shift),
        "shift_sweep_r_group": {str(k): float(v) for k, v in sweep.items()},
        "oracle_shift": orc,
        "native_shift2": nat2,
        "r_group": orc["r_group"],
        "r_indiv": orc["r_indiv"],
        "r_mean_indiv": orc["r_mean_indiv"],
        "r_resid_indiv": orc["r_resid_indiv"],
    }


def train_variant(variant: str, device: torch.device) -> None:
    use_l2sp = (variant == "ML_LTPE_UDS")
    use_uds = (variant == "ML_LTPE_UDS")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    verify_ltpe_exactness()
    verify_ml_router_identity()
    print(f"[{variant}] Verified LTPE & MultiLayerROIRouter exactness.", flush=True)

    unique_feats_gpu, unique_ml_gpu, offsets, sorted_fmri_gpu, sorted_sub_gpu = load_train8_csr_ml(device)
    n_uniq_tr = len(unique_feats_gpu)
    val_feats, val_ml, val_fmri, val_spans = load_moth_split_ml(VAL_STORIES)
    test_feats, test_ml, test_fmri, test_spans = load_moth_split_ml(TEST_STORIES)
    val_feats_gpu, val_ml_gpu = val_feats.to(device), val_ml.to(device)
    test_feats_gpu, test_ml_gpu = test_feats.to(device), test_ml.to(device)
    del val_feats, val_ml, test_feats, test_ml

    torch.manual_seed(122)
    np.random.seed(122)
    model = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=False).to(device)
    ltpe = LearnableTimeShiftPE(d_model=256, temperature=10_000.0, t_ref=T_REF, init_delta=0.0).to(device)
    model.position_encoder = ltpe
    ml_router = MultiLayerROIRouter().to(device)
    roi_layout = model.roi_layout
    dom_bank = DomainAdapterBank(roi_layout, model, rank=RANK_DOM).to(device) if use_uds else None
    criterion = UnscaledCorrelationLoss(roi_layout.roi_slices, lambda_corr=1.0, lambda_l2=1.0)

    # Phase 1: 150-step tau warm-start
    for par in model.parameters():
        par.requires_grad_(False)
    for par in ml_router.parameters():
        par.requires_grad_(False)
    if dom_bank is not None:
        for par in dom_bank.parameters():
            par.requires_grad_(False)
    ltpe.delta_frames.requires_grad_(True)
    opt_tau = torch.optim.Adam([ltpe.delta_frames], lr=LR_TAU_WARM)
    rng = np.random.default_rng(122)
    for step in range(1, WARM_STEPS_TAU + 1):
        tr_b = rng.integers(0, n_uniq_tr, size=64)
        loc_i, row_i = [], []
        for li, tid in enumerate(tr_b):
            s_off, e_off = offsets[tid], offsets[tid + 1]
            if e_off > s_off:
                loc_i.append(li)
                row_i.append(rng.integers(s_off, e_off))
        tr_g = torch.from_numpy(tr_b).to(device)
        loc_g = torch.tensor(loc_i, dtype=torch.long, device=device)
        row_g = torch.tensor(row_i, dtype=torch.long, device=device)
        opt_tau.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks = encode_tokens(model, unique_feats_gpu[tr_g])
            pred = readout_universal_and_dev(model, toks[loc_g], sorted_sub_gpu[row_g], dom_bank=None, alpha_dom=0.0)
            loss = criterion(pred, sorted_fmri_gpu[row_g])
        loss.backward()
        opt_tau.step()
    warm_delta = float(ltpe.delta_frames.item())
    print(f"[{variant}] tau warm-start converged to {warm_delta:+.2f} frames ({warm_delta/50.0:+.2f}s)", flush=True)

    # Phase 2: Joint training
    dec_params, base_params, init_sp_pairs = [], [], []
    for mod in [model.input_proj, model.input_norm, model.query_embed, model.decoder]:
        for par in mod.parameters():
            par.requires_grad_(True)
            dec_params.append(par)
            if use_l2sp:
                init_sp_pairs.append((par, par.detach().clone()))
    for head in model.roi_readouts.values():
        for par in head.coeff_shared.parameters():
            par.requires_grad_(True)
            dec_params.append(par)
            if use_l2sp:
                init_sp_pairs.append((par, par.detach().clone()))
        for par in head.coeff_dev.parameters():
            par.requires_grad_(True)
            dec_params.append(par)
        head.bases_shared.requires_grad_(True)
        head.bases_dev.requires_grad_(True)
        base_params.append(head.bases_shared)
        base_params.append(head.bases_dev)
        if use_l2sp:
            init_sp_pairs.append((head.bases_shared, head.bases_shared.detach().clone()))

    for par in ml_router.parameters():
        par.requires_grad_(True)
    ml_params = list(ml_router.parameters())

    param_groups = [
        {"params": dec_params, "lr": 5e-4, "weight_decay": 1e-2},
        {"params": base_params, "lr": 1e-4, "weight_decay": 0.0},
        {"params": ml_params, "lr": 1e-3, "weight_decay": 1e-3},
        {"params": [ltpe.delta_frames], "lr": LR_TAU_JOINT, "weight_decay": 0.0},
    ]
    all_trainable = dec_params + base_params + ml_params + [ltpe.delta_frames]
    if dom_bank is not None:
        for par in dom_bank.parameters():
            par.requires_grad_(True)
        dc = list(dom_bank.coeff_dom.parameters())
        db = list(dom_bank.bases_dom.parameters())
        param_groups.append({"params": dc, "lr": 5e-4, "weight_decay": 0.0})
        param_groups.append({"params": db, "lr": 3e-4, "weight_decay": 0.0})
        all_trainable = all_trainable + dc + db

    optimizer = torch.optim.AdamW(param_groups)
    best_val_lang, best_ep, best_delta = -1e9, 0, warm_delta
    best_model_sd, best_ml_sd, best_dom_sd = None, None, None
    no_improve = 0
    history = []

    for ep in range(1, NUM_EPOCHS + 1):
        model.train()
        ml_router.train()
        if dom_bank is not None:
            dom_bank.train()
        perm = np.random.permutation(n_uniq_tr)
        tot_loss, n_steps = 0.0, 0
        for i in range(0, n_uniq_tr, UNIQ_TR_BATCH):
            tr_b = perm[i:i + UNIQ_TR_BATCH]
            loc_i, row_i = [], []
            for li, tid in enumerate(tr_b):
                s_off, e_off = offsets[tid], offsets[tid + 1]
                cnt = e_off - s_off
                if cnt > 0:
                    loc_i.append(np.full(cnt, li, dtype=np.int64))
                    row_i.append(np.arange(s_off, e_off, dtype=np.int64))
            if not row_i:
                continue
            tr_g = torch.from_numpy(tr_b).to(device)
            loc_g = torch.from_numpy(np.concatenate(loc_i)).to(device)
            row_g = torch.from_numpy(np.concatenate(row_i)).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                toks = encode_tokens(model, unique_feats_gpu[tr_g]) + ml_router(unique_ml_gpu[tr_g], ltpe.delta_frames)
                pred = readout_universal_and_dev(
                    model, toks[loc_g], sorted_sub_gpu[row_g],
                    dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0),
                )
                loss = criterion(pred, sorted_fmri_gpu[row_g]) + 1e-3 * model.compute_anchor_loss()
            if use_l2sp:
                sp_pen = torch.zeros((), device=device, dtype=torch.float32)
                for par, par0 in init_sp_pairs:
                    sp_pen = sp_pen + (par.float() - par0.float()).pow(2).sum()
                loss = loss + LAMBDA_SP * sp_pen
            if dom_bank is not None:
                loss = loss + 1e-5 * dom_bank.reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_steps += 1

        cur_delta = float(ltpe.delta_frames.item())
        val_toks = extract_ml_tokens(model, ml_router, val_feats_gpu, val_ml_gpu, cur_delta)
        val_langs = []
        for s_i, sub in enumerate(TRAIN_SUBS):
            vp = predict_from_ml_tokens(model, val_toks, s_i, dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0))
            val_langs.append(eval_temporal_r(vp, val_fmri[sub], val_spans, roi_layout)["_lang20"])
        mean_val = float(np.mean(val_langs))
        del val_toks
        history.append({"epoch": ep, "loss": tot_loss / n_steps, "val_lang20": mean_val, "delta_frames": cur_delta})
        print(f"  [{variant}] ep {ep:02d}/{NUM_EPOCHS} | loss={tot_loss/n_steps:.4f} | val_lang20={mean_val:.4f} | delta={cur_delta:+.2f} | {time.time()-t0:.1f}s", flush=True)

        if mean_val > best_val_lang:
            best_val_lang = mean_val
            best_ep = ep
            best_delta = cur_delta
            best_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ml_sd = {k: v.detach().cpu().clone() for k, v in ml_router.state_dict().items()}
            best_dom_sd = {k: v.detach().cpu().clone() for k, v in dom_bank.state_dict().items()} if dom_bank is not None else None
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  [{variant}] early stop at ep {ep}", flush=True)
                break

    model.load_state_dict({k: v.to(device) for k, v in best_model_sd.items()}, strict=True)
    ml_router.load_state_dict({k: v.to(device) for k, v in best_ml_sd.items()}, strict=True)
    if dom_bank is not None and best_dom_sd is not None:
        dom_bank.load_state_dict({k: v.to(device) for k, v in best_dom_sd.items()}, strict=True)

    ckpt_path = OUT_DIR / f"{variant.lower()}.pt"
    payload = {
        "model": best_model_sd,
        "ml_router": best_ml_sd,
        "best_epoch": best_ep,
        "best_val_lang20": best_val_lang,
        "warm_delta_frames": warm_delta,
        "learned_delta_frames": best_delta,
    }
    if best_dom_sd is not None:
        payload["dom_bank"] = best_dom_sd
    torch.save(payload, ckpt_path)

    # Extract learned per-ROI layer and temporal weights
    with torch.no_grad():
        alpha_np = torch.softmax(ml_router.layer_logits, dim=-1).cpu().numpy()
        beta_np = torch.softmax(ml_router.time_logits, dim=-1).cpu().numpy()
        roi_names = list(roi_layout.roi_names)
        learned_layer_weights = {roi_names[i]: alpha_np[i].tolist() for i in range(len(roi_names))}
        learned_time_weights = {roi_names[i]: beta_np[i].tolist() for i in range(len(roi_names))}

    # Eval Moth test
    ltpe.set_eval_delta(best_delta)
    test_toks = extract_ml_tokens(model, ml_router, test_feats_gpu, test_ml_gpu, best_delta)
    seen_by_sub = {
        sub: eval_temporal_r(
            predict_from_ml_tokens(model, test_toks, i, dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0)),
            test_fmri[sub], test_spans, roi_layout,
        )
        for i, sub in enumerate(TRAIN_SUBS)
    }
    unseen_pred = predict_from_ml_tokens(model, test_toks, None, dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0))
    unseen_by_sub = {sub: eval_temporal_r(unseen_pred, test_fmri[sub], test_spans, roi_layout) for sub in UNSEEN_SUBS}
    moth_res = {"seen_train8": summarize_moth_metrics(seen_by_sub), "unseen_moth2": summarize_moth_metrics(unseen_by_sub)}
    del test_toks, unique_feats_gpu, unique_ml_gpu, sorted_fmri_gpu, sorted_sub_gpu, val_feats_gpu, val_ml_gpu, test_feats_gpu, test_ml_gpu
    torch.cuda.empty_cache()

    # Eval 21styear (with delta=0.0)
    wav = load_audio(NARR_AUDIO_PATH, target_sr=16_000)
    sub_fmris_raw = [
        np.nan_to_num(np.load(NARR_FMRI_DIR / f"{sub}_41394.npy"), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for sub in NARR_SUBS
    ]
    delayed_21st, mean_21st, subs_21st = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends",
    )
    del wav, sub_fmris_raw
    w2v_21_gpu = extract_backbone_feats(model, delayed_21st, device, batch_size=32).to(device)
    ml_21_gpu = torch.from_numpy(np.load(ML_21ST_PATH)).to(device)
    del delayed_21st

    result = {
        "train": {
            "best_epoch": best_ep,
            "best_val_lang20": best_val_lang,
            "warm_delta_frames": warm_delta,
            "learned_delta_frames": best_delta,
            "history": history,
            "ckpt_path": str(ckpt_path),
            "wall_seconds": round(time.time() - t0, 1),
        },
        "moth": moth_res,
        "learned_layer_weights": learned_layer_weights,
        "learned_time_weights": learned_time_weights,
    }
    if dom_bank is None:
        result["narratives_21styear"] = eval_21st_ml(model, ml_router, w2v_21_gpu, ml_21_gpu, mean_21st, subs_21st, roi_layout)
    else:
        sw = OrderedDict()
        for a in (0.0, 0.5, 1.0):
            sw[f"alpha_{a:.1f}"] = eval_21st_ml(model, ml_router, w2v_21_gpu, ml_21_gpu, mean_21st, subs_21st, roi_layout, dom_bank=dom_bank, alpha_dom=a)
        result["narratives_21styear"] = sw["alpha_0.0"]
        result["narratives_21styear_alpha_sweep"] = sw

    with open(OUT_DIR / f"metrics_{variant.lower()}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"\n[{variant}] DONE | delta={best_delta:+.2f} | Moth seen8={moth_res['seen_train8']['lang20_r']:.4f} "
        f"unseen2={moth_res['unseen_moth2']['lang20_r']:.4f} | "
        f"21st shift2={result['narratives_21styear']['native_shift2']['r_group']['lang20_r']:.4f} "
        f"high={result['narratives_21styear']['native_shift2']['r_group']['higher_r']:.4f}",
        flush=True,
    )


def run_merge() -> None:
    out = OrderedDict()
    for var in ["ML_LTPE_Joint8", "ML_LTPE_UDS"]:
        p = OUT_DIR / f"metrics_{var.lower()}.json"
        if p.exists():
            with open(p) as f:
                out[var] = json.load(f)
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("=== EXP 3 (ML-LTPE-RABBiT) SUMMARY ===")
    for k, v in out.items():
        n2 = v["narratives_21styear"]["native_shift2"]["r_group"]
        print(
            f"{k:16s} | Moth seen8={v['moth']['seen_train8']['lang20_r']:.4f} "
            f"unseen2={v['moth']['unseen_moth2']['lang20_r']:.4f} | "
            f"21st shift2={n2['lang20_r']:.4f} high={n2['higher_r']:.4f} | best_sh={v['narratives_21styear']['best_shift']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["ML_LTPE_Joint8", "ML_LTPE_UDS"])
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.variant:
        train_variant(args.variant, device)
    if args.merge:
        run_merge()


if __name__ == "__main__":
    main()
