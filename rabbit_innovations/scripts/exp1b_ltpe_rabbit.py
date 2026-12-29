"""Experiment 1B: LTPE-RABBiT (Learnable Temporal Phase-Alignment PE + U-D-S Readout).

Supports:
  --diagnostic              Run zero-shot phase sweep on Moth VAL (delta_frames in [-150..+150]).
  --variant LTPE_Joint8     Train/eval LearnableTimeShiftPE without L2SP/UDS.
  --variant LTPE_UDS_RABBiT Train/eval LearnableTimeShiftPE + light L2SP(1e-5) + UDS DomainAdapterBank.
  --merge                   Combine Exp1 + Exp1B metrics + native shift=2 metrics into metrics_all.json.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.eval.metrics import correlation_4fold, pearson_r_per_voxel
from rabbit.inference.audio import load_audio
from rabbit.model import build_flat_roi_layout
from rabbit.model.encoder import TemporalPositionEmbeddingSine
from rabbit.model.roi_layout import FS6_ROI_DIMS
from rabbit.train.loss import UnscaledCorrelationLoss
from compare_onnx_vs_pt_uts01 import build_pt_model
from eval_narratives_21styear import (
    AUDIO_PATH as NARR_AUDIO_PATH,
    FMRI_DIR as NARR_FMRI_DIR,
    LANGUAGE_ROIS,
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
    DomainAdapterBank,
    HIGHER_ORDER_ROIS,
    OUT_DIR,
    RANK_DOM,
    ROI_GROUPS,
    TRAIN_SUBS,
    T_REF,
    UNIQ_TR_BATCH,
    build_joint8_model,
    encode_tokens,
    eval_on_moth,
    extract_tokens_batched,
    load_moth_split_all,
    predict_from_tokens,
    readout_universal_and_dev,
)
from finetune_moth_joint10 import FEAT_DIR, FMRI_BASE, TEST_STORIES, TRIM_END, TRIM_START, VAL_STORIES, eval_temporal_r


NUM_EPOCHS = 18
PATIENCE = 5
WARM_STEPS_TAU = 150
LR_TAU_WARM = 1.0
LR_TAU_JOINT = 0.05
LAMBDA_SP = 1e-5


class LearnableTimeShiftPE(nn.Module):
    """Right-aligned 1-D sinusoidal PE with learnable dataset phase shift delta_frames."""

    def __init__(
        self,
        d_model: int = 256,
        temperature: float = 10_000.0,
        t_ref: int = T_REF,
        scale: float = 2.0 * math.pi,
        init_delta: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        self.t_ref = int(t_ref)
        self.scale = float(scale)
        self.delta_frames = nn.Parameter(torch.tensor(float(init_delta), dtype=torch.float32))
        self._override_delta: float | None = None

    def set_eval_delta(self, val: float | None) -> None:
        self._override_delta = None if val is None else float(val)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, T, D], got {tuple(x.shape)}")
        batch_size, time_steps, _ = x.shape
        device = x.device
        dtype = x.dtype
        delta = self.delta_frames.to(device=device, dtype=torch.float32) if self._override_delta is None else float(self._override_delta)
        base_idx = self.t_ref - time_steps + torch.arange(1, time_steps + 1, device=device, dtype=torch.float32)
        pos_1d = (base_idx + delta) / float(self.t_ref) * self.scale
        pos = pos_1d.unsqueeze(0).expand(batch_size, -1)
        half_dim = max(1, self.d_model // 2)
        dim_t = torch.arange(half_dim, device=device, dtype=torch.float32)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / half_dim)
        angles = pos[..., None] / dim_t
        pos_embed = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if pos_embed.shape[-1] < self.d_model:
            pos_embed = torch.nn.functional.pad(pos_embed, (0, self.d_model - pos_embed.shape[-1]))
        elif pos_embed.shape[-1] > self.d_model:
            pos_embed = pos_embed[..., : self.d_model]
        return pos_embed.to(dtype=dtype)


def verify_ltpe_exactness() -> float:
    ref = TemporalPositionEmbeddingSine(d_model=256, temperature=10_000.0, normalize=True)
    ltpe = LearnableTimeShiftPE(d_model=256, temperature=10_000.0, t_ref=T_REF, init_delta=0.0)
    x = torch.zeros(2, T_REF, 256)
    with torch.no_grad():
        diff = float((ref(x, None) - ltpe(x, None)).abs().max().item())
    assert diff < 1e-6, f"LTPE mismatch at delta=0, T={T_REF}: diff={diff}"
    return diff


@torch.no_grad()
def eval_21styear_detailed(
    model,
    w2v_feats_gpu: torch.Tensor,
    mean_tgt: np.ndarray,
    subs_tgt: list[np.ndarray],
    roi_layout,
    dom_bank: DomainAdapterBank | None = None,
    alpha_dom: float = 0.0,
    is_friends_pt: bool = False,
) -> dict:
    if isinstance(model.position_encoder, LearnableTimeShiftPE):
        model.position_encoder.set_eval_delta(0.0)
    toks = extract_tokens_batched(model, w2v_feats_gpu, batch_size=64)
    sub_idx = 0 if is_friends_pt else None
    preds = predict_from_tokens(model, toks, sub_idx, dom_bank=dom_bank, alpha_dom=alpha_dom, batch_size=64)
    if isinstance(model.position_encoder, LearnableTimeShiftPE):
        model.position_encoder.set_eval_delta(None)

    best_shift, sweep, best_grp, best_ind = sweep_zero_shot(preds, mean_tgt, subs_tgt, roi_layout, shifts=(0, 1, 2, 3))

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
    return {
        "best_shift": int(best_shift),
        "shift_sweep_r_group": {str(k): float(v) for k, v in sweep.items()},
        "oracle_shift": _eval_at_shift(best_shift),
        "native_shift2": _eval_at_shift(2),
        # Compatibility top-level fields pointing to oracle_shift
        "r_group": _eval_at_shift(best_shift)["r_group"],
        "r_indiv": _eval_at_shift(best_shift)["r_indiv"],
        "r_mean_indiv": _eval_at_shift(best_shift)["r_mean_indiv"],
        "r_resid_indiv": _eval_at_shift(best_shift)["r_resid_indiv"],
    }


def run_diagnostic(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, roi_layout = build_pt_model(ONNX_PT_CKPT)
    model = model.to(device).eval()
    val_feats_cpu, val_fmri_by_sub, val_spans = load_moth_split_all(VAL_STORIES)
    val_feats_gpu = val_feats_cpu.to(device)
    toks = extract_tokens_batched(model, val_feats_gpu)
    pred0 = predict_from_tokens(model, toks, 0)
    r_orig = float(np.mean([eval_temporal_r(pred0, val_fmri_by_sub[s], val_spans, roi_layout)["_lang20"] for s in TRAIN_SUBS]))
    r_orig_high = float(np.mean([np.mean([eval_temporal_r(pred0, val_fmri_by_sub[s], val_spans, roi_layout)[k] for k in HIGHER_ORDER_ROIS]) for s in TRAIN_SUBS]))

    deltas = [-150, -125, -100, -75, -60, -50, -40, -25, 0, 25, 50, 75, 100, 150]
    ltpe = LearnableTimeShiftPE(d_model=256, temperature=10_000.0, t_ref=T_REF, init_delta=0.0).to(device)
    model.position_encoder = ltpe
    sweep = []
    for df in deltas:
        ltpe.set_eval_delta(float(df))
        tok_d = extract_tokens_batched(model, val_feats_gpu)
        pred_d = predict_from_tokens(model, tok_d, 0)
        sub_ms = [eval_temporal_r(pred_d, val_fmri_by_sub[s], val_spans, roi_layout) for s in TRAIN_SUBS]
        r_lang = float(np.mean([m["_lang20"] for m in sub_ms]))
        r_high = float(np.mean([np.mean([m[k] for k in HIGHER_ORDER_ROIS]) for m in sub_ms]))
        sweep.append({
            "delta_frames": int(df),
            "delta_seconds": round(df / 50.0, 2),
            "val_lang20": r_lang,
            "val_higher": r_high,
            "rel_vs_orig_pct": round((r_lang - r_orig) / r_orig * 100.0, 2),
        })
        print(f"[Diagnostic] delta={df:+4d} ({df/50.0:+5.2f}s) | val_lang20={r_lang:.5f} ({(r_lang-r_orig)/r_orig*100:+.1f}%)", flush=True)

    payload = {
        "orig_norm_pe_val_lang20": r_orig,
        "orig_norm_pe_val_higher": r_orig_high,
        "sweep": sweep,
    }
    with open(OUT_DIR / "phase_diagnostic.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {OUT_DIR / 'phase_diagnostic.json'}", flush=True)


def load_train8_csr(device: torch.device):
    held = set(VAL_STORIES) | set(TEST_STORIES)
    train_stories = sorted(p.stem for p in FEAT_DIR.glob("*.npy") if not p.name.startswith("_") and p.stem not in held)
    uniq_feats_list, story_base_tr, story_max_trs, cur_tr = [], {}, {}, 0
    for s in train_stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        story_base_tr[s] = cur_tr
        story_max_trs[s] = len(x)
        uniq_feats_list.append(torch.from_numpy(x[TRIM_START:-TRIM_END]))
        cur_tr += len(x) - TRIM_START - TRIM_END
    unique_train_feats_gpu = torch.cat(uniq_feats_list, dim=0).to(device)
    del uniq_feats_list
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
    return unique_train_feats_gpu, offsets, sorted_fmri_gpu, sorted_sub_gpu


def train_ltpe_variant(variant: str, device: torch.device, *, moth_only: bool = False) -> dict | None:
    use_l2sp = (variant == "LTPE_UDS_RABBiT")
    use_uds = (variant == "LTPE_UDS_RABBiT")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    diff = verify_ltpe_exactness()
    print(f"[{variant}] Verified LTPE exactness at delta=0, T=521: max_abs_diff={diff:.2e}", flush=True)

    unique_train_feats_gpu, offsets, sorted_fmri_gpu, sorted_sub_gpu = load_train8_csr(device)
    n_uniq_tr = len(unique_train_feats_gpu)
    val_feats_cpu, val_fmri_by_sub, val_spans = load_moth_split_all(VAL_STORIES)
    test_feats_cpu, test_fmri_by_sub, test_spans = load_moth_split_all(TEST_STORIES)
    val_feats_gpu = val_feats_cpu.to(device)
    test_feats_gpu = test_feats_cpu.to(device)
    del val_feats_cpu, test_feats_cpu

    torch.manual_seed(122)
    np.random.seed(122)
    model = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=False).to(device)
    ltpe = LearnableTimeShiftPE(d_model=256, temperature=10_000.0, t_ref=T_REF, init_delta=0.0).to(device)
    model.position_encoder = ltpe
    roi_layout = model.roi_layout
    dom_bank = DomainAdapterBank(roi_layout, model, rank=RANK_DOM).to(device) if use_uds else None
    criterion = UnscaledCorrelationLoss(roi_layout.roi_slices, lambda_corr=1.0, lambda_l2=1.0)

    # Phase 1: Warm-start ONLY delta_frames for WARM_STEPS_TAU steps
    for par in model.parameters():
        par.requires_grad_(False)
    if dom_bank is not None:
        for par in dom_bank.parameters():
            par.requires_grad_(False)
    ltpe.delta_frames.requires_grad_(True)

    opt_tau = torch.optim.Adam([ltpe.delta_frames], lr=LR_TAU_WARM)
    model.eval()
    rng = np.random.default_rng(122)
    warm_traj = []
    for step in range(1, WARM_STEPS_TAU + 1):
        tr_batch = rng.integers(0, n_uniq_tr, size=64)
        local_tr_idx, row_idx_list = [], []
        for loc_i, tr_id in enumerate(tr_batch):
            s_off, e_off = offsets[tr_id], offsets[tr_id + 1]
            if e_off > s_off:
                # Sample 1 subject per TR during tau warm-start for fast gradient signal
                pick = rng.integers(s_off, e_off)
                local_tr_idx.append(loc_i)
                row_idx_list.append(pick)
        tr_gpu = torch.from_numpy(tr_batch).to(device)
        loc_gpu = torch.tensor(local_tr_idx, dtype=torch.long, device=device)
        row_gpu = torch.tensor(row_idx_list, dtype=torch.long, device=device)
        opt_tau.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks = encode_tokens(model, unique_train_feats_gpu[tr_gpu])
            pred = readout_universal_and_dev(model, toks[loc_gpu], sorted_sub_gpu[row_gpu], dom_bank=None, alpha_dom=0.0)
            loss = criterion(pred, sorted_fmri_gpu[row_gpu])
        loss.backward()
        opt_tau.step()
        if step in (1, 25, 50, 100, 150):
            warm_traj.append({"step": step, "delta_frames": float(ltpe.delta_frames.item()), "loss": float(loss.item())})
            print(f"[{variant} tau warm] step={step:3d} | delta_frames={ltpe.delta_frames.item():+.2f} ({ltpe.delta_frames.item()/50.0:+.2f}s) | loss={loss.item():.4f}", flush=True)
    warm_delta = float(ltpe.delta_frames.item())

    # Phase 2: Joint training of decoder + readouts (+ dom_bank) + delta_frames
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

    param_groups = [
        {"params": dec_params, "lr": 5e-4, "weight_decay": 1e-2},
        {"params": base_params, "lr": 1e-4, "weight_decay": 0.0},
        {"params": [ltpe.delta_frames], "lr": LR_TAU_JOINT, "weight_decay": 0.0},
    ]
    all_trainable = dec_params + base_params + [ltpe.delta_frames]
    if dom_bank is not None:
        for par in dom_bank.parameters():
            par.requires_grad_(True)
        dom_c = list(dom_bank.coeff_dom.parameters())
        dom_b = list(dom_bank.bases_dom.parameters())
        param_groups.append({"params": dom_c, "lr": 5e-4, "weight_decay": 0.0})
        param_groups.append({"params": dom_b, "lr": 3e-4, "weight_decay": 0.0})
        all_trainable = all_trainable + dom_c + dom_b

    optimizer = torch.optim.AdamW(param_groups)
    best_val_lang = -1e9
    best_epoch = 0
    best_model_sd = None
    best_dom_sd = None
    best_delta = warm_delta
    no_improve = 0
    history = []

    for ep in range(1, NUM_EPOCHS + 1):
        model.train()
        if dom_bank is not None:
            dom_bank.train()
        perm = np.random.permutation(n_uniq_tr)
        tot_loss, n_steps = 0.0, 0

        for i in range(0, n_uniq_tr, UNIQ_TR_BATCH):
            tr_batch = perm[i:i + UNIQ_TR_BATCH]
            local_tr_idx, row_idx_list = [], []
            for loc_i, tr_id in enumerate(tr_batch):
                s_off, e_off = offsets[tr_id], offsets[tr_id + 1]
                cnt = e_off - s_off
                if cnt > 0:
                    local_tr_idx.append(np.full(cnt, loc_i, dtype=np.int64))
                    row_idx_list.append(np.arange(s_off, e_off, dtype=np.int64))
            if not row_idx_list:
                continue

            tr_gpu = torch.from_numpy(tr_batch).to(device)
            loc_gpu = torch.from_numpy(np.concatenate(local_tr_idx)).to(device)
            row_gpu = torch.from_numpy(np.concatenate(row_idx_list)).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                toks = encode_tokens(model, unique_train_feats_gpu[tr_gpu])
                pred = readout_universal_and_dev(
                    model, toks[loc_gpu], sorted_sub_gpu[row_gpu],
                    dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0),
                )
                loss = criterion(pred, sorted_fmri_gpu[row_gpu]) + 1e-3 * model.compute_anchor_loss()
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

        val_toks = extract_tokens_batched(model, val_feats_gpu)
        val_langs = []
        for s_i, sub in enumerate(TRAIN_SUBS):
            vp = predict_from_tokens(model, val_toks, s_i, dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0))
            val_langs.append(eval_temporal_r(vp, val_fmri_by_sub[sub], val_spans, roi_layout)["_lang20"])
        mean_val = float(np.mean(val_langs))
        del val_toks
        cur_delta = float(ltpe.delta_frames.item())
        history.append({"epoch": ep, "loss": tot_loss / n_steps, "val_lang20": mean_val, "delta_frames": cur_delta})
        print(f"  [{variant}] ep {ep:02d}/{NUM_EPOCHS} | loss={tot_loss/n_steps:.4f} | val_lang20={mean_val:.4f} | delta={cur_delta:+.2f} | {time.time()-t0:.1f}s", flush=True)

        if mean_val > best_val_lang:
            best_val_lang = mean_val
            best_epoch = ep
            best_delta = cur_delta
            best_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dom_sd = {k: v.detach().cpu().clone() for k, v in dom_bank.state_dict().items()} if dom_bank is not None else None
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  [{variant}] early stop at ep {ep}", flush=True)
                break

    model.load_state_dict({k: v.to(device) for k, v in best_model_sd.items()}, strict=True)
    if dom_bank is not None and best_dom_sd is not None:
        dom_bank.load_state_dict({k: v.to(device) for k, v in best_dom_sd.items()}, strict=True)

    ckpt_path = OUT_DIR / f"{variant.lower()}.pt"
    payload = {
        "model": best_model_sd,
        "best_epoch": best_epoch,
        "best_val_lang20": best_val_lang,
        "warm_delta_frames": warm_delta,
        "learned_delta_frames": best_delta,
        "use_ltpe": True,
    }
    if best_dom_sd is not None:
        payload["dom_bank"] = best_dom_sd
    torch.save(payload, ckpt_path)

    # Eval on Moth (uses learned delta_frames)
    ltpe.set_eval_delta(best_delta)
    moth_res = eval_on_moth(
        model, test_feats_gpu, test_fmri_by_sub, test_spans, roi_layout,
        dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0), is_friends_pt=False,
    )

    # Free Moth train VRAM before 21styear wav2vec2 eval
    if moth_only:
        return dict(best_epoch=best_epoch, best_val_lang20=best_val_lang,
                    warm_delta_frames=warm_delta, learned_delta_frames=best_delta,
                    history=history, moth=moth_res)
    del unique_train_feats_gpu, sorted_fmri_gpu, sorted_sub_gpu, val_feats_gpu, test_feats_gpu
    torch.cuda.empty_cache()

    # Eval on 21styear (with delta_frames = 0.0)
    wav = load_audio(NARR_AUDIO_PATH, target_sr=16_000)
    sub_fmris_raw = [
        np.nan_to_num(np.load(NARR_FMRI_DIR / f"{sub}_41394.npy"), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for sub in NARR_SUBS
    ]
    delayed_21st, mean_21st, subs_21st = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends",
    )
    del wav, sub_fmris_raw
    w2v_feats_21st_gpu = extract_backbone_feats(model, delayed_21st, device, batch_size=32).to(device)
    del delayed_21st

    result = {
        "train": {
            "best_epoch": best_epoch,
            "best_val_lang20": best_val_lang,
            "warm_delta_frames": warm_delta,
            "learned_delta_frames": best_delta,
            "warm_traj": warm_traj,
            "history": history,
            "ckpt_path": str(ckpt_path),
            "wall_seconds": round(time.time() - t0, 1),
        },
        "moth": moth_res,
    }
    if dom_bank is None:
        result["narratives_21styear"] = eval_21styear_detailed(model, w2v_feats_21st_gpu, mean_21st, subs_21st, roi_layout)
    else:
        alpha_sweep = OrderedDict()
        for a in (0.0, 0.5, 1.0):
            alpha_sweep[f"alpha_{a:.1f}"] = eval_21styear_detailed(
                model, w2v_feats_21st_gpu, mean_21st, subs_21st, roi_layout, dom_bank=dom_bank, alpha_dom=a,
            )
        result["narratives_21styear"] = alpha_sweep["alpha_0.0"]
        result["narratives_21styear_alpha_sweep"] = alpha_sweep

    out_json = OUT_DIR / f"metrics_{variant.lower()}.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"\n[{variant}] DONE | delta={best_delta:+.2f} | Moth seen8={moth_res['seen_train8']['lang20_r']:.4f} "
        f"unseen2={moth_res['unseen_moth2']['lang20_r']:.4f} | "
        f"21st native_shift2={result['narratives_21styear']['native_shift2']['r_group']['lang20_r']:.4f} "
        f"oracle(sh={result['narratives_21styear']['best_shift']})={result['narratives_21styear']['r_group']['lang20_r']:.4f}",
        flush=True,
    )


def run_merge(device: torch.device) -> None:
    with open(OUT_DIR / "metrics.json") as f:
        base = json.load(f)
    merged = OrderedDict()
    merged["pe_verification_diff_at_T521"] = base["pe_verification_diff_at_T521"]
    if (OUT_DIR / "phase_diagnostic.json").exists():
        with open(OUT_DIR / "phase_diagnostic.json") as f:
            merged["phase_diagnostic"] = json.load(f)

    # Re-evaluate native_shift2 detailed metrics cleanly for Friends_PT, Naive_Joint8, PT_Anchor_Joint8, PT_UDS_RABBiT
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    wav = load_audio(NARR_AUDIO_PATH, target_sr=16_000)
    sub_fmris_raw = [
        np.nan_to_num(np.load(NARR_FMRI_DIR / f"{sub}_41394.npy"), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for sub in NARR_SUBS
    ]
    delayed_21st, mean_21st, subs_21st = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends",
    )
    del wav, sub_fmris_raw

    friends_m, _ = build_pt_model(ONNX_PT_CKPT)
    friends_m = friends_m.to(device).eval()
    w2v_feats_gpu = extract_backbone_feats(friends_m, delayed_21st, device, batch_size=32).to(device)
    del delayed_21st

    merged["Friends_PT"] = {
        "moth": base["Friends_PT"]["moth"],
        "narratives_21styear": eval_21styear_detailed(friends_m, w2v_feats_gpu, mean_21st, subs_21st, roi_layout, is_friends_pt=True),
    }
    del friends_m

    for key, fname, use_pt in [
        ("Naive_Joint8", "naive_joint8.pt", False),
        ("PT_Anchor_Joint8", "pt_anchor_joint8.pt", True),
        ("PT_UDS_RABBiT", "pt_uds_rabbit.pt", True),
    ]:
        ck = torch.load(OUT_DIR / fname, map_location="cpu", weights_only=True)
        m = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=use_pt).to(device).eval()
        m.load_state_dict({k: v.to(device) for k, v in ck["model"].items()}, strict=True)
        db = None
        if "dom_bank" in ck:
            db = DomainAdapterBank(roi_layout, m, rank=RANK_DOM).to(device).eval()
            db.load_state_dict({k: v.to(device) for k, v in ck["dom_bank"].items()}, strict=True)
        entry = OrderedDict(base[key])
        if db is None:
            entry["narratives_21styear"] = eval_21styear_detailed(m, w2v_feats_gpu, mean_21st, subs_21st, roi_layout)
        else:
            sw = OrderedDict()
            for a in (0.0, 0.5, 1.0):
                sw[f"alpha_{a:.1f}"] = eval_21styear_detailed(m, w2v_feats_gpu, mean_21st, subs_21st, roi_layout, dom_bank=db, alpha_dom=a)
            entry["narratives_21styear"] = sw["alpha_0.0"]
            entry["narratives_21styear_alpha_sweep"] = sw
        merged[key] = entry
        del m, db

    for var in ["LTPE_Joint8", "LTPE_UDS_RABBiT"]:
        p = OUT_DIR / f"metrics_{var.lower()}.json"
        if p.exists():
            with open(p) as f:
                merged[var] = json.load(f)

    out_all = OUT_DIR / "metrics_all.json"
    with open(out_all, "w") as f:
        json.dump(merged, f, indent=2)

    print("\n=== UNIFIED EXP 1 + 1B SUMMARY ===", flush=True)
    for k in ["Friends_PT", "Naive_Joint8", "PT_Anchor_Joint8", "PT_UDS_RABBiT", "LTPE_Joint8", "LTPE_UDS_RABBiT"]:
        if k not in merged:
            continue
        e = merged[k]
        ms = e["moth"]["seen_train8"]["lang20_r"]
        mu = e["moth"]["unseen_moth2"]["lang20_r"]
        n2 = e["narratives_21styear"]["native_shift2"]["r_group"]["lang20_r"]
        no = e["narratives_21styear"]["oracle_shift"]["r_group"]["lang20_r"]
        sh = e["narratives_21styear"]["best_shift"]
        nh = e["narratives_21styear"]["oracle_shift"]["r_group"]["higher_r"]
        dt = e.get("train", {}).get("learned_delta_frames", 0.0)
        print(f"{k:18s} | dt={dt:+6.1f} | Moth seen8={ms:.4f} unseen2={mu:.4f} | 21st shift2={n2:.4f} oracle(sh={sh})={no:.4f} high={nh:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--variant", choices=["LTPE_Joint8", "LTPE_UDS_RABBiT"])
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.diagnostic:
        run_diagnostic(device)
    if args.variant:
        train_ltpe_variant(args.variant, device)
    if args.merge:
        run_merge(device)


if __name__ == "__main__":
    main()
