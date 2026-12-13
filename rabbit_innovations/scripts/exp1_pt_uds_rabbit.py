"""Experiment 1: PT-UDS-RABBiT (Physical-Time Right-Aligned PE + L2-SP Anchor + U-D-S Readout).

Trains three 8-subject Moth models (UTS01-UTS08, held-out UTS09-UTS10):
  1. Naive_Joint8: standard cosine/sine normalized PE, no decoder L2-SP, 2-way readout
  2. PT_Anchor_Joint8: Physical-Time Right-Aligned PE (T_ref=521) + L2-SP decoder anchor
  3. PT_UDS_RABBiT: Physical-Time PE + L2-SP decoder anchor + Universal-Domain-Subject 3-way readout

Evaluates zero-shot against Friends_PT on:
  - Moth seen subjects (UTS01-08, TEST_STORIES=4 stories)
  - Moth unseen subjects (UTS09-10, TEST_STORIES=4 stories)
  - Narratives 21styear unseen dataset/TR (n=5, TR=1.49s, hrf_delay=6, shift_search=(0,1,2,3))
    including alpha_dom in {0.0, 0.5, 1.0} for PT_UDS_RABBiT

Also computes training-only 8-subject LOO ISC per ROI on VAL_STORIES for Exp 2 (SR-AdaFS).
"""
from __future__ import annotations

from collections import OrderedDict
import copy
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
from rabbit.model import RABBiT, build_flat_roi_layout
from rabbit.model.encoder import TemporalPositionEmbeddingSine
from rabbit.model.roi_layout import FS6_ROI_DIMS, flatten_roi_blocks
from rabbit.train.loss import UnscaledCorrelationLoss
from compare_onnx_vs_pt_uts01 import build_pt_model
from convert_onnx_to_pt import OfflineWav2Vec2Backbone
from eval_narratives_21styear import (
    AUDIO_PATH as NARR_AUDIO_PATH,
    FMRI_DIR as NARR_FMRI_DIR,
    LANGUAGE_ROIS,
    ONNX_PT_CKPT,
    SUBJECTS as NARR_SUBS,
    build_grid,
    compute_mean_and_resid_r,
    extract_backbone_feats,
    sweep_zero_shot,
)
from finetune_moth_joint10 import (
    FEAT_DIR,
    FMRI_BASE,
    TEST_STORIES,
    TRIM_END,
    TRIM_START,
    VAL_STORIES,
    eval_temporal_r,
)


TRAIN_SUBS = [f"UTS{i:02d}" for i in range(1, 9)]
UNSEEN_SUBS = ["UTS09", "UTS10"]
ALL_MOTH_SUBS = TRAIN_SUBS + UNSEEN_SUBS
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/exp1_pt_uds"

HIGHER_ORDER_ROIS = [
    "angular_gyrus_lh", "angular_gyrus_rh",
    "supramarginal_lh", "supramarginal_rh",
    "ifg_lh", "ifg_rh",
    "mfg_dlpfc_lh", "mfg_dlpfc_rh",
    "mpfc_tom_lh", "mpfc_tom_rh",
]
ROI_GROUPS = [
    "aud_primary", "aud_belt", "stg_sts", "posterior_temp",
    "angular_gyrus", "supramarginal", "ifg", "mfg_dlpfc", "mpfc_tom",
]

T_REF = 521
UNIQ_TR_BATCH = 128
NUM_EPOCHS = 22
PATIENCE = 5
LAMBDA_SP = 5e-5
RANK_DOM = 15


class PhysicalTimePositionEmbeddingSine(nn.Module):
    """Right-aligned physical-time 1-D sinusoidal PE anchored to T_ref=521 (10.43 s at 50 Hz)."""

    def __init__(self, d_model: int = 256, temperature: float = 10_000.0, t_ref: int = T_REF, scale: float = 2.0 * math.pi):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        self.t_ref = int(t_ref)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, T, D], got {tuple(x.shape)}")
        batch_size, time_steps, _ = x.shape
        device = x.device
        dtype = x.dtype
        pos_1d = (self.t_ref - time_steps + torch.arange(1, time_steps + 1, device=device, dtype=torch.float32)) / float(self.t_ref) * self.scale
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


class DomainAdapterBank(nn.Module):
    """Lightweight low-rank domain residual readout across all 30 ROIs (coeff_dom @ bases_dom)."""

    def __init__(self, roi_layout, template_model: RABBiT, rank: int = RANK_DOM):
        super().__init__()
        self.roi_names = list(roi_layout.roi_names)
        self.coeff_dom = nn.ModuleDict()
        self.bases_dom = nn.ParameterDict()
        rng = torch.Generator().manual_seed(2026)
        for name in self.roi_names:
            head = template_model.roi_readouts[name]
            v_dim = head.bases_shared.shape[1]
            lin = nn.Linear(256, rank, bias=True)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.coeff_dom[name] = lin
            # Orthonormal domain basis scaled to match cohort dev basis norm
            raw = torch.randn(v_dim, rank, generator=rng, dtype=torch.float32)
            q, _ = torch.linalg.qr(raw, mode="reduced")  # (V, R)
            target_norm = float(head.bases_dev[0].detach().float().norm().item())
            basis = q.T * (target_norm / math.sqrt(rank))
            self.bases_dom[name] = nn.Parameter(basis)

    def forward_blocks(self, roi_tokens: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        out = OrderedDict()
        for i, name in enumerate(self.roi_names):
            c = self.coeff_dom[name](roi_tokens[:, i, :])
            out[name] = c @ self.bases_dom[name]
        return out

    def reg_loss(self) -> torch.Tensor:
        loss = torch.zeros((), device=next(self.parameters()).device, dtype=torch.float32)
        for name in self.roi_names:
            c = self.coeff_dom[name]
            b = self.bases_dom[name]
            loss = loss + c.weight.float().pow(2).sum() + c.bias.float().pow(2).sum() + 0.1 * b.float().pow(2).sum()
        return loss


def verify_physical_time_pe() -> float:
    ref_pe = TemporalPositionEmbeddingSine(d_model=256, temperature=10_000.0, normalize=True)
    pt_pe = PhysicalTimePositionEmbeddingSine(d_model=256, temperature=10_000.0, t_ref=T_REF)
    x = torch.zeros(2, T_REF, 256)
    with torch.no_grad():
        a = ref_pe(x, None)
        b = pt_pe(x, None)
    diff = float((a - b).abs().max().item())
    assert diff < 1e-6, f"PhysicalTime PE mismatch at T_ref={T_REF}: diff={diff}"
    return diff


def build_joint8_model(ckpt_path: Path, use_pt_pe: bool) -> RABBiT:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"]
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    roi_bases = OrderedDict()
    dev_roi_bases = {}
    for roi in roi_layout.roi_names:
        bs = sd[f"roi_readouts.{roi}.bases_shared"].clone()
        bd0 = sd[f"roi_readouts.{roi}.bases_dev"][0].clone()
        roi_bases[roi] = bs
        dev_roi_bases[roi] = [bd0.clone() for _ in range(len(TRAIN_SUBS))]

    model = RABBiT(
        readout_type="shared_deviation",
        backbone=OfflineWav2Vec2Backbone(),
        roi_layout=roi_layout,
        hidden_dim=256,
        nhead=8,
        num_layers=2,
        dim_feedforward=1024,
        dropout=0.1,
        position_embedding="sine",
        max_positions=4096,
        query_init_std=0.05,
        use_self_attention=True,
        readout_bias=True,
        roi_bases=roi_bases,
        dev_roi_bases=dev_roi_bases,
    )
    new_sd = model.state_dict()
    for k, v in sd.items():
        if ".bases_dev" in k or "._dev_init" in k:
            continue
        new_sd[k] = v.clone()
    model.load_state_dict(new_sd, strict=True)
    if use_pt_pe:
        model.position_encoder = PhysicalTimePositionEmbeddingSine(d_model=256, temperature=10_000.0, t_ref=T_REF)
    return model


def load_moth_split_all(stories: list[str]) -> tuple[torch.Tensor, dict[str, np.ndarray], list[tuple[str, int, int]]]:
    feats_list, spans = [], []
    cur = 0
    story_lens = {}
    for s in stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        min_l = len(x)
        for sub in ALL_MOTH_SUBS:
            L_sub = np.load(FMRI_BASE / sub / f"{s}.npy", mmap_mode="r").shape[0]
            min_l = min(min_l, L_sub)
        story_lens[s] = min_l
        x_trim = x[:min_l][TRIM_START:-TRIM_END]
        feats_list.append(torch.from_numpy(x_trim))
        spans.append((s, cur, cur + len(x_trim)))
        cur += len(x_trim)

    fmri_by_sub = {}
    for sub in ALL_MOTH_SUBS:
        ys = []
        for s in stories:
            L = story_lens[s]
            y = np.nan_to_num(np.load(FMRI_BASE / sub / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
            ys.append(y[:L][TRIM_START:-TRIM_END])
        fmri_by_sub[sub] = np.concatenate(ys, axis=0)
    return torch.cat(feats_list, dim=0), fmri_by_sub, spans


def compute_train8_val_isc(val_fmri_by_sub: dict[str, np.ndarray], val_spans: list[tuple[str, int, int]], roi_layout) -> dict:
    """Compute 8-subject training-cohort-only LOO ISC per ROI on VAL_STORIES."""
    sub_arrays = [val_fmri_by_sub[s].astype(np.float32) for s in TRAIN_SUBS]
    n_subs = len(sub_arrays)
    roi_isc = {name: [] for name in roi_layout.roi_names}
    for i in range(n_subs):
        others = np.mean([sub_arrays[j] for j in range(n_subs) if j != i], axis=0)
        sub_r = eval_temporal_r(others, sub_arrays[i], val_spans, roi_layout)
        for name in roi_layout.roi_names:
            roi_isc[name].append(sub_r[name])
    roi_mean = {name: float(np.mean(vals)) for name, vals in roi_isc.items()}
    lang_vals = np.array([roi_mean[name] for name in LANGUAGE_ROIS], dtype=np.float64)
    all_vals = np.array([roi_mean[name] for name in roi_layout.roi_names], dtype=np.float64)
    return {
        "train_subjects": TRAIN_SUBS,
        "stories": VAL_STORIES,
        "roi_isc": roi_mean,
        "mean_lang20_isc": float(lang_vals.mean()),
        "mean_all30_isc": float(all_vals.mean()),
        "std_all30_isc": float(all_vals.std()),
    }


def encode_tokens(model: RABBiT, hidden_states: torch.Tensor) -> torch.Tensor:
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
    return roi_tokens


def readout_universal_and_dev(
    model: RABBiT,
    roi_tokens: torch.Tensor,
    subject_indices: torch.Tensor | None,
    dom_bank: DomainAdapterBank | None = None,
    alpha_dom: float = 0.0,
) -> torch.Tensor:
    preds = OrderedDict()
    dom_blocks = dom_bank.forward_blocks(roi_tokens) if (dom_bank is not None and alpha_dom != 0.0) else None
    for i, name in enumerate(model.roi_layout.roi_names):
        head = model.roi_readouts[name]
        tok = roi_tokens[:, i, :]
        if subject_indices is not None:
            base = head(tok, subject_indices)
        else:
            shared = head.coeff_shared(tok) @ head.bases_shared
            avg_dev_basis = head.bases_dev.mean(dim=0)
            dev = head.coeff_dev(tok) @ avg_dev_basis
            base = shared + dev
        if dom_blocks is not None:
            base = base + alpha_dom * dom_blocks[name]
        preds[name] = base
    return flatten_roi_blocks(preds, model.roi_layout)


@torch.no_grad()
def extract_tokens_batched(model: RABBiT, feats_gpu: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    toks = []
    for i in range(0, len(feats_gpu), batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks.append(encode_tokens(model, feats_gpu[i:i + batch_size]))
    return torch.cat(toks, dim=0)


@torch.no_grad()
def predict_from_tokens(
    model: RABBiT,
    tokens_gpu: torch.Tensor,
    sub_idx: int | None,
    dom_bank: DomainAdapterBank | None = None,
    alpha_dom: float = 0.0,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    if dom_bank is not None:
        dom_bank.eval()
    outs = []
    for i in range(0, len(tokens_gpu), batch_size):
        tb = tokens_gpu[i:i + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sb = None if sub_idx is None else torch.full((len(tb),), sub_idx, dtype=torch.long, device=tb.device)
            pred = readout_universal_and_dev(model, tb, sb, dom_bank=dom_bank, alpha_dom=alpha_dom)
        outs.append(pred.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def summarize_moth_metrics(by_sub: dict[str, dict[str, float]]) -> dict:
    langs = [m["_lang20"] for m in by_sub.values()]
    alls = [m["_all30"] for m in by_sub.values()]
    highs = [np.mean([m[k] for k in HIGHER_ORDER_ROIS]) for m in by_sub.values()]
    groups = {g: float(np.mean([0.5 * (m[f"{g}_lh"] + m[f"{g}_rh"]) for m in by_sub.values()])) for g in ROI_GROUPS}
    return {
        "lang20_r": float(np.mean(langs)),
        "all30_r": float(np.mean(alls)),
        "higher_r": float(np.mean(highs)),
        "roi_groups": groups,
        "per_subject_lang20": {k: float(v["_lang20"]) for k, v in by_sub.items()},
    }


def eval_on_moth(
    model: RABBiT,
    test_feats_gpu: torch.Tensor,
    test_fmri_by_sub: dict[str, np.ndarray],
    test_spans: list[tuple[str, int, int]],
    roi_layout,
    dom_bank: DomainAdapterBank | None = None,
    alpha_dom: float = 1.0,
    is_friends_pt: bool = False,
) -> dict:
    toks = extract_tokens_batched(model, test_feats_gpu)
    seen_by_sub = {}
    if is_friends_pt:
        pred0 = predict_from_tokens(model, toks, 0, dom_bank=None, alpha_dom=0.0)
        for sub in TRAIN_SUBS:
            seen_by_sub[sub] = eval_temporal_r(pred0, test_fmri_by_sub[sub], test_spans, roi_layout)
        unseen_pred = pred0
    else:
        for i, sub in enumerate(TRAIN_SUBS):
            pred_s = predict_from_tokens(model, toks, i, dom_bank=dom_bank, alpha_dom=alpha_dom)
            seen_by_sub[sub] = eval_temporal_r(pred_s, test_fmri_by_sub[sub], test_spans, roi_layout)
        unseen_pred = predict_from_tokens(model, toks, None, dom_bank=dom_bank, alpha_dom=alpha_dom)

    unseen_by_sub = {
        sub: eval_temporal_r(unseen_pred, test_fmri_by_sub[sub], test_spans, roi_layout)
        for sub in UNSEEN_SUBS
    }
    del toks
    return {
        "seen_train8": summarize_moth_metrics(seen_by_sub),
        "unseen_moth2": summarize_moth_metrics(unseen_by_sub),
    }


@torch.no_grad()
def eval_on_21styear(
    model: RABBiT,
    w2v_feats_gpu: torch.Tensor,
    mean_tgt: np.ndarray,
    subs_tgt: list[np.ndarray],
    roi_layout,
    dom_bank: DomainAdapterBank | None = None,
    alpha_dom: float = 0.0,
    is_friends_pt: bool = False,
) -> dict:
    toks = extract_tokens_batched(model, w2v_feats_gpu, batch_size=64)
    sub_idx = 0 if is_friends_pt else None
    preds = predict_from_tokens(model, toks, sub_idx, dom_bank=dom_bank, alpha_dom=alpha_dom, batch_size=64)
    best_shift, sweep, best_grp, best_ind = sweep_zero_shot(preds, mean_tgt, subs_tgt, roi_layout, shifts=(0, 1, 2, 3))

    # Compute r_mean and r_resid at best_shift on individual subjects
    if best_shift > 0:
        p_al = preds[:-best_shift]
        subs_al = [s[best_shift:] for s in subs_tgt]
    elif best_shift < 0:
        p_al = preds[-best_shift:]
        subs_al = [s[:best_shift] for s in subs_tgt]
    else:
        p_al = preds
        subs_al = subs_tgt

    rm_list, rr_list = [], []
    for st in subs_al:
        rm, rr = compute_mean_and_resid_r(p_al, st, roi_layout)
        rm_list.append(rm)
        rr_list.append(rr)

    def _pack(m: dict) -> dict:
        return {
            "lang20_r": float(m["_lang20"]),
            "all30_r": float(m["_all30"]),
            "higher_r": float(np.mean([m[k] for k in HIGHER_ORDER_ROIS])),
            "roi_groups": {g: float(0.5 * (m[f"{g}_lh"] + m[f"{g}_rh"])) for g in ROI_GROUPS},
        }

    del toks
    return {
        "best_shift": int(best_shift),
        "shift_sweep_r_group": {str(k): float(v) for k, v in sweep.items()},
        "r_group": _pack(best_grp),
        "r_indiv": _pack(best_ind),
        "r_mean_indiv": float(np.mean(rm_list)),
        "r_resid_indiv": float(np.mean(rr_list)),
    }


def train_variant(
    name: str,
    use_pt_pe: bool,
    use_l2sp: bool,
    use_uds: bool,
    unique_train_feats_gpu: torch.Tensor,
    offsets: np.ndarray,
    sorted_fmri_gpu: torch.Tensor,
    sorted_sub_gpu: torch.Tensor,
    val_feats_gpu: torch.Tensor,
    val_fmri_by_sub: dict[str, np.ndarray],
    val_spans: list[tuple[str, int, int]],
    device: torch.device,
) -> tuple[RABBiT, DomainAdapterBank | None, dict]:
    print(f"\n=== Training {name} (PT_PE={use_pt_pe}, L2SP={use_l2sp}, UDS={use_uds}) ===", flush=True)
    torch.manual_seed(122)
    np.random.seed(122)
    model = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=use_pt_pe).to(device)
    roi_layout = model.roi_layout
    dom_bank = DomainAdapterBank(roi_layout, model, rank=RANK_DOM).to(device) if use_uds else None

    for par in model.parameters():
        par.requires_grad_(False)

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
    ]
    all_trainable = dec_params + base_params
    if dom_bank is not None:
        dom_coeff_params = list(dom_bank.coeff_dom.parameters())
        dom_base_params = list(dom_bank.bases_dom.parameters())
        param_groups.append({"params": dom_coeff_params, "lr": 5e-4, "weight_decay": 0.0})
        param_groups.append({"params": dom_base_params, "lr": 3e-4, "weight_decay": 0.0})
        all_trainable = all_trainable + dom_coeff_params + dom_base_params

    criterion = UnscaledCorrelationLoss(roi_layout.roi_slices, lambda_corr=1.0, lambda_l2=1.0)
    optimizer = torch.optim.AdamW(param_groups)

    n_uniq_tr = len(unique_train_feats_gpu)
    best_val_lang = -1e9
    best_epoch = 0
    best_model_sd = None
    best_dom_sd = None
    no_improve = 0
    history = []
    t0 = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        model.train()
        if dom_bank is not None:
            dom_bank.train()
        perm = np.random.permutation(n_uniq_tr)
        tot_loss, tot_sp, n_steps = 0.0, 0.0, 0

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

            tr_batch_gpu = torch.from_numpy(tr_batch).to(device)
            local_tr_gpu = torch.from_numpy(np.concatenate(local_tr_idx)).to(device)
            row_idx_gpu = torch.from_numpy(np.concatenate(row_idx_list)).to(device)
            xb = unique_train_feats_gpu[tr_batch_gpu]
            yb = sorted_fmri_gpu[row_idx_gpu]
            sb = sorted_sub_gpu[row_idx_gpu]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                toks = encode_tokens(model, xb)
                pred = readout_universal_and_dev(
                    model, toks[local_tr_gpu], sb, dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0),
                )
                loss = criterion(pred, yb) + 1e-3 * model.compute_anchor_loss()
            if use_l2sp:
                sp_pen = torch.zeros((), device=device, dtype=torch.float32)
                for par, par0 in init_sp_pairs:
                    sp_pen = sp_pen + (par.float() - par0.float()).pow(2).sum()
                sp_term = LAMBDA_SP * sp_pen
                loss = loss + sp_term
                tot_sp += float(sp_term.item())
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
            vp = predict_from_tokens(
                model, val_toks, s_i, dom_bank=dom_bank, alpha_dom=(1.0 if dom_bank is not None else 0.0),
            )
            vm = eval_temporal_r(vp, val_fmri_by_sub[sub], val_spans, roi_layout)
            val_langs.append(vm["_lang20"])
        mean_val = float(np.mean(val_langs))
        del val_toks
        elapsed = time.time() - t0
        history.append({"epoch": ep, "loss": tot_loss / n_steps, "sp_term": tot_sp / n_steps, "val_lang20": mean_val})
        print(f"  [{name}] ep {ep:02d}/{NUM_EPOCHS} | loss={tot_loss/n_steps:.4f} | sp={tot_sp/n_steps:.4f} | val_lang20={mean_val:.4f} | {elapsed:.1f}s", flush=True)

        if mean_val > best_val_lang:
            best_val_lang = mean_val
            best_epoch = ep
            best_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dom_sd = {k: v.detach().cpu().clone() for k, v in dom_bank.state_dict().items()} if dom_bank is not None else None
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  [{name}] early stop at ep {ep} (best ep {best_epoch}, val={best_val_lang:.4f})", flush=True)
                break

    model.load_state_dict({k: v.to(device) for k, v in best_model_sd.items()}, strict=True)
    if dom_bank is not None and best_dom_sd is not None:
        dom_bank.load_state_dict({k: v.to(device) for k, v in best_dom_sd.items()}, strict=True)

    ckpt_path = OUT_DIR / f"{name.lower()}.pt"
    payload = {"model": best_model_sd, "best_epoch": best_epoch, "best_val_lang20": best_val_lang, "use_pt_pe": use_pt_pe}
    if best_dom_sd is not None:
        payload["dom_bank"] = best_dom_sd
    torch.save(payload, ckpt_path)

    return model, dom_bank, {
        "best_epoch": best_epoch,
        "best_val_lang20": best_val_lang,
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
        "ckpt_path": str(ckpt_path),
    }


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    pe_diff = verify_physical_time_pe()
    print(f"Verified PhysicalTimePositionEmbeddingSine at T_ref={T_REF}: max_abs_diff={pe_diff:.2e}", flush=True)

    # 1. Load Moth unique train TRs + 8-subject CSR (UTS01-UTS08)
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
    print(f"Train8 CSR ready: {len(sorted_sub_gpu)} pairs, VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)

    val_feats_cpu, val_fmri_by_sub, val_spans = load_moth_split_all(VAL_STORIES)
    test_feats_cpu, test_fmri_by_sub, test_spans = load_moth_split_all(TEST_STORIES)
    val_feats_gpu = val_feats_cpu.to(device)
    test_feats_gpu = test_feats_cpu.to(device)
    del val_feats_cpu, test_feats_cpu

    # 2. Load 21styear data and extract shared frozen wav2vec2 features once
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    isc_info = compute_train8_val_isc(val_fmri_by_sub, val_spans, roi_layout)
    with open(OUT_DIR / "roi_isc_train8.json", "w") as f:
        json.dump(isc_info, f, indent=2)
    print(f"Saved train8 VAL ISC: mean_lang20={isc_info['mean_lang20_isc']:.4f}, mean_all30={isc_info['mean_all30_isc']:.4f}", flush=True)

    wav = load_audio(NARR_AUDIO_PATH, target_sr=16_000)
    sub_fmris_raw = [
        np.nan_to_num(np.load(NARR_FMRI_DIR / f"{sub}_41394.npy"), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for sub in NARR_SUBS
    ]
    delayed_21st, mean_21st, subs_21st = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends",
    )
    del wav, sub_fmris_raw

    friends_model, _ = build_pt_model(ONNX_PT_CKPT)
    friends_model = friends_model.to(device).eval()
    w2v_feats_21st_gpu = extract_backbone_feats(friends_model, delayed_21st, device, batch_size=32).to(device)
    del delayed_21st
    print(f"Cached 21styear w2v feats: {tuple(w2v_feats_21st_gpu.shape)}", flush=True)

    # 3. Evaluate Friends_PT baseline
    results = OrderedDict()
    results["pe_verification_diff_at_T521"] = pe_diff
    results["Friends_PT"] = {
        "moth": eval_on_moth(friends_model, test_feats_gpu, test_fmri_by_sub, test_spans, roi_layout, is_friends_pt=True),
        "narratives_21styear": eval_on_21styear(friends_model, w2v_feats_21st_gpu, mean_21st, subs_21st, roi_layout, is_friends_pt=True),
    }
    del friends_model
    torch.cuda.empty_cache()

    # 4. Train and evaluate the 3 Joint-8 variants
    configs = [
        ("Naive_Joint8", False, False, False),
        ("PT_Anchor_Joint8", True, True, False),
        ("PT_UDS_RABBiT", True, True, True),
    ]
    for tag, use_pt, use_sp, use_uds in configs:
        reuse_ckpt = OUT_DIR / f"{tag.lower()}.pt"
        if tag == "Naive_Joint8" and reuse_ckpt.exists():
            print(f"\n=== Reusing existing checkpoint {reuse_ckpt} ===", flush=True)
            ck = torch.load(reuse_ckpt, map_location="cpu", weights_only=True)
            m = build_joint8_model(ONNX_PT_CKPT, use_pt_pe=use_pt).to(device)
            m.load_state_dict({k: v.to(device) for k, v in ck["model"].items()}, strict=True)
            db = None
            train_meta = {
                "best_epoch": int(ck.get("best_epoch", 11)),
                "best_val_lang20": float(ck.get("best_val_lang20", 0.0899)),
                "reused": True,
                "ckpt_path": str(reuse_ckpt),
            }
        else:
            m, db, train_meta = train_variant(
                tag, use_pt, use_sp, use_uds,
                unique_train_feats_gpu, offsets, sorted_fmri_gpu, sorted_sub_gpu,
                val_feats_gpu, val_fmri_by_sub, val_spans, device,
            )
        moth_res = eval_on_moth(
            m, test_feats_gpu, test_fmri_by_sub, test_spans, roi_layout,
            dom_bank=db, alpha_dom=(1.0 if db is not None else 0.0), is_friends_pt=False,
        )
        if db is None:
            narr_res = eval_on_21styear(m, w2v_feats_21st_gpu, mean_21st, subs_21st, roi_layout)
            results[tag] = {"train": train_meta, "moth": moth_res, "narratives_21styear": narr_res}
        else:
            narr_by_alpha = OrderedDict()
            for a in (0.0, 0.5, 1.0):
                narr_by_alpha[f"alpha_{a:.1f}"] = eval_on_21styear(
                    m, w2v_feats_21st_gpu, mean_21st, subs_21st, roi_layout, dom_bank=db, alpha_dom=a,
                )
            results[tag] = {
                "train": train_meta,
                "moth": moth_res,
                "narratives_21styear": narr_by_alpha["alpha_0.0"],
                "narratives_21styear_alpha_sweep": narr_by_alpha,
            }
        del m, db
        torch.cuda.empty_cache()

    results["total_wall_seconds"] = round(time.time() - t_all, 1)
    out_file = OUT_DIR / "metrics.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== EXP 1 SUMMARY ===", flush=True)
    for k in ["Friends_PT", "Naive_Joint8", "PT_Anchor_Joint8", "PT_UDS_RABBiT"]:
        entry = results[k]
        m_seen = entry["moth"]["seen_train8"]["lang20_r"]
        m_unseen = entry["moth"]["unseen_moth2"]["lang20_r"]
        n_grp = entry["narratives_21styear"]["r_group"]["lang20_r"]
        n_ind = entry["narratives_21styear"]["r_indiv"]["lang20_r"]
        n_high = entry["narratives_21styear"]["r_group"]["higher_r"]
        print(f"{k:18s} | Moth seen8={m_seen:.4f} unseen2={m_unseen:.4f} | 21st r_grp={n_grp:.4f} r_ind={n_ind:.4f} high={n_high:.4f}", flush=True)


if __name__ == "__main__":
    main()
