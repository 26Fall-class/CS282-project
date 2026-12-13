"""Fast two-stage fine-tuning on Moth UTS01 using cached wav2vec2 features.

Evaluates on 5 held-out stories (74 train / 5 val / 5 test):
  - Baseline: zero-shot (rabbit_from_onnx.pt, subject_indices=0)
  - Stage 1:  SID-only (freeze everything except coeff_dev, ~115K params)
  - Stage 2:  Decoder + SID (freeze backbone; train input_proj/decoder/readouts)
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.model.roi_layout import flatten_roi_blocks
from rabbit.train.loss import UnscaledCorrelationLoss
from compare_onnx_vs_pt_uts01 import build_pt_model


FMRI_DIR = Path(__file__).resolve().parent.parent / "cache/moth_fs6/UTS01"
FEAT_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_feats"
CKPT_PATH = Path(__file__).resolve().parent.parent / "checkpoints/rabbit_from_onnx.pt"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/moth_uts01_ft"

TRIM_START = 5
TRIM_END = 5
BATCH_SIZE = 256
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


def load_split_tensors(stories: list[str]) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, int, int]]]:
    feats_list, fmri_list, spans = [], [], []
    cur = 0
    for s in stories:
        x = np.load(FEAT_DIR / f"{s}.npy")  # (T, 499, 768) float16
        y = np.load(FMRI_DIR / f"{s}.npy")  # (T, 41394) float16
        assert len(x) == len(y), f"{s}: {len(x)} vs {len(y)}"
        x = x[TRIM_START:-TRIM_END]
        y = y[TRIM_START:-TRIM_END]
        feats_list.append(torch.from_numpy(x))
        fmri_list.append(torch.from_numpy(y))
        spans.append((s, cur, cur + len(x)))
        cur += len(x)
    return torch.cat(feats_list, dim=0), torch.cat(fmri_list, dim=0), spans


@torch.no_grad()
def predict_from_feats(model, feats_cpu: torch.Tensor, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(feats_cpu), batch_size):
        xb = feats_cpu[i:i + batch_size].to(device, non_blocking=True)
        sb = torch.zeros(len(xb), dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = forward_from_hidden(model, xb, sb)
        outs.append(pred.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def eval_temporal_r(pred: np.ndarray, target: np.ndarray, spans: list[tuple[str, int, int]], roi_layout) -> dict[str, float]:
    roi_rs = {name: [] for name in roi_layout.roi_names}
    for _, s, e in spans:
        p = pred[s:e].astype(np.float32)
        t = target[s:e].astype(np.float32)
        p = (p - p.mean(0, keepdims=True)) / np.where(p.std(0, keepdims=True) < 1e-8, 1.0, p.std(0, keepdims=True))
        t = (t - t.mean(0, keepdims=True)) / np.where(t.std(0, keepdims=True) < 1e-8, 1.0, t.std(0, keepdims=True))
        r = (p * t).mean(0)
        for name, slc in roi_layout.roi_slices.items():
            roi_rs[name].append(float(r[slc].mean()))
    summary = {name: float(np.mean(vals)) for name, vals in roi_rs.items()}
    summary["_all30"] = float(np.mean([summary[k] for k in roi_layout.roi_names]))
    summary["_lang20"] = float(np.mean([summary[k] for k in LANGUAGE_ROIS]))
    return summary


def train_stage(
    name: str,
    model,
    train_feats: torch.Tensor,
    train_fmri: torch.Tensor,
    val_feats: torch.Tensor,
    val_fmri: torch.Tensor,
    val_spans: list[tuple[str, int, int]],
    param_groups: list[dict],
    num_epochs: int,
    patience: int,
    lambda_l2: float,
    lambda_anchor: float,
    device: torch.device,
    save_path: Path,
) -> tuple[object, float]:
    t_start = time.time()
    criterion = UnscaledCorrelationLoss(model.roi_layout.roi_slices, lambda_corr=1.0, lambda_l2=lambda_l2)
    optimizer = torch.optim.AdamW(param_groups)
    loader = DataLoader(
        TensorDataset(train_feats, train_fmri),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=True,
        num_workers=0,
    )
    val_np = val_fmri.numpy()
    best_r = -1e9
    best_state = None
    no_improve = 0

    for ep in range(1, num_epochs + 1):
        model.train()
        tot_loss = 0.0
        n_steps = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            sb = torch.zeros(len(xb), dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = forward_from_hidden(model, xb, sb)
                loss = criterion(pred, yb)
                if lambda_anchor > 0:
                    loss = loss + lambda_anchor * model.compute_anchor_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], 1.0
            )
            optimizer.step()
            tot_loss += float(loss.item())
            n_steps += 1

        val_pred = predict_from_feats(model, val_feats, device)
        val_m = eval_temporal_r(val_pred, val_np, val_spans, model.roi_layout)
        val_lang = val_m["_lang20"]
        val_all = val_m["_all30"]
        print(
            f"[{name}] ep {ep:02d}/{num_epochs} | train_loss={tot_loss/n_steps:.4f} | "
            f"val_lang20={val_lang:.4f} | val_all30={val_all:.4f} | elapsed={time.time()-t_start:.1f}s",
            flush=True,
        )
        if val_lang > best_r:
            best_r = val_lang
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{name}] early stop at epoch {ep}", flush=True)
                break

    model.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "val_lang20": best_r}, save_path)
    return model, time.time() - t_start


def main() -> None:
    torch.manual_seed(122)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    stories = sorted(p.stem for p in FEAT_DIR.glob("*.npy") if not p.name.startswith("_"))
    assert len(stories) == 84, f"Expected 84 stories, got {len(stories)}"
    train_stories = stories[:74]
    val_stories = stories[74:79]
    test_stories = stories[79:84]
    print(f"Split: train={len(train_stories)}, val={len(val_stories)}, test={len(test_stories)}")
    print(f"Val stories:  {val_stories}")
    print(f"Test stories: {test_stories}")

    t0 = time.time()
    train_feats, train_fmri, _ = load_split_tensors(train_stories)
    val_feats, val_fmri, val_spans = load_split_tensors(val_stories)
    test_feats, test_fmri, test_spans = load_split_tensors(test_stories)
    print(
        f"Loaded tensors in {time.time()-t0:.1f}s: "
        f"train={tuple(train_feats.shape)}, val={tuple(val_feats.shape)}, test={tuple(test_feats.shape)}",
        flush=True,
    )
    test_np = test_fmri.numpy()

    # ── Baseline: Zero-shot ───────────────────────────────────────────────────
    model_zs, roi_layout = build_pt_model(CKPT_PATH)
    model_zs = model_zs.to(device)
    zs_pred = predict_from_feats(model_zs, test_feats, device)
    zs_m = eval_temporal_r(zs_pred, test_np, test_spans, roi_layout)

    # ── Stage 1: SID-only (coeff_dev, ~115K params) ───────────────────────────
    model_s1, _ = build_pt_model(CKPT_PATH)
    model_s1 = model_s1.to(device)
    for p in model_s1.parameters():
        p.requires_grad_(False)
    s1_params = []
    for head in model_s1.roi_readouts.values():
        for p in head.coeff_dev.parameters():
            p.requires_grad_(True)
            s1_params.append(p)
    print(f"\n[Stage 1] Trainable params (coeff_dev only): {sum(p.numel() for p in s1_params):,}", flush=True)
    model_s1, s1_time = train_stage(
        "Stage1-SID",
        model_s1,
        train_feats, train_fmri, val_feats, val_fmri, val_spans,
        [{"params": s1_params, "lr": 1e-3, "weight_decay": 1e-2}],
        num_epochs=15, patience=4, lambda_l2=0.0, lambda_anchor=0.0,
        device=device, save_path=OUT_DIR / "stage1_sid_best.pt",
    )
    s1_pred = predict_from_feats(model_s1, test_feats, device)
    s1_m = eval_temporal_r(s1_pred, test_np, test_spans, roi_layout)

    # ── Stage 2: Decoder + SID (backbone frozen) ──────────────────────────────
    model_s2, _ = build_pt_model(CKPT_PATH)
    model_s2 = model_s2.to(device)
    for p in model_s2.parameters():
        p.requires_grad_(False)
    dec_params, base_params = [], []
    for mod in [model_s2.input_proj, model_s2.input_norm, model_s2.query_embed, model_s2.decoder]:
        for p in mod.parameters():
            p.requires_grad_(True)
            dec_params.append(p)
    for head in model_s2.roi_readouts.values():
        for p in list(head.coeff_shared.parameters()) + list(head.coeff_dev.parameters()):
            p.requires_grad_(True)
            dec_params.append(p)
        head.bases_dev.requires_grad_(True)
        base_params.append(head.bases_dev)
    print(
        f"\n[Stage 2] Trainable params: decoder+coeff={sum(p.numel() for p in dec_params):,}, "
        f"bases_dev={sum(p.numel() for p in base_params):,}",
        flush=True,
    )
    model_s2, s2_time = train_stage(
        "Stage2-Dec+SID",
        model_s2,
        train_feats, train_fmri, val_feats, val_fmri, val_spans,
        [
            {"params": dec_params, "lr": 5e-4, "weight_decay": 1e-2},
            {"params": base_params, "lr": 1e-4, "weight_decay": 0.0},
        ],
        num_epochs=20, patience=5, lambda_l2=1.0, lambda_anchor=1e-3,
        device=device, save_path=OUT_DIR / "stage2_dec_sid_best.pt",
    )
    s2_pred = predict_from_feats(model_s2, test_feats, device)
    s2_m = eval_temporal_r(s2_pred, test_np, test_spans, roi_layout)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n=== TEST SET RESULTS (5 held-out UTS01 stories, {len(test_np)} TRs) ===")
    print(f"Train times: Stage1={s1_time:.1f}s, Stage2={s2_time:.1f}s")
    keys = ["_all30", "_lang20", "aud_primary", "aud_belt", "stg_sts", "posterior_temp", "angular_gyrus", "supramarginal", "ifg", "mfg_dlpfc", "mpfc_tom"]
    print(f"{'ROI':<18s} | {'Zero-shot':>9s} | {'Stage1(SID)':>11s} | {'Stage2(Dec+SID)':>15s}")
    print("-" * 62)
    for k in keys:
        if k.startswith("_"):
            v0, v1, v2 = zs_m[k], s1_m[k], s2_m[k]
        else:
            v0 = 0.5 * (zs_m[f"{k}_lh"] + zs_m[f"{k}_rh"])
            v1 = 0.5 * (s1_m[f"{k}_lh"] + s1_m[f"{k}_rh"])
            v2 = 0.5 * (s2_m[f"{k}_lh"] + s2_m[f"{k}_rh"])
        print(f"{k:<18s} | {v0:9.4f} | {v1:11.4f} | {v2:15.4f}")


if __name__ == "__main__":
    main()
