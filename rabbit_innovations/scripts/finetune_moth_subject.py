"""Two-stage fine-tuning on a Moth subject using GPU-resident cached wav2vec2 features."""
from __future__ import annotations

import argparse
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
from rabbit.model.roi_layout import flatten_roi_blocks
from rabbit.train.loss import UnscaledCorrelationLoss
from compare_onnx_vs_pt_uts01 import build_pt_model


FMRI_BASE = Path(__file__).resolve().parent.parent / "cache/moth_fs6"
FEAT_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_feats"
CKPT_PATH = Path(__file__).resolve().parent.parent / "checkpoints/rabbit_from_onnx.pt"
OUT_BASE = Path(__file__).resolve().parent.parent / "outputs/moth_ft"

VAL_STORIES = ["stagefright", "swimmingwithastronauts", "thatthingonmyarm"]
TEST_STORIES = ["theclosetthatateeverything", "tildeath", "undertheinfluence", "wheretheressmoke"]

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


def load_split_tensors(fmri_dir: Path, stories: list[str]) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, int, int]]]:
    feats_list, fmri_list, spans = [], [], []
    cur = 0
    for s in stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        y = np.nan_to_num(np.load(fmri_dir / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
        L = min(len(x), len(y))
        x = x[:L][TRIM_START:-TRIM_END]
        y = y[:L][TRIM_START:-TRIM_END]
        feats_list.append(torch.from_numpy(x))
        fmri_list.append(torch.from_numpy(y))
        spans.append((s, cur, cur + len(x)))
        cur += len(x)
    return torch.cat(feats_list, dim=0), torch.cat(fmri_list, dim=0), spans


@torch.no_grad()
def predict_from_feats(model, feats_gpu: torch.Tensor, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(feats_gpu), batch_size):
        xb = feats_gpu[i:i + batch_size]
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
    train_feats_gpu: torch.Tensor,
    train_fmri_gpu: torch.Tensor,
    val_feats_gpu: torch.Tensor,
    val_np: np.ndarray,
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
    n_train = len(train_feats_gpu)
    best_r = -1e9
    best_state = None
    no_improve = 0

    for ep in range(1, num_epochs + 1):
        model.train()
        tot_loss = 0.0
        n_steps = 0
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb = train_feats_gpu[idx]
            yb = train_fmri_gpu[idx]
            sb = torch.zeros(len(xb), dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = forward_from_hidden(model, xb, sb)
                loss = criterion(pred, yb)
                if lambda_anchor > 0:
                    loss = loss + lambda_anchor * model.compute_anchor_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]], 1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_steps += 1

        val_pred = predict_from_feats(model, val_feats_gpu, device)
        val_m = eval_temporal_r(val_pred, val_np, val_spans, model.roi_layout)
        val_lang = val_m["_lang20"]
        val_all = val_m["_all30"]
        print(
            f"[{name}] ep {ep:02d}/{num_epochs} | loss={tot_loss/n_steps:.4f} | "
            f"val_lang20={val_lang:.4f} | val_all30={val_all:.4f} | {time.time()-t_start:.1f}s",
            flush=True,
        )
        if val_lang > best_r:
            best_r = val_lang
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{name}] early stop at ep {ep}", flush=True)
                break

    model.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "val_lang20": best_r}, save_path)
    return model, time.time() - t_start


def main() -> None:
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(122)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    fmri_dir = FMRI_BASE / args.subject
    out_dir = OUT_BASE / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)

    avail = sorted(p.stem for p in fmri_dir.glob("*.npy") if not p.name.startswith("_"))
    held = set(VAL_STORIES) | set(TEST_STORIES)
    assert set(VAL_STORIES).issubset(avail) and set(TEST_STORIES).issubset(avail), f"{args.subject} missing val/test"
    train_stories = [s for s in avail if s not in held]
    print(f"[{args.subject}] stories: train={len(train_stories)}, val={len(VAL_STORIES)}, test={len(TEST_STORIES)}", flush=True)

    train_feats, train_fmri, _ = load_split_tensors(fmri_dir, train_stories)
    val_feats, val_fmri, val_spans = load_split_tensors(fmri_dir, VAL_STORIES)
    test_feats, test_fmri, test_spans = load_split_tensors(fmri_dir, TEST_STORIES)
    val_np = val_fmri.numpy()
    test_np = test_fmri.numpy()

    # Keep split tensors directly in 85GB VRAM to eliminate CPU DataLoader bottleneck
    train_feats_gpu = train_feats.to(device)
    train_fmri_gpu = train_fmri.to(device)
    val_feats_gpu = val_feats.to(device)
    test_feats_gpu = test_feats.to(device)
    del train_feats, train_fmri, val_feats, val_fmri, test_feats, test_fmri
    print(f"[{args.subject}] TRs on GPU: train={len(train_feats_gpu)}, val={len(val_feats_gpu)}, test={len(test_feats_gpu)}", flush=True)

    # Zero-shot
    model_zs, roi_layout = build_pt_model(CKPT_PATH)
    model_zs = model_zs.to(device)
    zs_m = eval_temporal_r(predict_from_feats(model_zs, test_feats_gpu, device), test_np, test_spans, roi_layout)
    del model_zs

    # Stage 1: SID-only
    model_s1, _ = build_pt_model(CKPT_PATH)
    model_s1 = model_s1.to(device)
    for par in model_s1.parameters():
        par.requires_grad_(False)
    s1_params = []
    for head in model_s1.roi_readouts.values():
        for par in head.coeff_dev.parameters():
            par.requires_grad_(True)
            s1_params.append(par)
    model_s1, s1_time = train_stage(
        f"{args.subject}/S1", model_s1,
        train_feats_gpu, train_fmri_gpu, val_feats_gpu, val_np, val_spans,
        [{"params": s1_params, "lr": 1e-3, "weight_decay": 1e-2}],
        num_epochs=15, patience=4, lambda_l2=0.0, lambda_anchor=0.0,
        device=device, save_path=out_dir / "stage1_sid_best.pt",
    )
    s1_m = eval_temporal_r(predict_from_feats(model_s1, test_feats_gpu, device), test_np, test_spans, roi_layout)
    del model_s1

    # Stage 2: Decoder + SID
    model_s2, _ = build_pt_model(CKPT_PATH)
    model_s2 = model_s2.to(device)
    for par in model_s2.parameters():
        par.requires_grad_(False)
    dec_params, base_params = [], []
    for mod in [model_s2.input_proj, model_s2.input_norm, model_s2.query_embed, model_s2.decoder]:
        for par in mod.parameters():
            par.requires_grad_(True)
            dec_params.append(par)
    for head in model_s2.roi_readouts.values():
        for par in list(head.coeff_shared.parameters()) + list(head.coeff_dev.parameters()):
            par.requires_grad_(True)
            dec_params.append(par)
        head.bases_dev.requires_grad_(True)
        base_params.append(head.bases_dev)
    model_s2, s2_time = train_stage(
        f"{args.subject}/S2", model_s2,
        train_feats_gpu, train_fmri_gpu, val_feats_gpu, val_np, val_spans,
        [
            {"params": dec_params, "lr": 5e-4, "weight_decay": 1e-2},
            {"params": base_params, "lr": 1e-4, "weight_decay": 0.0},
        ],
        num_epochs=20, patience=5, lambda_l2=1.0, lambda_anchor=1e-3,
        device=device, save_path=out_dir / "stage2_dec_sid_best.pt",
    )
    s2_m = eval_temporal_r(predict_from_feats(model_s2, test_feats_gpu, device), test_np, test_spans, roi_layout)

    res = {
        "subject": args.subject,
        "n_train_stories": len(train_stories),
        "n_train_trs": int(len(train_feats_gpu)),
        "n_val_trs": int(len(val_feats_gpu)),
        "n_test_trs": int(len(test_feats_gpu)),
        "s1_time_s": round(s1_time, 2),
        "s2_time_s": round(s2_time, 2),
        "zero_shot": zs_m,
        "stage1": s1_m,
        "stage2": s2_m,
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    print(
        f"[{args.subject}] DONE | all30: {zs_m['_all30']:.4f}->{s1_m['_all30']:.4f}->{s2_m['_all30']:.4f} | "
        f"lang20: {zs_m['_lang20']:.4f}->{s1_m['_lang20']:.4f}->{s2_m['_lang20']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
