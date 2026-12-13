"""10-subject joint SID fine-tuning on Moth (UTS01-UTS10) with shared-audio batching."""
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
from rabbit.model import RABBiT, build_flat_roi_layout
from rabbit.model.roi_layout import FS6_ROI_DIMS, flatten_roi_blocks
from rabbit.train.loss import UnscaledCorrelationLoss
from convert_onnx_to_pt import OfflineWav2Vec2Backbone


FMRI_BASE = Path(__file__).resolve().parent.parent / "cache/moth_fs6"
FEAT_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_feats"
CKPT_PATH = Path(__file__).resolve().parent.parent / "checkpoints/rabbit_from_onnx.pt"
SINGLE_OUT_BASE = Path(__file__).resolve().parent.parent / "outputs/moth_ft"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs/moth_ft_joint10"

SUBJECTS = [f"UTS{i:02d}" for i in range(1, 11)]
VAL_STORIES = ["stagefright", "swimmingwithastronauts", "thatthingonmyarm"]
TEST_STORIES = ["theclosetthatateeverything", "tildeath", "undertheinfluence", "wheretheressmoke"]

TRIM_START = 5
TRIM_END = 5
UNIQ_TR_BATCH = 128
NUM_EPOCHS = 25
PATIENCE = 5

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


def build_joint10_model(ckpt_path: Path) -> RABBiT:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"]
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    roi_bases = OrderedDict()
    dev_roi_bases = {}
    for roi in roi_layout.roi_names:
        bs = sd[f"roi_readouts.{roi}.bases_shared"].clone()
        # Initialize all 10 subject slots to pretrained cohort-average bases_dev[0]
        bd0 = sd[f"roi_readouts.{roi}.bases_dev"][0].clone()
        roi_bases[roi] = bs
        dev_roi_bases[roi] = [bd0.clone() for _ in range(len(SUBJECTS))]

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
    return model


def encode_tokens_from_feats(model: RABBiT, hidden_states: torch.Tensor) -> torch.Tensor:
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


def readout_from_tokens(model: RABBiT, roi_tokens: torch.Tensor, subject_indices: torch.Tensor) -> torch.Tensor:
    preds = OrderedDict()
    for i, name in enumerate(model.roi_layout.roi_names):
        preds[name] = model.roi_readouts[name](roi_tokens[:, i, :], subject_indices)
    return flatten_roi_blocks(preds, model.roi_layout)


@torch.no_grad()
def readout_avg_dev_from_tokens(model: RABBiT, roi_tokens: torch.Tensor) -> torch.Tensor:
    preds = OrderedDict()
    for i, name in enumerate(model.roi_layout.roi_names):
        head = model.roi_readouts[name]
        tok = roi_tokens[:, i, :]
        shared = head.coeff_shared(tok) @ head.bases_shared
        avg_dev_basis = head.bases_dev.mean(dim=0)  # (R, V)
        dev = head.coeff_dev(tok) @ avg_dev_basis
        preds[name] = shared + dev
    return flatten_roi_blocks(preds, model.roi_layout)


@torch.no_grad()
def extract_all_roi_tokens(model: RABBiT, feats_gpu: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    toks = []
    for i in range(0, len(feats_gpu), batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks.append(encode_tokens_from_feats(model, feats_gpu[i:i + batch_size]))
    return torch.cat(toks, dim=0)


@torch.no_grad()
def predict_subject_from_tokens(model: RABBiT, tokens_gpu: torch.Tensor, sub_idx: int | None, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(tokens_gpu), batch_size):
        tb = tokens_gpu[i:i + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if sub_idx is None:
                pred = readout_avg_dev_from_tokens(model, tb)
            else:
                sb = torch.full((len(tb),), sub_idx, dtype=torch.long, device=tb.device)
                pred = readout_from_tokens(model, tb, sb)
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


def load_eval_split(stories: list[str]) -> tuple[torch.Tensor, dict[str, np.ndarray], list[tuple[str, int, int]]]:
    feats_list, spans = [], []
    cur = 0
    story_lens = {}
    for s in stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        # Ensure length matches minimum across all 10 subjects
        min_l = len(x)
        for sub in SUBJECTS:
            L_sub = np.load(FMRI_BASE / sub / f"{s}.npy", mmap_mode="r").shape[0]
            min_l = min(min_l, L_sub)
        story_lens[s] = min_l
        x_trim = x[:min_l][TRIM_START:-TRIM_END]
        feats_list.append(torch.from_numpy(x_trim))
        spans.append((s, cur, cur + len(x_trim)))
        cur += len(x_trim)

    fmri_by_sub = {}
    for sub in SUBJECTS:
        ys = []
        for s in stories:
            L = story_lens[s]
            y = np.nan_to_num(np.load(FMRI_BASE / sub / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
            ys.append(y[:L][TRIM_START:-TRIM_END])
        fmri_by_sub[sub] = np.concatenate(ys, axis=0)
    return torch.cat(feats_list, dim=0), fmri_by_sub, spans


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(122)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    held = set(VAL_STORIES) | set(TEST_STORIES)
    train_stories = sorted(
        p.stem for p in FEAT_DIR.glob("*.npy")
        if not p.name.startswith("_") and p.stem not in held
    )
    print(f"Unique train stories: {len(train_stories)}, val: {len(VAL_STORIES)}, test: {len(TEST_STORIES)}", flush=True)

    # 1. Load unique train audio features and assign global unique TR IDs
    uniq_feats_list = []
    story_base_tr = {}
    story_max_trs = {}
    cur_tr = 0
    for s in train_stories:
        x = np.load(FEAT_DIR / f"{s}.npy")
        n_trim = len(x) - TRIM_START - TRIM_END
        story_base_tr[s] = cur_tr
        story_max_trs[s] = len(x)
        uniq_feats_list.append(torch.from_numpy(x[TRIM_START:-TRIM_END]))
        cur_tr += n_trim
    unique_train_feats_gpu = torch.cat(uniq_feats_list, dim=0).to(device)
    n_uniq_tr = len(unique_train_feats_gpu)
    del uniq_feats_list
    print(f"unique_train_feats_gpu: {tuple(unique_train_feats_gpu.shape)} ({unique_train_feats_gpu.nbytes/1e9:.2f} GB)", flush=True)

    # 2. Load all 10 subjects' fMRI grouped by unique TR ID (CSR layout)
    rows_by_tr_fmri: list[list[np.ndarray]] = [[] for _ in range(n_uniq_tr)]
    rows_by_tr_sub: list[list[int]] = [[] for _ in range(n_uniq_tr)]
    sub_train_counts = {}
    for sub_idx, sub in enumerate(SUBJECTS):
        sub_dir = FMRI_BASE / sub
        sub_avail = sorted(p.stem for p in sub_dir.glob("*.npy") if not p.name.startswith("_") and p.stem not in held)
        sub_trs = 0
        for s in sub_avail:
            y = np.nan_to_num(np.load(sub_dir / f"{s}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
            L = min(len(y), story_max_trs[s])
            y_trim = y[:L][TRIM_START:-TRIM_END]
            base = story_base_tr[s]
            for local_t in range(len(y_trim)):
                rows_by_tr_fmri[base + local_t].append(y_trim[local_t])
                rows_by_tr_sub[base + local_t].append(sub_idx)
            sub_trs += len(y_trim)
        sub_train_counts[sub] = (len(sub_avail), sub_trs)
        print(f"  {sub}: {len(sub_avail)} train stories, {sub_trs} TRs", flush=True)

    # Pack into CSR arrays on GPU
    offsets = np.zeros(n_uniq_tr + 1, dtype=np.int64)
    flat_fmri_list, flat_sub_list = [], []
    for t in range(n_uniq_tr):
        offsets[t + 1] = offsets[t] + len(rows_by_tr_sub[t])
        if rows_by_tr_sub[t]:
            flat_fmri_list.extend(rows_by_tr_fmri[t])
            flat_sub_list.extend(rows_by_tr_sub[t])
    del rows_by_tr_fmri, rows_by_tr_sub
    sorted_fmri_gpu = torch.from_numpy(np.stack(flat_fmri_list, axis=0)).to(device)
    sorted_sub_gpu = torch.tensor(flat_sub_list, dtype=torch.long, device=device)
    del flat_fmri_list, flat_sub_list
    total_pairs = len(sorted_sub_gpu)
    print(
        f"CSR packed: {total_pairs} (subject, TR) pairs ({sorted_fmri_gpu.nbytes/1e9:.2f} GB), "
        f"VRAM used={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
        flush=True,
    )

    # 3. Load shared val and test splits
    val_feats_cpu, val_fmri_by_sub, val_spans = load_eval_split(VAL_STORIES)
    test_feats_cpu, test_fmri_by_sub, test_spans = load_eval_split(TEST_STORIES)
    val_feats_gpu = val_feats_cpu.to(device)
    test_feats_gpu = test_feats_cpu.to(device)
    del val_feats_cpu, test_feats_cpu

    # 4. Build joint 10-subject model & freeze backbone
    model = build_joint10_model(CKPT_PATH).to(device)
    roi_layout = model.roi_layout
    for par in model.parameters():
        par.requires_grad_(False)
    dec_params, base_params = [], []
    for mod in [model.input_proj, model.input_norm, model.query_embed, model.decoder]:
        for par in mod.parameters():
            par.requires_grad_(True)
            dec_params.append(par)
    for head in model.roi_readouts.values():
        for par in list(head.coeff_shared.parameters()) + list(head.coeff_dev.parameters()):
            par.requires_grad_(True)
            dec_params.append(par)
        head.bases_shared.requires_grad_(True)
        head.bases_dev.requires_grad_(True)
        base_params.append(head.bases_shared)
        base_params.append(head.bases_dev)
    print(
        f"Joint-10 trainable params: dec+coeff={sum(p.numel() for p in dec_params):,}, "
        f"bases(shared+10dev)={sum(p.numel() for p in base_params):,}",
        flush=True,
    )

    # Evaluate zero-shot baseline before training (slot 0 == avg_dev init)
    zs_tokens = extract_all_roi_tokens(model, test_feats_gpu)
    zs_by_sub = {
        sub: eval_temporal_r(predict_subject_from_tokens(model, zs_tokens, i), test_fmri_by_sub[sub], test_spans, roi_layout)
        for i, sub in enumerate(SUBJECTS)
    }
    test_group_mean = np.mean([test_fmri_by_sub[sub].astype(np.float32) for sub in SUBJECTS], axis=0)
    zs_group_pred = predict_subject_from_tokens(model, zs_tokens, None)
    zs_r_group = eval_temporal_r(zs_group_pred, test_group_mean, test_spans, roi_layout)
    del zs_tokens

    # 5. Train with shared-audio multi-subject batching
    criterion = UnscaledCorrelationLoss(roi_layout.roi_slices, lambda_corr=1.0, lambda_l2=1.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": 5e-4, "weight_decay": 1e-2},
            {"params": base_params, "lr": 1e-4, "weight_decay": 0.0},
        ]
    )
    all_trainable = dec_params + base_params
    best_val_lang = -1e9
    best_state = None
    no_improve = 0
    t_train = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        model.train()
        perm = np.random.permutation(n_uniq_tr)
        tot_loss = 0.0
        n_steps = 0
        for i in range(0, n_uniq_tr, UNIQ_TR_BATCH):
            tr_batch = perm[i:i + UNIQ_TR_BATCH]
            # Collect all CSR rows for these unique TRs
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
                toks = encode_tokens_from_feats(model, xb)
                pred = readout_from_tokens(model, toks[local_tr_gpu], sb)
                loss = criterion(pred, yb) + 1e-3 * model.compute_anchor_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_steps += 1

        # Fast validation across all 10 subjects (1 decoder pass + 10 lightweight readouts)
        val_toks = extract_all_roi_tokens(model, val_feats_gpu)
        val_langs, val_alls = [], []
        for s_i, sub in enumerate(SUBJECTS):
            vp = predict_subject_from_tokens(model, val_toks, s_i)
            vm = eval_temporal_r(vp, val_fmri_by_sub[sub], val_spans, roi_layout)
            val_langs.append(vm["_lang20"])
            val_alls.append(vm["_all30"])
        mean_val_lang = float(np.mean(val_langs))
        mean_val_all = float(np.mean(val_alls))
        print(
            f"[Joint-10] ep {ep:02d}/{NUM_EPOCHS} | loss={tot_loss/n_steps:.4f} | "
            f"val_lang20={mean_val_lang:.4f} | val_all30={mean_val_all:.4f} | {time.time()-t_train:.1f}s",
            flush=True,
        )
        if mean_val_lang > best_val_lang:
            best_val_lang = mean_val_lang
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"[Joint-10] early stop at ep {ep}", flush=True)
                break

    train_time = time.time() - t_train
    model.load_state_dict(best_state)
    torch.save(
        {
            "model": best_state,
            "subjects": SUBJECTS,
            "val_lang20": best_val_lang,
            "rabbit_version": "0.1",
            "readout_type": "shared_deviation",
        },
        OUT_DIR / "joint10_best.pt",
    )

    # 6. Final test evaluation across all 10 subjects
    test_toks = extract_all_roi_tokens(model, test_feats_gpu)
    avg_pred = predict_subject_from_tokens(model, test_toks, None)
    j_sub_by_sub, j_avg_by_sub = {}, {}
    for s_i, sub in enumerate(SUBJECTS):
        sub_pred = predict_subject_from_tokens(model, test_toks, s_i)
        j_sub_by_sub[sub] = eval_temporal_r(sub_pred, test_fmri_by_sub[sub], test_spans, roi_layout)
        j_avg_by_sub[sub] = eval_temporal_r(avg_pred, test_fmri_by_sub[sub], test_spans, roi_layout)
    j_r_group = eval_temporal_r(avg_pred, test_group_mean, test_spans, roi_layout)

    # Load previous single-subject S2 metrics (UTS02-10) for side-by-side comparison
    single_s2 = {}
    for sub in SUBJECTS[1:]:
        mp = SINGLE_OUT_BASE / sub / "metrics.json"
        if mp.exists():
            single_s2[sub] = json.loads(mp.read_text())["stage2"]

    print(f"\n=== JOINT-10 TEST RESULTS (4 shared held-out stories, {len(test_group_mean)} TRs, train_time={train_time:.1f}s) ===")
    print(f"{'Sub':<6} | {'Train':>11} | {'ZS lang':>7} | {'SingleS2':>8} | {'Joint(sub)':>10} | {'Joint(avg)':>10} | {'Delta(J-S)':>10}")
    print("-" * 78)
    for sub in SUBJECTS:
        ns, ntr = sub_train_counts[sub]
        zs_l = zs_by_sub[sub]["_lang20"]
        s2_l = single_s2[sub]["_lang20"] if sub in single_s2 else float("nan")
        js_l = j_sub_by_sub[sub]["_lang20"]
        ja_l = j_avg_by_sub[sub]["_lang20"]
        delta = js_l - s2_l if sub in single_s2 else float("nan")
        s2_str = f"{s2_l:8.4f}" if sub in single_s2 else "     N/A"
        d_str = f"{delta:+10.4f}" if sub in single_s2 else "       N/A"
        print(f"{sub:<6} | {f'{ns}s/{ntr}':>11} | {zs_l:7.4f} | {s2_str} | {js_l:10.4f} | {ja_l:10.4f} | {d_str}")

    print("-" * 78)
    for label, subset in [("Mean(UTS02-10)", SUBJECTS[1:]), ("Mean(high >=47s: 02,03,09,10)", ["UTS02", "UTS03", "UTS09", "UTS10"]), ("Mean(low 19-20s: 04-08)", ["UTS04", "UTS05", "UTS06", "UTS07", "UTS08"])]:
        zs_m = np.mean([zs_by_sub[s]["_lang20"] for s in subset])
        s2_m = np.mean([single_s2[s]["_lang20"] for s in subset])
        js_m = np.mean([j_sub_by_sub[s]["_lang20"] for s in subset])
        ja_m = np.mean([j_avg_by_sub[s]["_lang20"] for s in subset])
        print(f"{label:<29} | {zs_m:7.4f} | {s2_m:8.4f} | {js_m:10.4f} | {ja_m:10.4f} | {js_m-s2_m:+10.4f}")

    print(
        f"\n=== 10-SUBJECT GROUP-AVERAGE r_group ===\n"
        f"Zero-shot: all30={zs_r_group['_all30']:.4f}, lang20={zs_r_group['_lang20']:.4f}, aud_primary={0.5*(zs_r_group['aud_primary_lh']+zs_r_group['aud_primary_rh']):.4f}, aud_belt={0.5*(zs_r_group['aud_belt_lh']+zs_r_group['aud_belt_rh']):.4f}\n"
        f"Joint-10 : all30={j_r_group['_all30']:.4f}, lang20={j_r_group['_lang20']:.4f}, aud_primary={0.5*(j_r_group['aud_primary_lh']+j_r_group['aud_primary_rh']):.4f}, aud_belt={0.5*(j_r_group['aud_belt_lh']+j_r_group['aud_belt_rh']):.4f}",
        flush=True,
    )

    out_json = {
        "subjects": SUBJECTS,
        "train_time_s": round(train_time, 2),
        "total_time_s": round(time.time() - t_all, 2),
        "val_lang20": best_val_lang,
        "sub_train_counts": sub_train_counts,
        "zero_shot_by_sub": zs_by_sub,
        "joint_sub_by_sub": j_sub_by_sub,
        "joint_avg_by_sub": j_avg_by_sub,
        "zero_shot_r_group": zs_r_group,
        "joint_r_group": j_r_group,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(out_json, indent=2))


if __name__ == "__main__":
    main()
