"""Cache 12-layer 1.0-Hz physical-time wav2vec2 features for Moth (84 stories) and 21styear."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import librosa
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.inference.audio import align_wav_to_trs, load_audio, make_delayed
from rabbit.model.roi_layout import FS6_ROI_DIMS, build_flat_roi_layout
from convert_onnx_to_pt import OfflineWav2Vec2Backbone
from eval_narratives_21styear import (
    AUDIO_PATH as NARR_AUDIO_PATH,
    FMRI_DIR as NARR_FMRI_DIR,
    ONNX_PT_CKPT,
    SUBJECTS as NARR_SUBS,
    build_grid,
)

STIM_DIR = Path("/data/public/CS282_26Fall/data/moth inconsistency/stimuli")
FEAT_12L_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_12l_10bin"
OLD_FEAT_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_feats"
OUT_21ST = Path(__file__).resolve().parent.parent / "cache/narratives_21styear/21styear_w2v_12l_10bin.npy"


def load_frozen_backbone(device: torch.device) -> OfflineWav2Vec2Backbone:
    ckpt = torch.load(ONNX_PT_CKPT, map_location="cpu", weights_only=True)
    bb_sd = {k[len("backbone."):]: v for k, v in ckpt["model"].items() if k.startswith("backbone.")}
    bb = OfflineWav2Vec2Backbone()
    bb.load_state_dict(bb_sd, strict=True)
    return bb.to(device).eval()


@torch.no_grad()
def extract_12l_10bin(bb: OfflineWav2Vec2Backbone, wav_windows: torch.Tensor, device: torch.device, batch_size: int = 32, slice_start: int = 0) -> np.ndarray:
    chunks = []
    for i in range(0, len(wav_windows), batch_size):
        xb = wav_windows[i:i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = bb.backbone(xb, output_hidden_states=True, return_dict=True)
            hs = torch.stack(out.hidden_states[1:13], dim=1)  # (B, 12, T, 768)
            if slice_start > 0:
                hs = hs[:, :, slice_start:, :]
            b, l, t, d = hs.shape
            pooled = F.adaptive_avg_pool1d(hs.reshape(b * l, t, d).transpose(1, 2), 10).transpose(1, 2)
            pooled = pooled.reshape(b, l, 10, d).to(torch.float16)
        chunks.append(pooled.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def cache_moth_shard(shard_idx: int, num_shards: int, device: torch.device) -> None:
    FEAT_12L_DIR.mkdir(parents=True, exist_ok=True)
    bb = load_frozen_backbone(device)
    stories = sorted(p.stem for p in OLD_FEAT_DIR.glob("*.npy") if not p.name.startswith("_"))
    my_stories = [s for idx, s in enumerate(stories) if idx % num_shards == shard_idx]
    t0 = time.time()
    for si, story in enumerate(my_stories):
        out_path = FEAT_12L_DIR / f"{story}.npy"
        n_fmri_trs = np.load(OLD_FEAT_DIR / f"{story}.npy", mmap_mode="r").shape[0]
        if out_path.exists():
            arr = np.load(out_path, mmap_mode="r")
            if arr.shape == (n_fmri_trs, 12, 10, 768):
                continue
        wav_np, _ = librosa.load(str(STIM_DIR / f"{story}.wav"), sr=16_000, mono=True)
        n_wav_trs = int(len(wav_np) // (2.0 * 16_000))
        wav = torch.from_numpy(wav_np.astype(np.float32))
        tr_times = np.arange(n_wav_trs, dtype=np.float64) * 2.0 + 1.0
        win = align_wav_to_trs(wav, tr_times, sample_rate=16_000, window_seconds=2.0)
        delayed = make_delayed(win, range(0, 5))
        delayed_aligned = delayed[5:5 + n_fmri_trs]
        arr = extract_12l_10bin(bb, delayed_aligned, device, batch_size=32, slice_start=0)
        assert arr.shape == (n_fmri_trs, 12, 10, 768)
        assert not np.isnan(arr).any()
        np.save(out_path, arr)
    print(f"[Shard {shard_idx}/{num_shards}] Cached {len(my_stories)} stories in {time.time()-t0:.1f}s", flush=True)


def cache_21styear(device: torch.device) -> None:
    if OUT_21ST.exists() and np.load(OUT_21ST, mmap_mode="r").shape == (2244, 12, 10, 768):
        print(f"[21styear] Already cached: {OUT_21ST}")
        return
    t0 = time.time()
    bb = load_frozen_backbone(device)
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    wav = load_audio(NARR_AUDIO_PATH, target_sr=16_000)
    sub_fmris_raw = [
        np.nan_to_num(np.load(NARR_FMRI_DIR / f"{s}_41394.npy"), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for s in NARR_SUBS
    ]
    delayed_21st, _, _ = build_grid(
        wav, sub_fmris_raw, roi_layout, tr_len=1.49, hrf_delay=6, trim_start=10, trim_end=9, convention="friends",
    )
    arr = extract_12l_10bin(bb, delayed_21st, device, batch_size=32, slice_start=21)
    assert arr.shape == (2244, 12, 10, 768), f"Unexpected 21styear shape {arr.shape}"
    assert not np.isnan(arr).any()
    np.save(OUT_21ST, arr)
    print(f"[21styear] Saved {OUT_21ST} {arr.shape} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=str, default=None, help="idx/total e.g. 0/4")
    parser.add_argument("--21styear", dest="do_21st", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.do_21st:
        cache_21styear(device)
    if args.shard is not None:
        idx_s, tot_s = args.shard.split("/")
        cache_moth_shard(int(idx_s), int(tot_s), device)


if __name__ == "__main__":
    main()
