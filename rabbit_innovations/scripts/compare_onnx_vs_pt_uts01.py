"""Compare ONNX vs converted PyTorch RABBiT outputs on UTS01 stimuli."""
from __future__ import annotations

from collections import OrderedDict
import glob
from pathlib import Path
import time

import librosa
import numpy as np
import onnxruntime as ort
import torch

from rabbit.model import RABBiT, build_flat_roi_layout
from rabbit.model.roi_layout import FS6_ROI_DIMS
from convert_onnx_to_pt import OfflineWav2Vec2Backbone


ONNX_PATH = "/data/public/CS282_26Fall/models/rabbit_fp32.onnx"
PT_PATH = Path("checkpoints/rabbit_from_onnx.pt")
UTS01_DIR = Path("/data/public/CS282_26Fall/data/moth inconsistency/derivatives/preprocessed_data/UTS01")
STIMULI_DIR = Path("/data/public/CS282_26Fall/data/moth inconsistency/stimuli")
WIN_SAMPLES = 166_880  # fixed ONNX input length (10.43 s at 16 kHz)
N_WINDOWS_PER_STORY = 10


def build_pt_model(ckpt_path: Path) -> tuple[RABBiT, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"]
    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    roi_bases = OrderedDict()
    dev_roi_bases = {}
    for roi in roi_layout.roi_names:
        bs = sd[f"roi_readouts.{roi}.bases_shared"]
        bd = sd[f"roi_readouts.{roi}.bases_dev"]
        roi_bases[roi] = bs.clone()
        dev_roi_bases[roi] = [bd[s].clone() for s in range(bd.shape[0])]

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
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, roi_layout


def pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = np.linalg.norm(a0) * np.linalg.norm(b0)
    return float(np.dot(a0, b0) / denom) if denom > 0 else 0.0


def report_diff(tag: str, a: np.ndarray, b: np.ndarray, roi_layout) -> None:
    diff = np.abs(a - b)
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    r_all = pearson_1d(a.ravel(), b.ravel())
    roi_rs = []
    for name, slc in roi_layout.roi_slices.items():
        roi_rs.append(pearson_1d(a[:, slc].ravel(), b[:, slc].ravel()))
    print(
        f"[{tag}] max_abs_diff={diff.max():.6e} | mean_abs_diff={diff.mean():.6e} | "
        f"rmse={rmse:.6e} | r_all={r_all:.8f} | roi_r_min={min(roi_rs):.8f} | roi_r_mean={np.mean(roi_rs):.8f}"
    )


def main() -> None:
    hf5_stems = {Path(p).stem for p in glob.glob(str(UTS01_DIR / "*.hf5"))}
    wav_stems = {Path(p).stem for p in glob.glob(str(STIMULI_DIR / "*.wav"))}
    stories = sorted(hf5_stems & wav_stems)[:3]
    print(f"Found {len(hf5_stems & wav_stems)} common UTS01 stories; testing first 3: {stories}")

    windows = []
    story_slices = {}
    idx = 0
    for story in stories:
        wav_path = STIMULI_DIR / f"{story}.wav"
        y, sr = librosa.load(str(wav_path), sr=16_000, mono=True)
        assert sr == 16_000
        start_idx = idx
        for w in range(N_WINDOWS_PER_STORY):
            s = w * WIN_SAMPLES
            e = s + WIN_SAMPLES
            assert e <= len(y), f"{story} too short for {N_WINDOWS_PER_STORY} windows"
            windows.append(y[s:e].astype(np.float32))
            idx += 1
        story_slices[story] = slice(start_idx, idx)

    batch_np = np.stack(windows, axis=0)  # (30, 166880)
    print(f"Prepared batch shape: {batch_np.shape}")

    # 1. ONNX inference (CPU)
    t0 = time.time()
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    onnx_preds = sess.run(["flat_predictions"], {"input_wav": batch_np})[0]
    print(f"ONNX CPU done in {time.time() - t0:.2f}s, out shape: {onnx_preds.shape}")

    # 2. PyTorch CPU inference (subject_indices=0 to match ONNX Gather index 0)
    pt_model, roi_layout = build_pt_model(PT_PATH)
    x_cpu = torch.from_numpy(batch_np)
    sub_cpu = torch.zeros(batch_np.shape[0], dtype=torch.long)
    t0 = time.time()
    with torch.no_grad():
        pt_cpu = pt_model(x_cpu, subject_indices=sub_cpu)["flat_predictions"].numpy()
    print(f"PT CPU done in {time.time() - t0:.2f}s, out shape: {pt_cpu.shape}")

    # 3. PyTorch GPU inference (fp32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_model = pt_model.to(device)
    x_gpu = x_cpu.to(device)
    sub_gpu = sub_cpu.to(device)
    t0 = time.time()
    with torch.no_grad():
        pt_gpu = pt_model(x_gpu, subject_indices=sub_gpu)["flat_predictions"].cpu().numpy()
    print(f"PT {device} done in {time.time() - t0:.2f}s, out shape: {pt_gpu.shape}")

    print("\n=== ONNX vs PyTorch (CPU) ===")
    for s, slc in story_slices.items():
        report_diff(f"CPU/{s}", onnx_preds[slc], pt_cpu[slc], roi_layout)
    report_diff("CPU/OVERALL", onnx_preds, pt_cpu, roi_layout)

    print("\n=== ONNX vs PyTorch (GPU fp32) ===")
    for s, slc in story_slices.items():
        report_diff(f"GPU/{s}", onnx_preds[slc], pt_gpu[slc], roi_layout)
    report_diff("GPU/OVERALL", onnx_preds, pt_gpu, roi_layout)

    # 4. Dynamic-length sanity check on GPU (224,000 samples = 7 * 2.0 s TR for Moth)
    y_dyn, _ = librosa.load(str(STIMULI_DIR / f"{stories[0]}.wav"), sr=16_000, mono=True, duration=14.0)
    x_dyn = torch.from_numpy(y_dyn[:224_000][None, :].astype(np.float32)).to(device)
    sub_dyn = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        out_dyn = pt_model(x_dyn, subject_indices=sub_dyn)["flat_predictions"].cpu().numpy()
    print(
        f"\n[Dynamic-length GPU test] in={tuple(x_dyn.shape)} (14.0s = 7x2.0s TR) -> "
        f"out={out_dyn.shape}, finite={bool(np.isfinite(out_dyn).all())}, "
        f"min={float(out_dyn.min()):.4f}, max={float(out_dyn.max()):.4f}, std={float(out_dyn.std()):.4f}"
    )


if __name__ == "__main__":
    main()
