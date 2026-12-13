"""Project Moth UTS01 .hf5 fMRI to fsaverage6 (41,394 vertices) and cache frozen wav2vec2 features."""
from __future__ import annotations

import glob
import json
from pathlib import Path
import sys
import time

import h5py
import librosa
import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.inference.audio import align_wav_to_trs, make_delayed
from convert_onnx_to_pt import OfflineWav2Vec2Backbone


MOTH_DIR = Path("/data/public/CS282_26Fall/data/moth inconsistency")
DERIV_DIR = MOTH_DIR / "derivatives"
STIM_DIR = MOTH_DIR / "stimuli"
FS6_DIR = Path(__file__).resolve().parent.parent / "cache/fsaverage6"
FLAT_TO_FS6_PATH = Path(__file__).resolve().parent.parent / "site/demo/assets/flat_to_fs6.i32"
OUT_FMRI_DIR = Path(__file__).resolve().parent.parent / "cache/moth_fs6/UTS01"
OUT_FEAT_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_feats"
CKPT_PATH = Path(__file__).resolve().parent.parent / "checkpoints/rabbit_from_onnx.pt"


def build_uts01_fs6_index() -> np.ndarray:
    lh_fs6 = nib.load(FS6_DIR / "sphere_left.gii.gz").darrays[0].data
    rh_fs6 = nib.load(FS6_DIR / "sphere_right.gii.gz").darrays[0].data
    assert lh_fs6.shape == (40962, 3) and rh_fs6.shape == (40962, 3)
    flat_to_fs6 = np.fromfile(FLAT_TO_FS6_PATH, dtype=np.int32)

    xfm_dir = DERIV_DIR / "pycortex-db/UTS01/transforms/UTS01_auto"
    mask_xyz = nib.load(xfm_dir / "mask_thick.nii.gz").get_fdata() > 0  # (84, 84, 54)
    xfm = np.array(json.loads((xfm_dir / "matrices.xfm").read_text())["coord"])

    # Pycortex stores hf5 columns in (z, y, x) C-order of mask_thick.T
    col_map_zyx = np.full(mask_xyz.shape, -1, dtype=np.int32)
    for c, (z, y, x) in enumerate(np.argwhere(mask_xyz.transpose(2, 1, 0))):
        col_map_zyx[x, y, z] = c

    surf_dir = DERIV_DIR / "pycortex-db/UTS01/surfaces"
    fs_dir = DERIV_DIR / "freesurfer_subjdir/UTS01/surf"
    cols_by_hemi = []
    for hemi, fs6_sph in [("lh", lh_fs6), ("rh", rh_fs6)]:
        wm = nib.load(surf_dir / f"wm_{hemi}.gii").darrays[0].data
        pia = nib.load(surf_dir / f"pia_{hemi}.gii").darrays[0].data
        mid = 0.5 * (wm + pia)
        vox = (np.hstack([mid, np.ones((len(mid), 1))]) @ xfm.T)[:, :3]
        ijk = np.round(vox).astype(int)
        sub_cols = col_map_zyx[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        assert (sub_cols >= 0).all()

        sub_sph, _ = nib.freesurfer.read_geometry(fs_dir / f"{hemi}.sphere.reg")
        sub_sph_u = sub_sph / np.linalg.norm(sub_sph, axis=1, keepdims=True)
        fs6_sph_u = fs6_sph / np.linalg.norm(fs6_sph, axis=1, keepdims=True)
        _, nn = cKDTree(sub_sph_u).query(fs6_sph_u)
        cols_by_hemi.append(sub_cols[nn])
    return np.concatenate(cols_by_hemi)[flat_to_fs6].astype(np.int32)


def zscore(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=0, keepdims=True)
    s = x.std(axis=0, keepdims=True)
    s = np.where(s < 1e-8, 1.0, s)
    return (x - m) / s


def main() -> None:
    OUT_FMRI_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FEAT_DIR.mkdir(parents=True, exist_ok=True)

    idx_path = OUT_FMRI_DIR / "_fs6_to_hf5_col.npy"
    fs6_idx = build_uts01_fs6_index()
    np.save(idx_path, fs6_idx)
    print(f"Built UTS01 fs6 index: shape={fs6_idx.shape}, unique_voxels={len(np.unique(fs6_idx))}")

    hf5_stems = {Path(p).stem for p in glob.glob(str(DERIV_DIR / "preprocessed_data/UTS01/*.hf5"))}
    wav_stems = {Path(p).stem for p in glob.glob(str(STIM_DIR / "*.wav"))}
    stories = sorted(hf5_stems & wav_stems)
    print(f"Found {len(stories)} common UTS01 stories.")

    # Load frozen wav2vec2 backbone from converted checkpoint
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    bb_sd = {
        k[len("backbone."):]: v
        for k, v in ckpt["model"].items()
        if k.startswith("backbone.")
    }
    backbone = OfflineWav2Vec2Backbone()
    backbone.load_state_dict(bb_sd, strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    backbone = backbone.to(device).eval()

    diffs = set()
    t0 = time.time()
    for si, story in enumerate(stories):
        fmri_out = OUT_FMRI_DIR / f"{story}.npy"
        feat_out = OUT_FEAT_DIR / f"{story}.npy"

        with h5py.File(DERIV_DIR / f"preprocessed_data/UTS01/{story}.hf5", "r") as f:
            fmri_raw = f["data"][:]  # (n_fmri_trs, 81126)
        n_fmri_trs = fmri_raw.shape[0]

        if not fmri_out.exists():
            proj = zscore(fmri_raw[:, fs6_idx].astype(np.float32)).astype(np.float16)
            np.save(fmri_out, proj)

        wav_np, _ = librosa.load(str(STIM_DIR / f"{story}.wav"), sr=16_000, mono=True)
        n_wav_trs = int(len(wav_np) // (2.0 * 16_000))
        diffs.add(n_wav_trs - n_fmri_trs)

        if not feat_out.exists():
            # Moth preprocessed hf5 trims 5 TRs at start and 5 TRs at end (diff ~10);
            # extract TRs [5 : 5 + n_fmri_trs] with 10.0 s (5-TR) context ending at each TR.
            wav = torch.from_numpy(wav_np.astype(np.float32))
            tr_times = np.arange(n_wav_trs, dtype=np.float64) * 2.0 + 1.0
            win = align_wav_to_trs(wav, tr_times, sample_rate=16_000, window_seconds=2.0)
            delayed = make_delayed(win, range(0, 5))  # (n_wav_trs, 160000)
            start_tr = 5
            end_tr = start_tr + n_fmri_trs
            assert end_tr <= delayed.shape[0], f"{story}: end_tr {end_tr} > {delayed.shape[0]}"
            delayed_aligned = delayed[start_tr:end_tr]

            feats = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(delayed_aligned), 64):
                    xb = delayed_aligned[i:i + 64].to(device)
                    hs, _ = backbone(xb)
                    feats.append(hs.to(torch.float16).cpu().numpy())
            feat_arr = np.concatenate(feats, axis=0)  # (n_fmri_trs, 499, 768)
            np.save(feat_out, feat_arr)

        if (si + 1) % 20 == 0 or (si + 1) == len(stories):
            print(f"  [{si + 1}/{len(stories)}] {story}: TRs={n_fmri_trs}, elapsed={time.time() - t0:.1f}s")

    print(f"All {len(stories)} stories done in {time.time() - t0:.1f}s. (wav_TRs - fmri_TRs) values: {sorted(diffs)}")


if __name__ == "__main__":
    main()
