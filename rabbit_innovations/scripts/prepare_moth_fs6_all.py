"""Project Moth UTS02-UTS10 .hf5 fMRI to fsaverage6 (41,394 vertices) and verify zero-shot."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import sys
import time

import h5py
import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rabbit.model.roi_layout import flatten_roi_blocks
from compare_onnx_vs_pt_uts01 import build_pt_model


MOTH_DIR = Path("/data/public/CS282_26Fall/data/moth inconsistency")
DERIV_DIR = MOTH_DIR / "derivatives"
FS6_DIR = Path(__file__).resolve().parent.parent / "cache/fsaverage6"
FLAT_TO_FS6_PATH = Path(__file__).resolve().parent.parent / "site/demo/assets/flat_to_fs6.i32"
OUT_BASE = Path(__file__).resolve().parent.parent / "cache/moth_fs6"
FEAT_DIR = Path(__file__).resolve().parent.parent / "cache/moth_w2v_feats"
CKPT_PATH = Path(__file__).resolve().parent.parent / "checkpoints/rabbit_from_onnx.pt"

SUBJECTS = [f"UTS{i:02d}" for i in range(2, 11)]


def load_surface_pts(surf_dir: Path, kind: str, hemi: str) -> np.ndarray:
    gii = surf_dir / f"{kind}_{hemi}.gii"
    if gii.exists():
        return nib.load(gii).darrays[0].data
    npz = surf_dir / f"{kind}_{hemi}.npz"
    if npz.exists():
        return np.load(npz)["pts"]
    raise FileNotFoundError(f"Missing surface {kind}_{hemi} in {surf_dir}")


def build_subject_fs6_index(sub: str, lh_fs6: np.ndarray, rh_fs6: np.ndarray, flat_to_fs6: np.ndarray) -> tuple[np.ndarray, float]:
    xfm_dir = DERIV_DIR / f"pycortex-db/{sub}/transforms/{sub}_auto"
    mask_xyz = nib.load(xfm_dir / "mask_thick.nii.gz").get_fdata() > 0
    X, Y, Z = mask_xyz.shape
    xfm = np.array(json.loads((xfm_dir / "matrices.xfm").read_text())["coord"])

    col_map_zyx = np.full(mask_xyz.shape, -1, dtype=np.int32)
    nz_zyx = np.argwhere(mask_xyz.transpose(2, 1, 0))
    for c, (z, y, x) in enumerate(nz_zyx):
        col_map_zyx[x, y, z] = c
    nz_xyz_pts = nz_zyx[:, ::-1].astype(np.float64)
    vox_tree = cKDTree(nz_xyz_pts)

    surf_dir = DERIV_DIR / f"pycortex-db/{sub}/surfaces"
    fs_dir = DERIV_DIR / f"freesurfer_subjdir/{sub}/surf"
    cols_by_hemi = []
    direct_hits, total_verts = 0, 0
    for hemi, fs6_sph in [("lh", lh_fs6), ("rh", rh_fs6)]:
        wm = load_surface_pts(surf_dir, "wm", hemi)
        pia = load_surface_pts(surf_dir, "pia", hemi)
        mid = 0.5 * (wm + pia)
        vox = (np.hstack([mid, np.ones((len(mid), 1))]) @ xfm.T)[:, :3]
        ijk = np.round(vox).astype(int)
        in_b = (ijk[:, 0] >= 0) & (ijk[:, 0] < X) & (ijk[:, 1] >= 0) & (ijk[:, 1] < Y) & (ijk[:, 2] >= 0) & (ijk[:, 2] < Z)
        sub_cols = np.full(len(mid), -1, dtype=np.int32)
        sub_cols[in_b] = col_map_zyx[ijk[in_b, 0], ijk[in_b, 1], ijk[in_b, 2]]
        miss = sub_cols < 0
        direct_hits += int((~miss).sum())
        total_verts += len(mid)
        if miss.any():
            _, nn_vox = vox_tree.query(vox[miss])
            sub_cols[miss] = nn_vox.astype(np.int32)

        sub_sph, _ = nib.freesurfer.read_geometry(fs_dir / f"{hemi}.sphere.reg")
        sub_sph_u = sub_sph / np.linalg.norm(sub_sph, axis=1, keepdims=True)
        fs6_sph_u = fs6_sph / np.linalg.norm(fs6_sph, axis=1, keepdims=True)
        _, nn = cKDTree(sub_sph_u).query(fs6_sph_u)
        cols_by_hemi.append(sub_cols[nn])
    return np.concatenate(cols_by_hemi)[flat_to_fs6].astype(np.int32), direct_hits / total_verts


def zscore(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=0, keepdims=True)
    s = x.std(axis=0, keepdims=True)
    s = np.where(s < 1e-8, 1.0, s)
    return (x - m) / s


@torch.no_grad()
def predict_from_feats(model, feats_np: np.ndarray, device: torch.device) -> np.ndarray:
    outs = []
    for i in range(0, len(feats_np), 64):
        xb = torch.from_numpy(feats_np[i:i + 64]).to(device)
        sb = torch.zeros(len(xb), dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mem = model.input_norm(model.input_proj(xb))
            mem_pos = model.position_encoder(mem, None)
            toks, _ = model.decoder(model.query_embed.weight, mem, memory_pos=mem_pos, memory_valid_mask=None, return_attn=False)
            preds = OrderedDict((n, model.roi_readouts[n](toks[:, j, :], sb)) for j, n in enumerate(model.roi_layout.roi_names))
            flat = flatten_roi_blocks(preds, model.roi_layout)
        outs.append(flat.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def main() -> None:
    lh_fs6 = nib.load(FS6_DIR / "sphere_left.gii.gz").darrays[0].data
    rh_fs6 = nib.load(FS6_DIR / "sphere_right.gii.gz").darrays[0].data
    flat_to_fs6 = np.fromfile(FLAT_TO_FS6_PATH, dtype=np.int32)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, roi_layout = build_pt_model(CKPT_PATH)
    model = model.to(device).eval()

    adol_feat = np.load(FEAT_DIR / "adollshouse.npy")
    adol_pred = predict_from_feats(model, adol_feat, device)

    t0 = time.time()
    for sub in SUBJECTS:
        out_dir = OUT_BASE / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        fs6_idx, hit_rate = build_subject_fs6_index(sub, lh_fs6, rh_fs6, flat_to_fs6)
        np.save(out_dir / "_fs6_to_hf5_col.npy", fs6_idx)

        hf5s = sorted((DERIV_DIR / f"preprocessed_data/{sub}").glob("*.hf5"))
        mismatches = []
        for hf5_p in hf5s:
            story = hf5_p.stem
            out_p = out_dir / f"{story}.npy"
            feat_len = np.load(FEAT_DIR / f"{story}.npy", mmap_mode="r").shape[0]
            with h5py.File(hf5_p, "r") as f:
                raw = f["data"][:]
            if raw.shape[0] != feat_len:
                mismatches.append((story, raw.shape[0], feat_len))
            if not out_p.exists():
                proj = zscore(raw[:, fs6_idx].astype(np.float32)).astype(np.float16)
                np.save(out_p, proj)

        # Zero-shot sanity check on adollshouse
        adol_tgt = np.load(out_dir / "adollshouse.npy").astype(np.float32)
        L = min(len(adol_pred), len(adol_tgt))
        p = zscore(adol_pred[:L][5:-5])
        t = zscore(adol_tgt[:L][5:-5])
        r = (p * t).mean(0)
        a1 = 0.5 * (r[roi_layout.roi_slices["aud_primary_lh"]].mean() + r[roi_layout.roi_slices["aud_primary_rh"]].mean())
        belt = 0.5 * (r[roi_layout.roi_slices["aud_belt_lh"]].mean() + r[roi_layout.roi_slices["aud_belt_rh"]].mean())
        stg = 0.5 * (r[roi_layout.roi_slices["stg_sts_lh"]].mean() + r[roi_layout.roi_slices["stg_sts_rh"]].mean())
        print(
            f"{sub}: hit={hit_rate:.4f}, stories={len(hf5s)}, mismatches={mismatches} | "
            f"adollshouse ZS: aud_primary={a1:.4f}, aud_belt={belt:.4f}, stg_sts={stg:.4f}, all30={r.mean():.4f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
