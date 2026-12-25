"""Exploratory spatial projection only. No test BOLD enters a fitted basis."""

import json
import os
import sys
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from audit_real import digest
from moth_cpu import data, dest, index_path, prep, stories, subjects
from rabbit.model import build_flat_roi_layout
from rabbit.model.roi_layout import FS6_ROI_DIMS
from sklearn.utils.extmath import randomized_svd

from run import scores, summarize

train = "adollshouse"
cohort = [f"UTS{i:02}" for i in range(1, 9)]
rank = 15
layout = build_flat_roi_layout(FS6_ROI_DIMS)
source = str(Path(os.environ["RUN_ROOT"]) / "local_model/bases/average/pca_bases.npz")


def targets(sub, names, info):
    spheres = [
        nib.load(Path(os.environ["FS6_DIR"]) / ("sphere_" + h + ".gii.gz"))
        .darrays[0]
        .data
        for h in ("left", "right")
    ]
    idx, hit = prep.build_subject_fs6_index(
        sub, *spheres, np.fromfile(index_path, dtype="<i4")
    )
    for name in names:
        path = data / sub / (name + ".hf5")
        with h5py.File(path) as f:
            y = f["data"][5:-5][:, idx].astype(np.float32)
        bad = ~np.isfinite(y).all(0)
        info[str(path.relative_to(data))] = dict(
            excluded_columns=int(bad.sum()), hit=hit, sha256=digest(path)
        )
        if bad.any():
            if sub in subjects:
                raise ValueError("Invalid held-out BOLD")
            y[:, bad] = 0
        yield name, y


def fit():
    if (dest / "probe.npz").exists():
        raise FileExistsError("Use a fresh replay directory")
    assert train not in set(
        stories + ["stagefright", "swimmingwithastronauts", "thatthingonmyarm"]
    )
    assert not set(cohort) & set(subjects)
    info = {}
    mean = 0
    for sub in cohort:
        _, y = next(targets(sub, [train], info))
        mean = mean + prep.zscore(y) / len(cohort)
        print(sub, y.shape, flush=True)
    rng = np.random.default_rng(0)
    arrays = {}
    with np.load(source) as ref:
        for roi, sl in layout.roi_slices.items():
            _, s, b = randomized_svd(mean[:, sl], n_components=rank, random_state=0)
            assert s[-1] > 1e-6
            arrays["moth_" + roi] = b
            arrays["permuted_" + roi] = b[:, rng.permutation(b.shape[1])]
            arrays["source_" + roi] = np.linalg.qr(ref[roi][:rank].T)[0].T
    np.savez(dest / "probe.npz", **arrays)
    (dest / "fit.json").write_text(
        json.dumps(
            dict(
                train=train,
                subjects=cohort,
                inputs=info,
                rank=rank,
                seed=0,
                source_sha256=digest(source),
                basis_sha256=digest(dest / "probe.npz"),
            ),
            indent=2,
        )
    )


def evaluate():
    info = json.loads((dest / "fit.json").read_text())
    assert info["basis_sha256"] == digest(dest / "probe.npz")
    assert not set(info["subjects"]) & set(subjects) and info["train"] not in stories
    report = {name: {} for name in stories}
    with np.load(dest / "probe.npz") as archive:
        bases = dict(archive)
    for sub in subjects:
        for name, y in targets(sub, stories, {}):
            x = np.load(dest / (name + ".npy"))
            row = {"original": scores(x, y, layout)}
            for method in ("source", "moth", "permuted"):
                p = np.empty_like(x)
                for roi, sl in layout.roi_slices.items():
                    b = bases[method + "_" + roi]
                    np.testing.assert_allclose(b @ b.T, np.eye(rank), atol=1e-5)
                    p[:, sl] = (x[:, sl] @ b.T) @ b
                row[method] = scores(p, y, layout)
            report[name][sub] = row
    info.update(per_subject=summarize(report), stories=report)
    print(info["per_subject"])
    (dest / "probe.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    {"fit": fit, "evaluate": evaluate}[sys.argv[1]]()
