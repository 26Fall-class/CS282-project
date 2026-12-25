import gzip
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy.sparse import csr_matrix

cfg = yaml.safe_load(Path("friends5.yaml").read_text())["data"]
root = Path(cfg["fmri_dir"])
inv = json.loads(Path("inventory.json").read_text())["valid"]
spec = json.loads(Path("split.json").read_text())
main = Path(os.environ["PROJECT"]) / "rabbit-main"
# Only layout constants are needed. Avoid loading a backbone in worker threads.
from rabbit.model.roi_layout import FS6_ROI_DIMS

assert list(FS6_ROI_DIMS) == cfg["roi_names"]
ix = np.fromfile(main / "site/demo/assets/flat_to_fs6.i32", dtype="<i4")
assert len(ix) == len(set(ix)) == sum(FS6_ROI_DIMS.values()) == 41394
surfs = []
for typ in ["white", "pial"]:
    pts = np.concatenate(
        [
            nib.load(Path(os.environ["FS6_DIR"]) / f"{typ}_{h}.gii.gz").darrays[0].data
            for h in ["left", "right"]
        ]
    )
    assert pts.shape == (81924, 3)
    surfs.append(pts[ix].astype("float64"))


@lru_cache(4)
def weights(shape, affine):
    invaff = np.linalg.inv(np.array(affine).reshape(4, 4))
    mat = csr_matrix((len(ix), np.prod(shape)), dtype="float32")
    rows = np.arange(len(ix))
    for a in np.linspace(0, 1, 5):
        xyz = nib.affines.apply_affine(invaff, (1 - a) * surfs[0] + a * surfs[1])
        base = np.floor(xyz).astype(int)
        frac = xyz - base
        for offset in itertools.product([0, 1], repeat=3):
            col = np.ravel_multi_index((base + offset).T, shape, order="F")
            w = np.where(offset, frac, 1 - frac).prod(1) / 5
            mat += csr_matrix((w.astype("float32"), (rows, col)), shape=mat.shape)
    np.testing.assert_allclose(mat.sum(1), 1, atol=1e-6)
    uniq, cols = np.unique(mat.indices, return_inverse=True)
    return uniq, csr_matrix(
        (mat.data, cols.astype("int32"), mat.indptr), shape=(len(ix), len(uniq))
    )


def one(job):
    k, s = job
    start = time.time()
    dest = root / ("sub-" + s) / (k + ".npz")
    qc = Path("qc") / ("sub-" + s) / (k + ".json")
    if dest.exists() and qc.exists():
        return
    if dest.exists():
        raise FileExistsError(dest)
    path = inv[k]["paths"][s]
    img = nib.load(path)
    shape = img.shape[:3]
    n = img.shape[-1]
    assert n == inv[k]["tr"]
    vox, w = weights(shape, tuple(img.affine.ravel()))
    proxy = img.dataobj
    y = np.empty((n, len(ix)), np.float32)
    with gzip.open(path, "rb") as f:
        f.seek(proxy.offset)
        for t in range(0, n, 12):
            count = min(12, n - t)
            arr = np.frombuffer(
                f.read(int(np.prod(shape)) * count * proxy.dtype.itemsize),
                dtype=proxy.dtype,
            ).reshape(count, -1)
            v = arr[:, vox].astype("float64") * proxy.slope + proxy.inter
            y[t : t + count] = (w @ v.astype("float32").T).T
        assert f.read(1) == b""
    assert np.isfinite(y).all()
    mean = y.mean(0, dtype="float64")
    std = y.std(0, dtype="float64")
    ok = std > 1e-6
    assert ok.mean() > 0.90, (k, s, ok.mean())
    y -= mean
    y /= np.where(ok, std, 1)
    y[:, ~ok] = 0
    parts = dict(
        zip(
            FS6_ROI_DIMS,
            np.split(y, np.cumsum(list(FS6_ROI_DIMS.values()))[:-1], axis=1),
        )
    )
    assert np.isfinite(y).all() and np.max(np.abs(y.mean(0))) < 1e-3
    dest.parent.mkdir(parents=True, exist_ok=True)
    qc.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, **parts)
    tmp.replace(dest)
    rec = dict(
        clip=k,
        sub=s,
        source=path,
        tr=n,
        constant=int((~ok).sum()),
        median_raw_sd=float(np.median(std)),
        elapsed=round(time.time() - start, 2),
    )
    qc.write_text(json.dumps(rec))
    print(k, s, n, rec["constant"], rec["elapsed"], flush=True)


if __name__ == "__main__":
    options = dict(
        pilot=spec["test"][:1],
        test=spec["test"],
        partial=spec["val"] + spec["train"][:2],
        all=spec["test"] + spec["val"] + spec["train"],
    )
    jobs = list(itertools.product(options[sys.argv[1]], spec["subjects"]))
    with ThreadPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(one, jobs))
    print("DONE", sys.argv[1], len(jobs))
