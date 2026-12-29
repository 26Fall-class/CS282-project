"""Build the full Exp1 cache from raw Moth scans and the frozen export."""
import json
import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import torch

from moth_cpu import audio, data, index_path, prep, build_pt_model
from exp1_pt_uds_rabbit import ALL_MOTH_SUBS, TEST_STORIES, VAL_STORIES
from audit_real import digest


def save(path, array):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, array)
    tmp.replace(path)


@torch.inference_mode()
def main():
    root = Path(os.environ["RUN_ROOT"]) / "joint_cache"
    feats = root / "features"
    feats.mkdir(parents=True, exist_ok=True)
    spheres = [nib.load(Path(os.environ["FS6_DIR"]) / f"sphere_{h}.gii.gz").darrays[0].data
               for h in ("left", "right")]
    mapping = np.fromfile(index_path, dtype="<i4")
    pt = Path(os.environ["RABBIT_PT"])
    identity = dict(model=digest(pt), mapping=digest(index_path), data=str(data.resolve()))
    marker = root / "source.json"
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError("Cache inputs changed. Use a fresh RUN_ROOT")
    marker.write_text(json.dumps(identity))
    model, _ = build_pt_model(pt)
    model.cuda().eval()
    lengths, scans = {}, {}
    for sub in ALL_MOTH_SUBS:
        out = root / sub
        out.mkdir(exist_ok=True)
        idx, hit = prep.build_subject_fs6_index(sub, *spheres, mapping)
        scans[sub] = {}
        for path in sorted((data / sub).glob("*.hf5")):
            name = path.stem
            with h5py.File(path) as f:
                n = f["data"].shape[0]
                lengths[name] = max(n, lengths.get(name, 0))
                dest = out / (name + ".npy")
                if not dest.exists():
                    y = f["data"][:][:, idx].astype(np.float32)
                    y[:, ~np.isfinite(y).all(0)] = 0
                    save(dest, prep.zscore(y).astype(np.float16))
                scans[sub][name] = n
        if not set(TEST_STORIES + VAL_STORIES) <= scans[sub].keys():
            raise ValueError(f"Missing held-out scans for {sub}")
        print(sub, len(scans[sub]), "mapping hit", hit, flush=True)
    if len(lengths) != 84:
        raise ValueError(f"Expected 84 stories, found {len(lengths)}")
    for i, (name, n) in enumerate(sorted(lengths.items()), 1):
        dest = feats / (name + ".npy")
        if dest.exists():
            continue
        wav = audio(name)
        # hf5 starts at TR 5. A 10 s window ending at its centre starts at 1 s.
        x = np.lib.stride_tricks.sliding_window_view(wav, 160000)[16000::32000][:n]
        if len(x) <= 10:
            raise ValueError(name)
        h = torch.cat([model.backbone(torch.from_numpy(x[j:j+16].copy()).cuda())[0].half().cpu()
                       for j in range(0, len(x), 16)])
        if not torch.isfinite(h).all():
            raise ValueError(name)
        save(dest, h.numpy())
        print(i, name, tuple(h.shape), n, flush=True)
    (root / "scans.json").write_text(json.dumps(scans, indent=2))


if __name__ == "__main__":
    main()
