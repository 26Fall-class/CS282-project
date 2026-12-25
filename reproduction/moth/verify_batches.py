import json
import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import torch
from moth_cpu import (
    audio,
    build_pt_model,
    data,
    dest,
    index_path,
    prep,
    stories,
    subjects,
)

from run import features, predict, scores

torch.set_grad_enabled(False)
model, layout = build_pt_model(Path(os.environ["RABBIT_PT"]))
model.cuda().eval()
m = json.loads(Path("moth/metrics.json").read_text())
b = json.loads(Path("basis/metrics.json").read_text())
spheres = [
    nib.load(Path(os.environ["FS6_DIR"]) / ("sphere_" + h + ".gii.gz")).darrays[0].data
    for h in ("left", "right")
]
idx = {
    s: prep.build_subject_fs6_index(s, *spheres, np.fromfile(index_path, dtype="<i4"))[
        0
    ]
    for s in subjects
}
rows = []
for t in stories:
    ref = np.load(dest / (t + ".npy"))
    wav = audio(t)
    x = np.lib.stride_tricks.sliding_window_view(wav, 160000)[176000::32000][: len(ref)]
    for batch in (8, 16):
        p = np.concatenate(
            [
                predict(
                    model,
                    features(model, torch.from_numpy(x[i : i + batch].copy()), "cuda"),
                    0,
                )
                for i in range(0, len(x), batch)
            ]
        )
        for s in subjects:
            with h5py.File(data / s / (t + ".hf5")) as f:
                y = f["data"][5:-5][:, idx[s]].astype("float32")

            def diff(a, b):
                return float(
                    np.max(abs(np.subtract(list(a.values()), list(b.values()))))
                )

            rows.append(
                dict(
                    story=t,
                    subject=s,
                    batch=batch,
                    max_pred_delta_vs_batch8=float(abs(p - ref).max()),
                    max_roi_delta_vs_moth=diff(
                        scores(p, y, layout), m["stories"][t][s]["sid0"]
                    ),
                    max_roi_delta_vs_basis=diff(
                        scores(p, prep.zscore(y), layout), b["stories"][t][s]["sid0"]
                    ),
                )
            )
        print(rows[-2:])
Path("batch_check.json").write_text(json.dumps(rows, indent=2))
