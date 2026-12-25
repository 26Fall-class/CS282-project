"""Exp1 held-out protocol using raw Moth data and reproduction/run.py."""

import json
import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import torch
from moth_cpu import audio, build_pt_model, data, index_path, prep, stories, subjects

from run import features, fit_basis, predict, scores, summarize

torch.set_grad_enabled(False)
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, layout = build_pt_model(Path(os.environ["RABBIT_PT"]))
model.to(dev).eval()
cohort = ["UTS%02d" % i for i in range(1, 9)]
val = ["stagefright", "swimmingwithastronauts", "thatthingonmyarm"]
train = sorted(
    set.intersection(*[{p.stem for p in (data / s).glob("*.hf5")} for s in cohort])
    - set(val + stories)
)
assert len(train) == 19 and not set(cohort) & set(subjects)
spheres = [
    nib.load(Path(os.environ["FS6_DIR"]) / ("sphere_" + h + ".gii.gz")).darrays[0].data
    for h in ("left", "right")
]
indices = {
    s: prep.build_subject_fs6_index(s, *spheres, np.fromfile(index_path, dtype="<i4"))
    for s in cohort + subjects
}
print("maps ready", dev, train)
bad = {}


def target(s, t):
    with h5py.File(data / s / (t + ".hf5")) as f:
        y = f["data"][5:-5][:, indices[s][0]].astype("float32")
    mask = ~np.isfinite(y).all(0)
    if mask.any():
        bad[s + "/" + t] = int(mask.sum())
        assert s not in subjects
        y[:, mask] = 0
    return prep.zscore(y)


def tokens(t, n):
    wav = audio(t)
    x = np.lib.stride_tricks.sliding_window_view(wav, 160000)[176000::32000][:n]
    assert len(x) == n, (t, len(x), n)
    return features(model, torch.from_numpy(x.copy()), dev)


xs, ys = [], []
for t in train:
    y = sum(target(s, t) / 8 for s in cohort)
    ys.append(y)
    xs.append(tokens(t, len(y)).cpu().numpy())
    print(t, len(y))
x, y = np.concatenate(xs), np.concatenate(ys)
del xs, ys
fits = {}
for i, (roi, sl) in enumerate(layout.roi_slices.items()):
    fits[roi] = fit_basis(
        x[:, i], y[:, sl], model.roi_readouts[roi].bases_shared.cpu().numpy(), 15, 100.0
    )
print("fit", x.shape, y.shape)
rows = {}
for t in stories:
    blocks = {s: target(s, t) for s in cohort + subjects}
    tok = tokens(t, len(blocks["UTS09"]))
    pred = {
        k: predict(model, tok, sid)
        for k, sid in [("sid0", 0), ("shared", None), ("avg_dev", "average")]
    }
    for method in ["source", "moth"]:
        parts = []
        for i, roi in enumerate(layout.roi_names):
            xm, ym, w, b = fits[roi][method]
            parts.append((tok[:, i].cpu().numpy() - xm) @ w @ b + ym)
        pred[method] = np.concatenate(parts, axis=1)
    rows[t] = {
        s: {k: scores(p, v, layout) for k, p in pred.items()} for s, v in blocks.items()
    }
    print("test", t)
summary = summarize(rows)
means = {
    k: {
        m: float(np.mean([summary[s][k][m] for s in subjects]))
        for m in ["all30", "lang20"]
    }
    for k in pred
}
report = dict(
    protocol="Course Exp1, 10 s windows, 2 s stride, 5 TR trimmed each edge, per-story zscore. Source = QR of trained shared weights, not author PCA.",
    train=train,
    val=val,
    train_subjects=cohort,
    unseen=subjects,
    rank=15,
    penalty=100,
    train_TR=len(x),
    zeroed_columns=bad,
    stories=rows,
    per_subject=summary,
    unseen_mean=means,
)
Path("basis").mkdir(exist_ok=True)
Path("basis/metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(means)
