import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import train_full as f
import yaml
from rabbit.train.loss import UnscaledCorrelationLoss

out = Path(os.environ.get("FRIENDS_RUN", "p3_resumed")) / "cohort"
out.mkdir(exist_ok=True)
base = Path(os.environ.get("FRIENDS_RUN", "p3_resumed"))
cfg = f.cfg = yaml.safe_load((base / "config.yaml").read_text())
d = cfg["data"]
d.update(
    fmri_dir=os.environ["RABBIT_DATA_ROOT"], audio_dir=os.environ["RABBIT_AUDIO_ROOT"]
)
cfg["parametric"]["bases_dir"] = str(Path(os.environ.get("SAFE", "p3")) / "bases")
cfg["backbone"]["model_name"] = os.environ["W2V_DIR"]
sp = json.loads(Path("split.json").read_text())
test = json.loads((base / "metrics.json").read_text())
subs = d["subjects"]
assert subs == sp["subjects"] == ["01", "02", "03", "05", "06"]
assert all(sp[k] == test[k] == d[k + "_clips"] for k in ["train", "val", "test"])
assert len(sp["val"]) == 4 and len(set(sp["val"] + sp["train"] + sp["test"])) == 287
f.m = f.FriendsClipManifest.discover(
    d["fmri_dir"], d["audio_dir"], subs, d["roi_names"]
)
assert set(sp["val"]) <= set(f.m.clip_names)
model = f.build_rabbit_from_config(cfg)
path = base / "full/best.pt"
ck = torch.load(path, map_location="cpu", weights_only=True)
model.load_state_dict(ck["model"], strict=True)
assert ck["epoch"] == test["best_epoch"] == 13 and ck["eval_loss"] == test["eval_loss"]
model.cuda().eval()
layout = model.roi_layout
criterion = UnscaledCorrelationLoss(layout.roi_slices)
print("loaded", ck["epoch"], ck["eval_loss"])


def corr(a, b, axis):
    x = a.astype("float64")
    y = b.astype("float64")
    x -= x.mean(axis, keepdims=True)
    y -= y.mean(axis, keepdims=True)
    rule = "ij,ij->j" if axis == 0 else "ij,ij->i"
    den = np.sqrt(np.einsum(rule, x, x) * np.einsum(rule, y, y))
    return np.divide(np.einsum(rule, x, y), den, out=np.zeros_like(den), where=den > 0)


from compare_onnx_vs_pt_uts01 import build_pt_model
from rabbit.data import FriendsClipDataset

from run import features, predict

pre, _ = build_pt_model(Path(os.environ["RABBIT_PT"]))
pre.cuda().eval()
val = json.loads((base / "validation/metrics.json").read_text())
assert hashlib.sha256(path.read_bytes()).hexdigest() == val["sha256"]
assert list(pre.roi_layout.roi_names) == list(layout.roi_names) == d["roi_names"]
assert set(sp["test"]) <= set(f.m.clip_names)
rows = []


def z(x):
    y = x.astype("float64")
    y -= y.mean(0)
    norm = np.sqrt(np.einsum("ij,ij->j", y, y))
    y /= np.where(norm > 0, norm, 1)
    return y


def dot(a, b):
    return np.einsum("ij,ij->j", a, b)


def record(method, r):
    assert r.shape == (41394,) and np.isfinite(r).all() and np.abs(r).max() <= 1.000001
    roi = {key: float(r[sl].mean()) for key, sl in layout.roi_slices.items()}
    rt = list(roi.values())
    rows.append(
        dict(
            split=split,
            clip=k,
            tr=n,
            method=method,
            lang20=np.mean(rt[:20]),
            all30=np.mean(rt),
            vertex_mean=r.mean(),
            **roi,
        )
    )


keys = ["lang20", "all30", "vertex_mean"]
results = {}
with torch.inference_mode():
    for split in ["val", "test"]:
        for k in sp[split]:
            print("loading", k)
            ds = FriendsClipDataset(k, f.m, processor=None, **cfg["temporal"]).fetch()
            n = ds.n_TRs_per_subject
            y = ds.fmri_data.numpy().reshape(5, n, 41394)
            assert np.isfinite(y).all()
            total = y.sum(0, dtype=np.float64)
            group = z(total / 5)
            individual = [z(b) for b in y]
            avgz = np.mean(individual, axis=0)
            record(
                "loo_isc",
                np.mean(
                    [dot(z((total - y[i]) / 4), individual[i]) for i in range(5)],
                    axis=0,
                ),
            )
            x = ds.delayed_wav.numpy()
            norm = (x - x.mean(1, keepdims=True)) / np.sqrt(
                x.var(1, keepdims=True) + 1e-7
            )
            tok = features(model, torch.from_numpy(norm), "cuda")
            sid = np.stack([predict(model, tok, i) for i in range(5)])
            meanpred = sid.mean(0, dtype=np.float64)
            np.testing.assert_allclose(
                meanpred, predict(model, tok, "average"), atol=1e-5, rtol=1e-5
            )
            record(
                "p3_matched_sid",
                np.mean([dot(z(sid[i]), individual[i]) for i in range(5)], axis=0),
            )
            shared = predict(model, tok)
            ptok = features(pre, ds.delayed_wav, "cuda")
            for method, p in [
                ("p3_avg_dev", meanpred),
                ("p3_shared", shared),
                ("p0_export", predict(pre, ptok, 0)),
                ("p0_shared", predict(pre, ptok)),
            ]:
                zp = z(p)
                record(method + "_group", dot(zp, group))
                record(method + "_individual", dot(zp, avgz))
            print("scored", k, n, rows[-8]["lang20"])
            del y, total, group, avgz, individual, sid, meanpred, x, norm, shared, zp, p
            ds.release()
            with (out / "scores.csv").open("w", newline="") as h:
                w = csv.DictWriter(h, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        results[split] = {
            m: {
                key: float(
                    np.mean(
                        [
                            r[key]
                            for r in rows
                            if r["split"] == split and r["method"] == m
                        ]
                    )
                )
                for key in keys
            }
            for m in sorted(set(r["method"] for r in rows))
        }
        print(split, results[split])
assert len(rows) == 80
p0 = json.loads(Path("p0/metrics.json").read_text())
checks = {}
for split, method, prior in [
    ("test", "p0_export_individual", p0["mean"]["export_sid0"]),
    ("test", "p0_shared_individual", p0["mean"]["shared"]),
    ("test", "p3_matched_sid", test["mean"]),
    ("val", "p3_matched_sid", val["mean"]),
]:
    checks[split + "_" + method] = max(
        abs(results[split][method][key] - prior[key]) for key in keys[:2]
    )
print("checks", checks)
report = dict(
    epoch=ck["epoch"],
    sha256=val["sha256"],
    subjects=subs,
    val=sp["val"],
    test=sp["test"],
    mean=results,
    max_abs_difference=checks,
)
(out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
assert max(checks.values()) < 1e-5
print("COMPLETE")
