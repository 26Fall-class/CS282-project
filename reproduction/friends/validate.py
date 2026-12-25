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

out = Path(os.environ.get("FRIENDS_RUN", "p3_resumed")) / "validation"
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


rows = []
details = {}
losses = []
keys = ["lang20", "all30", "vertex_mean", "spatial_global", "spatial_roi30"]
with torch.inference_mode():
    for k in sp["val"]:
        ds = f.fetch(k)
        n = ds.n_TRs_per_subject
        assert ds.fmri_data.shape == (5 * n, 41394)
        tok = f.features(model, ds.delayed_wav, "cuda")
        preds = []
        details[k] = {}
        for i, s in enumerate(subs):
            p = f.predict(model, tok, i)
            y = ds.fmri_data[i * n : (i + 1) * n].numpy()
            assert np.isfinite(p).all() and np.isfinite(y).all()
            preds.append(p)
            r = corr(p, y, 0)
            temporal = {
                name: float(r[sl].mean()) for name, sl in layout.roi_slices.items()
            }
            spatial = {
                name: float(corr(p[:, sl], y[:, sl], 1).mean())
                for name, sl in layout.roi_slices.items()
            }
            rt = list(temporal.values())
            np.testing.assert_allclose(
                rt, list(f.scores(p, y, layout).values()), atol=1e-6
            )
            row = dict(
                clip=k,
                subject="sub-" + s,
                tr=n,
                constant=int((np.ptp(y, axis=0) == 0).sum()),
                lang20=np.mean(rt[:20]),
                all30=np.mean(rt),
                vertex_mean=r.mean(),
                spatial_global=corr(p, y, 1).mean(),
                spatial_roi30=np.mean(list(spatial.values())),
            )
            rows.append(row)
            details[k][s] = dict(temporal=temporal, spatial=spatial)
        batch = cfg["training"]["batch_size"]
        pred = torch.from_numpy(np.concatenate(preds))
        losses.append(
            np.mean(
                [
                    criterion(pred[j : j + batch], ds.fmri_data[j : j + batch]).item()
                    for j in range(0, len(ds), batch)
                ]
            )
        )
        del preds, pred
        ds.release()
        print("scored", k, n, losses[-1])


def mean(group):
    return {key: float(np.mean([r[key] for r in group])) for key in keys}


per = {s: mean([r for r in rows if r["subject"] == "sub-" + s]) for s in subs}
clips = {k: mean([r for r in rows if r["clip"] == k]) for k in sp["val"]}
assert len(rows) == 20
report = dict(
    epoch=ck["epoch"],
    stored_loss=ck["eval_loss"],
    recomputed_loss=np.mean(losses),
    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    mean=mean(rows),
    subjects=per,
    clips=clips,
    rows=rows,
    roi=details,
)
with (out / "scores.csv").open("w", newline="") as h:
    w = csv.DictWriter(h, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print("DONE", report["mean"], report["recomputed_loss"])
