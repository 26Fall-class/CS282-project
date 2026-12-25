import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from rabbit.data import FriendsClipDataset, FriendsClipManifest
from rabbit.inference.checkpoint import build_rabbit_from_config
from rabbit.train import TrainConfig, Trainer
from sklearn.utils.extmath import randomized_svd
from transformers import get_linear_schedule_with_warmup

from run import scores, summarize

torch.manual_seed(122)
np.random.seed(122)
cfg = yaml.safe_load(Path("friends5.yaml").read_text())
d = cfg["data"]
spec = json.loads(Path("split.json").read_text())
subs = d["subjects"]
train = spec["train"][:2]
val = spec["val"]
test = spec["test"]
assert len(set(train + val + test)) == 10
m = FriendsClipManifest.discover(d["fmri_dir"], d["audio_dir"], subs, d["roi_names"])
assert set(train + val + test) <= set(m.clip_names)
out = Path("p2").resolve()
out.mkdir(exist_ok=True)
bases = out / "bases"
cfg["parametric"]["bases_dir"] = str(bases)
cfg["backbone"]["model_name"] = str(Path(os.environ["W2V_DIR"]))
cfg["training"]["num_epochs"] = 1
cfg["output"] = dict(save_dir=str(out), exp_name="partial")
d["train_clips"] = train
inv = json.loads(Path("inventory.json").read_text())["valid"]
steps = sum(
    math.ceil((inv[k]["tr"] - 19) * 5 / cfg["training"]["batch_size"]) for k in train
)
cfg["actual_steps"] = steps
(out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
if not (bases / "complete.json").exists():
    packs = {"average": {}, **{"sub-" + s: {} for s in subs}}
    for roi in m.roi_names:
        mats = []
        for s in subs:
            blocks = []
            for k in train:
                with np.load(Path(d["fmri_dir"]) / ("sub-" + s) / (k + ".npz")) as z:
                    blocks.append(z[roi][10:-9])
            mats.append(np.concatenate(blocks))
        for g, x in zip(
            ["sub-" + s for s in subs] + ["average"], mats + [np.mean(mats, axis=0)]
        ):
            x = x - x.mean(0)
            _, _, b = randomized_svd(
                x, n_components=min(100, x.shape[1], len(x) - 1), random_state=0
            )
            packs[g][roi + "_bases"] = b
        print("PCA", roi, flush=True)
    for g, pack in packs.items():
        (bases / g).mkdir(parents=True, exist_ok=True)
        np.savez(bases / g / "pca_bases.npz", **pack)
    (bases / "complete.json").write_text(json.dumps(train))
assert json.loads((bases / "complete.json").read_text()) == train
model = build_rabbit_from_config(cfg)


def fetch(k):
    print("loading", k, flush=True)
    return FriendsClipDataset(
        k, m, processor=model.backbone.processor, **cfg["temporal"]
    ).fetch()


tc = TrainConfig(**cfg["training"], save_dir=out, exp_name="partial")
trainer = Trainer(model, train, val, fetch, tc, device="cuda")
# The upstream estimate uses 300 samples per clip, omitting the five-subject multiplier.
trainer.scheduler = get_linear_schedule_with_warmup(
    trainer.optimizer, int(steps * tc.warmup_fraction), steps
)
trainer.tlog.set_config(cfg)
best = out / "partial/best.pt"
if not best.exists():
    trainer.fit()
    assert trainer.scheduler.last_epoch == steps
ck = torch.load(best, map_location="cpu", weights_only=True)
model.load_state_dict(ck["model"], strict=True)
assert np.isfinite(ck["eval_loss"])
model.eval()
rows = {}
with torch.inference_mode():
    for k in test:
        ds = fetch(k)
        n = ds.n_TRs_per_subject
        rows[k] = {}
        # Compute each unique window once and apply each of the five trained subject heads.
        wav = torch.stack([ds[i][0] for i in range(n)])
        from run import features, predict

        tok = features(model, wav, "cuda")
        for i, s in enumerate(subs):
            rows[k][s] = {
                "trained_sid": scores(
                    predict(model, tok, i),
                    ds.fmri_data[i * n : (i + 1) * n].numpy(),
                    model.roi_layout,
                )
            }
        ds.release()
per = summarize(rows)
mean = {
    key: float(np.mean([per[s]["trained_sid"][key] for s in subs]))
    for key in ("lang20", "all30")
}
report = dict(
    train=train,
    val=val,
    test=test,
    epochs=1,
    steps=steps,
    eval_loss=ck["eval_loss"],
    mean=mean,
    per_subject=per,
    clips=rows,
)
(out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print("DONE", mean)
