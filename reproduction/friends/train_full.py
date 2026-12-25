"""Five-person full training. Run from output/friends5 after all scans pass QC."""

import hashlib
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

from run import features, predict, scores, summarize


class FiveTrainer(Trainer):
    def _set_backbone_trainable(self, trainable):
        # Preserve the original LoRA-only parameter selection after the freeze.
        allowed = {id(p) for g in self.optimizer.param_groups for p in g["params"]}
        for p in self.model.backbone.parameters():
            p.requires_grad_(trainable and id(p) in allowed)

    def _train_epoch(self, epoch):
        self.model.train()
        losses = []
        regs = []
        seen = 0
        for clip in self.train_clips:
            ds = self.clip_factory(clip)
            for start in range(0, len(ds), self.cfg.batch_size):
                end = min(len(ds), start + self.cfg.batch_size)
                self.optimizer.zero_grad(set_to_none=True)
                lossval = 0.0
                for lo in range(start, end, 32):
                    hi = min(end, lo + 32)
                    idx = torch.arange(lo, hi) % ds.n_TRs_per_subject
                    x = ds.delayed_wav[idx].to(self.device)
                    sid = ds.subj_idx[lo:hi].to(self.device)
                    y = ds.fmri_data[lo:hi].to(self.device)
                    pred = self.model(x, sid)["flat_predictions"]
                    loss = self.criterion(pred, y) * ((hi - lo) / (end - start))
                    loss.backward()
                    lossval += loss.detach().item()
                reg = self.model.compute_anchor_loss() * self.cfg.lambda_anchor
                if self.cfg.mu_ortho:
                    reg = reg + self.model.compute_ortho_loss() * self.cfg.mu_ortho
                reg.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.grad_clip, error_if_nonfinite=True
                )
                self.optimizer.step()
                self.scheduler.step()
                losses.append(lossval)
                regs.append(reg.item())
                seen += end - start
            ds.release()
        return float(np.mean(losses)), float(np.mean(regs)), seen


def build_bases(out, train, m):
    out.mkdir(exist_ok=True, parents=True)
    if (out / "complete.json").exists():
        assert json.loads((out / "complete.json").read_text()) == train
        return
    groups = ["sub-" + s for s in m.subjects] + ["average"]
    for roi in m.roi_names:
        dest = out / (roi + ".npz")
        if dest.exists():
            continue
        pack = {}
        mean = None
        for g in groups:
            if g == "average":
                x = mean
            else:
                blocks = []
                for k in train:
                    with np.load(m.roi_dir / g / (k + ".npz")) as z:
                        blocks.append(z[roi][10:-9])
                x = np.concatenate(blocks)
                del blocks
                if mean is None:
                    mean = np.zeros_like(x)
                mean += x / len(m.subjects)
            assert np.isfinite(x).all()
            x -= x.mean(0)
            _, _, b = randomized_svd(
                x, n_components=min(100, x.shape[1]), random_state=0
            )
            pack[g] = b
            del x
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, **pack)
        tmp.replace(dest)
        print("PCA", roi, flush=True)
    for g in groups:
        (out / g).mkdir(exist_ok=True)
        pack = {}
        for roi in m.roi_names:
            with np.load(out / (roi + ".npz")) as z:
                pack[roi + "_bases"] = z[g]
        np.savez(out / g / "pca_bases.npz", **pack)
    (out / "complete.json").write_text(json.dumps(train))


def fetch(k):
    print("loading", k, flush=True)
    ds = FriendsClipDataset(k, m, processor=None, **cfg["temporal"]).fetch()
    x = ds.delayed_wav.numpy()
    y = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-7)
    ds.delayed_wav = torch.from_numpy(y)
    return ds


if __name__ == "__main__":
    torch.manual_seed(122)
    np.random.seed(122)
    assert (
        hashlib.sha256(Path("split.json").read_bytes()).hexdigest()
        == Path("split.sha256").read_text().split()[0]
    )
    cfg = yaml.safe_load(Path("friends5.yaml").read_text())
    d = cfg["data"]
    spec = json.loads(Path("split.json").read_text())
    subs = d["subjects"]
    train, val, test = [spec[x] for x in ["train", "val", "test"]]
    m = FriendsClipManifest.discover(
        d["fmri_dir"], d["audio_dir"], subs, d["roi_names"]
    )
    assert len(subs) == 5 and len(train) == 279 and len(set(train + val + test)) == 287
    assert set(train + val + test) <= set(m.clip_names)
    out = Path("p3").resolve()
    out.mkdir(exist_ok=True)
    cfg["parametric"]["bases_dir"] = str(out / "bases")
    cfg["backbone"]["model_name"] = str(Path(os.environ["W2V_DIR"]))
    cfg["output"] = dict(save_dir=str(out), exp_name="full")
    inv = json.loads(Path("inventory.json").read_text())["valid"]
    tc = TrainConfig(**cfg["training"], save_dir=out, exp_name="full")
    steps = (
        sum(math.ceil((inv[k]["tr"] - 19) * 5 / tc.batch_size) for k in train)
        * tc.num_epochs
    )
    cfg.update(total_steps=steps, microbatch=32)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    build_bases(out / "bases", train, m)
    model = build_rabbit_from_config(cfg)
    trainer = FiveTrainer(model, train, val, fetch, tc, device="cuda")
    trainer.scheduler = get_linear_schedule_with_warmup(
        trainer.optimizer, int(steps * tc.warmup_fraction), steps
    )
    trainer.tlog.set_config(cfg)
    if not (out / "training_done").exists():
        trainer.fit()
        (out / "training_done").write_text(str(trainer.scheduler.last_epoch))
    ck = torch.load(out / "full/best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    rows = {}
    with torch.inference_mode():
        for k in test:
            ds = fetch(k)
            n = ds.n_TRs_per_subject
            tok = features(model, ds.delayed_wav, "cuda")
            rows[k] = {
                s: {
                    "trained_sid": scores(
                        predict(model, tok, i),
                        ds.fmri_data[i * n : (i + 1) * n].numpy(),
                        model.roi_layout,
                    )
                }
                for i, s in enumerate(subs)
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
        best_epoch=ck["epoch"],
        eval_loss=ck["eval_loss"],
        mean=mean,
        per_subject=per,
        clips=rows,
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("DONE", mean)
