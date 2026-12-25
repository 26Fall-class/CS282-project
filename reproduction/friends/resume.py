import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import train_full as f
import yaml
from train_full import (
    FiveTrainer,
    FriendsClipManifest,
    TrainConfig,
    build_rabbit_from_config,
    features,
    fetch,
    get_linear_schedule_with_warmup,
    predict,
    scores,
    summarize,
)

if __name__ == "__main__":
    torch.manual_seed(122)
    np.random.seed(122)
    assert (
        hashlib.sha256(Path("split.json").read_bytes()).hexdigest()
        == Path("split.sha256").read_text().split()[0]
    )
    cfg = f.cfg = yaml.safe_load(Path("friends5.yaml").read_text())
    d = cfg["data"]
    spec = json.loads(Path("split.json").read_text())
    subs = d["subjects"]
    train, val, test = [spec[x] for x in ["train", "val", "test"]]
    m = f.m = FriendsClipManifest.discover(
        d["fmri_dir"], d["audio_dir"], subs, d["roi_names"]
    )
    assert len(subs) == 5 and len(train) == 279 and len(set(train + val + test)) == 287
    assert set(train + val + test) <= set(m.clip_names)

    resume_dir = Path(os.environ["SAFE"])
    out = Path("p3_resumed").resolve()
    cfg["parametric"]["bases_dir"] = str(resume_dir / "bases")
    cfg["backbone"]["model_name"] = os.environ["W2V_DIR"]
    cfg["output"] = dict(save_dir=str(out), exp_name="full")
    inv = json.loads(Path("inventory.json").read_text())["valid"]
    tc = TrainConfig(**cfg["training"], save_dir=out, exp_name="full")
    steps = (
        sum(math.ceil((inv[k]["tr"] - 19) * 5 / tc.batch_size) for k in train)
        * tc.num_epochs
    )
    cfg.update(total_steps=steps, microbatch=32)
    if "--check" not in sys.argv:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    model = build_rabbit_from_config(cfg)

    if "--check" in sys.argv:
        ck = torch.load(
            (out / "full/latest.pt")
            if (out / "full/latest.pt").exists()
            else (resume_dir / "full/epoch_3.pt"),
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(ck["model"], strict=True)
        assert ck["epoch"] >= 3 and np.isfinite(ck["eval_loss"])
        print("STRICT LOAD OK", ck["epoch"], ck["eval_loss"], steps // tc.num_epochs)
        sys.exit(0)
    trainer = FiveTrainer(model, train, val, fetch, tc, device="cuda")
    trainer.scheduler = get_linear_schedule_with_warmup(
        trainer.optimizer, int(steps * tc.warmup_fraction), steps
    )
    trainer.tlog.set_config(cfg)
    save = out / "full"
    save.mkdir(exist_ok=True)
    latest = save / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler.load_state_dict(state["scheduler"])
        trainer.best_eval_loss = state["best_eval_loss"]
        trainer.epochs_no_improve = state["epochs_no_improve"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(tuple(state["np_rng"]))
        start = state["epoch"] + 1
        del state
    else:
        state = torch.load(
            resume_dir / "full/epoch_3.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state["model"], strict=True)
        start = state["epoch"] + 1
        trainer.best_eval_loss = state["eval_loss"]
        trainer.epochs_no_improve = 0
        shutil.copyfile(resume_dir / "full/epoch_3.pt", save / "best.pt")
        at = start * (steps // tc.num_epochs)
        trainer.scheduler.step(at)
        print("Warm start with new AdamW moments. Scheduler step", at)
        del state

    def atomic(obj, path):
        temp = path.with_suffix(".part")
        with temp.open("wb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)

    trainer._set_backbone_trainable(start >= tc.freeze_backbone_epochs)
    for epoch in range(start, tc.num_epochs):
        if trainer.epochs_no_improve >= tc.early_stopping_patience:
            break
        if epoch == tc.freeze_backbone_epochs:
            trainer._set_backbone_trainable(True)
        print("Starting epoch", epoch)
        train_loss, reg, n = trainer._train_epoch(epoch)
        val_loss = trainer._eval_epoch()
        assert np.isfinite(val_loss) and np.isfinite(train_loss)
        record = dict(
            model=model.state_dict(),
            epoch=epoch,
            eval_loss=val_loss,
            readout_type=model.readout_type,
            roi_names=list(model.roi_layout.roi_names),
        )
        atomic(record, save / f"epoch_{epoch}.pt")
        if val_loss < trainer.best_eval_loss:
            trainer.best_eval_loss = val_loss
            trainer.epochs_no_improve = 0
            atomic(record, save / "best.pt")
        else:
            trainer.epochs_no_improve += 1
        nr = list(np.random.get_state())
        nr[1] = nr[1].tolist()
        atomic(
            dict(
                **record,
                optimizer=trainer.optimizer.state_dict(),
                scheduler=trainer.scheduler.state_dict(),
                best_eval_loss=trainer.best_eval_loss,
                epochs_no_improve=trainer.epochs_no_improve,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                np_rng=nr,
                python_rng=random.getstate(),
            ),
            latest,
        )
        print("Saved epoch", epoch, "train", train_loss, "val", val_loss, "samples", n)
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
