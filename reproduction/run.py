"""Run from the repository root. See README.md for data contracts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "rabbit-main"
sys.path[:0] = [str(MAIN / "src"), str(ROOT / "rabbit_innovations/scripts")]


def split(names, spec):
    val, test = spec["val"], spec["test"]
    if len(val) != 4 or len(test) != 4 or len(set(val + test)) != 8:
        raise ValueError("Expected four validation and four disjoint test clips")
    missing = set(val + test) - set(names)
    if missing:
        raise ValueError(f"Missing held-out clips: {missing}")
    train = sorted(set(names) - set(val + test))
    if not train:
        raise ValueError("Empty training set")
    return train


def scores(p, y, layout):
    if p.shape != y.shape or len(p) < 3 or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Invalid prediction/target pair")
    p, y = p - p.mean(0), y - y.mean(0)
    den = np.linalg.norm(p, axis=0) * np.linalg.norm(y, axis=0)
    r = np.divide((p*y).sum(0), den, out=np.zeros_like(den), where=den > 0)
    return {roi: float(r[s].mean()) for roi, s in layout.roi_slices.items()}


def features(model, x, device, cached=False):
    import torch
    pieces = []
    for batch in x.split(16):
        h = batch.float().to(device)
        if not cached:
            h, _ = model.backbone(h)
        memory = model.input_dropout(model.input_norm(model.input_proj(h)))
        pos = model.position_encoder(memory, None)
        tokens, _ = model.decoder(model.query_embed.weight, memory, memory_pos=pos,
                                  memory_valid_mask=None, return_attn=False)
        pieces.append(tokens)
    return torch.cat(pieces)


def predict(model, tokens, sid=None):
    import torch
    blocks = []
    for i, roi in enumerate(model.roi_layout.roi_names):
        head = model.roi_readouts[roi]
        x = tokens[:, i]
        if sid == "average":
            block = head.coeff_shared(x) @ head.bases_shared
            block += head.coeff_dev(x) @ head.bases_dev.mean(0)
        elif sid is None:
            block = head.coeff_shared(x) @ head.bases_shared
        else:
            block = head(x, torch.full((len(x),), sid, device=x.device, dtype=torch.long))
        blocks.append(block)
    return torch.cat(blocks, dim=1).cpu().numpy()


def friends(a):
    import torch
    from rabbit.data import FriendsClipManifest, FriendsClipDataset
    from rabbit.utils import load_config
    cfg = load_config(str(MAIN / "configs/friends_shared_dev.yaml"))
    d = cfg["data"]
    m = FriendsClipManifest.discover(d["fmri_dir"], d["audio_dir"], d["subjects"], d["roi_names"])
    spec = json.loads(a.split.read_text())
    train = split(m.clip_names, spec)
    if a.task in ("partial", "full"):
        import subprocess
        import os
        import yaml
        if a.task == "partial":
            if not 0 < a.limit < len(train):
                raise ValueError("Partial run requires 0 < limit < training clip count")
            train = train[:a.limit]
            cfg["training"]["num_epochs"] = 1
        from bases import build
        dest = a.out.resolve() / "bases"
        build(m, train, dest)
        cfg["parametric"]["bases_dir"] = str(dest)
        d.update(train_clips=train, val_clips=spec["val"], test_clips=spec["test"])
        cfg["output"] = dict(save_dir=str(a.out.resolve()), exp_name=a.task)
        path = a.out / "config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        subprocess.run([sys.executable, str(MAIN / "scripts/train.py"), "--config", str(path),
                        "--device", a.device], check=True,
                       env=dict(os.environ, PYTHONPATH=str(MAIN / "src")))
        return {"train": train, "split": spec}
    if a.native:
        from rabbit.inference.checkpoint import build_rabbit_from_config
        saved = load_config(a.native.parents[1] / "config.yaml")
        if saved["data"]["test_clips"] != spec["test"] or saved["data"]["val_clips"] != spec["val"]:
            raise ValueError("Training and evaluation splits differ")
        model = build_rabbit_from_config(saved)
        model.load_state_dict(torch.load(a.native, map_location="cpu", weights_only=True)["model"])
    else:
        from compare_onnx_vs_pt_uts01 import build_pt_model
        model, _ = build_pt_model(a.pt)
    layout = model.roi_layout
    if list(layout.roi_names) != m.roi_names:
        raise ValueError("ROI order mismatch")
    models = {"baseline": model.to(a.device).eval()}
    if a.joint:
        from exp1_pt_uds_rabbit import build_joint8_model
        joint = build_joint8_model(a.pt, use_pt_pe=a.physical)
        joint.load_state_dict(torch.load(a.joint, map_location="cpu", weights_only=True)["model"])
        models["joint"] = joint.to(a.device).eval()
    results = {}
    for clip in spec["test"]:
        ds = FriendsClipDataset(clip, m, processor=model.backbone.processor, **cfg["temporal"]).fetch()
        n = ds.n_TRs_per_subject
        wav = torch.stack([ds[i][0] for i in range(n)])
        results[clip] = {}
        for label, net in models.items():
            tok = features(net, wav, a.device)
            shared = predict(net, tok)
            for i, sub in enumerate(m.subjects):
                y = ds.fmri_data[i*n:(i+1)*n].numpy()
                row = results[clip].setdefault(sub, {})
                row[label] = scores(shared, y, layout)
                if label == "baseline" and all(i < h.bases_dev.shape[0] for h in net.roi_readouts.values()):
                    row["baseline_sid_unverified"] = scores(predict(net, tok, i), y, layout)
                if label == "joint":
                    row["delta_shared"] = {k: v-row["baseline"][k] for k,v in row[label].items()}
        ds.release()
    return {"split": spec, "clips": results}


def fit_basis(x, y, original, rank, penalty):
    """Matched ridge maps into fixed source and target PCA subspaces."""
    from sklearn.utils.extmath import randomized_svd
    if not 0 < rank <= min(len(x)-1, len(original), y.shape[1]):
        raise ValueError("Invalid basis rank")
    xm, ym = x.mean(0), y.mean(0)
    x, y = x-xm, y-ym
    _, _, target = randomized_svd(y, n_components=rank, random_state=0)
    source = np.linalg.qr(original[:rank].T)[0].T
    projection = np.linalg.solve(x.T@x + penalty*np.eye(x.shape[1]), x.T)
    return {name: (xm, ym, projection @ (y @ b.T), b)
            for name,b in [("source", source), ("moth", target)]}


def moth(a):
    import torch
    import exp1_pt_uds_rabbit as e
    model, layout = e.build_pt_model(a.pt)
    model.to(a.device).eval()
    def tokens(story):
        x = np.load(a.cache / "moth_w2v_feats" / (story+".npy"))
        return features(model, torch.from_numpy(x[e.TRIM_START:-e.TRIM_END]), a.device, True)

    def bold(story, sub):
        y = np.load(a.cache / "moth_fs6" / sub / (story+".npy"), mmap_mode="r")
        return y[e.TRIM_START:-e.TRIM_END]

    test = e.TEST_STORIES
    train = []
    fits = {}
    if a.task == "basis":
        train = sorted({p.stem for p in (a.cache/"moth_w2v_feats").glob("*.npy")}
                       - set(test + e.VAL_STORIES))
        if not train:
            raise ValueError("No training stories")
        xs, ys = [], []
        for story in train:
            x = tokens(story).cpu().numpy()
            blocks = [bold(story,s) for s in e.TRAIN_SUBS]
            n = min(len(x), *(len(y) for y in blocks))
            xs.append(x[:n])
            ys.append(sum(np.nan_to_num(y[:n]) / len(blocks) for y in blocks))
        x, y = np.concatenate(xs), np.concatenate(ys)
        del xs, ys
        for i, (roi, sl) in enumerate(layout.roi_slices.items()):
            b = model.roi_readouts[roi].bases_shared.cpu().numpy()
            fits[roi] = fit_basis(x[:,i], y[:,sl], b, a.rank, 100.)
    results = {}
    for story in test:
        tok = tokens(story)
        pred = {"sid0": predict(model,tok,0), "shared": predict(model,tok), "avg_dev": predict(model,tok,"average")}
        blocks = {s: bold(story,s) for s in e.ALL_MOTH_SUBS}
        n = min(len(tok), *(len(y) for y in blocks.values()))
        if fits:
            for name in ("source","moth"):
                parts = []
                for i,roi in enumerate(layout.roi_names):
                    xm,ym,w,b = fits[roi][name]
                    parts.append((tok[:,i].cpu().numpy()-xm)@w@b+ym)
                pred[name] = np.concatenate(parts,axis=1)
        results[story] = {sub: {k:scores(p[:n],np.nan_to_num(y[:n]),layout)
                                 for k,p in pred.items()} for sub,y in blocks.items()}
    return {"train":train, "unseen":e.UNSEEN_SUBS, "stories":results}


def summarize(rows):
    from collections import defaultdict
    values = defaultdict(list)
    for clip in rows.values():
        for sub, models in clip.items():
            for model, rois in models.items():
                r = list(rois.values())
                values[sub, model].append([np.mean(r), np.mean(r[:20])])
    summary = {}
    for (sub, model), pairs in values.items():
        all30, lang20 = np.mean(pairs, axis=0)
        summary.setdefault(sub, {})[model] = dict(all30=float(all30), lang20=float(lang20))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["friends","moth","basis","partial","full"])
    p.add_argument("--split", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--rank", type=int, default=15)
    base = ROOT / "rabbit_innovations"
    p.add_argument("--cache", type=Path, default=base/"cache")
    p.add_argument("--pt", type=Path, default=base/"checkpoints/rabbit_from_onnx.pt")
    p.add_argument("--native", type=Path)
    p.add_argument("--joint", type=Path)
    p.add_argument("--physical", action="store_true")
    a = p.parse_args()
    if a.task in ("friends","partial","full") and not a.split:
        p.error("Friends requires --split")
    if a.native and (a.joint or a.task != "friends"):
        p.error("Evaluate native checkpoints separately on Friends")
    if a.task not in ("partial","full") and not (a.native or a.pt).is_file():
        p.error(f"Missing checkpoint: {a.native or a.pt}")
    import torch
    a.out.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        report = moth(a) if a.task in ("moth","basis") else friends(a)
    if "clips" in report or "stories" in report:
        report["per_subject"] = summarize(report.get("clips", report.get("stories")))
    report["args"] = vars(a)
    (a.out/"metrics.json").write_text(json.dumps(report, default=str, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
