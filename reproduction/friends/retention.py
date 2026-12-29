"""Five-subject Friends retention after full Moth Joint8 adaptation."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

import exp1_pt_uds_rabbit as exp
import exp1b_ltpe_rabbit as lt
from rabbit.data import FriendsClipDataset, FriendsClipManifest
from run import features, predict, scores, summarize

BASE = "Friends_PT"
# Physical PE, L2-SP, domain adapter, learnable time offset
ARMS = {
    "Naive_Joint8": (False, False, False, False),
    "PT_Anchor_Joint8": (True, True, False, False),
    "PT_UDS_RABBiT": (True, True, True, False),
    "LTPE_Joint8": (False, False, False, True),
    "LTPE_UDS_RABBiT": (False, True, True, True),
}
CONFIG = Path(__file__).resolve().parents[1] / "configs"


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def configure():
    root = Path(os.environ["RUN_ROOT"])
    cache = root / "joint_cache"
    out = root / "retention"
    out.mkdir(parents=True, exist_ok=True)
    for module in (exp, lt):
        module.OUT_DIR = out
        module.ONNX_PT_CKPT = Path(os.environ["RABBIT_PT"])
        module.FEAT_DIR = cache / "features"
        module.FMRI_BASE = cache
    return out


def train(tag, device):
    physical, anchor, domain, shift = ARMS[tag]
    if shift:
        return lt.train_ltpe_variant(tag, device, moth_only=True)
    csr = lt.load_train8_csr(device)
    x, y, spans = exp.load_moth_split_all(exp.VAL_STORIES)
    _, _, meta = exp.train_variant(tag, physical, anchor, domain, *csr,
                                   x.to(device), y, spans, device)
    return meta


def restore(tag, path):
    if tag == BASE:
        return exp.build_pt_model(path)[0], None
    physical, _, domain, shift = ARMS[tag]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (bool(ck.get("use_ltpe")) != shift or bool(ck.get("use_pt_pe")) != physical
            or ("dom_bank" in ck) != domain):
        raise ValueError(f"Unexpected checkpoint architecture for {tag}")
    model = exp.build_joint8_model(exp.ONNX_PT_CKPT, use_pt_pe=physical)
    if shift:
        model.position_encoder = lt.LearnableTimeShiftPE()
    model.load_state_dict(ck["model"], strict=True)
    bank = None
    if domain:
        bank = exp.DomainAdapterBank(model.roi_layout, model)
        bank.load_state_dict(ck["dom_bank"], strict=True)
    return model, bank


@torch.no_grad()
def friends(model, device):
    cfg = yaml.safe_load((CONFIG / "friends5.yaml").read_text())
    d = cfg["data"]
    raw = (CONFIG / "split.json").read_text()
    if hashlib.sha256(raw.encode()).hexdigest() != (CONFIG / "split.sha256").read_text().split()[0]:
        raise ValueError("Frozen split changed")
    split = json.loads(raw)
    subjects = split["subjects"]
    layout = model.roi_layout
    if subjects != d["subjects"] or d["roi_names"] != list(layout.roi_names):
        raise ValueError("Incompatible subject or ROI order")
    manifest = FriendsClipManifest.discover(os.environ["RABBIT_DATA_ROOT"],
        os.environ["RABBIT_AUDIO_ROOT"], subjects, d["roi_names"])
    rows, tr = {}, {}
    for clip in split["test"]:
        ds = FriendsClipDataset(clip, manifest, processor=None, **cfg["temporal"]).fetch()
        n = tr[clip] = ds.n_TRs_per_subject
        if ds.fmri_data.shape != (5*n, 41394) or ds.delayed_wav.shape != (n, 166880):
            raise ValueError(clip)
        pred = predict(model, features(model, ds.delayed_wav, device))
        rows[clip] = {s: {"shared": scores(pred, ds.fmri_data[i*n:(i+1)*n].numpy(), layout)}
                      for i, s in enumerate(subjects)}
        ds.release()
    if sum(tr.values()) != 1783:
        raise ValueError(tr)
    per = {s: scores_["shared"] for s, scores_ in summarize(rows).items()}
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in ("lang20", "all30")}
    return dict(valid_TR=tr, clips=rows, per_subject=per, mean=mean)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-missing", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    out = configure()
    device = torch.device("cuda")
    cache = exp.FMRI_BASE
    with exp.ONNX_PT_CKPT.open("rb") as f:
        source = hashlib.file_digest(f, "sha256").hexdigest()
    if json.loads((cache / "source.json").read_text())["model"] != source:
        raise ValueError("Different backbone in feature cache")
    scans = json.loads((cache / "scans.json").read_text())
    names = {name for sub in exp.TRAIN_SUBS for name in scans[sub]}
    if len(names) != 84 or names != {p.stem for p in exp.FEAT_DIR.glob("*.npy")}:
        raise ValueError("Incomplete Moth corpus")
    x, y, spans = exp.load_moth_split_all(exp.TEST_STORIES)
    test = x.to(device), y, spans
    report = {}
    for tag in [BASE, *args.arms]:
        path = exp.ONNX_PT_CKPT if tag == BASE else out / (tag.lower() + ".pt")
        if not path.exists():
            if not args.train_missing:
                raise FileNotFoundError(path)
            meta = train(tag, device)
            write(out / (tag + "_train.json"), meta)
            torch.cuda.empty_cache()
        model, bank = restore(tag, path)
        model.to(device).eval()
        if bank is not None:
            bank.to(device).eval()
        moth = exp.eval_on_moth(model, *test, model.roi_layout, dom_bank=bank,
                                is_friends_pt=tag == BASE)
        if isinstance(model.position_encoder, lt.LearnableTimeShiftPE):
            model.position_encoder.set_eval_delta(0.0)
        result = friends(model, device)
        mean = result["mean"]
        if tag == BASE:
            reference = mean
            if not np.allclose([mean["lang20"], mean["all30"]], [0.09032693, 0.08822414], atol=1e-5):
                raise ValueError(f"P0 mismatch: {mean}")
        delta = {k: mean[k] - reference[k] for k in mean}
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        report[tag] = dict(friends=mean, delta=delta, moth=moth, sha256=sha)
        write(out / (tag + "_friends.json"), result)
        write(out / "metrics.json", report)
        print("RESULT", tag, mean, delta, moth["unseen_moth2"]["lang20_r"], flush=True)
        del model, bank


if __name__ == "__main__":
    main()
