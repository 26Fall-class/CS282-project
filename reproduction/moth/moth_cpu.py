"""CPU replay of the Exp1 Friends_PT unseen Moth row, with full precision."""

import json
import os
import time
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import onnxruntime as ort
import prepare_moth_fs6_all as prep
import soundfile as sf
import soxr
import torch
from audit_real import digest, here
from compare_onnx_vs_pt_uts01 import build_pt_model

from run import scores, summarize

root = Path(os.environ["MOTH_ROOT"])
prep.DERIV_DIR = root / "derivatives"
data = prep.DERIV_DIR / "preprocessed_data"
stories = [
    "theclosetthatateeverything",
    "tildeath",
    "undertheinfluence",
    "wheretheressmoke",
]
subjects = ["UTS09", "UTS10"]
index_path = here.parent / "rabbit-main/site/demo/assets/flat_to_fs6.i32"
dest = Path("cpu_replay")


def audio(name):
    x, sr = sf.read(root / "stimuli" / (name + ".wav"), dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    return soxr.resample(x, sr, 16000, quality="HQ")


def forward(model, x):
    return (
        model(
            torch.from_numpy(x).to(next(model.parameters()).device),
            subject_indices=torch.zeros(
                len(x), dtype=torch.long, device=next(model.parameters()).device
            ),
        )["flat_predictions"]
        .cpu()
        .numpy()
    )


def parity(model):
    names = sorted(
        p.stem
        for p in (data / "UTS01").glob("*.hf5")
        if (root / "stimuli" / (p.stem + ".wav")).exists()
    )[:3]
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 6
    sess = ort.InferenceSession(
        os.environ["RABBIT_ONNX"], opt, providers=["CPUExecutionProvider"]
    )
    ref, pt = [], []
    for name in names:
        x = audio(name)[: 10 * 166880].reshape(10, -1)
        ref.append(sess.run(None, {"input_wav": x})[0])
        pt.append(forward(model, x))
    a, b = map(np.concatenate, (ref, pt))
    result = dict(
        stories=names,
        shape=a.shape,
        max_abs=float(abs(a - b).max()),
        r=np.corrcoef(a.ravel(), b.ravel())[0, 1],
    )
    print(result, flush=True)
    assert result["max_abs"] < 1e-4 and result["r"] > 0.99999
    return result


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    dest.mkdir(exist_ok=False)
    model, layout = build_pt_model(Path(os.environ["RABBIT_PT"]))
    mapping = np.fromfile(index_path, dtype="<i4")
    assert len(mapping) == 41394 and mapping.min() >= 0 and mapping.max() < 81924
    spheres = [
        nib.load(Path(os.environ["FS6_DIR"]) / ("sphere_" + h + ".gii.gz"))
        .darrays[0]
        .data
        for h in ("left", "right")
    ]
    indices = {s: prep.build_subject_fs6_index(s, *spheres, mapping) for s in subjects}
    print("Mapping ready", flush=True)
    meta = dict(
        parity=parity(model),
        hits={k: v[1] for k, v in indices.items()},
        hashes={
            "flat_to_fs6.i32": digest(index_path),
            "rabbit_fp32.onnx": digest(os.environ["RABBIT_ONNX"]),
            "local_model/model.pt": digest(os.environ["RABBIT_PT"]),
            **{
                f"sphere_{h}.gii.gz": digest(
                    Path(os.environ["FS6_DIR"]) / f"sphere_{h}.gii.gz"
                )
                for h in ("left", "right")
            },
        },
        stories={},
        shapes={},
    )
    if torch.cuda.is_available():
        model.cuda()
    for story in stories:
        start = time.time()
        targets = {}
        for sub in subjects:
            path = data / sub / (story + ".hf5")
            with h5py.File(path) as f:
                y = f["data"][:][:, indices[sub][0]].astype("float32")
            targets[sub] = y[5:-5]
            meta["hashes"][str(path.relative_to(root))] = digest(path)
        wav = audio(story)
        path = root / "stimuli" / (story + ".wav")
        meta["hashes"][str(path.relative_to(root))] = digest(path)
        n = len(targets[subjects[0]])
        assert all(len(y) == n and np.isfinite(y).all() for y in targets.values())
        assert len(wav) // 32000 >= n + 15
        # TR j has center 2*j+1 s. First retained j=5 (hf5 offset) + 5 (edge trim).
        x = np.lib.stride_tricks.sliding_window_view(wav, 160000)[11 * 16000 :: 32000][
            :n
        ]
        assert len(x) == n
        pred = np.concatenate(
            [forward(model, x[i : i + 8].copy()) for i in range(0, n, 8)]
        )
        np.save(dest / (story + ".npy"), pred)
        meta["shapes"][story] = dict(
            pred=pred.shape, audio_TR=len(wav) // 32000, hf5_TR=n + 10
        )
        meta["stories"][story] = {
            s: {"sid0": scores(pred, y, layout)} for s, y in targets.items()
        }
        meta["per_subject"] = summarize(meta["stories"])
        (dest / "metrics.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        print(story, time.time() - start, meta["per_subject"], flush=True)


if __name__ == "__main__":
    main()
