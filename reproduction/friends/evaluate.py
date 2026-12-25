import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from compare_onnx_vs_pt_uts01 import build_pt_model
from rabbit.data import FriendsClipDataset, FriendsClipManifest

from run import features, predict, scores, summarize

torch.set_grad_enabled(False)
cfg = yaml.safe_load(Path("friends5.yaml").read_text())
d = cfg["data"]
split = json.loads(Path("split.json").read_text())
assert (
    hashlib.sha256(Path("split.json").read_bytes()).hexdigest()
    == Path("split.sha256").read_text().split()[0]
)
subjects = split["subjects"]
assert subjects == d["subjects"] == ["01", "02", "03", "05", "06"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, layout = build_pt_model(Path(os.environ["RABBIT_PT"]))
model.to(dev).eval()
assert list(layout.roi_names) == d["roi_names"]
rows = {}
tr = {}
parity = {}
out = Path("p0")
out.mkdir(exist_ok=True)
opt = ort.SessionOptions()
opt.intra_op_num_threads = 3
ref = ort.InferenceSession(
    os.environ["RABBIT_ONNX"], opt, providers=["CPUExecutionProvider"]
)
for k in split["test"]:
    m = FriendsClipManifest.discover(
        d["fmri_dir"], d["audio_dir"], subjects, d["roi_names"]
    )
    if k not in m.clip_names:
        raise FileNotFoundError(k)
    ds = FriendsClipDataset(k, m, processor=None, **cfg["temporal"]).fetch()
    n = ds.n_TRs_per_subject
    x = ds.delayed_wav
    assert x.shape == (n, 166880) and ds.fmri_data.shape == (5 * n, 41394)
    tok = features(model, x, dev)
    preds = {"export_sid0": predict(model, tok, 0), "shared": predict(model, tok)}
    check = [0, n // 2, n - 1]
    a = ref.run(None, {"input_wav": x[check].numpy()})[0]
    b = preds["export_sid0"][check]
    parity[k] = dict(
        r=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
        max_abs=float(abs(a - b).max()),
    )
    print(k, n, parity[k], flush=True)
    assert parity[k]["r"] > 0.9999
    rows[k] = {}
    tr[k] = n
    for i, s in enumerate(subjects):
        y = ds.fmri_data[i * n : (i + 1) * n].numpy()
        rows[k][s] = {method: scores(pred, y, layout) for method, pred in preds.items()}
    ds.release()
    tmp = out / (k + ".json")
    tmp.write_text(json.dumps(rows[k], allow_nan=False))
    print(k, summarize(rows), flush=True)
per = summarize(rows)
means = {
    method: {
        key: float(np.mean([per[s][method][key] for s in subjects]))
        for key in ("lang20", "all30")
    }
    for method in preds
}
report = dict(
    protocol="Five subjects, custom split; overlap with original training unknown. Same exported slot zero for all participants, plus shared readout. No assumption of participant SID identity.",
    split=split,
    valid_TR=tr,
    parity=parity,
    mean=means,
    per_subject=per,
    clips=rows,
)
(out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print("COMPLETE", means, flush=True)
