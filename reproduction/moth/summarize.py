import json
import os
from pathlib import Path

import numpy as np
from audit_real import digest


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


m = read("cpu_replay/metrics.json")
assert len(m["stories"]) == 4 and m["parity"]["max_abs"] < 1e-4
assert m["hashes"]["rabbit_fp32.onnx"] == digest(os.environ["RABBIT_ONNX"])
for t, row in m["stories"].items():
    p = np.load("cpu_replay/" + t + ".npy", mmap_mode="r")
    assert list(p.shape) == m["shapes"][t]["pred"] and np.isfinite(p).all()
    assert set(row) == {"UTS09", "UTS10"}
    assert all(len(v["sid0"]) == 30 for v in row.values())
ref = read(
    Path(os.environ["PROJECT"])
    / "rabbit_innovations/results_json/exp1_pt_uds/metrics_all.json"
)["Friends_PT"]["moth"]["unseen_moth2"]


def avg(d):
    return float(np.mean(d))


r = {
    k: avg([v["sid0"][k] for v in m["per_subject"].values()])
    for k in ["lang20", "all30"]
}
m.update(
    unseen_mean=r,
    archive_lang20=ref["lang20_r"],
    protocol="Course Exp1 sid0, CUDA inference after CPU parity test. Not paper A.4 mixed training.",
)
save("moth/metrics.json", m)
