import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


sp = read("split.json")
assert len(set(sp["train"] + sp["test"] + sp["val"])) == 287
assert (
    hashlib.sha256(Path("split.json").read_bytes()).hexdigest()
    == Path("split.sha256").read_text().split()[0]
)
qc = [read(p) for p in Path("qc").glob("*/*.json")]
alltr = sum(read("p0/metrics.json")["valid_TR"].values())
report = dict(
    subjects=sp["subjects"],
    completed_scans=len(qc),
    planned_scans=1435,
    nonzero_constant_columns=[
        dict(clip=q["clip"], subject=q["sub"], columns=q["constant"])
        for q in qc
        if q["constant"]
    ],
    test_TR_per_subject=alltr,
)
for name in ["p0", "p2", "p3", "p3_resumed"]:
    path = Path(name) / "metrics.json"
    if not path.is_file():
        continue
    m = read(path)
    assert set(m["clips"]) == set(sp["test"])
    if name != "p0":
        assert set(m["train"]) <= set(sp["train"]) and set(m["val"]) == set(sp["val"])
    for method in next(iter(m["per_subject"].values())):
        x = np.array(
            [
                [list(d[s][method].values()) for s in sp["subjects"]]
                for d in m["clips"].values()
            ]
        )
        assert x.shape == (4, 5, 30) and np.isfinite(x).all()
        mean = m["mean"][method] if name == "p0" else m["mean"]
        np.testing.assert_allclose(
            [x.mean(), x[:, :, :20].mean()], [mean["all30"], mean["lang20"]], atol=1e-9
        )
    report[name] = m["mean"]
Path("audit.json").write_text(json.dumps(report, indent=2))
print(report)
