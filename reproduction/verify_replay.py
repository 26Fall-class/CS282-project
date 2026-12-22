"""Cross-check local predictions, ROI aggregation and split boundaries before archiving."""
from pathlib import Path
import json
import numpy as np
from audit_real import digest, save, out

root = Path("cpu_replay")
replay = json.loads((root/"metrics.json").read_text())
probe = json.loads((root/"probe.json").read_text())
external = json.loads(Path("external_smoke/report.json").read_text())
team = json.loads((out/"archived.json").read_text())["exp1"]["Friends_PT"]
assert set(replay["stories"]) == set(probe["stories"]) and len(replay["stories"]) == 4
assert probe["train"] not in replay["stories"]
assert set(probe["subjects"]).isdisjoint(replay["per_subject"])
assert external["mode"] == "audio_only" and external["shape"] == [16,41394]
assert external["model_sha256"] == digest("local_model/model.pt")
assert probe["basis_sha256"] == digest(root/"probe.npz")
paths = [Path("external_smoke/prediction.npy")]
for name,rows in replay["stories"].items():
    path = root/(name+".npy")
    paths.append(path)
    x = np.load(path,mmap_mode="r")
    assert np.isfinite(x).all() and list(x.shape) == replay["shapes"][name]["pred"]
    assert set(rows)=={"UTS09","UTS10"}
    for sub,entry in rows.items():
        assert entry["sid0"] == probe["stories"][name][sub]["original"]
totals = {}
for method in ("original","source","moth","permuted"):
    vals = []
    for sub in ("UTS09","UTS10"):
        blocks = [v[sub][method] for v in probe["stories"].values()]
        assert all(len(b)==30 for b in blocks)
        score = float(np.mean([list(b.values())[:20] for b in blocks]))
        assert abs(score-probe["per_subject"][sub][method]["lang20"]) < 1e-9
        vals.append(score)
    totals[method] = float(np.mean(vals))
replay["hashes"] = {Path(k).name if Path(k).is_absolute() else k:v for k,v in replay["hashes"].items()}
save("moth_cpu.json",replay)
save("basis_probe.json",probe)
save("audio_only.json",external)
summary = dict(lang20=totals,archived=team["unseen"],difference=totals["original"]-team["unseen"],
               valid_TR=sum(v["pred"][0] for v in replay["shapes"].values()),
               prediction_hashes={str(p):digest(p) for p in paths})
save("summary.json",summary)
print(summary)
