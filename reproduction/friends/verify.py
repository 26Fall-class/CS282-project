import csv
import json
import os
import re
from pathlib import Path

import numpy as np
from rabbit.data.friends import build_clip_audio_path, load_audio

out = Path("audio")
out.mkdir(exist_ok=True)
root = Path(os.environ["RABBIT_AUDIO_ROOT"])
data = Path(os.environ["FMRIPREP"])
rows = list(csv.DictReader((root / "mapping.tsv").open(), delimiter="\t"))
assert len(rows) == 292 and len(set(r["audio"] for r in rows)) == 292
sets = {}
for sub in sorted(data.glob("sub-??")):
    if sub.is_dir():
        sets[sub.name] = {
            re.search("task-([^_]+)", p.name)[1]
            for p in sub.rglob("*.dtseries.nii")
            if p.stat().st_size > 1048576
        }
clips = set()
for i, r in enumerate(rows):
    clip = Path(r["roi_name"]).stem
    path = build_clip_audio_path(root, clip)
    assert path == root / r["audio"] and path.is_file()
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    assert (
        raw.dtype == np.float32
        and raw.ndim == 1
        and np.isfinite(raw).all()
        and raw.std() > 0
    ), path
    x = load_audio(path).numpy()
    assert np.array_equal(x, raw)
    task = clip.replace("_", "")
    clips.add(task)
    r.update(
        samples=len(x),
        seconds=len(x) / 16000,
        **{k: int(task in v) for k, v in sets.items()},
    )
    if i % 50 == 0:
        print(i, path.name)
with (out / "pairing.tsv").open("w") as f:
    w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(rows)
summary = dict(
    clips=len(clips),
    cd=sum(t[-1] in "cd" for t in clips),
    seconds=sum(r["seconds"] for r in rows),
    matched={s: len(v & clips) for s, v in sets.items()},
    missing_audio={s: sorted(v - clips) for s, v in sets.items()},
    common_available=len(set.intersection(clips, *[v for v in sets.values() if v])),
    common_all_six=len(set.intersection(clips, *sets.values())),
    criterion="unique task names in CIFTI files > 1 MiB, not fs6 validation",
)
print(summary)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
