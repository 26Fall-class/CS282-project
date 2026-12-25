import collections
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

subs = ["01", "02", "03", "05", "06"]


def inspect(path):
    s, a, b, c = re.search(
        r"sub-(\d+)_.*task-s(\d\d)e(\d\d)([abcd])_", Path(path).name
    ).groups()
    img = nib.load(path)
    assert img.shape[:3] == (97, 115, 97) and np.allclose(
        img.header.get_zooms(), [2, 2, 2, 1.49]
    ), path
    return f"s{a}_e{b}_{c}", s, img.shape[-1], path


by = collections.defaultdict(lambda: collections.defaultdict(list))
with ThreadPoolExecutor(4) as pool:
    for k, s, n, p in pool.map(inspect, Path("volumes.txt").read_text().splitlines()):
        by[k][s].append((n, p))
valid = {}
issues = {}
for k, block in by.items():
    if set(block) != set(subs):
        continue
    a, b, c = k.split("_")
    audio = (
        Path(os.environ["RABBIT_AUDIO_ROOT"])
        / ("s" + str(int(a[1:])))
        / f"friends_{a}{b}{c}.npy"
    )
    seconds = len(np.load(audio, mmap_mode="r")) / 16000
    common = set.intersection(*[{n for n, p in v} for v in block.values()])
    if not common:
        issues[k] = [seconds, {s: [n for n, p in v] for s, v in block.items()}]
        continue
    n = min(common, key=lambda t: (abs(t * 1.49 - seconds), t))
    valid[k] = dict(
        tr=n,
        seconds=seconds,
        paths={s: min(p for m, p in v if m == n) for s, v in block.items()},
    )
print("common", len(valid), "issues", len(issues), list(issues.items())[:4])
print(
    "audio excess",
    np.percentile(
        [v["seconds"] - 1.49 * v["tr"] for v in valid.values()], [0, 10, 50, 90, 100]
    ),
)
out = {
    "subjects": subs,
    "valid": valid,
    "inconsistent": issues,
    "duplicates": {
        k: {s: v for s, v in block.items() if len(v) > 1}
        for k, block in by.items()
        if any(len(v) > 1 for v in block.values())
    },
}
Path("inventory.json").write_text(json.dumps(out, indent=2))
