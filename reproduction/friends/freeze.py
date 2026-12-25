import hashlib
import json
import os
from pathlib import Path

import yaml

inv = json.loads(Path("inventory.json").read_text())
keys = sorted(
    inv["valid"],
    key=lambda k: hashlib.sha256(("Friends5-v1:" + k).encode()).hexdigest(),
)
assert len(keys) == 287
split = dict(
    subjects=inv["subjects"],
    strategy="Sort ascending by SHA256(Friends5-v1:<clip>), first four validation, next four test, remaining training. Custom, pretrained overlap unknown.",
    val=keys[:4],
    test=keys[4:8],
    train=keys[8:],
)
raw = json.dumps(split, indent=2)
dest = Path("split.json")
if dest.exists():
    assert dest.read_text() == raw
else:
    dest.write_text(raw)
print(split["val"], split["test"], keys[8:10], hashlib.sha256(raw.encode()).hexdigest())
cfg = yaml.safe_load((Path(os.environ["REPRO"]) / "configs/friends5.yaml").read_text())
cfg["data"].update(
    subjects=inv["subjects"],
    fmri_dir=os.environ["RABBIT_DATA_ROOT"],
    audio_dir=os.environ["RABBIT_AUDIO_ROOT"],
    train_clips=keys[8:],
    val_clips=keys[:4],
    test_clips=keys[4:8],
)
Path("friends5.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(inv["duplicates"])
