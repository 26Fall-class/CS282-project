"""Verify the published tables offline using Python's standard library."""

import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]
base = root / "results/friends"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(name):
    with (base / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    if not isclose(float(x), float(y), abs_tol=1e-7):
        raise ValueError((x, y))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    path = root / "configs/split.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == path.with_suffix(".sha256").read_text().split()[0]
    )
    split = read(path)
    subs = split["subjects"]
    assert subs == ["01", "02", "03", "05", "06"]
    assert [len(split[k]) for k in ("train", "val", "test")] == [279, 4, 4]
    assert len(set(split["train"] + split["val"] + split["test"])) == 287
    audit = read(base / "audit.json")
    assert audit["completed_scans"] == audit["planned_scans"] == 1435
    assert audit["test_TR_per_subject"] == 1783
    for label, key in [("pretrained", "p0"), ("partial", "p2"), ("full", "p3_resumed")]:
        m = read(base / label / "metrics.json")
        assert set(m["clips"]) == set(split["test"])
        assert m["mean"] == audit[key]
        if key != "p0":
            assert m["train"] == (split["train"][:2] if key == "p2" else split["train"])
            assert m["val"] == split["val"]
        for method in m["per_subject"]["01"]:
            for metric, size in [("lang20", 20), ("all30", 30)]:
                scores = []
                for sub in subs:
                    blocks = [
                        list(v[sub][method].values()) for v in m["clips"].values()
                    ]
                    assert all(
                        len(b) == 30 and all(-1 <= x <= 1 for x in b) for b in blocks
                    )
                    scores.append(mean(mean(b[:size]) for b in blocks))
                    close(scores[-1], m["per_subject"][sub][method][metric])
                close(
                    mean(scores),
                    (m["mean"][method] if key == "p0" else m["mean"])[metric],
                )
    hist = table("full/training_history.csv")
    assert [int(r["epoch"]) for r in hist] == list(range(19))
    assert all(int(r["n_samples"]) == 632595 for r in hist)
    best = min(hist, key=lambda r: float(r["eval_loss"]))
    val = read(base / "validation/metrics.json")
    cohort = read(base / "cohort/metrics.json")
    assert (
        int(best["epoch"]) == m["best_epoch"] == val["epoch"] == cohort["epoch"] == 13
    )
    assert val["sha256"] == cohort["sha256"]
    for x in (best["eval_loss"], val["stored_loss"], val["recomputed_loss"]):
        close(x, m["eval_loss"])
    vr = table("validation/scores.csv")
    cr = table("cohort/scores.csv")
    assert len(vr) == 20 and len(cr) == 80
    assert {(r["clip"], r["subject"]) for r in vr} == {
        (k, "sub-" + s) for k in split["val"] for s in subs
    }
    for metric in ["lang20", "all30"]:
        close(mean(float(r[metric]) for r in vr), val["mean"][metric])
        close(cohort["mean"]["test"]["p3_matched_sid"][metric], m["mean"][metric])
        for group, methods in cohort["mean"].items():
            for method, values in methods.items():
                rows = [r for r in cr if r["split"] == group and r["method"] == method]
                assert sorted(r["clip"] for r in rows) == sorted(split[group])
                close(mean(float(r[metric]) for r in rows), values[metric])
    for name in ["moth", "basis"]:
        report = read(base.parent / name / "metrics.json")
        assert len(report["stories"]) == 4
        for metric in ["lang20", "all30"]:
            close(
                mean(
                    report["per_subject"][s]["sid0"][metric] for s in ["UTS09", "UTS10"]
                ),
                report["unseen_mean"].get("sid0", report["unseen_mean"])[metric],
            )
    print(
        "OK: split, 1435 scans, Friends P0/P2/P3, 19 epochs, validation, cohort, Moth and basis."
    )


if __name__ == "__main__":
    main()
