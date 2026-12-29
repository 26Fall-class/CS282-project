"""Verify the P1 paired comparisons offline with Python 3.11."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/friends"
P1 = BASE / "retention"
ARMS = ["Friends_PT", "Naive_Joint8", "PT_Anchor_Joint8", "PT_UDS_RABBiT",
        "LTPE_Joint8", "LTPE_UDS_RABBiT"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b):
    if not isclose(a, b, abs_tol=1e-7):
        raise ValueError((a, b))


def main():
    split = read(ROOT / "configs/split.json")
    baseline = read(BASE / "pretrained/metrics.json")
    report = read(P1 / "metrics.json")
    assert set(report) == set(ARMS)
    assert len({v["sha256"] for v in report.values()}) == len(ARMS)
    print("variant             Lang20   delta    All30    delta    Moth09-10")
    for tag in ARMS:
        entry = report[tag]
        scores = read(P1 / f"{tag}_friends.json")
        assert scores["valid_TR"] == baseline["valid_TR"]
        assert set(scores["clips"]) == set(split["test"])
        if tag != ARMS[0]:
            train = read(P1 / f"{tag}_train.json")
            best = max(train["history"], key=lambda r: r["val_lang20"])
            assert train["best_epoch"] == best["epoch"]
            close(train["best_val_lang20"], best["val_lang20"])
        for clip, rows in scores["clips"].items():
            assert set(rows) == set(split["subjects"])
            for sub, methods in rows.items():
                rois = methods["shared"]
                ref = baseline["clips"][clip][sub]["shared"]
                assert len(rois) == 30 and list(rois) == list(ref)
                assert all(isfinite(r) and abs(r) <= 1.000001 for r in rois.values())
                if tag == ARMS[0]:
                    for name in rois:
                        close(rois[name], ref[name])
        values = []
        for metric, count in [("lang20", 20), ("all30", 30)]:
            paired = []
            for sub in split["subjects"]:
                value = mean(mean(list(rows[sub]["shared"].values())[:count])
                             for rows in scores["clips"].values())
                close(value, scores["per_subject"][sub][metric])
                paired.append(value - baseline["per_subject"][sub]["shared"][metric])
            close(mean(paired), entry["delta"][metric])
            close(scores["mean"][metric], entry["friends"][metric])
            close(mean(paired) + baseline["mean"]["shared"][metric], scores["mean"][metric])
            values.extend([scores["mean"][metric], mean(paired)])
        unseen = entry["moth"]["unseen_moth2"]
        assert set(unseen["per_subject_lang20"]) == {"UTS09", "UTS10"}
        close(mean(unseen["per_subject_lang20"].values()), unseen["lang20_r"])
        print(f"{tag:19}", " ".join(f"{v:+.6f}" for v in values + [unseen["lang20_r"]]))


if __name__ == "__main__":
    main()
