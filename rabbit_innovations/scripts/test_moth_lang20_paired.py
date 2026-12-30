"""Exploratory paired tests on saved Moth Lang20 scores. Python 3, stdlib only."""
import json
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results_json"


def signed_rank(d):
    """Exact two-sided Wilcoxon via all signs, average ranks for ties, omit zeros."""
    d = [x for x in d if x != 0]
    a = sorted(map(abs, d))
    ranks = [a.index(abs(x)) + (a.count(abs(x)) + 1) / 2 for x in d]
    pos = sum(r for r, x in zip(ranks, d) if x > 0)
    obs = abs(2 * pos - sum(ranks))
    hits = sum(abs(sum(s*r for s, r in zip(signs, ranks))) >= obs
               for signs in product((-1, 1), repeat=len(d)))
    return min(pos, sum(ranks)-pos), hits / 2**len(d)


def main():
    models = {}
    for rel in ("exp1_pt_uds/metrics_all.json", "exp3_ml_ltpe/metrics.json"):
        models.update(json.loads((ROOT / rel).read_text(encoding="utf-8")))
    rows = []
    for split, ids in (("unseen_moth2", range(9, 11)), ("seen_train8", range(1, 9))):
        def scores(model):
            block = models[model]["moth"][split]
            values = block["per_subject_lang20"]
            assert set(values) == {f"UTS{i:02}" for i in ids}
            assert abs(mean(values.values()) - block["lang20_r"]) < 1e-8
            return values
        ml = scores("ML_LTPE_Joint8")
        for name in ("Friends_PT", "LTPE_Joint8"):
            base = scores(name)
            changes = {s: ml[s]-base[s] for s in sorted(ml)}
            d = list(changes.values())
            w, p = signed_rank(d)
            rows.append(dict(split=split, baseline=name, ml_r=mean(ml.values()),
                             baseline_r=mean(base.values()), delta_r=mean(d),
                             improved=sum(x>0 for x in d), n=len(d), W=w, p=p,
                             paired_deltas=changes))
    # Treat both splits and both contrasts as one exploratory family.
    adj = 0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        adj = max(adj, min(1, (len(rows)-i)*row["p"]))
        row["holm_p"] = adj
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    assert signed_rank([1, 2]) == (0, .5)
    assert signed_rank([-1, 1, 0]) == (1.5, 1)
    main()
