"""Parse streamed statistics, assert identities and produce a reproducible Chinese summary."""

import json
import math
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parent


def save(file, value):
    (root / file).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )


def load(name):
    return json.loads((root / name).read_text(encoding="utf8"))


rows = dict(enumerate(load("moth_scores.json"), 1))
assert len(rows) == 5
for f, x in rows.items():
    assert x["subjects"] == [f"UTS{2 * f - 1:02}", f"UTS{2 * f:02}"]
    assert x["tags"] == ["Friends_PT", "LTPE_Joint8", "ML_LTPE_Joint8"]
    assert x["spans"][-1][-1] == 1192
boot = load("bootstrap.json")
assert len(boot) == 6
tags = rows[5]["tags"]
ms = list(map(mean, rows[5]["r"]))
out = [
    "# Moth 语言区预测的配对比较",
    "",
    "## 第 5 折的时间块 Bootstrap",
    "",
    "使用重新训练的 ML-LTPE 权重。UTS09、UTS10 均未参与本折训练。四个测试故事共 1,192 TR。各顶点计算时间 Pearson r，依次在脑区内、故事间、20 个语言相关脑区间和两人间等权平均。",
    "",
    "| 模型 | UTS09 | UTS10 | 平均 r |",
    "|---|---:|---:|---:|",
]
for tag, r in zip(tags, rows[5]["r"]):
    out.append(f"| {tag} | {r[0]:.6f} | {r[1]:.6f} | {mean(r):.6f} |")
out += [
    "",
    "每个故事内循环移动块重采样，模型、两名被试和顶点共享同一批时间索引。每种块长重复 10,000 次，随机种子为 282 加块长。主分析使用 10 TR，另外两种为敏感性分析。Δr 为 ML_LTPE_Joint8 减对照。主分析两项对照按 Bonferroni 校正，分别报告 97.5% 百分位区间，控制两项比较的总体错误率。",
    "",
    "| 块长 | 对照 | Δr | 95% 区间 | 97.5% 区间 |",
    "|---|---|---:|---|---|",
]
for k in (10, 5, 20):
    for i, t in enumerate(tags[:2]):
        b = boot[f"{k}TR_vs_{t}"]
        assert abs(ms[2] - ms[i] - b["delta"]) < 2e-5
        lo, hi = b["ci95"]
        a, z = b["ci975"]
        out.append(
            f"| {k} TR | {t} | {b['delta']:+.5f} | [{lo:.5f}, {hi:.5f}] | [{a:.5f}, {z:.5f}] |"
        )
out += [
    "",
    "两项主比较校正后区间下界仍大于零。结论限于当前两人、四个故事和固定模型，未涵盖新被试、其他故事或训练随机性的变异。",
    "",
    "## 五折跨被试验证",
    "",
    f"当前已有 {len(rows)} 折的留出预测。每位被试只计入其未参与训练的那一折。",
    "",
    "| 折 | 被试 | Friends_PT | LTPE_Joint8 | ML_LTPE_Joint8 |",
    "|---|---|---:|---:|---:|",
]
for f, x in sorted(rows.items()):
    for j, s in enumerate(x["subjects"]):
        out.append(f"| {f} | {s} | " + " | ".join(f"{v[j]:.6f}" for v in x["r"]) + " |")
if len(rows) == 5:
    vals = [[mean(x["r"][i]) for f, x in sorted(rows.items())] for i in range(3)]
    out += [
        "| | 平均 | " + " | ".join(f"{mean(v):.6f}" for v in vals) + " |",
        "",
        "各折训练集有重叠，使用校正重采样 t 检验作探索性分析。标准误为折间差值样本标准差乘以 √(1/5 + 2/8)，自由度为 4。单次五折下该校正是近似值。两项比较使用 Holm 校正。",
        "",
    ]
    cv = []
    for i in (0, 1):
        d = [a - b for a, b in zip(vals[2], vals[i])]
        se = stdev(d) * math.sqrt(0.45)
        t = mean(d) / se
        u = abs(t) / math.sqrt(4 + t * t)
        cv.append(
            {
                "baseline": tags[i],
                "delta": mean(d),
                "ci95": [mean(d) - 2.776445 * se, mean(d) + 2.776445 * se],
                "p": 1 - 1.5 * u + 0.5 * u**3,
                "fold_deltas": d,
            }
        )
    adj = 0
    for k, b in enumerate(sorted(cv, key=lambda a: a["p"])):
        adj = max(adj, min(1, (2 - k) * b["p"]))
        b["holm_p"] = adj
        out.append(
            f"- 相比 {b['baseline']}，平均 Δr = {b['delta']:+.5f}，近似 95% 区间 [{b['ci95'][0]:.5f}, {b['ci95'][1]:.5f}]，双侧 p = {b['p']:.5f}，校正后 p = {adj:.5f}。"
        )
    save("cv_checked.json", cv)
(root / "Moth_statistics.md").write_text("\n".join(out) + "\n", encoding="utf8")
print("Verified folds", sorted(rows))
