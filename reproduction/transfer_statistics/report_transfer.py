import itertools
import json
from pathlib import Path
from statistics import mean

from scipy.stats import wilcoxon

root = Path(__file__).resolve().parent


def load(name):
    return json.loads((root / name).read_text(encoding="utf8"))


tags = ["Friends_PT", "LTPE_Joint8", "ML_LTPE_Joint8"]


def summarize(rows):
    tests = []
    for tag in tags[:2]:
        d = [s[tags[2]] - s[tag] for s in rows.values()]
        assert len(set(map(abs, d))) == len(d) and 0 not in d
        p = float(wilcoxon(d, alternative="two-sided", method="exact").pvalue)
        ranks = [sorted(map(abs, d)).index(abs(v)) + 1 for v in d]
        obs = abs(sum(r if v > 0 else -r for r, v in zip(ranks, d)))
        p2 = sum(
            abs(sum(s * r for s, r in zip(sign, ranks))) >= obs
            for sign in itertools.product([-1, 1], repeat=len(d))
        ) / (2 ** len(d))
        assert abs(p - p2) < 1e-10
        leave = [mean(d[:i] + d[i + 1 :]) for i in range(len(d))]
        tests.append(
            {
                "baseline": tag,
                "delta": mean(d),
                "wins": sum(x > 0 for x in d),
                "p": p,
                "leave_one_out": [min(leave), max(leave)],
            }
        )
    prev = 0
    for j, t in enumerate(sorted(tests, key=lambda x: x["p"])):
        prev = max(prev, min(1, t["p"] * (2 - j)))
        t["holm"] = prev
    return {
        "means": {t: mean(s[t] for s in rows.values()) for t in tags},
        "tests": tests,
    }


lpp = load("transfer_scores.json")["lpp"]
narr = load("transfer_scores.json")["narratives"]
plan = load("pilot_narratives.json")["tasks"]
assert set(narr) == set(plan) and len(narr) == 7
assert all(len(v) == 5 for v in plan.values())
assert len({s for v in plan.values() for s in v}) == 35
assert len(lpp) == 9
checks = {}
out = [
    "# 跨故事群体脑响应预测",
    "",
    "三个模型共用原项目 Lang20 范围。每个故事或章节先对每位被试的顶点时间序列做标准化，再对人取平均。按项目评估代码在四个连续时间段内分别对预测和实测信号做逐顶点标准化，拼接后计算逐顶点 Pearson 相关，再汇总为 20 个 ROI 的等权平均。模型均固定使用 Moth 第 5 折对应权重，迁移时 LTPE 偏移归零，不按测试效果选择时间偏移。",
    "",
    "在每个数据集内，以故事或章节为配对单位做双侧精确 Wilcoxon 符号秩检验，对两个对照做 Holm 校正。使用 SciPy 和穷举符号组合交叉验证。两个队列的样本量、时间对齐和空间处理不同，不合并，也不与论文图 3(c) 直接排名。",
    "",
]


def section(title, rows, method):
    result = summarize(rows)
    checks[title] = dict(rows=rows, **result)
    out.extend(
        [
            "## " + title,
            "",
            method,
            "",
            "| 测试单元 | Friends_PT | LTPE_Joint8 | ML_LTPE_Joint8 |",
            "|---|---:|---:|---:|",
        ]
    )
    for i, r in [*rows.items(), ("平均", result["means"])]:
        out.append("| " + i + " | " + " | ".join(f"{r[t]:.5f}" for t in tags) + " |")
    out.append("")
    for t in result["tests"]:
        lo, hi = t["leave_one_out"]
        out.append(
            f"- 相比 {t['baseline']}，平均 Δr = {t['delta']:+.5f}，{t['wins']}/{len(rows)} 个单元提高，双侧 p = {t['p']:.5f}，Holm 校正后 p = {t['holm']:.5f}。每次去掉一个单元后平均 Δr 的范围为 [{lo:+.5f}, {hi:+.5f}]。"
        )
    out.append("")
    print(title, result)


if len(lpp) == 9:
    rows = {str(i): {t: lpp[str(i)][t]["0"] for t in tags} for i in range(1, 10)}
    section(
        "Le Petit Prince 英文版",
        rows,
        "固定 49 名听者，共 9 段，TR 为 2 秒。用整段连续信号生成 10 秒语音窗口，首尾裁剪 10 和 9 TR。按论文表 3 使用 0 TR 偏移。各章节共享同一批听者且故事连续，章节之间可能相关，p 值只作探索性参考，不能用于独立被试或新书的推断。",
    )
    out += [
        "### 偏移敏感性",
        "",
        "| TR | Friends_PT | LTPE_Joint8 | ML_LTPE_Joint8 |",
        "|---|---:|---:|---:|",
    ]
    for k in ["-1", "0", "1"]:
        out.append(
            "| "
            + k
            + " | "
            + " | ".join(f"{mean(r[t][k] for r in lpp.values()):.5f}" for t in tags)
            + " |"
        )
    checks["lpp_shifts"] = lpp
    qc = load("projection_qc.json")["registration"]
    cs = load("projection_qc.json")["sections"]
    assert len(cs) == 9 and all(i["subjects"] == 49 for i in cs)
    out += [
        "",
        "### 空间处理",
        "",
        "使用 [McGill N27](https://www.bic.mni.mcgill.ca/ServicesAtlases/Colin27)、[TemplateFlow MNI152NLin6Asym](https://www.templateflow.org/) 和 [neuromaps 注册融合坐标](https://netneurolab.github.io/neuromaps/)。用 SimpleITK 对模板做多尺度非线性配准，将 fsaverage6 的 41,394 个目标顶点映射到 N27，以三线性插值提取每位听者的时间序列。这是独立实现，模板间变换会带来误差。",
        "",
        f"模板掩膜 Dice 从 {qc['before']['dice']:.3f} 提高到 {qc['after']['dice']:.3f}，最小雅可比行列式 {qc['jacobian_range'][0]:.3f}。所有顶点均在扫描范围内。各段被试有效顶点比例中位数为 {min(c['coverage_median'] for c in cs):.1%} 至 {max(c['coverage_median'] for c in cs):.1%}。",
        "",
    ]
if len(narr) == 7:
    section(
        "Narratives 试跑",
        narr,
        "7 个故事各选 5 名不重复被试，共 35 人。使用 [Narratives](https://github.com/snastase/narratives) 的 AFNI 未平滑 fsaverage6 清理数据。沿用项目的 1.49 秒时间网格和统一 2 TR 预测偏移。音频起点按论文表 2 设置，预测偏移与论文表 3 的逐故事设置有差异。试跑样本不同于论文的全样本。21styear 采用项目原有五人；其余各故事按作者排除记录过滤后，用固定随机种子 282 不放回选样。每个故事内先核对各人事件起点一致，再取共同扫描长度。slumlordreach 截至 1,208 TR，sherlock 截至 726 TR。每个故事均剔除重采样后开头 10 和末尾 9 TR。",
    )
else:
    out += [
        "## Narratives 试跑",
        "",
        f"目前收到 {len(narr)}/7 个故事的分数。等七个故事全部完成后再做配对检验。",
    ]
if len(narr) == 7 and len(lpp) == 9:
    server = load("server_checks.json")["narratives"]
    for r in checks["Narratives 试跑"]["tests"]:
        s = server[r["baseline"]]
        assert (
            abs(r["delta"] - s["mean_delta"]) < 1e-10
            and r["p"] == s["p"]
            and r["holm"] == s["holm"]
        )
    out[2:2] = [
        "**结论**　两个数据集上，ML-LTPE 相对 Friends 的提升均通过了探索性配对检验。相对 LTPE，平均分均提高，但未达到 0.05 显著性水平。与 Friends 的差异还包含 Moth 微调等因素，不能单独归因于多层融合。",
        "",
    ]
    out += [
        "",
        "## 四项比较一起校正",
        "",
        "将两个队列的四个主比较合并成一个检验族，做 Holm 校正。这里仅校正 p 值，不合并两个队列的相关系数。",
        "",
        "| 队列 | 对照 | 原始 p | 四项 Holm p |",
        "|---|---|---:|---:|",
    ]
    tests = [
        (k, r)
        for k in ["Narratives 试跑", "Le Petit Prince 英文版"]
        for r in checks[k]["tests"]
    ]
    prev = 0
    for j, (k, r) in enumerate(sorted(tests, key=lambda t: t[1]["p"])):
        prev = min(1, max(prev, (4 - j) * r["p"]))
        r["holm_four"] = prev
        out.append(f"| {k} | {r['baseline']} | {r['p']:.6f} | {prev:.6f} |")
    out += [
        "",
        "以上分析以固定训练权重和固定测试样本为条件。校正不能消除相邻章节依赖，也不能替代不同随机种子或全样本重复实验。",
    ]
(root / "transfer_results.json").write_text(
    json.dumps(checks, indent=2, ensure_ascii=False)
)
(root / "Transfer_statistics.md").write_text("\n".join(out) + "\n", encoding="utf8")
