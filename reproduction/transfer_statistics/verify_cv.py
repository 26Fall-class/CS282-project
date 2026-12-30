import json
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

root = Path(__file__).resolve().parent


def load(name):
    return json.loads((root / name).read_text(encoding="utf8"))


server = load("server_checks.json")["cv"]
local = load("cv_checked.json")
rows = load("moth_scores.json")
assert len(set(s for row in rows for s in row["subjects"])) == 10
assert all(row["spans"] == rows[0]["spans"] for row in rows)
notes = [
    "",
    "### 分折敏感性分析",
    "",
    "精确符号翻转按整折同时改变两名被试的差值符号，穷举 32 种组合。五折双侧检验的最小 p 值为 0.0625。由于训练集重叠，各折独立翻转的假设也未必成立，仅作敏感性参考。",
    "",
]
for i, tag in enumerate(rows[0]["tags"][:2]):
    d = [mean(row["r"][2]) - mean(row["r"][i]) for row in rows]
    a = next(x for x in local if x["baseline"] == tag)
    p = 2 * t.sf(abs(mean(d)) / (stdev(d) * math.sqrt(0.45)), df=4)
    assert (
        abs(p - a["p"]) < 1e-10 and abs(p - server[tag]["corrected_t_approx_p"]) < 1e-10
    )
    assert abs(mean(d) - server[tag]["delta"]) < 1e-10
    exact = (
        sum(
            abs(sum(s * v for s, v in zip(signs, d))) >= abs(sum(d)) - 1e-12
            for signs in product([-1, 1], repeat=5)
        )
        / 32
    )
    notes.append(
        f"- 对照 {tag}，{server[tag]['subjects_improved']}/10 人提高，{sum(v > 0 for v in d)}/5 折均值提高。双侧符号翻转 p = {exact:.5f}。各折 Δr 按折号依次为 "
        + "、".join(f"{v:+.5f}" for v in d)
        + "。"
    )
notes += [
    "",
    "以上结果用服务器回传的逐被试分数复算，校正 t 检验的双侧 p 值已与 SciPy 和服务器输出交叉核对。固定四个测试故事和一次训练划分，不能据此推断跨故事效果。",
]
print(*notes, sep="\n")
path = root / "Moth_statistics.md"
body = path.read_text(encoding="utf8").split("### 分折敏感性分析")[0].rstrip()
path.write_text(body + "\n" + "\n".join(notes) + "\n", encoding="utf8")
