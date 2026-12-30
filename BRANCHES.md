# CS282 分支与实验导航

继续做复现和保留性实验，建议从 `feat/reproduction-retention` 开始。若要复查新增保留性实验之前的版本，使用 `feat/rabbit-reproduction` 对应的提交。

## 提交关系

下图列出四个历史分支头及其后的统计分支。箭头表示后者包含前者的全部历史。

```text
main                         002719c
  ↓
feat/ltpe-ml-adafs           12cdba1
  ↓ 4 个提交
feat/rabbit-reproduction     9a5b8f3
  ↓ 1 个提交
feat/reproduction-retention  939cb51
  ↓
feat/transfer-statistics
```

| 分支 | 适合查什么 | 入口 |
|---|---|---|
| `main` | 项目早期基线 | [基线快照](https://github.com/26Fall-class/CS282-project/tree/002719c) |
| `feat/ltpe-ml-adafs` | LTPE、ML-LTPE、AdaFS 等创新实验和原有汇总 | [创新实验说明](rabbit_innovations/README.md) |
| `feat/rabbit-reproduction` | 五人 Friends 复现、预训练对照、完整训练、群体评估和 Moth 对照 | [该提交的实验说明](https://github.com/26Fall-class/CS282-project/blob/9a5b8f3/reproduction/README.md) |
| `feat/reproduction-retention` | 在上一分支基础上，研究 Moth 微调后还能保留多少 Friends 预测能力 | [复现与保留性说明](reproduction/README.md) · [保留性结果](reproduction/results/friends/retention/metrics.json) |

## 两个复现分支的差异

提交 `939cb51` 增加 Moth 联合训练缓存、五个微调变体的 Friends 回测、运行和核查脚本及 12 个结果 JSON。五个变体为 Naive_Joint8、PT_Anchor_Joint8、PT_UDS_RABBiT、LTPE_Joint8、LTPE_UDS_RABBiT。Friends_PT 是共同对照。ML_LTPE_Joint8 不在这次五变体回测中。

比较 Friends 保留性时，请使用共享读出基线 Lang20 = 0.090327。复现表中的 0.093406 使用导出模型的第 0 个读出槽，0.211383 使用群体平均响应作为目标。三者衡量的条件不同。

在仓库根目录运行以下命令，可核对两个快照的关系和文件差异，无需切换分支。

```bash
git rev-list --left-right --count 9a5b8f3...939cb51
git diff --stat 9a5b8f3 939cb51
cd reproduction
python3 scripts/check_results.py
python3 scripts/check_retention.py
```

第一条命令应输出 `0 1`。仅查看复现成果无需反向合并两个分支。

## 后续统计实验

在 `feat/transfer-statistics` 查看 [统计报告、分数和复核命令](reproduction/transfer_statistics/README.md)。该分支继承 `feat/reproduction-retention`。复核使用轻量分数文件，原始扫描和模型权重保留在实验环境。
