# ML-LTPE 迁移统计

[五折与 Bootstrap 报告](Moth_statistics.md) · [跨故事报告](Transfer_statistics.md) · [分支导航](../../BRANCHES.md)

| 测试 | Friends_PT | LTPE_Joint8 | ML_LTPE_Joint8 |
|---|---:|---:|---:|
| Moth，10 名留出被试的平均个体 r | 0.05444 | 0.07734 | 0.08941 |
| Narratives，7 个故事的平均群体 r | 0.11182 | 0.13893 | 0.14557 |
| Le Petit Prince，9 个章节的平均群体 r | 0.19582 | 0.21876 | 0.23499 |

三个测试中 ML-LTPE 均值最高。Moth 的五折推断对检验方法敏感。两个外部数据集上，ML-LTPE 相比 LTPE 的平均增益未通过校正后的显著性检验。群体和个体指标分开解读。

## 离线复核

在仓库根目录使用 Python 3.11 和 SciPy 运行以下命令。

```bash
python reproduction/transfer_statistics/rebuild.py
```

脚本由逐被试、逐故事和逐章节分数重建两篇报告及 [五折统计](cv_checked.json)、[迁移统计](transfer_results.json)。它核对服务器汇总、留出被试覆盖、样本是否重复，以及 Bootstrap 点估计与第 5 折分数是否一致。复算不需要 GPU 或原始扫描。

- [Moth 分数](moth_scores.json) 包含五折的被试、模型顺序和四个故事的时间范围。[服务器汇总](server_checks.json) 用于交叉核对。
- [迁移分数](transfer_scores.json) 包含 Narratives 的固定偏移结果与《小王子》的三个偏移结果。另附 [35 人选样清单](pilot_narratives.json) 和 [模板配准与投影质控](projection_qc.json)。
- [原有配对检验](../../rabbit_innovations/results_json/moth_lang20_paired.json) 使用早期保存的实验分数。它与本次重新训练后的五折结果来源不同。

## 在有逐时间点数据时重跑 Bootstrap

仓库提供 [已保存的区间](bootstrap.json)。重新计算需 NumPy、PyTorch 和服务器保留的第 5 折数组。以下命令只打印结果。默认使用可用的 CUDA。

```bash
python reproduction/transfer_statistics/bootstrap_fold5.py ~/CS282/stats_moth_v1/fold5/paired.npz
```

输入数组 pred 的模型顺序为 Friends_PT、LTPE_Joint8、ML_LTPE_Joint8，truth 的被试顺序为 UTS09、UTS10。后两维均为 1,192 个 TR 和 41,394 个顶点。各故事内同步重采样，固定两名被试。仓库没有附带扫描、模型权重、私有连接配置或下载缓存。
