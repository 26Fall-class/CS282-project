# RABBiT 使用的数据清单

> 来源：论文 *RABBiT* (arXiv:2607.05171v2, NeurIPS 2026) 正文 §3.4 与附录 A.2 / A.3 / A.4 / E.1；代码仓库 `docs/training.md`。
> 整理日期：2026-12-03

## 总览

| 角色 | 数据集 | 使用的子集 | 被试 | 时长 / TR 数 | TR | 下载 |
|---|---|---|---|---|---|---|
| 训练 | CNeuroMod Friends | Friends 剧集（仅音频轨作为输入） | 6 | ~565,000 TR，~234 h（~39 h/人） | 1.49 s | https://www.cneuromod.ca （需申请数据访问） |
| 零样本测试 | Narratives (OpenNeuro `ds002345`) | 7 个故事 | 275 人次 | 6,396 TR，~159 min | 1.5 s | https://openneuro.org/datasets/ds002345 |
| 零样本测试 | Le Petit Prince (OpenNeuro `ds003643`) | 仅英文部分 | 49 | 9 个分段，~93 min | 2.0 s | https://openneuro.org/datasets/ds003643 |
| 少样本测试 | Narratives `21styear`（主）/ `slumlordreach`（补充） | 见下文 | 19 / 18 | 56.2 min / 30 min | 1.5 s | 同 Narratives |
| 尝试过但未采用 | Moth Radio Hour (LeBel et al. 2023) | 6 名被试 | 6 | ~113,000 TR | 2.0 s | https://openneuro.org/datasets/ds003020 |

零样本测试共 **324 个"被试–故事"实例** = 275（Narratives）+ 49（LPP）。论文称各故事被试池独立；与 Friends 训练被试无重叠。

---

## 1. 训练集：CNeuroMod Friends

- 被试：sub-01 … sub-06（全部 6 名）
- 规模：~565,000 TR ≈ 234 小时，≈ 39 小时/人
- TR = 1.49 s；只用音频轨（16 kHz 单声道）
- fMRI：发布版为 MNI 体素空间 2 mm，已按 run 逐体素 z-score；作者投影到 **fsaverage6**，只保留 30 个 ROI（15 个双侧 HCP-MMP1 分组）内的 **41,394 个顶点**
- 划分：每个被试固定留出 **4 个片段做验证、4 个片段做测试**，其余训练；所有超参数（Transformer 宽/深、LoRA rank、SID anchor）只在 Friends 验证集上选
- 论文引用：CNeuroMod / Algonauts 2025 challenge (Gifford et al., arXiv:2501.00504)；St-Laurent et al. 2026

代码期望的目录结构（`docs/training.md`）：

```
$RABBIT_DATA_ROOT/sub-{01..06}/sXX_eYY_{a,b}.npz   # 每片段 30 个 ROI 的 fMRI，(n_TRs, V_roi) float32
$RABBIT_AUDIO_ROOT/s{1..6}/friends_sXXeXX{a,b}.npy  # 16 kHz 波形
$RABBIT_BASES_DIR/average/pca_bases.npz
$RABBIT_BASES_DIR/sub-{01..06}/pca_bases.npz
```

> ⚠️ 论文未写明用了哪几季。代码目录只有 `s1`–`s6`，推测为第 1–6 季（第 7 季在 Algonauts 2025 中作为保留测试集）。每人 ~39 h 也少于 Friends 发布的总时长，说明并非全量。

---

## 2. 零样本测试：Narratives（`ds002345`）

只用 7 个故事（4 个长故事 + 3 个短但被试多的故事），TR = 1.5 s：

| 故事 | TR 数 | 时长 (min) | 被试数 | 校准音频起点 (s) |
|---|---|---|---|---|
| 21styear | 2249 | 56.2 | 20 | 0.0 |
| slumlordreach | 1210 | 30.0 | 18 | 3.0 |
| tunnel | 1037 | 25.5 | 23 | 0.0 |
| sherlock | 725 | 18.0 | 36 | 3.0 |
| pieman | 300 | 7.5 | 82 | 0.0 |
| notthefall | 400 | 9.7 | 56 | 1.5 |
| prettymouth | 475 | 11.9 | 40 | 1.5 |
| **合计** | **6396** | **~159** | **275** | — |

- 被试数是"人次"，各故事独立计数。
- 与 TRIBEv2 的对比图使用 7 个 Narratives 故事 + 8 个 LPP 分段（LPP 第 2 段在该图中缺失）。

---

## 3. 零样本测试：Le Petit Prince（`ds003643`）

- 只用 **英文有声书部分**（不用中文、法文队列）
- **49 名英语母语被试**，每人听完全部 **9 个扫描分段**，共 ~93 分钟
- TR = 2.0 s；3T GE Discovery MR750（与 Friends、Narratives 扫描仪不同，作为分布外测试）
- 使用已预处理的 run（已去掉开头静音），音频起点设为 0
- 9 段中有 3 段噪声较大，仍按 0-TR 对齐评估

---

## 4. 少样本测试（Narratives 子集）

| 设置 | 故事 | 被试 | 测试段 | 校准时长 |
|---|---|---|---|---|
| 主实验 | 21styear（56 min/人） | 20 人，排除 **sub-244**（质量原因）→ **19 人** | 固定为最后 400 TR（~10 min） | 前缀连续片段：200 / 400 / 800 / 1200 / 1600 TR（≈ 5 / 10 / 20 / 30 / 40 min） |
| 补充验证 | slumlordreach（~30 min） | 18 人 | — | — |

- 只更新每个 ROI 的偏差系数映射 ρᵢ，约 **115K 参数/被试**；其余全部冻结。

---

## 5. 尝试过但未采用：Moth Radio Hour

- LeBel et al. 2023（Scientific Data），选 6 名被试，~113,000 TR，TR = 2.0 s
- 与 Friends 按 1:2 的 batch 比例混合训练 → 零样本性能反而下降，最终模型未使用（附录 A.4）

---

## 6. 复现最少需要下载的内容

1. **CNeuroMod Friends**：6 名被试的 fMRI + 剧集音频（第 1–6 季，推测）
2. **Narratives `ds002345`**：只需上表 7 个故事对应的被试和刺激音频（不必下载全部 ~130+ GB）
3. **Le Petit Prince `ds003643`**：只需英文被试 (49 人) 与英文音频

预处理（作者未提供处理好的文件）：投影到 fsaverage6 → 提取 30 个 ROI → 每个 ROI z-score → 存成 `.npz`；音频重采样到 16 kHz。

> ⚠️ 数据集总体规模（Narratives 345 人 / ~130–140 GB、LPP 112 人 / ~144 GB）来自网页搜索摘要，未在 OpenNeuro 页面核实。
