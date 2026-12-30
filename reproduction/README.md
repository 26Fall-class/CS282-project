# RABBiT 五人复现实验

[分支与实验导航](../BRANCHES.md) 说明两个复现分支的关系、各实验的结果位置和核查方法。另见 [ML-LTPE 五折与跨故事统计](transfer_statistics/README.md)。

先看 [Friends 测试结果](results/friends/full/metrics.json)、[逐轮损失](results/friends/full/training_history.csv) 和 [群体对照](results/friends/cohort/scores.csv)。在仓库的 `reproduction/` 下执行以下命令，无需模型、数据或 GPU 即可核对冻结划分、分数汇总和最佳轮次。

```bash
python3 scripts/check_results.py
```

## Friends 结果

以下均为本项目实测。P0 使用公开模型导出的第 0 个读出槽，在转换为 PyTorch 后与 ONNX 核对。P3 对每名已知被试使用对应读出。预训练模型可能见过自定义留出片段，且两个模型的读出设置不同，因此差值不能归因于重训本身，也不能用于声称超过论文结果。

| 实验 | 划分与读出 | Lang20 | All30 |
| --- | --- | ---: | ---: |
| [P0 预训练](results/friends/pretrained/metrics.json) | 测试，export_sid0 | 0.093406 | 0.090935 |
| P0 共享读出 | 测试，shared | 0.090327 | 0.088224 |
| [P2 流程检查](results/friends/partial/metrics.json) | 两个训练片段，训练一轮后测试 | 0.003127 | 0.003015 |
| [P3 完整训练](results/friends/full/metrics.json) | 测试，trained_sid | 0.128401 | 0.120828 |
| [P3 验证](results/friends/validation/scores.csv) | 验证，trained_sid | 0.119350 | 0.111160 |
| [P3 群体](results/friends/cohort/metrics.json) | 测试，p3_avg_dev_group | 0.211383 | 0.205375 |

逐片段计算各顶点时间序列的 Pearson r，常数列记零。先在 ROI 内平均，再对前 20 个或全部 30 个 ROI 等权平均，片段和被试也等权。群体行以群体平均响应为目标，须与个体结果分开解读。下方 P1 使用 P0 共享读出作为基线。

- 五名被试为 01、02、03、05、06。292 段音频中有 287 个片段满足五人配对条件，共 1,435 份扫描。每人测试集包含 1,783 个有效 TR。[质控汇总](results/friends/audit.json) 列出含常数列的扫描。
- [冻结清单](configs/split.json) 按 `SHA256(Friends5-v1:<clip>)` 升序取前 4 个作验证、接下来 4 个作测试，其余 279 个作训练。此划分由本项目定义。加载器支持 a、b、c、d 四种片段后缀。
- P3 从 wav2vec2 初始化，在训练集上拟合组均值和个体 PCA。第 3 轮后服务器中断，第 4 轮从权重和调度步数 10428 恢复，AdamW 动量重新初始化。第 13 轮验证损失最低，约 1.857435。随后连续 5 轮未改善，完成第 18 轮后早停。轮次从 0 开始。连续训练的结果可能与这次恢复运行有差异。

## P1 · Moth 联合微调后还能保留多少 Friends 性能？

在服务器上用同一份预训练模型重新训练五个变体，然后严格重新载入各自的最佳权重。[汇总与权重 SHA256](results/friends/retention/metrics.json) 和 [训练历史、逐片段 ROI 分数](results/friends/retention/) 可离线核查。Δ 为各模型减去 Friends_PT 的 Friends Lang20。

| 模型 | 最佳轮次 | Friends Lang20 | Δ | Friends All30 | Moth 留出两人 Lang20 |
|---|---:|---:|---:|---:|---:|
| Friends_PT | — | 0.090327 | 0 | 0.088224 | 0.049273 |
| Naive_Joint8 | 11 | −0.013256 | −0.103583 | −0.004935 | 0.074322 |
| PT_Anchor_Joint8 | 21 | 0.076140 | −0.014187 | 0.075653 | 0.072480 |
| PT_UDS_RABBiT | 20 | 0.076122 | −0.014204 | 0.075803 | 0.072622 |
| LTPE_Joint8 | 11 | −0.017042 | −0.107369 | −0.008396 | 0.074892 |
| LTPE_UDS_RABBiT | 18 | 0.045399 | −0.044928 | 0.047389 | 0.074125 |

五名 Friends 被试上，PT_Anchor 和 PT_UDS 都比朴素微调保留更多性能，但均低于预训练基线。PT_UDS 相对 PT_Anchor 的 Lang20 差值约 −0.000017。单次训练无法支持 UDS 带来额外保留收益的结论。PT_Anchor 同时改变位置编码和 L2-SP 正则，LTPE 两组的正则和域分支也不同。Exp1 和 Exp1B 分别最多训练 22 和 18 轮，不能将跨组差异单独归因于 LTPE。

- Moth 覆盖 84 个故事、10 人共 494 份扫描。每个故事按被试逐顶点标准化，非有限列置零。使用冻结骨干，前八人的 77 个训练故事按实际可用配对训练，另 3 个故事按这八人的验证 Lang20 选轮，4 个故事测试。UTS09、10 不参与训练。沿用 Exp1 的 Moth 读出，预训练取槽 0，微调取共享加平均个体偏差，有域分支时启用。LTPE 在 Moth 保留学到的偏移。
- Friends 使用冻结的四个测试片段，每人 1,783 TR。全部模型只用共享读出，关闭 Moth 域分支，LTPE 偏移归零。结果反映该读出下的保留性。预训练阶段可能见过这些片段。

按下方环境配置好五人 ROI、音频、转换后的 RABBIT_PT、FS6_DIR 和 MOTH_ROOT 后，在 reproduction 下运行。缓存和检查点分别位于 RUN_ROOT/joint_cache 和 RUN_ROOT/retention。输入变动或需要独立重训时使用新 RUN_ROOT。训练默认复用已存在的同名权重。

```bash
bash scripts/retention.sh baseline
bash scripts/retention.sh cache
bash scripts/retention.sh train
bash scripts/retention.sh evaluate
python3 scripts/check_retention.py
```

最后一条只核对仓库归档结果。训练与评估均在 RUN_ROOT/retention 下生成 metrics.json，单独指定 --arms 时汇总仅含本次所选模型和基线。

## 环境与输入

在 Linux 上使用 Bash 和 Python 3.11。服务器使用 PyTorch 2.15.0+cu132。先安装与 GPU 驱动匹配的 PyTorch，再参考 [依赖版本](requirements-replay.txt) 安装其余包。训练和 Moth 批次核对使用 CUDA。脚本离线加载模型，保留仓库中的 `rabbit-main` 和 `rabbit_innovations`。

从 [环境脚本](scripts/environment.sh) 查看默认路径。需要覆盖的变量请在加载脚本前导出，路径使用绝对路径。以下输入单独准备，不随结果提交。

| 变量 | 内容 |
| --- | --- |
| FMRIPREP | 含五个 sub-XX 的 Friends fMRIPrep 根目录，MNI152NLin2009cAsym 2 mm，97 × 115 × 97，TR 1.49 秒 |
| RABBIT_AUDIO_ROOT | 16 kHz 单声道 float32 音频，例如 `s1/friends_s01e01a.npy`，音频检查需要 mapping.tsv |
| FS6_DIR | fsaverage6 左右半球 white、pial 表面，Moth 另需 sphere，文件名如 `white_left.gii.gz` |
| W2V_DIR | 本地 facebook/wav2vec2-base-960h 模型和处理器，版本 `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` |
| RABBIT_ONNX | rabbit_fp32.onnx |
| MOTH_ROOT | Moth 的 stimuli 与 derivatives 目录的父目录，仅 Moth 需要 |

## 运行 Friends

选择空的 RUN_ROOT，避免覆盖已有结果。默认生成的 ROI 在 RUN_ROOT/roi，转换权重在 RUN_ROOT/local_model/model.pt，实验输出在 RUN_ROOT/friends5。可分别用 RABBIT_DATA_ROOT 和 RABBIT_PT 覆盖前两项。原始运行和检查点均保存在 Git 忽略的 output/ 下。

```bash
export PYTHON=python3
export RUN_ROOT="$PWD/output/replay"
source scripts/environment.sh
# 已准备好 npy 和 mapping.tsv 时跳过下面的提取命令
"$PYTHON" friends/prepare_friends_audio.py --source /path/to/movies/friends --out "$RABBIT_AUDIO_ROOT"
bash scripts/friends.sh audio
bash scripts/convert.sh
bash scripts/full_pipeline.sh
```

提取音频需要 FFmpeg。已有转换权重时跳过 convert.sh。完整流程依次扫描影像、核对冻结划分、投影、运行 P0 和 P2、检查训练路径、训练 P3、验证和评估群体。投影默认用两个工作线程，按内存调整 WORKERS。

仅核对 P0 时，在准备好环境、音频和模型后运行以下步骤。已有同一批 ROI 时可以跳过 project。

```bash
bash scripts/friends.sh prepare
bash scripts/friends.sh project all
bash scripts/friends.sh evaluate
```

### 复查已有训练

指定已有的 RUN_ROOT，保留原来的数据、配置、基底和 full/best.pt。连续训练使用 `FRIENDS_RUN=p3`，恢复训练使用 `FRIENDS_RUN=p3_resumed`。以下命令会写入该运行的 validation 和 cohort 子目录。

```bash
export FRIENDS_RUN=p3_resumed
bash scripts/friends.sh validate
bash scripts/friends.sh cohort
```

`bash scripts/resume.sh --check` 只检查模型能否严格加载。仅在需要恢复时使用 `bash scripts/resume.sh --run`。脚本优先读取 p3_resumed/full/latest.pt 中的训练状态，否则按本次中断场景从 p3/full/epoch_3.pt 热启动。SAFE 可指定包含 bases 和 full 的原始训练目录。该回退逻辑固定为第 3 轮，不能自动选择其他轮次。

## Moth 与空间基底

在上述环境中运行 `bash scripts/replay.sh`。需要转换生成的 local_model/bases、原始故事音频与预处理响应，并要求 cpu_replay 目录尚不存在。[四故事对照](results/moth/metrics.json) 中 UTS09 和 UTS10 的 sid0 平均 Lang20 为 0.049273，All30 为 0.036664。课程 Exp1 协议与论文附录 A.4 的训练条件不同。

[等秩基底对照](results/basis/metrics.json) 用 UTS01 至 UTS08 的 19 个训练故事拟合读出。导出共享基底经 QR 正交化后 Lang20 为 0.053726，Moth PCA 为 0.060113。共享基底可能经过更新，无法由此恢复训练前的 Friends PCA。单故事探查另存于 single_story_probe.json。

[旧版入口](LEGACY.md) 保留 run.py 的六人和缓存用法。五人实验使用本页脚本。安装依赖后可用 `python3 -m unittest discover -s . -p test_run.py -v` 运行合成测试。
