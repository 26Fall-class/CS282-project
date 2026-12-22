# 六项复现实验核查

结果汇总见 summary.json。四个单元测试日志见 tests.log。没有实测的项目仅保存 status.json。

P0 Moth 课程对照见 moth/metrics.json。使用 Friends ONNX 转换模型 sid0，在 UTS09、UTS10 的 4 个故事上计算顶点时间相关，按 ROI、故事、被试等权平均。两端各裁 5 TR。前 20 个语言 ROI 的 r 为 0.049273，全部 30 个 ROI 为 0.036664。课程归档 lang20 为 0.049178。论文 A.4 的六人 Moth 加六人 Friends 混合训练未完成，两者不能直接比较。

P1 基底对照见 basis/metrics.json。UTS01–08 的 19 个训练故事共 6788 TR。排除 3 个验证和 4 个测试故事。逐故事标准化，非有限列置零并记录在 zeroed_columns。冻结特征，两个读出均为秩 15、岭惩罚 100。UTS09–10 的 lang20 分别为导出共享基底 0.053726 和 Moth PCA 0.060113，差值 +0.006388。共享基底由训练后权重前 15 行正交化得到，不能替代作者初始 Friends PCA。仅比较同一读出设置，未检验显著性。

## Friends

缺少六人配对的 fsaverage6 ROI、音频及冻结划分。sub-04 无大于 1 MiB 的 CIFTI，未找到完整 MNI 预处理 BOLD。 在 friends 下找到 0 个 npy、npz、wav 或 flac 文件。各被试大于 1 MiB 的 CIFTI 数为 {'sub-01': 292, 'sub-02': 293, 'sub-03': 291, 'sub-04': 0, 'sub-05': 289, 'sub-06': 293}。CIFTI 文件大小仅作盘点，不能证明内容可用。P1 另缺创新模型权重。P0 推理、P1 遗忘评估、P2 部分训练和 P3 全量训练均未运行。

## 复算

在本目录使用 ~/envs/CS282rabbit/bin/python。replay.sh 的前四行设置路径和线程，模型转换与留出预测见 moth_cpu.py，原始预测保存在 cpu_replay。该脚本保留历史目录名，实际使用 CUDA 推理。basis_probe.py 是额外的单故事投影诊断，与 raw_basis.py 的 19 故事岭回归独立。请在新的输出副本中运行 bash replay.sh，随后使用同样的环境运行 python raw_basis.py 和 python report.py。依赖版本见 requirements-extra.txt。


## 数值复核

两条路径的 sid0 采用不同批大小（8、16）。跨批大小的 240 项 ROI 分数有 1 项绝对差超过 0.00002，最大差 0.0000207983，语言区均值差 0.000000288。分别按对应批大小重算，均通过原容差。见 verification.json 和 batch_check.json。重跑 report.py 前应先使用同一环境运行 verify_batches.py。

UTS04 在 sloth、tildeath、wheretheressmoke 各有 4 列非有限值，按列置零。未对留出被试 UTS09、UTS10 作此处理。
