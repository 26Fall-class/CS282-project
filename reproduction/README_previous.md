# RABBiT 复现与迁移对照

从仓库根目录执行。需要安装 rabbit-main 的训练依赖以及 scikit-learn、onnx、onnxruntime、librosa。默认使用 CUDA。每次指定新的输出目录。下列命令为 run.py 的运行入口。独立 CPU 复算、真实数据结果及限制见 [Evidence audit](AUDIT.md)。

## 数据与划分

Friends 使用六位被试共同拥有且有音频的片段。设置 RABBIT_DATA_ROOT 指向含 sub-01 至 sub-06 的目录，RABBIT_AUDIO_ROOT 指向含 s1 等季目录的音频根目录。示例配对为 sub-01/s01_e02_a.npz 和 s1/friends_s01e02a.npy。前者需要按官方顺序提取的 30 个 fsaverage6 ROI（每个为 TR × 顶点），后者为 16 kHz 单声道。这里不含原始影像到皮层的投影。

split.json 需有 val、test 两个字符串数组，各含四个互不重复的片段名（去掉扩展名）。请在查看结果前冻结清单并记下来源。未取得作者留出编号时，只能报告自定义留出。预训练模型可能见过自定义测试片段。全量仅指本地可配对的全部训练片段，须另核对数据覆盖率。

Moth 使用组员的 rabbit_innovations/cache 下 moth_w2v_feats 和 moth_fs6。缓存需与冻结的预训练骨干和 ROI 顺序一致。沿用 Exp1 四个测试故事、三个验证故事和两端各去掉五个 TR 的设置。项目资料未提供可核实的论文 Moth 标准测试协议。这里是课程对照。

## 命令

如仅有 ONNX，先在 rabbit_innovations 内运行转换脚本。转换导出的基底仅供检查，训练会重新计算。

    (cd rabbit_innovations && PYTHONPATH=../rabbit-main/src python scripts/convert_onnx_to_pt.py --onnx /path/to/rabbit_fp32.onnx)
    python reproduction/run.py friends --split split.json --out runs/friends
    python reproduction/run.py moth --out runs/moth
    python reproduction/run.py friends --split split.json --joint rabbit_innovations/outputs/exp1_pt_uds/pt_uds_rabbit.pt --physical --out runs/retention
    python reproduction/run.py basis --rank 15 --out runs/basis
    python reproduction/run.py partial --split split.json --limit 2 --out runs/partial
    python reproduction/run.py full --split split.json --out runs/full
    python reproduction/run.py friends --native runs/full/full/best.pt --split split.json --out runs/full_test

## 如何解读 metrics.json

- 每个片段按顶点计算时间 Pearson r，常数列记零，再按 ROI 求均值。per_subject 对片段等权，all30 与 lang20 分别平均全部和官方顺序前 20 个 ROI。保留逐片段结果。不可直接与其他指标或不同划分的论文数字比较。
- Friends 的 baseline 与 joint 只比较共享读出，delta_shared 为后者减前者。Moth 的被试编号不能对应到 Friends。支持 Exp1 的 Naive_Joint8（去掉 --physical）、PT_Anchor_Joint8 和 PT_UDS_RABBiT（加 --physical）。关闭域分支，不能据此评价完整 LTPE 或多层模型。baseline_sid_unverified 需要核验导出模型被试顺序及第零槽是否已被平均值替换。
- Moth 的 sid0 对照现有脚本，avg_dev 使用平均偏差基底，shared 只用共享路径。重点查看 UTS09、UTS10。basis 另用 UTS01–08 训练故事的平均响应拟合 Moth PCA。source 为转换权重中共享基底前 k 行的正交化结果，可能已经训练更新。两组使用相同冻结 token、秩和岭回归惩罚 100。这是独立读出对照，无法代替原始 Friends PCA 文件。训练矩阵放在主存中。
- partial 取排序后的前两个训练片段跑一轮。full 使用官方配置和早停。两者独立从训练集构建 100 维组均值及个体 PCA，使用随机化 SVD。初始化使用预训练 wav2vec2，未加载 RABBiT 任务权重。保留运行目录和基底以便加载 best.pt。首次训练需要本地模型缓存或下载权限。

## 验证

    python -m unittest discover -s reproduction -v

合成测试覆盖划分、相关系数、训练集 PCA 及等秩对照。Moth 留出基线已单独复算。Friends 配对推理、训练与跨数据集基底增益仍待验证。
