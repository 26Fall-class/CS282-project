# RABBiT evidence audit | 2026-12-22

## Scope and provenance

Remote 26Fall-class/CS282-project had three heads at fetch. main (002719c) contains the upstream snapshot (rabbit-main tree b23ef1d5343f766d15445adae5d041557e3dad40). Its exact upstream commit is unverified. feat/ltpe-ml-adafs (12cdba1) adds conversion, evaluation, adaptation, figures and archived JSON. feat/rabbit-reproduction (25884eabb53e1aeae711982820fd1a6a278b09fa) adds split controls, train-only PCA, Friends/Moth runners and tests. Its README explicitly reports no real-data results. The audit was developed from that tip in a separate worktree and merged into feat/rabbit-reproduction. The original ignored environment was preserved.

[Paper v2](https://arxiv.org/pdf/2607.05171v2), SHA256 fb81b4bae2129655dbc2b61cdf17d453850103d7a536e7024835e2d8060141c2. Compare §3.4, A.2–4, E.1 and rabbit-main/docs/training.md. The model uses speech features, temporal position encoding and ROI queries to predict coefficients over shared and participant-deviation bases. The released code already exposes a dataset_shared_deviation variant. The course rank-15 residual bank is a particular design, not evidence of priority for the general idea.

## Paper versus executed protocols

| Item | Paper | Local evidence |
|---|---|---|
| Friends | 6 participants, ~565k TR, 1.49 s, MNI 2 mm to fsaverage6, 30 ROIs, same 4 validation and 4 test clips across participants | No paired runs in the expected input format. Neither the executable runner, pretrained weights nor T=521 PE verification demonstrates team inference, training or scoring on Friends. No such historical run established. |
| A.4 | 6 Moth (~113k TR, 2 s) plus 6 Friends, joint shared basis and participant SID, Moth:Friends batches 1:2 per block. Four-story zero-shot mean vertex r 0.117 Friends-only vs 0.108 mixed | No matching mixed run. Moth-only adaptation from Friends weights changes cohort, data, initialization and budget. Neither the six Moth IDs nor an exact A.4 training schedule was established. |
| Training | Base config uses LoRA rank 16, batch 256, up to 30 epochs, backbone frozen for first 3 | No native training checkpoint or fit logs here. Default train.py fallback reserves one validation clip. Require explicit split. Trainer saves model and epoch metadata without full optimizer/RNG recovery. |
| Transfer | 7 Narratives stories, 275 participant-story instances, 49 English LPP participants. E.1 uses 19 for 21styear after exclusion and a fixed final 400 TR | Five 21styear participants in archived runs, no verified full benchmark, LPP or slumlordreach run. Story-level tuning can bias reported transfer. |

### Data checks

[evidence/inventory.json](evidence/inventory.json) and [run list](evidence/friends_runs.txt) describe fMRIPrep derivatives. Five participants have 1,458 large CIFTI files in total and as many MNI preprocessed volumes. Read three finite, nonconstant TRs from one CIFTI per available participant, including sub-01 s01e02a (482 × 91,282). Counts use file size, not full validation. sub-04 has 198 annex CIFTI pointers and no large MNI BOLD. Task names span s01–s06. No stimulus audio or ROI NPZ under friends. Do not treat fsLR 91k as fsaverage6 or assume the raw volumes have already been standardized.

Moth has 494 story HF5 files across ten participants, not a balanced 10 × 84 design. Only the first three have 84 each. There are 26 common names in UTS01–08 including the seven held-out names. The projection in prepare_moth_fs6_all.py maps mask columns in ZYX order, samples mid-surfaces, uses registered spheres and concatenates LH then RH before the demo index. Its zscore alone does not repair NaNs. A historical four-vertex UTS04 repair has no independently verified repair log. Mask membership and column order still depend on the source derivatives. Do not replace missing runs with zero targets.

## Team results, independently read from JSON

See [archived extraction](evidence/archived.json) for SHA256, per-subject values, fixed versus oracle and few-shot curves. Source paths below are under rabbit_innovations. No matching raw prediction sets, trained team checkpoints or standalone training logs were located in the checkout. Embedded histories support selected runs. The archived numbers are not independent reruns.

| Model | UTS09 | UTS10 | Moth mean | 21styear fixed 2 |
|---|---:|---:|---:|---:|
| Friends_PT | .04542 | .05293 | .04918 | .26610 |
| Naive_Joint8 | .07488 | .07380 | .07434 | .24464 |
| PT_Anchor_Joint8 | .07542 | .06928 | .07235 | .25080 |
| PT_UDS_RABBiT | .07667 | .06834 | .07251 | .24487 |
| LTPE_Joint8 | .07588 | .07407 | .07498 | .26694 |
| LTPE_UDS_RABBiT | .07704 | .07163 | .07433 | .26930 |

- scripts/exp1_pt_uds_rabbit.py and exp1b_ltpe_rabbit.py → results_json/exp1_pt_uds/metrics_all.json. Moth uses temporal vertex Pearson, equal stories, equal language ROIs then participants. Friends_PT uses slot 0. Adapted unseen predictions use shared plus averaged deviations and any active domain branch. 21styear uses four-fold normalized vertex r against the group mean, then equal language ROIs. The displayed higher_r in the original summary uses oracle shifts. Fixed 2 is the primary descriptive comparison. Test-selected shifts and alpha sweeps are exploratory.
- UDS vs matched anchor changes Moth by +0.00016 and 21styear by −0.00593. With LTPE the changes are −0.00064 and +0.00235. The latter Moth difference has opposite signs by participant. Exp3 ML-LTPE changes .08819 → .08785 and .26801 → .26962 (results_json/exp3_ml_ltpe/metrics.json). The strongest Moth row here uses no UDS.
- Both Exp1B and Exp3 select alpha=0 for external reporting. Thus the external comparison measures a training effect with the branch disabled. For the same LTPE-UDS checkpoint, alpha=1 vs 0 at shift 2 gives .26951 vs .26930. Without LTPE it gives .24697 vs .24487. No independent seed distribution or capacity match supports attribution. The −50.85-frame warm offset is recorded for LTPE-UDS, not PT-UDS.
- finetune_moth_joint10.py → moth_ft_joint10/metrics.json confirms archived group .13811 → .22681 on trained participants. rerun_fewshot_21styear.py → narratives_21styear_eval/fewshot_appE2.json uses shifts 2 and 3 respectively. Joint10 at C=200 falls from its own .14798 to .13702 (−8.21% as reported in JSON). Friends_PT at C=200 is .15532. Joint10 first exceeds Friends_PT among sampled durations at 1200. The code averages participant-relative gains. The ratio of group means gives −7.41% instead. Individual denominators are absent from this JSON. Full-story normalization in build_grid precedes calibration splitting. Refit nuisance transforms on calibration only for a clean few-shot test.
- Exp2 SR-AdaFS, Exp3 multilayer routing, Exp4 bilinear/closed-form, Exp5 lag analysis and Exp6 retrieval have corresponding scripts and results_json/exp*/metrics.json. These are course extensions. Presence and structure were checked, not every secondary claim. Exp1B merges earlier rows. Reusing the same five participants across methods limits confirmatory interpretation.


## New CPU experiments

[Aggregate and prediction hashes](evidence/summary.json) · [ROI replay](evidence/moth_cpu.json) · [Projection probe](evidence/basis_probe.json) · [Audio smoke](evidence/audio_only.json)

Downloaded [public ONNX](https://huggingface.co/omermosa/rabbit/tree/c6405bf1788c46e7fa710f5c246f16b443ab024e) and [Nilearn fsaverage6](https://osf.io/jzxyr/download). No hash for the server copy was supplied. The converter consumed 448 initializers and strict-loaded 494 tensors. ONNX includes learned shared bases and six deviation slots. Exported arrays use bare ROI keys whereas the native loader expects ROI_bases and computes deviations from participant PCA. Do not substitute the exports for initial templates. For 30 contiguous UTS01 audio windows from three stories, CPU ONNX vs converted PyTorch gave r=0.999999999991 and max absolute error 5.48e−6 (team report 3.52e−6). This checks conversion at 166,880 samples only.

Used dynamic PyTorch float32 at 160,000 samples, slot 0, 16 kHz mono, SOXR HQ, Moth centers 2j+1 seconds. Followed team HF5 start offset 5 TR plus edge trim 5 per side. Audio minus HF5 lengths were 10, 10, 9 and 9 TRs. No shift tuning. No cached bf16/float16 roundtrip. Four test stories yielded 304, 313, 294 and 281 valid TRs respectively, each with 41,394 outputs. Pearson scoring uses no fitted test transform. The small replay discrepancy cannot be assigned to any one implementation difference.

| New lang20 temporal r | UTS09 | UTS10 | Mean |
|---|---:|---:|---:|
| Unmodified Friends_PT | .04554 | .05300 | .04927 |
| Source projection | .04126 | .04634 | .04380 |
| Moth PCA projection | .04460 | .05021 | .04741 |
| Permuted Moth projection | .03896 | .03899 | .03898 |

Exploratory P1 probe, designed after seeing initial baseline outputs. Project frozen predictions per ROI via X Bᵀ B, rank 15 throughout the projection arms. Source uses QR of the first 15 learned shared rows whose ordering may no longer be optimal. Moth uses randomized SVD on the mean of participant-standardized training responses from adollshouse, UTS01–08, 231 TRs, seed 0. No invalid training columns were detected on this story. The permutation preserves within-ROI orthonormality. No test targets enter fitting. Target PCA beats the selected source projection by .00361 but trails unmodified predictions by .00186. This measures within-Moth spatial filtering with target-domain training data. It does not test a trained additive UDS or establish transfer to a third dataset. Two participants and four shared stories do not support a population claim.

21styear has 25 local raw run paths. Read the five team headers (64 × 64 × 27 × 2249), built 2244 audio windows and predicted 16 × 41394. No new external BOLD score. Registered arrays must have verified vertex order, preprocessing and onset. Do not flatten scanner voxels into surface indices.

## Replay from the data root

Use a fresh output location for each replay. The worktree folder here is CS282-project. Keep model/data outside Git. The local Python 3.11 environment used torch 2.15.0 CPU, transformers 5.25.1, peft 0.22.0, accelerate 1.16.0, onnx 1.24.0, onnxruntime 1.32.0, librosa 0.11.0, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, nibabel 5.5.0, h5py 3.16.0, soundfile 0.14.0 and soxr 1.2.0. Put both extracted sphere GIFTIs and rabbit_fp32.onnx in the data root.

```powershell
$env:PYTHONPATH=".deps;CS282-project/rabbit-main/src;CS282-project/rabbit_innovations/scripts"
$env:PYTHONUTF8="1"
$env:MKL_THREADING_LAYER="SEQUENTIAL"
$env:OMP_NUM_THREADS="6"
$py="D:\Anaconda\envs\neurosci\python.exe"
& $py CS282-project/reproduction/audit_real.py
& $py CS282-project/rabbit_innovations/scripts/convert_onnx_to_pt.py --onnx rabbit_fp32.onnx --out-ckpt local_model/model.pt --out-bases-dir local_model/bases --out-cfg local_model/config.yaml
& $py -u CS282-project/reproduction/moth_cpu.py
& $py CS282-project/reproduction/basis_probe.py fit
& $py CS282-project/reproduction/basis_probe.py evaluate
& $py CS282-project/reproduction/external_cpu.py --smoke --out external_smoke
& $py CS282-project/reproduction/verify_replay.py
& $py -m unittest discover -s CS282-project/reproduction -v
```

Four inherited tests passed. verify_replay checks split separation, raw predictions, hashes, and recomputes summary scores. Actual probe and audio smoke used 2 and 3 OMP threads. Inference products remain under cpu_replay and external_smoke. After retrieving team surface arrays, run the fixed-shift evaluation below.

```powershell
& $py CS282-project/reproduction/external_cpu.py --cache CS282-project/rabbit_innovations/cache/narratives_21styear --out fixed2
```

### Remaining gates

1. P0 requires authorized Friends synchronized audio, verified preprocessing to 30 ordered ROI blocks, original split IDs and sub-04 for the six-subject run. Without author splits, label any custom run pipeline-only. Get the team surface cache for 21styear or reproduce registration with QC. Reconcile the training and held-out story lists before A.4.
2. P1 requires matched checkpoints or retraining. Cross UDS and LTPE independently, add an equal-parameter generic rank-15 residual, fix data order, seed pairs, update counts, validation criterion and shift. Compare on a fresh external story and the same Friends holdout. Report per-story and per-participant paired changes. Keep test-set sweeps diagnostic.
3. P2 requires paired Friends clips, a training-only PCA and an explicit validation/test split. Test checkpoint reload and add optimizer, scheduler and RNG recovery before claiming resumability. P3 full training needs the complete cohort and suitable compute. Neither training stage was run here.
