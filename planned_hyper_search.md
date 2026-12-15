# Planned hyperparameter search

## Goal

Improve generalization of sign recognition on WLASL and then use the selected model as the starting point for LSF fine-tuning. The previous random split showed clear overfitting, so comparisons must use a stable validation set and must not use test results to choose settings. A lightweight pose-only Transformer is now available as a separate experiment alongside the original ViT+GAT model.

## Current protocol

- Dataset: the 50-class WLASL subset already cached locally.
- Split: official assignments from `dataset/WLASL/WLASL_v0.3.json`, saved as `dataset/WLASL/wlasl50_official_split.json`.
- Available clips in this subset: 764 train, 172 validation, 111 test; all 50 labels occur in all three splits.
- Random seed: 42.
- Completed official-split baseline: Adam; other trainable layers learning rate `1e-4`; final ViT block learning rate `1e-5`; one ViT block unfrozen; batch size 4; seed 42. The saved run reached 100% training accuracy, 36.6% best validation accuracy, and 39.6% test accuracy.
- Early stopping: patience 5 on validation loss. Preserve the baseline CSV and checkpoint.
- A separate `pose_transformer` model consumes the existing 21-point MediaPipe hand sequences and skips RGB frame loading. It is inspired by the 2023 encoder-only keypoint Transformer study, but it does not reproduce that paper's WLASL-alt/OpenPose/body-size-normalized setup.
- Per-epoch CSVs now include train and validation macro-F1. The plotting script creates a macro-F1 graph when those columns exist.

The WLASL split is fixed throughout model selection. Keep the 111-video test split untouched until the configuration is selected. For LSF, similarly keep the existing LSF split fixed and use its validation set for model selection; only evaluate its test set once at the end.

## Search plan

Run a small, staged search rather than a full grid because training is slow on the available CPU. Change one factor at a time where possible, keeping seed, split, epochs, batch size, and preprocessing fixed.

| Trial | Other-layer LR | ViT LR | Trainable ViT blocks | Optimizer / weight decay | Purpose |
|---|---:|---:|---:|---|---|
| A | `1e-4` | `1e-5` | 1 | Current Adam, no explicit weight decay | Official-split baseline (currently running) |
| B | `3e-5` | `3e-6` | 1 | AdamW, `1e-4` weight decay | Test a lower learning rate and mild regularization |
| C | `3e-5` | `3e-6` | 1 | AdamW, `1e-3` weight decay | Test stronger regularization |
| D | Best of A–C | Best of A–C | 0 or 2 | Same optimizer/decay as best trial | Check whether freezing more or unfreezing one extra block helps |

The trainer now accepts `--weight-decay` and `--optimizer {adam,adamw}` and records these settings in checkpoints. Do not compare trials unless their split, frame/keypoint preprocessing, and evaluation code are identical.

## Pose-only Transformer comparison

First train one pose-only baseline using the same official WLASL-50 split, seed 42, batch size, label set, and early-stopping rule. Use a distinct output name such as `weights/wlasl50_pose_transformer_seed42.pth`. Compare validation accuracy, validation macro-F1, loss curves, and the final untouched test metrics against the completed ViT+GAT baseline.

The 2023 paper reports 87% top-1 for 50 classes and 83% for 100 classes using WLASL-alt and OpenPose body-and-hand keypoints, with signer-size normalization and repeated runs. The local pose Transformer uses the existing MediaPipe hand-only cache, so its score is an adapted baseline, not a reproduction or a direct comparison with the paper. If this model is promising, the next data-engineering step is to add body keypoints and evaluate signer-size normalization before trying multiple seeds.

Do not implement or train a SIGNET-style multi-backbone system yet. First establish reliable single-model baselines and understand the pose-only comparison. SIGNET's WLASL100 scores are per-instance/per-class top-1 results from a more complex cross-language model and use a different experimental setup.

## Selection and reporting

1. Compare configurations using validation top-1 accuracy and macro-F1 (one score per class, then averaged), plus validation loss. Macro-F1 helps reveal whether a high overall score hides weak classes.
2. Keep the checkpoint selected using validation data only. Early stopping is a compute safeguard, not a way to tune on the test set.
3. After selecting one WLASL configuration, run its untouched WLASL test set once and report top-1 accuracy, macro-F1, and a confusion matrix.
4. Fine-tune that selected checkpoint on the existing LSF train split. Use the LSF validation split to select the checkpoint and settings; evaluate the LSF test split once at the end.
5. Save a separate CSV, checkpoint, and plots for every trial. Never overwrite the earlier random-split or seed-42 results.

## Checks before interpreting results

- Confirm the label-to-index ordering is identical between a checkpoint and its evaluation manifest.
- Confirm that a clip appears in only one split and that each split contains every intended label.
- Compare the WLASL split and training protocol to the cited implementation before comparing its reported accuracy. Its README reports 94.7%, but does not state enough split and evaluation details to establish a like-for-like comparison: <https://github.com/Anusha-Sundar-2912/Sign-Language-Recognition-using-VIT-and-GAT>.
- Report class counts and the number of test examples alongside accuracy. Small test sets make accuracy change substantially when a few predictions change.

## Practical limit

The current CPU run takes several minutes per epoch. Finish the official-split baseline first, inspect its validation curve, then decide whether trials B–D are worth the additional runtime. Do not launch a full grid search on this machine.
