# Planned hyperparameter search

## Goal

Improve generalization of the ViT+GAT recognizer on WLASL, then use the selected WLASL checkpoint as the starting point for LSF fine-tuning. The previous random split showed clear overfitting, so comparisons must use a stable validation set and must not use test results to choose settings.

## Current protocol

- Dataset: the 50-class WLASL subset already cached locally.
- Split: official assignments from `dataset/WLASL/WLASL_v0.3.json`, saved as `dataset/WLASL/wlasl50_official_split.json`.
- Available clips in this subset: 764 train, 172 validation, 111 test; all 50 labels occur in all three splits.
- Random seed: 42.
- Existing baseline: Adam; other trainable layers learning rate `1e-4`; final ViT block learning rate `1e-5`; one ViT block unfrozen; batch size 4.
- Early stopping: patience 5 on validation loss. The first run with this protocol is currently running; preserve its CSV and checkpoint as the official-split baseline.

The WLASL split is fixed throughout model selection. Keep the 111-video test split untouched until the configuration is selected. For LSF, similarly keep the existing LSF split fixed and use its validation set for model selection; only evaluate its test set once at the end.

## Search plan

Run a small, staged search rather than a full grid because training is slow on the available CPU. Change one factor at a time where possible, keeping seed, split, epochs, batch size, and preprocessing fixed.

| Trial | Other-layer LR | ViT LR | Trainable ViT blocks | Optimizer / weight decay | Purpose |
|---|---:|---:|---:|---|---|
| A | `1e-4` | `1e-5` | 1 | Current Adam, no explicit weight decay | Official-split baseline (currently running) |
| B | `3e-5` | `3e-6` | 1 | AdamW, `1e-4` weight decay | Test a lower learning rate and mild regularization |
| C | `3e-5` | `3e-6` | 1 | AdamW, `1e-3` weight decay | Test stronger regularization |
| D | Best of A–C | Best of A–C | 0 or 2 | Same optimizer/decay as best trial | Check whether freezing more or unfreezing one extra block helps |

Before trials B–D, add explicit `--weight-decay` and optimizer selection to `training/train.py`; record all settings in each checkpoint and a run summary. Do not compare trials unless their split, frame/keypoint preprocessing, and evaluation code are identical.

## Selection and reporting

1. Compare configurations using validation top-1 accuracy and macro-F1 (one score per class, then averaged), plus validation loss. Macro-F1 helps reveal whether a high overall score hides weak classes. Add macro-F1 to the per-epoch CSV before starting the search.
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
