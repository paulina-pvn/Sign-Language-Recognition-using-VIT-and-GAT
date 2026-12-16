"""Train/evaluate the ViT+GAT classifier; supports transfer from a checkpoint."""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.dataset_loader import WLASLDataset
from models.fusion_model import SignLanguageModel
from models.pose_transformer import PoseTransformer


def load_compatible_weights(model, checkpoint, labels, keep_classifier=False, architecture="vit_gat"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved_architecture = saved.get("architecture", "vit_gat") if isinstance(saved, dict) else "vit_gat"
    if saved_architecture != architecture:
        raise ValueError(
            f"Checkpoint architecture is {saved_architecture!r}, but the requested model is {architecture!r}. "
            "Train and fine-tune with the same architecture."
        )
    saved_labels = saved.get("labels") if isinstance(saved, dict) else None
    state = saved
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    if keep_classifier and saved_labels is not None and saved_labels != labels:
        raise ValueError("Cannot keep the checkpoint classifier: its labels/order do not match the current dataset.")
    current = model.state_dict()
    compatible = {key: value for key, value in state.items()
    if key in current and current[key].shape == value.shape
    and (keep_classifier or not key.startswith("classifier."))}
    model.load_state_dict(compatible, strict=False)
    classifier_message = "checkpoint classifier retained" if keep_classifier else "classifier initialized for current labels"
    print(f"Loaded {len(compatible)} transferable tensors from {checkpoint}; {classifier_message}.")


def run_epoch(model, loader, optimizer, criterion, device, train):
    model.train(train)
    total_loss = correct = total = 0
    confusion = None
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for frames, keypoints, labels in tqdm(loader, leave=False):
            frames, keypoints, labels = frames.to(device), keypoints.to(device), labels.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(frames, keypoints)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            predictions = logits.argmax(1)
            if confusion is None:
                num_classes = logits.shape[1]
                confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
            encoded = labels * logits.shape[1] + predictions
            confusion += torch.bincount(encoded, minlength=logits.shape[1] ** 2).reshape(
                logits.shape[1], logits.shape[1]
            )
            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    macro_f1 = 0.0
    if confusion is not None:
        true_positive = confusion.diag().float()
        precision = true_positive / confusion.sum(dim=0).clamp(min=1)
        recall = true_positive / confusion.sum(dim=1).clamp(min=1)
        class_f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
        macro_f1 = class_f1.mean().item()
    return total_loss / max(total, 1), correct / max(total, 1), macro_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-dir", default="dataset/WLASL/frame_cache")
    parser.add_argument("--keypoint-dir", default="dataset/WLASL/keypoints")
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--init-checkpoint", help="Optional WLASL checkpoint for LSF fine-tuning")
    parser.add_argument("--keep-classifier", action="store_true", help="Keep checkpoint classifier (only when labels and order match)")
    parser.add_argument("--output", default="weights/best_model.pth")
    parser.add_argument(
        "--metrics-output",
        help="CSV path for per-epoch metrics (default: evaluation_results/training/<checkpoint>_metrics.csv)",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many epochs without improved validation loss; 0 disables early stopping",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--architecture",
        choices=("vit_gat", "pose_transformer", "pose_transformer_bodyhands"),
        default="vit_gat",
        help="vit_gat preserves the original model; pose_transformer trains a separate keypoint-only baseline",
    )
    
    # Training hyperparameters
    
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--backbone-learning-rate", type=float, help="Learning rate for unfrozen ViT blocks; defaults to 10%% of --learning-rate")
    parser.add_argument("--unfreeze-last-vit-blocks", type=int, default=1, help="Number of final ViT transformer blocks to fine-tune")
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not evaluate the held-out test split during hyperparameter trials",
    )
    args = parser.parse_args()
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience must be zero or greater")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    print(f"Random seed: {args.seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    load_frames = args.architecture == "vit_gat"
    train_data = WLASLDataset(args.frame_dir, args.keypoint_dir, args.split_manifest, "train", load_frames=load_frames)
    val_data = WLASLDataset(
        args.frame_dir, args.keypoint_dir, args.split_manifest, "validation", train_data.labels, load_frames
    )
    test_data = WLASLDataset(
        args.frame_dir, args.keypoint_dir, args.split_manifest, "test", train_data.labels, load_frames
    )
    if not train_data.samples or not val_data.samples or not test_data.samples:
        raise RuntimeError("Train/validation/test split is empty. Check preprocessing and split manifest.")
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
    )
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if args.unfreeze_last_vit_blocks < 0:
        parser.error("--unfreeze-last-vit-blocks must be zero or greater")

    if args.architecture == "pose_transformer_bodyhands":
        model = PoseTransformer(len(train_data.labels), num_landmarks=57, coordinate_dims=2).to(device)
    elif args.architecture == "pose_transformer":
        model = PoseTransformer(len(train_data.labels)).to(device)
    else:
        model = SignLanguageModel(
            len(train_data.labels),
            unfreeze_last_vit_blocks=args.unfreeze_last_vit_blocks,
        ).to(device)
    if args.init_checkpoint:
        load_compatible_weights(
            model, args.init_checkpoint, train_data.labels, args.keep_classifier, args.architecture
        )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    backbone_params = []
    if args.architecture == "vit_gat":
        backbone_params = [p for p in model.vit.vit.parameters() if p.requires_grad]
    backbone_ids = {id(param) for param in backbone_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    backbone_learning_rate = args.backbone_learning_rate
    if backbone_learning_rate is None:
        backbone_learning_rate = args.learning_rate * 0.1
    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": args.learning_rate})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_learning_rate})
    optimizer_class = optim.AdamW if args.optimizer == "adamw" else optim.Adam
    optimizer = optimizer_class(param_groups, weight_decay=args.weight_decay)
    if args.architecture == "vit_gat":
        print(
            f"Architecture: ViT + GAT; fine-tuning last {model.vit.unfreeze_last_blocks} ViT block(s); "
            f"other layers lr={args.learning_rate:g}, ViT lr={backbone_learning_rate:g}"
        )
    else:
        print(f"Architecture: pose-only Transformer; lr={args.learning_rate:g}")
    print(f"Optimizer: {args.optimizer}, weight decay={args.weight_decay:g}")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    metrics_path = Path(args.metrics_output) if args.metrics_output else (
        Path("evaluation_results/training") / f"{Path(args.output).stem}_metrics.csv"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    best_val_loss = float("inf")
    best_loss_for_stopping = float("inf")
    epochs_without_loss_improvement = 0
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        metrics_writer = csv.writer(metrics_file)
        metrics_writer.writerow([
            "epoch", "train_loss", "train_accuracy", "train_macro_f1",
            "validation_loss", "validation_accuracy", "validation_macro_f1",
        ])
        metrics_file.flush()
        for epoch in range(args.epochs):
            train_loss, train_accuracy, train_macro_f1 = run_epoch(
                model, train_loader, optimizer, criterion, device, True
            )
            val_loss, val_accuracy, val_macro_f1 = run_epoch(
                model, val_loader, optimizer, criterion, device, False
            )
            print(
                f"Epoch {epoch+1}/{args.epochs} train loss={train_loss:.4f} acc={train_accuracy:.3f} "
                f"macro_f1={train_macro_f1:.3f} | validation loss={val_loss:.4f} "
                f"acc={val_accuracy:.3f} macro_f1={val_macro_f1:.3f}"
            )
            metrics_writer.writerow([
                epoch + 1, train_loss, train_accuracy, train_macro_f1,
                val_loss, val_accuracy, val_macro_f1,
            ])
            metrics_file.flush()
            # Accuracy is coarse on a small validation set. If epochs tie on accuracy,
            # prefer the model whose predicted probabilities fit the validation set better.
            if val_accuracy > best_accuracy or (val_accuracy == best_accuracy and val_loss < best_val_loss):
                best_accuracy = val_accuracy
                best_val_loss = val_loss
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "labels": train_data.labels,
                    "architecture": args.architecture,
                    "validation_accuracy": val_accuracy,
                    "validation_loss": val_loss,
                    "validation_macro_f1": val_macro_f1,
                    "epoch": epoch + 1,
                    "unfreeze_last_vit_blocks": args.unfreeze_last_vit_blocks,
                    "learning_rate": args.learning_rate,
                    "backbone_learning_rate": backbone_learning_rate,
                    "optimizer": args.optimizer,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                }, args.output)
            if val_loss < best_loss_for_stopping:
                best_loss_for_stopping = val_loss
                epochs_without_loss_improvement = 0
            else:
                epochs_without_loss_improvement += 1
                if (
                    args.early_stopping_patience
                    and epochs_without_loss_improvement >= args.early_stopping_patience
                ):
                    print(
                        f"Early stopping after epoch {epoch + 1}: validation loss did not improve "
                        f"for {args.early_stopping_patience} consecutive epochs."
                    )
                    break
    print(f"Per-epoch metrics saved to: {metrics_path}")
    best = torch.load(args.output, map_location=device, weights_only=True)
    print(
        f"Selected checkpoint from epoch {best['epoch']} "
        f"(validation acc={best['validation_accuracy']:.3f}, "
        f"loss={best['validation_loss']:.4f})"
    )
    if args.skip_test:
        print(f"Test split not evaluated (hyperparameter trial); checkpoint: {args.output}")
    else:
        model.load_state_dict(best["model_state_dict"])
        _, final_test_accuracy, final_test_macro_f1 = run_epoch(
            model, test_loader, optimizer, criterion, device, False
        )
        print(
            f"Final untouched test accuracy: {final_test_accuracy:.3f}; "
            f"macro-F1: {final_test_macro_f1:.3f}; checkpoint: {args.output}"
        )


if __name__ == "__main__":
    main()
