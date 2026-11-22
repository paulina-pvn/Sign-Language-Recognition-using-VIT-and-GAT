"""Train/evaluate the ViT+GAT classifier; supports transfer from a checkpoint."""
import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.dataset_loader import WLASLDataset
from models.fusion_model import SignLanguageModel


def load_compatible_weights(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    current = model.state_dict()
    compatible = {key: value for key, value in state.items()
                  if key in current and current[key].shape == value.shape
                  and not key.startswith("classifier.")}
    model.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} transferable tensors from {checkpoint}; new LSF classifier initialized.")


def run_epoch(model, loader, optimizer, criterion, device, train):
    model.train(train)
    total_loss = correct = total = 0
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
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-dir", default="dataset/WLASL/frame_cache")
    parser.add_argument("--keypoint-dir", default="dataset/WLASL/keypoints")
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--init-checkpoint", help="Optional WLASL checkpoint for LSF fine-tuning")
    parser.add_argument("--output", default="weights/best_model.pth")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    train_data = WLASLDataset(args.frame_dir, args.keypoint_dir, args.split_manifest, "train")
    val_data = WLASLDataset(args.frame_dir, args.keypoint_dir, args.split_manifest, "validation", train_data.labels)
    test_data = WLASLDataset(args.frame_dir, args.keypoint_dir, args.split_manifest, "test", train_data.labels)
    if not train_data.samples or not val_data.samples or not test_data.samples:
        raise RuntimeError("Train/validation/test split is empty. Check preprocessing and split manifest.")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SignLanguageModel(len(train_data.labels)).to(device)
    if args.init_checkpoint:
        load_compatible_weights(model, args.init_checkpoint)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    best_accuracy = -1.0
    for epoch in range(args.epochs):
        train_loss, train_accuracy = run_epoch(model, train_loader, optimizer, criterion, device, True)
        val_loss, val_accuracy = run_epoch(model, val_loader, optimizer, criterion, device, False)
        print(f"Epoch {epoch+1}/{args.epochs} train loss={train_loss:.4f} acc={train_accuracy:.3f} | validation loss={val_loss:.4f} acc={val_accuracy:.3f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "labels": train_data.labels,
                "validation_accuracy": val_accuracy,
                "epoch": epoch + 1,
            }, args.output)
    best = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    _, final_test_accuracy = run_epoch(model, test_loader, optimizer, criterion, device, False)
    print(f"Final untouched test accuracy: {final_test_accuracy:.3f}; checkpoint: {args.output}")


if __name__ == "__main__":
    main()
