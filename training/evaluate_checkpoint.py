"""Evaluate one saved ViT+GAT checkpoint on the manifest's data splits."""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

from models.fusion_model import SignLanguageModel
from models.pose_transformer import PoseTransformer
from training.dataset_loader import WLASLDataset


def evaluate(model, dataset, batch_size, device, criterion):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total_loss = correct = total = 0
    model.eval()
    with torch.no_grad():
        for frames, keypoints, labels in loader:
            frames = frames.to(device)
            keypoints = keypoints.to(device)
            labels = labels.to(device)
            logits = model(frames, keypoints)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return correct, total, total_loss / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-dir", default="dataset/LSF/frame_cache")
    parser.add_argument("--keypoint-dir", default="dataset/LSF/keypoints")
    parser.add_argument("--split-manifest", default="dataset/LSF/lsf_split.json")
    parser.add_argument("--checkpoint", default="weights/lsf_from_wlasl20_unfrozen_valloss.pth")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    architecture = checkpoint.get("architecture", "vit_gat")
    load_frames = architecture == "vit_gat"

    datasets = {
        split: WLASLDataset(
            args.frame_dir,
            args.keypoint_dir,
            args.split_manifest,
            split,
            labels,
            load_frames,
        )
        for split in ("train", "validation", "test")
    }
    if any(not dataset.samples for dataset in datasets.values()):
        raise RuntimeError("A data split is empty; check the preprocessing and split manifest.")
    if datasets["train"].labels != labels:
        raise ValueError("Checkpoint labels do not match the dataset split manifest.")

    if architecture == "pose_transformer_bodyhands":
        model = PoseTransformer(len(labels), num_landmarks=57, coordinate_dims=2).to(device)
    elif architecture == "pose_transformer":
        model = PoseTransformer(len(labels)).to(device)
    elif architecture == "vit_gat":
        model = SignLanguageModel(
            len(labels),
            unfreeze_last_vit_blocks=checkpoint.get("unfreeze_last_vit_blocks", 0),
        ).to(device)
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {architecture}")
    model.load_state_dict(checkpoint["model_state_dict"])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    print(f"\n{architecture} — évaluation du checkpoint")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Époque retenue : {checkpoint.get('epoch', 'inconnue')} / 25")
    print(f"Signes : {len(labels)} | Appareil : {device}\n")
    for split, title in (("train", "Entraînement"), ("validation", "Validation"), ("test", "Test indépendant")):
        correct, total, loss = evaluate(model, datasets[split], args.batch_size, device, criterion)
        accuracy = 100 * correct / total
        print(f"{title:20} {correct:2}/{total:<2} vidéos correctes | accuracy {accuracy:5.1f}% | loss {loss:.4f}")


if __name__ == "__main__":
    main()
