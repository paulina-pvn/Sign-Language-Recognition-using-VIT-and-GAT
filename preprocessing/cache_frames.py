"""Resize extracted images and cache each clip as a tensor for training."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-dir", default="dataset/WLASL/frames")
    parser.add_argument("--cache-dir", default="dataset/WLASL/frame_cache")
    args = parser.parse_args()
    frame_root, cache_root = Path(args.frame_dir), Path(args.cache_dir)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    for label_dir in sorted(p for p in frame_root.iterdir() if p.is_dir()):
        for clip_dir in tqdm(sorted(p for p in label_dir.iterdir() if p.is_dir()), desc=label_dir.name):
            images = sorted(clip_dir.glob("*.jpg"), key=lambda p: int(p.stem))
            if not images:
                continue
            if len(images) >= 16:
                indexes = torch.linspace(0, len(images) - 1, 16).long().tolist()
                images = [images[index] for index in indexes]
            else:
                images.extend([images[-1]] * (16 - len(images)))
            tensor = torch.stack([transform(Image.open(path).convert("RGB")) for path in images])
            destination = cache_root / label_dir.name / f"{clip_dir.name}.pt"
            destination.parent.mkdir(parents=True, exist_ok=True)
            torch.save(tensor, destination)
    print("Frame caching complete.")


if __name__ == "__main__":
    main()
