"""Convert class-folder LSF videos into the ViT+GAT cached tensor layout."""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

VIDEO_TYPES = {".mp4", ".webm", ".mov"}
FRAMES = 16
TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])


def sample_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"Skip unreadable video: {path}")
        return []
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    selected = np.linspace(0, max(count - 1, 0), FRAMES).astype(int) if count > 0 else None
    frames, index, wanted = [], 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if selected is None or (wanted < len(selected) and index >= selected[wanted]):
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                wanted += 1
                if wanted >= FRAMES:
                    break
            index += 1
    finally:
        cap.release()
    if not frames:
        return []
    while len(frames) < FRAMES:
        frames.append(frames[-1].copy())
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", default="../Sign-Language-Recognition--MediaPipe-DTW/data/videos")
    parser.add_argument("--output", default="dataset/LSF")
    args = parser.parse_args()
    source, output = Path(args.video_dir).resolve(), Path(args.output)
    frame_root, keypoint_root = output / "frame_cache", output / "keypoints"
    if not source.is_dir():
        raise FileNotFoundError(f"Video directory not found: {source}")

    hands_api = getattr(mp, "solutions", None)
    if hands_api is None:
        raise RuntimeError("This preprocessing script requires a MediaPipe version that includes mp.solutions.hands.")
    processed = 0
    with hands_api.hands.Hands(static_image_mode=True, max_num_hands=2) as hands:
        for label_dir in sorted(p for p in source.iterdir() if p.is_dir() and p.name != "user_uploads"):
            for video in sorted(p for p in label_dir.iterdir() if p.suffix.lower() in VIDEO_TYPES):
                frames = sample_frames(video)
                if not frames:
                    continue
                video_id = video.stem
                tensors = torch.stack([TRANSFORM(Image.fromarray(frame)) for frame in frames])
                points = []
                for frame in frames:
                    result = hands.process(frame)
                    all_hands = result.multi_hand_landmarks or []
                    points.append(np.array([[[lm.x, lm.y, lm.z] for lm in hand.landmark]
                                            for hand in all_hands[:1]], dtype=np.float32).reshape(-1, 3)
                                  if all_hands else np.zeros((21, 3), dtype=np.float32))
                (frame_root / label_dir.name).mkdir(parents=True, exist_ok=True)
                (keypoint_root / label_dir.name).mkdir(parents=True, exist_ok=True)
                torch.save(tensors, frame_root / label_dir.name / f"{video_id}.pt")
                np.save(keypoint_root / label_dir.name / f"{video_id}.npy", np.stack(points))
                processed += 1
                print(f"Prepared {label_dir.name}/{video.name}")
    print(f"Prepared {processed} videos in {output}")


if __name__ == "__main__":
    main()
