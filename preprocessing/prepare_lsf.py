"""Prepare local LSF videos as ViT frames and MediaPipe Tasks hand keypoints."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DTW_REPO = PROJECT.parent / "Sign-Language-Recognition--MediaPipe-DTW"
sys.path.insert(0, str(DTW_REPO))

from utils.mediapipe_utils import create_hand_landmarker, mediapipe_detection

VIDEO_TYPES = {".mp4", ".webm", ".mov"}
FRAME_COUNT = 16
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def sample_frames(video_path: Path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Unreadable video, skipped: {video_path}")
        return []
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        capture.release()
        print(f"No frames found, skipped: {video_path}")
        return []
    indexes = np.linspace(0, count - 1, FRAME_COUNT).astype(int)
    selected, frames, current = set(indexes), [], 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if current in selected:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            current += 1
    finally:
        capture.release()
    if not frames:
        return []
    while len(frames) < FRAME_COUNT:
        frames.append(frames[-1].copy())
    return frames[:FRAME_COUNT]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", default=str(DTW_REPO / "data/videos"))
    parser.add_argument("--output", default="dataset/LSF")
    args = parser.parse_args()
    source = Path(args.video_dir).expanduser().resolve()
    output = Path(args.output)
    if not source.is_dir():
        raise FileNotFoundError(f"LSF video directory not found: {source}")
    frame_root, keypoint_root = output / "frame_cache", output / "keypoints"
    candidates = [
        (label_dir, video)
        for label_dir in sorted(source.iterdir())
        if label_dir.is_dir() and label_dir.name != "user_uploads"
        for video in sorted(label_dir.iterdir())
        if video.is_file() and video.suffix.lower() in VIDEO_TYPES
    ]
    timestamp_ms = 0
    prepared = 0
    with create_hand_landmarker() as landmarker:
        for label_dir, video in candidates:
            frames = sample_frames(video)
            if not frames:
                continue
            label, video_id = label_dir.name, video.stem
            tensor_path = frame_root / label / f"{video_id}.pt"
            points_path = keypoint_root / label / f"{video_id}.npy"
            image_tensor = torch.stack([IMAGE_TRANSFORM(Image.fromarray(frame)) for frame in frames])
            points = []
            for frame in frames:
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                _, result = mediapipe_detection(bgr_frame, landmarker, timestamp_ms)
                timestamp_ms += 40
                hand = result.left_hand_landmarks or result.right_hand_landmarks
                if hand:
                    points.append(np.asarray([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32))
                else:
                    points.append(np.zeros((21, 3), dtype=np.float32))
            tensor_path.parent.mkdir(parents=True, exist_ok=True)
            points_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(image_tensor, tensor_path)
            np.save(points_path, np.stack(points))
            prepared += 1
            print(f"Prepared {label}/{video.name}")
    print(f"Prepared {prepared} LSF videos in {output}")


if __name__ == "__main__":
    main()
