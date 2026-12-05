"""Prepare labeled videos directly into frame tensors and MediaPipe keypoints."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DTW_REPO = PROJECT.parent / "Sign-Language-Recognition--MediaPipe-DTW"
sys.path.insert(0, str(DTW_REPO))
from utils.mediapipe_utils import create_hand_landmarker, mediapipe_detection

FRAME_COUNT = 16
VIDEO_TYPES = {".mp4", ".webm", ".mov"}
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def read_sampled_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        cap.release()
        return []
    wanted = set(np.linspace(0, count - 1, FRAME_COUNT).astype(int))
    sampled, index = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in wanted:
                sampled.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            index += 1
    finally:
        cap.release()
    if not sampled:
        return []
    while len(sampled) < FRAME_COUNT:
        sampled.append(sampled[-1].copy())
    return sampled[:FRAME_COUNT]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", default="dataset/WLASL/wlasl20")
    parser.add_argument("--frame-cache-dir", default="dataset/WLASL/frame_cache20")
    parser.add_argument("--keypoint-dir", default="dataset/WLASL/keypoints20")
    args = parser.parse_args()
    video_root = Path(args.video_dir)
    frame_root, keypoint_root = Path(args.frame_cache_dir), Path(args.keypoint_dir)
    if not video_root.is_dir():
        raise FileNotFoundError(f"Labeled video folder not found: {video_root}")
    clips = [(label, video) for label in sorted(video_root.iterdir()) if label.is_dir()
             for video in sorted(label.iterdir()) if video.is_file() and video.suffix.lower() in VIDEO_TYPES]
    timestamp_ms = 0
    prepared = failed = 0
    with create_hand_landmarker() as landmarker:
        for label_dir, video in tqdm(clips, desc="Preparing clips"):
            frames = read_sampled_frames(video)
            if not frames:
                print(f"Unreadable, skipped: {video}")
                failed += 1
                continue
            landmarks = []
            for rgb in frames:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                _, result = mediapipe_detection(bgr, landmarker, timestamp_ms)
                timestamp_ms += 40
                hand = result.left_hand_landmarks or result.right_hand_landmarks
                landmarks.append(np.asarray([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
                                 if hand else np.zeros((21, 3), dtype=np.float32))
            frame_tensor = torch.stack([TRANSFORM(Image.fromarray(frame)) for frame in frames])
            frame_path = frame_root / label_dir.name / f"{video.stem}.pt"
            point_path = keypoint_root / label_dir.name / f"{video.stem}.npy"
            frame_path.parent.mkdir(parents=True, exist_ok=True)
            point_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(frame_tensor, frame_path)
            np.save(point_path, np.stack(landmarks))
            prepared += 1
    print(f"Prepared {prepared} clips; unreadable: {failed}")
    print(f"Frame tensors: {frame_root}; keypoints: {keypoint_root}")


if __name__ == "__main__":
    main()
