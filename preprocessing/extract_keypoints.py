"""Extract hand keypoints with the MediaPipe Tasks API used by the DTW repo."""
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DTW_REPO = PROJECT.parent / "Sign-Language-Recognition--MediaPipe-DTW"
sys.path.insert(0, str(DTW_REPO))

from utils.mediapipe_utils import create_hand_landmarker, mediapipe_detection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-dir", default="dataset/WLASL/frames")
    parser.add_argument("--keypoint-dir", default="dataset/WLASL/keypoints")
    args = parser.parse_args()
    frame_root = Path(args.frame_dir)
    keypoint_root = Path(args.keypoint_dir)
    folders = sorted(p for p in frame_root.iterdir() if p.is_dir())
    timestamp_ms = 0
    with create_hand_landmarker() as landmarker:
        for label_path in folders:
            for video_path in tqdm(sorted(p for p in label_path.iterdir() if p.is_dir()), desc=label_path.name):
                output = keypoint_root / label_path.name / f"{video_path.name}.npy"
                if output.exists():
                    continue
                points = []
                images = sorted(video_path.glob("*.jpg"), key=lambda p: int(p.stem))
                for index, image_path in enumerate(images):
                    frame = cv2.imread(str(image_path))
                    if frame is None:
                        points.append(np.zeros((21, 3), dtype=np.float32))
                        continue
                    _, result = mediapipe_detection(frame, landmarker, timestamp_ms)
                    timestamp_ms += 40
                    hand = result.left_hand_landmarks or result.right_hand_landmarks
                    if hand:
                        points.append(np.asarray([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32))
                    else:
                        points.append(np.zeros((21, 3), dtype=np.float32))
                if points:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    np.save(output, np.stack(points))
    print("Keypoint extraction complete.")


if __name__ == "__main__":
    main()
