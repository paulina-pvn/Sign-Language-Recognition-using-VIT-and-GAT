"""Extract MediaPipe body-and-hand landmarks for the keypoint Transformer.

Each frame is stored as 57 two-dimensional points: 15 upper-body/face points
and 21 points for each hand. Coordinates are normalized per video using the
mean shoulder width, shoulder-midpoint-to-nose distance, and mean nose origin.
This adapts the 2023 OpenPose method to MediaPipe; it is not an exact replication.
"""
import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DTW_REPO = PROJECT.parent / "Sign-Language-Recognition--MediaPipe-DTW"
sys.path.insert(0, str(DTW_REPO))
from utils.mediapipe_utils import create_hand_landmarker, mediapipe_detection

VIDEO_TYPES = {".mp4", ".webm", ".mov"}
BODY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16]
DEFAULT_POSE_MODEL = PROJECT.parent / "Medisign-Assist" / "models" / "mediapipe" / "pose_landmarker_lite.task"


def sample_video(path: Path, count: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        return []
    wanted = set(np.linspace(0, frame_count - 1, count).astype(int))
    frames, index = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in wanted:
                frames.append(frame)
            index += 1
    finally:
        cap.release()
    while frames and len(frames) < count:
        frames.append(frames[-1].copy())
    return frames[:count]


def landmark_xy(landmarks, indices=None):
    if not landmarks:
        n = len(indices) if indices is not None else 21
        return np.zeros((n, 2), dtype=np.float32)
    points = np.asarray([[p.x, p.y] for p in landmarks], dtype=np.float32)
    return points[indices] if indices is not None else points


def normalize_sequence(sequence):
    """Normalize to shoulder width and nose origin while preserving missing zeros."""
    data = sequence.copy()
    valid = np.any(data != 0, axis=-1)
    # First 15 rows are the selected MediaPipe pose landmarks.
    nose = data[:, 0]
    left_shoulder, right_shoulder = data[:, 9], data[:, 10]
    shoulder_valid = valid[:, 9] & valid[:, 10]
    nose_valid = valid[:, 0]
    shoulder_widths = np.abs(right_shoulder[:, 0] - left_shoulder[:, 0])[shoulder_valid]
    shoulder_mid_y = (left_shoulder[:, 1] + right_shoulder[:, 1]) / 2
    torso_heights = np.abs(shoulder_mid_y - nose[:, 1])[shoulder_valid & nose_valid]
    scale_x = float(np.mean(shoulder_widths)) if shoulder_widths.size else 0.0
    scale_y = float(np.mean(torso_heights)) if torso_heights.size else 0.0
    if scale_x < 1e-6 or scale_y < 1e-6:
        return data
    origin_x = float(nose[nose_valid, 0].mean()) if nose_valid.any() else 0.0
    origin_y = float(nose[nose_valid, 1].mean()) if nose_valid.any() else 0.0
    data[..., 0] = np.where(valid, (data[..., 0] - origin_x) / scale_x, 0.0)
    data[..., 1] = np.where(valid, (data[..., 1] - origin_y) / scale_y, 0.0)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", default="dataset/WLASL/wlasl50")
    parser.add_argument("--output-dir", default="dataset/WLASL/keypoints_bodyhands50")
    parser.add_argument("--pose-model", default=str(DEFAULT_POSE_MODEL))
    parser.add_argument("--frames-per-video", type=int, default=16)
    args = parser.parse_args()
    video_root, output_root, model_path = Path(args.video_dir), Path(args.output_dir), Path(args.pose_model)
    if not video_root.is_dir():
        raise FileNotFoundError(f"Video directory not found: {video_root}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Pose model not found: {model_path}. Pass --pose-model with pose_landmarker_lite.task.")

    clips = [(label, clip) for label in sorted(video_root.iterdir()) if label.is_dir()
             for clip in sorted(label.iterdir()) if clip.is_file() and clip.suffix.lower() in VIDEO_TYPES]
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    timestamp_ms = 0
    prepared = skipped = 0
    with mp.tasks.vision.PoseLandmarker.create_from_options(pose_options) as pose, create_hand_landmarker() as hands:
        for label, clip in tqdm(clips, desc="Extracting body and hand points"):
            output = output_root / label.name / f"{clip.stem}.npy"
            if output.exists():
                skipped += 1
                continue
            frames = sample_video(clip, args.frames_per_video)
            if not frames:
                print(f"Unreadable, skipped: {clip}")
                continue
            sequence = []
            for frame in frames:
                mirrored_bgr, hand_result = mediapipe_detection(frame, hands, timestamp_ms)
                rgb = cv2.cvtColor(mirrored_bgr, cv2.COLOR_BGR2RGB)
                result = pose.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                )
                timestamp_ms += 40
                pose_points = landmark_xy(result.pose_landmarks[0], BODY_INDICES) if result.pose_landmarks else np.zeros((15, 2), np.float32)
                left = landmark_xy(hand_result.left_hand_landmarks.landmark if hand_result.left_hand_landmarks else None)
                right = landmark_xy(hand_result.right_hand_landmarks.landmark if hand_result.right_hand_landmarks else None)
                sequence.append(np.concatenate((pose_points, left, right), axis=0))
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, normalize_sequence(np.stack(sequence)).astype(np.float32))
            prepared += 1
    print(f"Prepared {prepared} clips; skipped existing: {skipped}; output: {output_root}")


if __name__ == "__main__":
    main()
