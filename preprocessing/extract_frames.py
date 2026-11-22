import cv2
import numpy as np
from pathlib import Path
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", default="dataset/WLASL/wlasl5")
    parser.add_argument("--frame-dir", default="dataset/WLASL/frames")
    args = parser.parse_args()
    dataset_dir, frame_dir = Path(args.video_dir), Path(args.frame_dir)
    num_frames = 16
    for label_path in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        label = label_path.name
        for video_path in sorted(p for p in label_path.iterdir() if p.suffix.lower() == ".mp4"):
            save_dir = frame_dir / label / video_path.stem
            save_dir.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(video_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                cap.release()
                continue
            selected = set(np.linspace(0, total - 1, num_frames).astype(int))
            frame_id = 0
            index = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if index in selected:
                    cv2.imwrite(str(save_dir / f"{frame_id}.jpg"), frame)
                    frame_id += 1
                index += 1
            cap.release()
    print("Frame extraction complete.")

if __name__ == "__main__":
    main()
