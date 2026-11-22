"""Trim downloaded WLASL source videos to annotated sign intervals."""
import argparse
import json
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="dataset/WLASL/WLASL_v0.3.json")
    parser.add_argument("--raw-dir", default="dataset/WLASL/raw_videos")
    parser.add_argument("--output-dir", default="dataset/WLASL/wlasl100")
    parser.add_argument("--num-classes", type=int, default=20)
    args = parser.parse_args()
    records = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    selected = sorted(records, key=lambda row: len(row["instances"]), reverse=True)[:args.num_classes]
    raw_dir, out_dir = Path(args.raw_dir), Path(args.output_dir)
    done = missing = failed = 0
    for row in selected:
        label = row["gloss"]
        for item in row["instances"]:
            video_id = str(item["video_id"])
            destination = out_dir / label / f"{video_id}.mp4"
            if destination.exists():
                done += 1
                continue
            source = next(iter(raw_dir.glob(video_id + ".*")), None)
            if source is None:
                missing += 1
                continue
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                failed += 1
                cap.release()
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            start = max(0, int(item.get("frame_start", 1)) - 1)
            end = int(item.get("frame_end", -1)) - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            ok, frame = cap.read()
            if not ok:
                failed += 1
                cap.release()
                continue
            height, width = frame.shape[:2]
            destination.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            index = start
            while ok and (end < 0 or index <= end):
                writer.write(frame)
                index += 1
                ok, frame = cap.read()
            writer.release()
            cap.release()
            if destination.stat().st_size == 0:
                destination.unlink(missing_ok=True)
                failed += 1
            else:
                done += 1
    print(f"Prepared clips: {done}; missing source videos: {missing}; unreadable/empty: {failed}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
