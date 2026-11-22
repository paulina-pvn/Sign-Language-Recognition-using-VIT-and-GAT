"""Download only videos belonging to the 100 largest WLASL gloss classes."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="dataset/WLASL/WLASL_v0.3.json")
    parser.add_argument("--output", default="dataset/WLASL/raw_videos")
    parser.add_argument("--num-classes", type=int, default=20,
                        help="Number of most frequent glosses to download (default: 20)")
    parser.add_argument("--max-videos", type=int,
                        help="Optional cap for a small storage pilot")
    parser.add_argument("--plan-only", action="store_true",
                        help="List the selected classes and clip count without downloading")
    args = parser.parse_args()
    if args.num_classes < 1:
        parser.error("--num-classes must be at least 1")
    if not args.plan_only and shutil.which("yt-dlp") is None:
        raise SystemExit("yt-dlp is required. Install it with: brew install yt-dlp")
    metadata = Path(args.metadata)
    if not metadata.is_file():
        raise SystemExit(f"Metadata file not found: {metadata}")
    records = json.loads(metadata.read_text(encoding="utf-8"))
    selected = sorted(records, key=lambda row: len(row["instances"]), reverse=True)[:args.num_classes]
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    videos = {str(instance["video_id"]): instance["url"]
              for row in selected for instance in row["instances"]}
    if args.max_videos is not None:
        if args.max_videos < 1:
            parser.error("--max-videos must be at least 1")
        # Round-robin over glosses so a small storage pilot is representative.
        balanced = {}
        for index in range(max((len(row["instances"]) for row in selected), default=0)):
            for row in selected:
                if index < len(row["instances"]):
                    instance = row["instances"][index]
                    balanced.setdefault(str(instance["video_id"]), instance["url"])
                    if len(balanced) >= args.max_videos:
                        break
            if len(balanced) >= args.max_videos:
                break
        videos = balanced
    print(f"Selected {len(selected)} glosses and {len(videos)} unique video IDs.")
    print("Glosses: " + ", ".join(row["gloss"] for row in selected))
    if args.plan_only:
        return
    for number, (video_id, url) in enumerate(videos.items(), 1):
        if any(destination.glob(video_id + ".*")):
            continue
        print(f"[{number}/{len(videos)}] {video_id}")
        subprocess.run([
            "yt-dlp", "--no-playlist", "--merge-output-format", "mp4",
            "-o", str(destination / (video_id + ".%(ext)s")), url,
        ], check=False)
    print(f"Downloaded files are in: {destination}")


if __name__ == "__main__":
    main()
