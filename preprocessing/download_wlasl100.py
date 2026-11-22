"""Download only videos belonging to the 100 largest WLASL gloss classes."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="dataset/WLASL_v0.3.json")
    parser.add_argument("--output", default="dataset/WLASL/raw_videos")
    args = parser.parse_args()
    if shutil.which("yt-dlp") is None:
        raise SystemExit("yt-dlp is required. Install it with: brew install yt-dlp")
    metadata = Path(args.metadata)
    if not metadata.is_file():
        raise SystemExit(f"Metadata file not found: {metadata}")
    records = json.loads(metadata.read_text(encoding="utf-8"))
    selected = sorted(records, key=lambda row: len(row["instances"]), reverse=True)[:100]
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    videos = {str(instance["video_id"]): instance["url"]
              for row in selected for instance in row["instances"]}
    print(f"Selected {len(selected)} glosses and {len(videos)} unique video IDs.")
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
