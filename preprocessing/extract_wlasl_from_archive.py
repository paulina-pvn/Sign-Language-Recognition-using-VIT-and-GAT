"""Extract videos for the most frequent WLASL glosses from a Kaggle ZIP."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--num-classes", type=int, default=50)
    parser.add_argument("--raw-dir", default="dataset/WLASL/raw_videos50")
    parser.add_argument("--metadata-out", default="dataset/WLASL/WLASL_v0.3_50.json")
    args = parser.parse_args()
    if args.num_classes < 1:
        parser.error("--num-classes must be at least 1")

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_out = Path(args.metadata_out)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(args.archive) as archive:
        metadata_name = "wlasl-complete/WLASL_v0.3.json"
        records = json.loads(archive.read(metadata_name))
        selected = sorted(records, key=lambda row: len(row["instances"]), reverse=True)[:args.num_classes]
        ids = {str(instance["video_id"]) for row in selected for instance in row["instances"]}
        videos = [name for name in archive.namelist()
                  if name.startswith("wlasl-complete/videos/") and name.lower().endswith(".mp4")
                  and Path(name).stem in ids]
        found = set()
        for number, name in enumerate(videos, 1):
            target = raw_dir / Path(name).name
            if not target.exists():
                with archive.open(name) as source, target.open("wb") as destination:
                    while chunk := source.read(1024 * 1024):
                        destination.write(chunk)
            found.add(target.stem)
            if number % 100 == 0 or number == len(videos):
                print(f"Extracted/kept {number}/{len(videos)} source videos")

    metadata_out.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
    requested = len(ids)
    print(f"Selected {len(selected)} glosses; archive contains {len(found)}/{requested} requested videos.")
    print("Glosses: " + ", ".join(row["gloss"] for row in selected))
    print(f"Raw videos: {raw_dir}; metadata: {metadata_out}")


if __name__ == "__main__":
    main()
