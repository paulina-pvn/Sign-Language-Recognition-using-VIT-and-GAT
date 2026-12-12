"""Create a reproducible, video-level train/test manifest from cached samples."""
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--wlasl-metadata",
        help="Use the official WLASL train/val/test assignments from WLASL_v0.3.json",
    )
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")

    rng = random.Random(args.seed)
    official_split = {}
    if args.wlasl_metadata:
        metadata = json.loads(Path(args.wlasl_metadata).read_text(encoding="utf-8"))
        official_split = {
            (entry["gloss"], str(instance["video_id"])): instance["split"]
            for entry in metadata
            for instance in entry["instances"]
            if instance.get("split") in {"train", "val", "test"}
        }

    labels, train, validation, test, excluded = [], [], [], [], []
    for label_dir in sorted(Path(args.frame_dir).iterdir()):
        if not label_dir.is_dir():
            continue
        ids = sorted(path.stem for path in label_dir.glob("*.pt"))
        if not ids:
            continue
        labels.append(label_dir.name)
        if args.wlasl_metadata:
            for video_id in ids:
                split = official_split.get((label_dir.name, video_id))
                if split is None:
                    raise ValueError(
                        f"No official WLASL split for cached clip {label_dir.name}/{video_id}"
                    )
                item = {"label": label_dir.name, "video_id": video_id}
                {"train": train, "val": validation, "test": test}[split].append(item)
            continue

        rng.shuffle(ids)
        if len(ids) < 2:
            train.extend({"label": label_dir.name, "video_id": item} for item in ids)
            excluded.append(label_dir.name)
            continue
        test_count = max(1, round(len(ids) * args.test_fraction))
        test_count = min(test_count, len(ids) - 1)
        test_ids = ids[:test_count]
        remaining = ids[test_count:]
        val_count = 1 if len(remaining) >= 3 else 0
        validation.extend({"label": label_dir.name, "video_id": item} for item in remaining[:val_count])
        train.extend({"label": label_dir.name, "video_id": item} for item in remaining[val_count:])
        test.extend({"label": label_dir.name, "video_id": item} for item in test_ids)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "seed": args.seed,
        "split_strategy": "official_wlasl" if args.wlasl_metadata else "stratified_random_by_video",
        "source_metadata": args.wlasl_metadata,
        "test_fraction_requested": args.test_fraction,
        "labels": labels,
        "train": train,
        "validation": validation,
        "test": test,
        "single_sample_labels_without_test": excluded,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Train: {len(train)} videos; validation: {len(validation)} videos; test: {len(test)} videos")
    if excluded:
        print("No independent test video for these single-sample labels: " + ", ".join(excluded))
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()
