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
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")

    rng = random.Random(args.seed)
    labels, train, validation, test, excluded = [], [], [], [], []
    for label_dir in sorted(Path(args.frame_dir).iterdir()):
        if not label_dir.is_dir():
            continue
        ids = sorted(path.stem for path in label_dir.glob("*.pt"))
        if not ids:
            continue
        labels.append(label_dir.name)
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
