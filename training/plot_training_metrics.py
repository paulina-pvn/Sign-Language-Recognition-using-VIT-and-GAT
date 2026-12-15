"""Create train-vs-validation accuracy and loss plots from a metrics CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def optional_float(value):
    return float(value) if value and value.strip() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics_csv", help="CSV written by training.train")
    parser.add_argument("--output-dir", help="Directory for PNG plots (default: next to the CSV)")
    args = parser.parse_args()

    csv_path = Path(args.metrics_csv)
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"No epoch records found in {csv_path}")

    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [optional_float(row.get("train_loss", "")) for row in rows]
    val_loss = [optional_float(row.get("validation_loss", "")) for row in rows]
    train_acc = [100 * value if value is not None else None for value in
                 (optional_float(row.get("train_accuracy", "")) for row in rows)]
    val_acc = [100 * value if value is not None else None for value in
               (optional_float(row.get("validation_accuracy", "")) for row in rows)]
    train_f1 = [100 * value if value is not None else None for value in
                (optional_float(row.get("train_macro_f1", "")) for row in rows)]
    val_f1 = [100 * value if value is not None else None for value in
              (optional_float(row.get("validation_macro_f1", "")) for row in rows)]
    out_dir = Path(args.output_dir) if args.output_dir else csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = csv_path.stem.removesuffix("_metrics")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc, marker="o", label="Entraînement")
    ax.plot(epochs, val_acc, marker="o", label="Validation")
    ax.set(title="Accuracy par epoch", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 100))
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    acc_path = out_dir / f"{stem}_accuracy.png"
    fig.savefig(acc_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, marker="o", label="Entraînement")
    ax.plot(epochs, val_loss, marker="o", label="Validation")
    ax.set(title="Loss par epoch", xlabel="Epoch", ylabel="Loss")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    loss_path = out_dir / f"{stem}_loss.png"
    fig.savefig(loss_path, dpi=160)
    plt.close(fig)

    print(f"Accuracy plot: {acc_path}")
    print(f"Loss plot: {loss_path}")

    if any(value is not None for value in train_f1 + val_f1):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, train_f1, marker="o", label="Entraînement")
        ax.plot(epochs, val_f1, marker="o", label="Validation")
        ax.set(title="Macro-F1 par epoch", xlabel="Epoch", ylabel="Macro-F1 (%)", ylim=(0, 100))
        ax.set_xticks(epochs)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        f1_path = out_dir / f"{stem}_macro_f1.png"
        fig.savefig(f1_path, dpi=160)
        plt.close(fig)
        print(f"Macro-F1 plot: {f1_path}")


if __name__ == "__main__":
    main()
