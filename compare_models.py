import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from model_variants import MODEL_NAMES, mouth_crop
from face_alignment import DETECTION_SIZE, TARGET_EYE_CENTER, TARGET_EYE_DISTANCE
from train import split_data


EXPERIMENTS = Path("results/experiments")


def summarize_models(directory):
    rows = []
    settings = ("seed", "epochs", "batch_size", "learning_rate", "device", "split_class_counts")
    reference = None
    for key, name in MODEL_NAMES.items():
        metrics = json.loads((directory / key / "metrics.json").read_text(encoding="utf-8"))
        current = {field: metrics[field] for field in settings}
        if metrics["model"] != key or (reference is not None and current != reference):
            raise ValueError("The experiment must use the same settings and split for every model.")
        reference = current
        matrix = metrics["confusion_matrix"]
        rows.append(dict(model=name, parameters=metrics["parameters"], best_epoch=metrics["best_epoch"],
                         validation_accuracy=round(100 * metrics["best_val_accuracy"], 2),
                         test_accuracy=round(100 * metrics["test_accuracy"], 2),
                         correct=matrix[0][0] + matrix[1][1], test_images=sum(map(sum, matrix)),
                         macro_f1=round(100 * metrics["classification_report"]["macro avg"]["f1-score"], 2),
                         missed_smiles=matrix[1][0], false_smiles=matrix[0][1]))

    with (directory / "model_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(10.2, 3.55), layout="constrained")
    ax.axis("off")
    columns = ("Model", "Parameters", "Best epoch", "Validation", "Test", "Macro F1", "Correct")
    cells = [[row["model"], f"{row['parameters']:,}", row["best_epoch"],
              f"{row['validation_accuracy']:.2f}%", f"{row['test_accuracy']:.2f}%", f"{row['macro_f1']:.2f}%",
              f"{row['correct']}/{row['test_images']}"] for row in rows]
    table = ax.table(cellText=cells, colLabels=columns, cellLoc="center", loc="center",
                     colWidths=(0.29, 0.12, 0.11, 0.13, 0.11, 0.12, 0.12))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.0)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#e1e7ef")
        if r == 0:
            cell.set_facecolor("#214b65")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#f0f5f9" if r % 2 else "white")
    ax.set_title("GENKI-4K model comparison", fontweight="bold", pad=0)
    ax.text(0.5, 0.09, f"Same split, {reference['epochs']} epochs per model, best checkpoint chosen by validation",
            transform=ax.transAxes, ha="center", color="#4b5c6b", fontsize=10)
    fig.savefig(directory / "model_comparison.png", dpi=170)
    plt.close(fig)
    return reference["seed"]


def show_mouth_region(directory, seed):
    with np.load("data/genki_faces.npz") as data:
        faces, labels = data["faces"], data["labels"]
    train = split_data(labels, seed)["train"]
    sample = faces[train[labels[train] == 1][0]]
    mouth = mouth_crop(sample)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6), layout="constrained")
    for ax, image, title in zip(axes, (sample, mouth), ("Full face (48 x 48)", "Lower-face crop (24 x 32)")):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    axes[0].add_patch(Rectangle((7.5, 22.5), 32, 24, fill=False, color="#29da8a", linewidth=2))
    fig.savefig(directory / "mouth_region.png", dpi=160)
    plt.close(fig)


def show_alignment(directory, seed):
    with np.load("data/genki_faces.npz") as raw, np.load("data/genki_faces_aligned.npz") as aligned:
        if not all(np.array_equal(raw[key], aligned[key]) for key in ("ids", "labels")):
            raise ValueError("The original and aligned datasets must have identical IDs and labels.")
        eyes = aligned["eye_pairs"]
        train = split_data(raw["labels"], seed)["train"]
        candidates = train[np.isfinite(eyes[train, 0, 0])]
        if not candidates.size:
            raise ValueError("No eye pairs are available to illustrate alignment.")
        offsets = eyes[candidates, 1] - eyes[candidates, 0]
        angles = np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0]))
        index = candidates[np.argmin(abs(abs(angles) - 14))]
        before, after = raw["faces"][index], aligned["faces"][index]
        source_eyes = (eyes[index] + 0.5) * before.shape[0] / DETECTION_SIZE - 0.5
        cx, cy = TARGET_EYE_CENTER
        target_eyes = np.array([(cx - TARGET_EYE_DISTANCE / 2, cy), (cx + TARGET_EYE_DISTANCE / 2, cy)])
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.5), layout="constrained")
        for ax, image, points, title in zip(axes, (before, after), (source_eyes, target_eyes),
                                            ("Original crop", "Aligned crop")):
            ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.plot(points[:, 0], points[:, 1], "o-", color="#37e596", markersize=4, linewidth=1.6)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"Eye-based alignment | Training image {raw['ids'][index]:04d}")
        fig.savefig(directory / "face_alignment.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    seed = summarize_models(EXPERIMENTS)
    show_mouth_region(EXPERIMENTS, seed)
    show_alignment(EXPERIMENTS, seed)
