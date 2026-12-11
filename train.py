import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from smile import CLASS_NAMES, face_tensor
from model_variants import MODEL_NAMES, build_model, load_variant


class FaceDataset(Dataset):
    def __init__(self, images, labels, augment=False):
        self.images = face_tensor(images)
        self.labels = torch.from_numpy(labels).long()
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augment and torch.rand(()).item() < 0.5:
            image = image.flip(-1)
        return image, self.labels[index]


def split_data(labels, seed):
    indices = np.arange(len(labels))
    train, holdout = train_test_split(
        indices, test_size=0.30, random_state=seed, stratify=labels
    )
    val, test = train_test_split(
        holdout, test_size=0.5, random_state=seed, stratify=labels[holdout]
    )
    return {"train": train, "val": val, "test": test}


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct = 0.0, 0
    predictions = []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            predicted = logits.argmax(dim=1)
            loss_sum += loss.item() * len(labels)
            correct += (predicted == labels).sum().item()
            predictions.extend(predicted.cpu().tolist())
    count = len(loader.dataset)
    return loss_sum / count, correct / count, predictions


def plot_history(history, best_epoch, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split, name in (("train", "Train"), ("val", "Validation")):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history], label=name)
        ax.axvline(best_epoch, color="0.55", linestyle="--", label="Best checkpoint")
        ax.set(xlabel="Epoch", ylabel=metric.title())
        ax.grid(alpha=0.22)
        ax.legend()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_examples(images, labels, ids, output, predictions=None):
    if predictions is None:
        chosen = np.array([np.flatnonzero(labels == k)[:4] for k in (0, 1)]).flatten()
        heading = "GENKI-4K crops from the training split"
    else:
        wrong = np.asarray(predictions) != labels
        chosen = np.concatenate([np.flatnonzero(wrong & (labels == k))[:4] for k in (0, 1)])
        heading = "Misclassified test crops"

    fig, axes = plt.subplots(2, 4, figsize=(8.4, 4.7), layout="constrained")
    fig.suptitle(heading)
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, chosen):
        title = f"{ids[index]:04d} | {CLASS_NAMES[labels[index]]}"
        if predictions is not None:
            title += f"\nPredicted: {CLASS_NAMES[predictions[index]]}"
        ax.imshow(images[index], cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(args.data) as data:
        images, labels, ids = data["faces"], data["labels"], data["ids"]
        raw_counts, skipped = data["raw_counts"], data["skipped"]
        eyes = data["eye_pairs"] if "eye_pairs" in data else None
    if (args.model == "aligned") != (eyes is not None):
        raise ValueError("The aligned model requires crops prepared with --align. Use ordinary crops for other models.")
    splits = split_data(labels, args.seed)
    print(f"Device: {device} | split sizes: { {name: len(idx) for name, idx in splits.items()} }", flush=True)
    loaders = {
        name: DataLoader(FaceDataset(images[idx], labels[idx], augment=name == "train"),
                         batch_size=args.batch_size, shuffle=name == "train")
        for name, idx in splits.items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "smile_cnn.pt"
    model = build_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    best_score, best_epoch = (-1, float("-inf")), 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _ = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_acc, _ = run_epoch(model, loaders["val"], criterion, device)
        score = (val_acc, -val_loss)
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                            val_loss=val_loss, val_accuracy=val_acc))
        print(f"Epoch {epoch:02d} | train {train_loss:.4f}, {train_acc:.2%} | "
              f"val {val_loss:.4f}, {val_acc:.2%}", flush=True)

    model = load_variant(args.model, checkpoint, device)
    test_loss, test_acc, predicted = run_epoch(model, loaders["test"], criterion, device)
    test_indices = splits["test"]
    actual = labels[test_indices]
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    report = classification_report(actual, predicted, labels=[0, 1], target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    summary = dict(
        model=args.model, class_order=CLASS_NAMES, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, device=str(device), parameters=sum(p.numel() for p in model.parameters()),
        raw_class_counts=raw_counts.tolist(), skipped_no_face_by_class=skipped.tolist(),
        split_class_counts={name: np.bincount(labels[idx], minlength=2).tolist()
                            for name, idx in splits.items()},
        best_epoch=best_epoch, best_val_accuracy=best_score[0],
        test_loss=test_loss, test_accuracy=test_acc,
        test_majority_baseline=float(np.bincount(actual).max() / len(actual)),
        confusion_matrix=matrix.tolist(), classification_report=report,
    )
    if eyes is not None:
        has_pair = np.isfinite(eyes[:, 0, 0])
        summary["aligned_counts"] = {name: int(has_pair[idx].sum()) for name, idx in splits.items()}
        correct = np.asarray(predicted) == actual
        summary["test_by_eye_pair"] = {
            name: {"correct": int(correct[mask].sum()), "images": int(mask.sum())}
            for name, mask in (("aligned", has_pair[test_indices]), ("fallback", ~has_pair[test_indices]))
        }
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, best_epoch, args.output / "learning_curves.png")
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title("GENKI-4K held-out test split")
    display.figure_.savefig(args.output / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(display.figure_)
    train_indices = splits["train"]
    plot_examples(images[train_indices], labels[train_indices], ids[train_indices], args.output / "train_examples.png")
    plot_examples(images[test_indices], actual, ids[test_indices], args.output / "test_errors.png", predicted)
    print(f"Best epoch: {best_epoch} | val accuracy: {best_score[0]:.2%}")
    print(f"Test accuracy: {test_acc:.2%} | test loss: {test_loss:.4f}\n{matrix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a smile CNN on GENKI-4K.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, help="Directory for weights, metrics and plots")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", choices=MODEL_NAMES, default="baseline")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        parser.error("Epochs, batch size, threads and learning rate must be positive.")
    if args.output is None:
        args.output = Path("results") if args.model == "baseline" else Path("results/experiments") / args.model
    if args.data is None:
        args.data = Path("data/genki_faces_aligned.npz" if args.model == "aligned" else "data/genki_faces.npz")
    train(args)
