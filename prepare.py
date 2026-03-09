"""
Fixed data preparation and evaluation utilities for Iris autoresearch.

Usage:
    python prepare.py
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
from dataclasses import dataclass
from pathlib import Path
import warnings

import matplotlib
import numpy as np

warnings.filterwarnings(
    "ignore",
    message=r".*joblib will operate in serial mode.*",
    category=UserWarning,
)

from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Fixed experiment constants
# ---------------------------------------------------------------------------

SEED = 42
TIME_BUDGET = 15.0
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.20
TEST_FRACTION = 0.10
AUGMENT_COPIES = 1
AUGMENT_NOISE_STD = 0.05
CACHE_DIR = Path(os.environ.get("IRIS_AUTORESEARCH_CACHE", ".iris_cache")).expanduser().resolve()
DATA_PATH = CACHE_DIR / "iris_prepared.npz"
DEFAULT_OUTPUT_DIR = Path("iris_outputs")


@dataclass(frozen=True)
class PreparedData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    class_names: np.ndarray


def augment_training_data(
    features: np.ndarray,
    labels: np.ndarray,
    num_copies: int,
    noise_std: float,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    if num_copies <= 0 or noise_std <= 0.0:
        return features, labels

    rng = np.random.default_rng(seed)
    augmented_features = [features]
    augmented_labels = [labels]

    for _ in range(num_copies):
        noise = rng.normal(0.0, noise_std, size=features.shape)
        augmented_features.append(features + noise)
        augmented_labels.append(labels.copy())

    return np.vstack(augmented_features), np.concatenate(augmented_labels)


def prepare_data(
    force: bool = False,
) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and not force:
        return DATA_PATH

    iris = load_iris()
    features = iris.data.astype(np.float64)
    labels = iris.target.astype(np.int64)

    x_train, x_temp, y_train, y_temp = train_test_split(
        features,
        labels,
        train_size=TRAIN_FRACTION,
        random_state=SEED,
        stratify=labels,
    )
    val_ratio_within_temp = VAL_FRACTION / (VAL_FRACTION + TEST_FRACTION)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        train_size=val_ratio_within_temp,
        random_state=SEED,
        stratify=y_temp,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)
    x_train, y_train = augment_training_data(
        x_train,
        y_train,
        num_copies=AUGMENT_COPIES,
        noise_std=AUGMENT_NOISE_STD,
    )

    np.savez(
        DATA_PATH,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        class_names=iris.target_names,
        augment_copies=np.array(AUGMENT_COPIES, dtype=np.int64),
        augment_noise_std=np.array(AUGMENT_NOISE_STD, dtype=np.float64),
    )
    return DATA_PATH


def load_prepared_data() -> PreparedData:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {DATA_PATH}. Run `uv run prepare.py` first."
        )

    with np.load(DATA_PATH, allow_pickle=False) as data:
        return PreparedData(
            x_train=data["x_train"],
            y_train=data["y_train"],
            x_val=data["x_val"],
            y_val=data["y_val"],
            x_test=data["x_test"],
            y_test=data["y_test"],
            class_names=data["class_names"],
        )


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    encoded = np.zeros((labels.shape[0], num_classes), dtype=np.float64)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded


def cross_entropy_loss(probabilities: np.ndarray, labels: np.ndarray) -> float:
    targets = one_hot(labels, probabilities.shape[1])
    clipped = np.clip(probabilities, 1e-9, 1.0)
    return float(-np.mean(np.sum(targets * np.log(clipped), axis=1)))


def classification_accuracy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    predictions = np.argmax(probabilities, axis=1)
    return float(np.mean(predictions == labels))


def save_training_curves(history: dict[str, list[float]], output_path: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_accuracy"], label="train")
    axes[1].plot(epochs, history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_confusion_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
    output_path: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_title("Test Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(np.arange(len(class_names)), labels=class_names, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(class_names)), labels=class_names)

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, matrix[row, col], ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def get_peak_memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage / (1024 * 1024))
    return float(usage / 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the Iris autoresearch dataset.")
    parser.add_argument("--force", action="store_true", help="Regenerate the cached split.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = prepare_data(force=args.force)
    data = load_prepared_data()
    print(f"Prepared dataset written to: {output_path}")
    print(
        "Split sizes: "
        f"train={data.x_train.shape[0]} "
        f"val={data.x_val.shape[0]} "
        f"test={data.x_test.shape[0]}"
    )
    print(
        "Augmentation: "
        f"copies={AUGMENT_COPIES} "
        f"noise_std={AUGMENT_NOISE_STD:.3f}"
    )
    print(f"Time budget per training run: {TIME_BUDGET:.1f}s")


if __name__ == "__main__":
    main()
