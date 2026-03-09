"""
Editable Iris autoresearch training script.
Usage:
    uv run train.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np

warnings.filterwarnings(
    "ignore",
    message=r".*joblib will operate in serial mode.*",
    category=UserWarning,
)

from prepare import (
    DEFAULT_OUTPUT_DIR,
    TIME_BUDGET,
    classification_accuracy,
    cross_entropy_loss,
    get_peak_memory_mb,
    load_prepared_data,
    one_hot,
    save_confusion_plot,
    save_training_curves,
)


# ---------------------------------------------------------------------------
# Baseline knobs. Codex is expected to modify only this file.
# ---------------------------------------------------------------------------

SEED = 42
HIDDEN_SIZE = 12
LEARNING_RATE = 0.05
WEIGHT_SCALE = 0.35
L2_REG = 0.0005
MAX_EPOCHS = 1_000_000
REPORT_EVERY = 5_000


@dataclass
class TrainingState:
    epoch: int = 0
    steps: int = 0


class SimpleNeuralNetwork:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, WEIGHT_SCALE, size=(input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = rng.normal(0.0, WEIGHT_SCALE, size=(hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

    @staticmethod
    def relu(values: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, values)

    @staticmethod
    def relu_derivative(values: np.ndarray) -> np.ndarray:
        return (values > 0.0).astype(np.float64)

    @staticmethod
    def softmax(values: np.ndarray) -> np.ndarray:
        shifted = values - np.max(values, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def forward(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = features @ self.w1 + self.b1
        hidden = self.relu(z1)
        logits = hidden @ self.w2 + self.b2
        probabilities = self.softmax(logits)
        return z1, hidden, probabilities

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        _, _, probabilities = self.forward(features)
        return probabilities

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(features), axis=1)

    def parameter_count(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> tuple[dict[str, list[float]], TrainingState]:
        state = TrainingState()
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }
        targets = one_hot(y_train, self.b2.shape[1])
        train_start = time.perf_counter()

        for epoch in range(1, MAX_EPOCHS + 1):
            if time.perf_counter() - train_start >= TIME_BUDGET:
                break

            z1, hidden, train_probabilities = self.forward(x_train)
            train_loss = cross_entropy_loss(train_probabilities, y_train)
            train_loss += 0.5 * L2_REG * (np.sum(self.w1 ** 2) + np.sum(self.w2 ** 2))

            sample_count = x_train.shape[0]
            dz2 = (train_probabilities - targets) / sample_count
            dw2 = hidden.T @ dz2 + L2_REG * self.w2
            db2 = np.sum(dz2, axis=0, keepdims=True)

            dz1 = (dz2 @ self.w2.T) * self.relu_derivative(z1)
            dw1 = x_train.T @ dz1 + L2_REG * self.w1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            self.w2 -= LEARNING_RATE * dw2
            self.b2 -= LEARNING_RATE * db2
            self.w1 -= LEARNING_RATE * dw1
            self.b1 -= LEARNING_RATE * db1

            val_probabilities = self.predict_proba(x_val)
            train_accuracy = classification_accuracy(train_probabilities, y_train)
            val_loss = cross_entropy_loss(val_probabilities, y_val)
            val_accuracy = classification_accuracy(val_probabilities, y_val)

            history["train_loss"].append(float(train_loss))
            history["train_accuracy"].append(float(train_accuracy))
            history["val_loss"].append(float(val_loss))
            history["val_accuracy"].append(float(val_accuracy))

            state.epoch = epoch
            state.steps += 1

            if epoch == 1 or epoch % REPORT_EVERY == 0:
                print(
                    f"epoch={epoch:6d} "
                    f"train_loss={train_loss:.6f} "
                    f"train_accuracy={train_accuracy:.3f} "
                    f"val_loss={val_loss:.6f} "
                    f"val_accuracy={val_accuracy:.3f}"
                )

        return history, state


def main() -> None:
    total_start = time.perf_counter()
    data = load_prepared_data()

    network = SimpleNeuralNetwork(
        input_size=data.x_train.shape[1],
        hidden_size=HIDDEN_SIZE,
        output_size=len(data.class_names),
        seed=SEED,
    )

    training_start = time.perf_counter()
    history, state = network.train(data.x_train, data.y_train, data.x_val, data.y_val)
    training_seconds = time.perf_counter() - training_start

    val_probabilities = network.predict_proba(data.x_val)
    test_probabilities = network.predict_proba(data.x_test)
    val_loss = cross_entropy_loss(val_probabilities, data.y_val)
    val_accuracy = classification_accuracy(val_probabilities, data.y_val)
    test_accuracy = classification_accuracy(test_probabilities, data.y_test)

    output_dir = Path(DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    curves_path = output_dir / "training_curves.png"
    confusion_path = output_dir / "confusion_matrix.png"
    save_training_curves(history, curves_path)
    save_confusion_plot(
        data.y_test,
        network.predict(data.x_test),
        data.class_names,
        confusion_path,
    )

    total_seconds = time.perf_counter() - total_start
    peak_memory_mb = get_peak_memory_mb()

    print("---")
    print(f"val_loss:         {val_loss:.6f}")
    print(f"val_accuracy:     {val_accuracy:.6f}")
    print(f"test_accuracy:    {test_accuracy:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_memory_mb:   {peak_memory_mb:.1f}")
    print(f"num_steps:        {state.steps}")
    print(f"num_params:       {network.parameter_count()}")
    print(f"hidden_size:      {HIDDEN_SIZE}")
    print(f"curves_path:      {curves_path}")
    print(f"confusion_path:   {confusion_path}")


if __name__ == "__main__":
    main()
