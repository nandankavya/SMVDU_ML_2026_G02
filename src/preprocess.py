"""Local practice script for UCI 224. AI-authored. No models or test scores."""

from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data" / "Dataset"


def load_batches(folder=DATA):
    """Read the original one-based feature indices in chronological order."""
    batches = {}
    for number in range(1, 11):
        path = Path(folder) / f"batch{number}.dat"
        matrix, labels = load_svmlight_file(str(path), zero_based=False, n_features=128)
        # The UCI files explicitly record every sensor feature, including zeros.
        if not len(labels) or np.any(np.diff(matrix.indptr) != 128):
            raise ValueError(f"{path}: missing rows or incomplete feature indices")
        if not np.isfinite(matrix.data).all():
            raise ValueError(f"{path}: non-finite sensor reading")
        if not np.isin(labels, np.arange(1, 7)).all():
            raise ValueError(f"{path}: expected gas IDs from 1 through 6")
        batches[number] = matrix.toarray(), labels.astype(int)
    if sum(len(y) for _, y in batches.values()) != 13910:
        raise ValueError("Expected 13,910 readings across the ten UCI batches")
    return batches


def prepare_split(batches, target):
    """Return scaled training features, training labels, target features and scaler."""
    if target not in range(3, 11):
        raise ValueError("Target batch must be 3 through 10")
    history = [batches[i] for i in range(1, target)]
    train_x = np.vstack([x for x, _ in history])
    train_y = np.concatenate([y for _, y in history])
    scaler = StandardScaler().fit(train_x)
    return (
        scaler.transform(train_x),
        train_y,
        scaler.transform(batches[target][0]),
        scaler,
    )


if __name__ == "__main__":
    batches = load_batches()
    print("Batch sizes:", {i: len(x) for i, (x, _) in batches.items()})
    print("Target  Train rows  Target rows  Features")
    for target in range(3, 11):
        train, labels, test, scaler = prepare_split(batches, target)
        if not (np.isfinite(train).all() and np.isfinite(test).all()):
            raise ValueError(f"Non-finite output for batch {target}")
        np.testing.assert_allclose(train.mean(axis=0), 0, atol=1e-8)
        print(f"{target:6}  {len(labels):10}  {len(test):11}  {train.shape[1]:8}")
