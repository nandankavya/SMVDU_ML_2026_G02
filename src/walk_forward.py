"""Expanding outer training windows with one historical validation batch."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from drift import correct
from linear import linear_predict
from preprocess import load_batches

OUT = Path(__file__).resolve().parents[1] / "results"
LABELS = np.arange(1, 7)


def score(y, p):
    return accuracy_score(y, p), f1_score(
        y, p, labels=LABELS, average="macro", zero_division=0
    )


def scale(history, target_x, t):
    if set(history) != set(range(1, t)) or t < 2:
        raise ValueError("Expected exactly batches 1 through T-1")
    x = np.vstack([history[i][0] for i in range(1, t)])
    y = np.concatenate([history[i][1] for i in range(1, t)])
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), y, scaler.transform(target_x)


def fold(history, target_x, t):
    if not 3 <= t <= 10 or set(history) != set(range(1, t)):
        raise ValueError("Invalid outer history")
    val_x, val_y = history[t - 1]
    inner = {i: history[i] for i in range(1, t - 1)}
    x, y, z = scale(inner, val_x, t - 1)
    grid = []
    for c in (0.1, 1.0, 10.0):
        trials = {
            "linear_svm": linear_predict(x, y, z, c),
            "rbf_svm": SVC(C=c, gamma="scale").fit(x, y).predict(z),
        }
        for name, pred in trials.items():
            grid.append((t, t - 2, t - 1, name, c, *score(val_y, pred)))
    chosen = {}
    for name in ("linear_svm", "rbf_svm"):
        candidates = [r for r in grid if r[3] == name]
        chosen[name] = max(candidates, key=lambda r: (r[-1], -r[4]))[4]
    # Keep the RBF pair identical except for target alignment.
    chosen["corrected"] = chosen["rbf_svm"]
    x, y, z = scale(history, target_x, t)
    model = SVC(C=chosen["rbf_svm"], gamma="scale").fit(x, y)
    return (
        grid,
        chosen,
        {
            "linear_svm": linear_predict(x, y, z, chosen["linear_svm"]),
            "rbf_svm": model.predict(z),
            "corrected": model.predict(correct(x, z)),
        },
    )


def main():
    batches = load_batches()
    grid, rows, counts = [], [], []
    (OUT / "local").mkdir(exist_ok=True)
    for t in range(3, 11):
        history = {i: batches[i] for i in range(1, t)}
        trials, chosen, predictions = fold(history, batches[t][0], t)
        grid.extend(trials)
        truth = batches[t][1]
        pd.DataFrame(dict(truth=truth, **predictions)).to_csv(
            OUT / "local" / f"walk{t}.csv", index=False
        )
        for name, pred in predictions.items():
            rows.append((t, name, chosen[name], *score(truth, pred)))
            matrix = confusion_matrix(truth, pred, labels=LABELS)
            for gas, row in zip(LABELS, matrix):
                counts.append((t, name, gas, *row))
        print(t, chosen, flush=True)
    for data, filename, columns in [
        (grid, "walk_grid", "batch train_end validation model C accuracy macro_f1"),
        (rows, "walk_scores", "batch model C accuracy macro_f1"),
        (counts, "walk_counts", "batch model actual p1 p2 p3 p4 p5 p6"),
    ]:
        pd.DataFrame(data, columns=columns.split()).to_csv(
            OUT / f"{filename}.csv", index=False
        )


if __name__ == "__main__":
    main()
