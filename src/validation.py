"""Retrospective practice diagnostic. Read only batches 1 and 2."""

import csv
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from preprocess import DATA


def historical_split():
    def read(batch):
        x, y = load_svmlight_file(
            str(DATA / f"batch{batch}.dat"), n_features=128, zero_based=False
        )
        return x.toarray(), y

    x, y = read(1)
    z, target = read(2)
    assert x.shape == (445, 128) and z.shape == (1244, 128)
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), y, scaler.transform(z), target


def main():
    warnings.simplefilter("error", ConvergenceWarning)
    x, y, z, target = historical_split()
    rows = []
    for kernel in ("linear", "rbf"):
        for c in (0.1, 1.0, 10.0):
            model = (
                LinearSVC(C=c, dual=False, random_state=42, max_iter=100000)
                if kernel == "linear"
                else SVC(kernel="rbf", C=c, gamma="scale")
            )
            pred = model.fit(x, y).predict(z)
            rows.append(
                [
                    kernel,
                    c,
                    accuracy_score(target, pred),
                    f1_score(
                        target,
                        pred,
                        labels=np.arange(1, 7),
                        average="macro",
                        zero_division=0,
                    ),
                ]
            )
        # Resolve ties in favour of the lower C. No evaluation on batches 3-10.
        print("Highest validation macro F1:", max(rows[-3:], key=lambda r: r[3]))
    out = Path(__file__).resolve().parents[1] / "results" / "validation.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "C", "batch2_accuracy", "batch2_macro_f1"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
