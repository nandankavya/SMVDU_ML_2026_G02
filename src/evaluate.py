"""AI-generated practice. Reproduce the fixed models, saving predictions for diagnostics."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from drift import correct
from preprocess import load_batches, prepare_split

D = Path(__file__).resolve().parents[1] / "results" / "local"
D.mkdir(exist_ok=True, parents=True)


def run():
    warnings.simplefilter("error", ConvergenceWarning)
    batches = load_batches()
    for t in range(3, 11):
        x, y, z, _ = prepare_split(batches, t)
        svm = SVC(C=1, gamma="scale").fit(x, y)
        p = {
            "baseline": np.full(len(z), np.bincount(y).argmax()),
            "lda": LinearDiscriminantAnalysis().fit(x, y).predict(z),
            "rbf_svm": svm.predict(z),
            "corrected": svm.predict(correct(x, z)),
        }
        if t == 9:
            # Post-hoc diagnostics only. Keep original settings and scores unchanged.
            shift = 0.25 * (x.mean(0) - z.mean(0))
            cases = pd.DataFrame(
                {
                    "raw": p["rbf_svm"],
                    "full": p["corrected"],
                    "mean_only": svm.predict(z + shift),
                    "cov_only": svm.predict(correct(x, z) - shift),
                }
            )
            cases["truth"] = batches[t][1]
            cases.to_csv(D / "diagnostics9.csv", index=False)
            print("train counts", np.bincount(y), flush=True)
        with parallel_backend("threading"):
            bag = BaggingClassifier(
                estimator=DecisionTreeClassifier(),
                n_estimators=50,
                random_state=42,
                n_jobs=4,
            )
            p["bagging"] = bag.fit(x, y).predict(z)
        print("Fitting LinearSVC", t, flush=True)
        p["linear_svm"] = (
            LinearSVC(C=1, dual=False, random_state=42, max_iter=10000)
            .fit(x, y)
            .predict(z)
        )
        truth = batches[t][1]
        pd.DataFrame(dict(truth=truth, **p)).to_csv(
            D / f"predictions{t}.csv", index=False
        )
        print("Saved predictions for batch", t, flush=True)


if __name__ == "__main__":
    run()
