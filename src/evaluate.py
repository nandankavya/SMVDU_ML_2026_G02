"""AI-generated practice. Reproduce the fixed models, saving predictions for diagnostics."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from drift import correct
from linear import linear_predict
from preprocess import load_batches, prepare_split

D = Path(__file__).resolve().parents[1] / "results" / "local"
D.mkdir(exist_ok=True, parents=True)


def predict_batch(history, target_x, t):
    """Predict from earlier labelled batches and current features only."""
    if not 3 <= t <= 10 or set(history) != set(range(1, t)):
        raise ValueError("Training history must contain exactly batches 1 through T-1")
    split = {**history, t: (target_x, None)}
    x, y, z, _ = prepare_split(split, t)
    svm = SVC(C=1, gamma="scale").fit(x, y)
    p = {
        "baseline": np.full(len(z), np.bincount(y).argmax()),
        "lda": LinearDiscriminantAnalysis().fit(x, y).predict(z),
        "rbf_svm": svm.predict(z),
        "corrected": svm.predict(correct(x, z)),
    }
    cases = None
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
    with parallel_backend("threading"):
        bag = BaggingClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=50,
            random_state=42,
            n_jobs=4,
        )
        p["bagging"] = bag.fit(x, y).predict(z)
    p["linear_svm"] = linear_predict(x, y, z)
    return pd.DataFrame(p), cases


def run():
    warnings.simplefilter("error", ConvergenceWarning)
    batches = load_batches()
    for t in range(3, 11):
        history = {i: batches[i] for i in range(1, t)}
        predictions, cases = predict_batch(history, batches[t][0], t)
        # Attach labels only after all methods and diagnostic variants return.
        truth = batches[t][1]
        predictions.insert(0, "truth", truth)
        predictions.to_csv(D / f"predictions{t}.csv", index=False)
        if cases is not None:
            cases["truth"] = truth
            cases.to_csv(D / "diagnostics9.csv", index=False)
        print("Saved predictions for batch", t, flush=True)


if __name__ == "__main__":
    run()
