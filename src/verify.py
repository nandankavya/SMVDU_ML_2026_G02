"""Check the public aggregate tables without access to raw observations."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
SIZES = [1586, 161, 197, 2300, 3613, 294, 470, 3600]
MODELS = ["baseline", "lda", "linear_svm", "rbf_svm", "bagging", "corrected"]


def main():
    counts = pd.read_csv(ROOT / "counts.csv")
    metrics = pd.read_csv(ROOT / "metrics.csv", index_col=0)
    paired = pd.read_csv(ROOT / "paired.csv", index_col=0)
    assert len(counts) == 288
    for t, n in enumerate(SIZES, 3):
        correct = {}
        for model in MODELS:
            c = counts[(counts.batch == t) & (counts.model == model)].set_index(
                "actual"
            )
            c = c.drop(columns=["batch", "model"])
            assert list(c.index) == list(c.columns) and c.shape == (6, 6)
            m = c.to_numpy()
            assert (m >= 0).all() and m.sum() == n
            if model == "baseline":
                support = m.sum(1)
            np.testing.assert_array_equal(m.sum(1), support)
            correct[model] = m.trace()
            denom = m.sum(0) + m.sum(1)
            f = np.divide(2 * m.diagonal(), denom, out=np.zeros(6), where=denom != 0)
            np.testing.assert_allclose(
                [m.trace() / n, f.mean()],
                metrics.loc[str(t), [model + "_accuracy", model + "_macro_f1"]],
                atol=1e-12,
            )
        r = paired.loc[t]
        assert (
            r.n == n
            and correct["corrected"] - correct["rbf_svm"] == r.net == r.fixed - r.broken
        )
    for label, start in [("Mean", 3), ("Mean 8-10", 8)]:
        np.testing.assert_allclose(
            metrics.loc[label], metrics.loc[[str(t) for t in range(start, 11)]].mean()
        )
    changes = pd.read_csv(ROOT / "changes9.csv")
    assert (
        changes.loc[changes.truth == changes.raw, "count"].sum()
        == paired.loc[9, "broken"]
    )
    assert (
        changes.loc[changes.truth == changes.full, "count"].sum()
        == paired.loc[9, "fixed"]
    )
    validation = pd.read_csv(ROOT / "validation.csv")
    readme = (ROOT.parent / "README.md").read_text()
    for key, name in [("linear", "Linear SVM"), ("rbf", "RBF SVM")]:
        rows = validation[validation.model == key].sort_values("C")
        np.testing.assert_allclose(rows.C, [0.1, 1, 10])
        scores = " | ".join(f"{v:.4f}" for v in rows.batch2_macro_f1)
        assert f"| {name} | {scores} |" in readme.replace("**", ""), name
    print("Checked all six validation scores against README.")
    print("Verified 48 confusion matrices, both score means, and paired changes.")


if __name__ == "__main__":
    main()
