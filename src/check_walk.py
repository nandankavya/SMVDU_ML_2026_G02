"""Recompute outer scores from published counts and check inner decisions."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    grid = pd.read_csv(OUT / "walk_grid.csv")
    scores = pd.read_csv(OUT / "walk_scores.csv")
    counts = pd.read_csv(OUT / "walk_counts.csv")
    base = pd.read_csv(OUT / "metrics.csv", index_col=0)
    assert (len(grid), len(scores), len(counts)) == (48, 24, 144)
    report = []
    for t, size in enumerate([1586, 161, 197, 2300, 3613, 294, 470, 3600], 3):
        for name in ("linear_svm", "rbf_svm", "corrected"):
            kernel = "rbf_svm" if name == "corrected" else name
            g = grid[(grid.batch == t) & (grid.model == kernel)]
            assert sorted(g.C) == [0.1, 1, 10]
            assert (g.train_end == t - 2).all() and (g.validation == t - 1).all()
            best = g.sort_values(["macro_f1", "C"], ascending=[False, True]).iloc[0]
            s = scores[(scores.batch == t) & (scores.model == name)]
            assert len(s) == 1 and s.iloc[0].C == best.C
            c = counts[(counts.batch == t) & (counts.model == name)].sort_values(
                "actual"
            )
            assert list(c.actual) == list(range(1, 7))
            m = c.iloc[:, 3:].to_numpy()
            assert m.sum() == size and (m >= 0).all()
            acc = m.trace() / size
            f1 = (2 * m.diagonal() / np.maximum(1, m.sum(0) + m.sum(1))).mean()
            np.testing.assert_allclose(
                [acc, f1], s.iloc[0][["accuracy", "macro_f1"]].to_numpy(float)
            )
            old = base.loc[str(t)]
            a, f = old[name + "_accuracy"], old[name + "_macro_f1"]
            if best.C == 1:
                np.testing.assert_allclose([a, f], [acc, f1])
            report.append([t, name, best.C, a, acc, (acc - a) * 100, f, f1, f1 - f])
    df = pd.DataFrame(
        report,
        columns=[
            "batch",
            "model",
            "C",
            "fixed_acc",
            "tuned_acc",
            "delta_pp",
            "fixed_f1",
            "tuned_f1",
            "delta_f1",
        ],
    )
    df.to_csv(OUT / "walk_comparison.csv", index=False, float_format="%.10f")
    for start in (3, 8):
        print(f"Batches {start} to 10")
        print(df[df.batch >= start].groupby("model")[df.columns[3:]].mean().to_string())


if __name__ == "__main__":
    main()
