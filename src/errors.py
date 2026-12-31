"""Calculate paired prediction changes and class-level diagnostics."""

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from charts import CACHE, D, gases, names


def main():
    metrics = []
    pairs, counts, classes = [], [], []
    for t in range(3, 11):
        df = pd.read_csv(CACHE / f"predictions{t}.csv")
        raw = df.rbf_svm.eq(df.truth)
        adj = df.corrected.eq(df.truth)
        pairs.append(
            [
                t,
                len(df),
                sum(~raw & adj),
                sum(raw & ~adj),
                sum(~raw & ~adj & df.rbf_svm.ne(df.corrected)),
                sum(adj) - sum(raw),
            ]
        )
        row = {}
        for model in names:
            row[model + "_accuracy"] = accuracy_score(df.truth, df[model])
            row[model + "_macro_f1"] = f1_score(
                df.truth,
                df[model],
                labels=range(1, 7),
                average="macro",
                zero_division=0,
            )
            c = confusion_matrix(df.truth, df[model], labels=range(1, 7))
            for i, g in enumerate(gases):
                n = c[i].sum()
                top = c[i].copy()
                top[i] = 0
                classes.append(
                    [
                        t,
                        model,
                        g,
                        n,
                        c[i, i],
                        c[i, i] / n if n else None,
                        gases[top.argmax()] if top.max() else "",
                        top.max(),
                    ]
                )
                counts.append([t, model, g, *c[i]])
        metrics.append(row)
    table = pd.DataFrame(metrics, index=range(3, 11))
    late = table.loc[8:10].mean()
    table.loc["Mean"] = table.mean()
    table.loc["Mean 8-10"] = late
    table.to_csv(D / "metrics.csv", index_label="batch")
    pairs = pd.DataFrame(
        pairs, columns=["batch", "n", "fixed", "broken", "wrong_to_other_wrong", "net"]
    )
    print(pairs.to_string(index=False))
    pairs.to_csv(D / "paired.csv", index=False)
    pd.DataFrame(
        classes,
        columns=[
            "batch",
            "model",
            "gas",
            "support",
            "correct",
            "recall",
            "most_common_error",
            "error_count",
        ],
    ).to_csv(D / "classes.csv", index=False)
    pd.DataFrame(counts, columns=["batch", "model", "actual", *gases]).to_csv(
        D / "counts.csv", index=False
    )
    d = pd.read_csv(CACHE / "diagnostics9.csv")
    assert d[["truth", "raw", "full"]].equals(
        pd.read_csv(CACHE / "predictions9.csv")[
            ["truth", "rbf_svm", "corrected"]
        ].set_axis(["truth", "raw", "full"], axis=1)
    )
    ablation = d.drop(columns="truth").eq(d.truth, axis=0)
    totals = ablation.groupby(d.truth).sum()
    totals.loc["All"] = ablation.sum()
    totals.to_csv(D / "ablation9.csv", index_label="true_gas_id")
    changed = d[d.raw != d.full]
    changed.groupby(["truth", "raw", "full"]).size().rename("count").to_csv(
        D / "changes9.csv"
    )


if __name__ == "__main__":
    main()
