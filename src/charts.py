"""Run after evaluate.py. Counts are raw and shading is normalized by true class."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

D = Path(__file__).resolve().parents[1] / "results"
CACHE = D / "local"
names = {
    "baseline": "Majority baseline",
    "lda": "LDA",
    "linear_svm": "Linear SVM",
    "rbf_svm": "RBF SVM",
    "bagging": "Bagged trees",
    "corrected": "Corrected RBF",
}
gases = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
ink = "#152c47"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)


def save(fig, name):
    fig.savefig(D / (name + ".png"), dpi=145, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def matrix(frame, label, title):
    fig, axs = plt.subplots(2, 3, figsize=(14, 9))
    fig.subplots_adjust(top=0.86, bottom=0.10, wspace=0.39, hspace=0.38)
    fig.text(
        0.065, 0.96, title + f"   /   {len(frame):,} readings", size=21, weight="bold"
    )
    fig.text(
        0.065,
        0.916,
        "Rows = actual gas    •    Columns = predicted ID    •    Numbers = counts    •    Darker cells = higher share of the row    •    Gray = absent gas",
    )
    for ax, (key, name) in zip(axs.flat, names.items()):
        cm = confusion_matrix(frame.truth, frame[key], labels=range(1, 7))
        assert cm.sum() == len(frame)
        freq = cm / np.where(
            cm.sum(1, keepdims=True) > 0, cm.sum(1, keepdims=True), np.nan
        )
        ax.imshow(
            freq, vmin=0, vmax=1, cmap=plt.get_cmap("BuGn").with_extremes(bad="#e2e6ea")
        )
        ax.set_title(f"{name}   {cm.trace() / cm.sum():.1%}", weight="bold")
        ax.set_xticks(range(6), range(1, 7))
        ax.set_yticks(
            range(6), [f"{i + 1}  {s}" for i, s in enumerate(gases)], fontsize=9
        )
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        for (r, c), v in np.ndenumerate(cm):
            ax.text(
                c,
                r,
                str(v) if v else "·",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if freq[r, c] > 0.57 else ink,
                weight="bold" if c == r else "normal",
            )
    fig.text(
        0.065,
        0.025,
        "Predicted ID     "
        + "      ".join(f"{i + 1}  {g}" for i, g in enumerate(gases)),
    )
    save(fig, "matrix_" + str(label))


def overview():
    current = pd.read_csv(D / "metrics.csv", index_col=0).iloc[:8]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.6))
    fig.subplots_adjust(hspace=0.52, left=0.18, top=0.84)
    fig.text(
        0.05,
        0.95,
        "Model performance across eight test batches",
        size=21,
        weight="bold",
    )
    fig.text(
        0.05,
        0.90,
        "Each batch has equal weight in the means. The last column averages batches 8–10. Darker cells indicate higher scores.",
    )
    for ax, m, title in zip(
        axes, ["accuracy", "macro_f1"], ["Accuracy (%)", "Macro F1 across six gases"]
    ):
        vals = []
        for k in names:
            v = current[k + "_" + m].to_numpy()
            vals.append([*v, v.mean(), v[-3:].mean()])
        vals = np.array(vals)
        ax.imshow(vals, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(6), names.values())
        ax.set_xticks(
            range(10), [f"B{i}" for i in range(3, 11)] + ["Mean", "Late mean"]
        )
        ax.set_title(title, loc="left", weight="bold", pad=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for x in [4.5, 7.5]:
            ax.axvline(x, color="white", lw=3)
        for (r, c), v in np.ndenumerate(vals):
            ax.text(
                c,
                r,
                f"{100 * v:.2f}" if m == "accuracy" else f"{v:.4f}",
                ha="center",
                va="center",
                color="white" if v > 0.57 else ink,
            )
    save(fig, "overview")


def diagnostic():
    z = pd.read_csv(CACHE / "diagnostics9.csv")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(6)
    for j, (k, label, color) in enumerate(
        zip(["raw", "full"], ["RBF SVM", "Corrected RBF"], ["#244973", "#c76129"])
    ):
        n = z[k].eq(z.truth).groupby(z.truth).sum()
        b = ax.bar(x + (j - 0.5) * 0.36, n, width=0.35, color=color, label=label)
        ax.bar_label(b, padding=3)
    ax.set_xticks(x, gases)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Correct predictions")
    ax.set_title(
        "Batch 9   /   Correct predictions by gas", weight="bold", size=16, pad=14
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(ncol=2, loc="upper right", frameon=False)
    save(fig, "batch9")


if __name__ == "__main__":
    overview()
    diagnostic()
    frames = {}
    for i in range(3, 11):
        if (CACHE / f"predictions{i}.csv").exists():
            frames[i] = pd.read_csv(CACHE / f"predictions{i}.csv")
            matrix(frames[i], i, f"Batch {i}")
    if len(frames) == 8:
        matrix(pd.concat(list(frames.values())), "all", "Batches 3–10 pooled")
        matrix(
            pd.concat([frames[i] for i in (8, 9, 10)]), "late", "Batches 8–10 pooled"
        )
