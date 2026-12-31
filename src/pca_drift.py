"""AI-authored exploratory plot. Never reuse this pooled fit for evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from preprocess import load_batches


def main():
    batches = load_batches()
    sizes = [len(batches[i][0]) for i in range(1, 11)]
    readings = np.vstack([batches[i][0] for i in range(1, 11)])
    # One basis keeps positions comparable. No gas labels enter the projection.
    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(StandardScaler().fit_transform(readings))
    assert coords.shape == (13910, 2) and np.isfinite(coords).all()
    groups = np.split(coords, np.cumsum(sizes)[:-1])
    a, b = 100 * pca.explained_variance_ratio_
    print(a, b, coords.min(0), coords.max(0), np.percentile(coords, [1, 99], axis=0))
    fig, axes = plt.subplots(2, 5, figsize=(16, 8), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.065, right=0.98, top=0.79, bottom=0.17, wspace=0.12, hspace=0.32
    )
    ink = "#142f48"
    fig.text(
        0.065,
        0.918,
        "Gas sensor readings across 10 batches",
        fontsize=24,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.065,
        0.858,
        f"13,910 readings   /   128 standardized features   /   PC1 and PC2 explain {a + b:.1f}% of total variance",
        fontsize=14,
        color="#435971",
    )
    for i, (ax, z) in enumerate(zip(axes.flat, groups), 1):
        ax.set_facecolor("#f1f5f8")
        ax.spines[:].set_visible(False)
        ax.grid(color="white", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=10, colors=ink)
        ax.scatter(*z.T, s=7, alpha=0.32, c="#007c83", linewidths=0)
        ax.scatter(
            *z.mean(0), s=70, marker="D", color="#ed632c", edgecolor="white", zorder=4
        )
        ax.set_title(f"Batch {i}", loc="left", weight="bold", color=ink)
        ax.set_title(f"n = {len(z):,}", loc="right", fontsize=10, color="#435971")
    fig.supylabel(f"PC2 ({b:.1f}%)", x=0.012, color=ink)
    fig.supxlabel(f"PC1 ({a:.1f}%)", y=0.092, color=ink)
    fig.text(
        0.065,
        0.035,
        "Teal dots show individual readings. Orange diamonds mark batch means. All panels use the same PCA axes and scale.",
        fontsize=12,
        color=ink,
    )
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "sensor_drift.png", dpi=160)
    # Keep all observations in the fit and means. Only change the viewport.
    outside = ((coords[:, 0] < -32) | (coords[:, 1] < -16) | (coords[:, 1] > 20)).sum()
    axes[0, 0].set(xlim=(-32, 14), ylim=(-16, 20))
    fig.texts[0].set_text("Gas sensor readings across 10 batches   /   Closer view")
    fig.texts[-1].set_text(
        f"Teal dots show readings. Orange diamonds mark full batch means. {outside} readings fall outside this view and appear in the full plot."
    )
    fig.savefig(out / "sensor_drift_detail.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
