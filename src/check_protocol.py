"""Exercise chronological boundaries with synthetic data only."""

import numpy as np

from evaluate import predict_batch
from preprocess import prepare_split


def main():
    rng = np.random.default_rng(42)
    data = {
        i: (rng.normal(size=(36, 4)) + i, np.tile(np.arange(1, 7), 6))
        for i in range(1, 11)
    }
    for t in range(3, 11):
        history = {i: data[i] for i in range(1, t)}
        target = data[t][0]
        x, y, z, scaler = prepare_split({**history, t: (target, None)}, t)
        source = np.vstack([a for a, _ in history.values()])
        np.testing.assert_allclose(scaler.mean_, source.mean(0))
        np.testing.assert_allclose(scaler.scale_, source.std(0))
        np.testing.assert_allclose(x, scaler.transform(source))
        np.testing.assert_array_equal(y, np.concatenate([b for _, b in history.values()]))
        np.testing.assert_allclose(z, scaler.transform(target))
        for bad in (data, {**history, t: data[t]}, dict(list(history.items())[1:])):
            try:
                predict_batch(bad, target, t)
            except ValueError as exc:
                if "Training history" not in str(exc):
                    raise
            else:
                raise AssertionError(f"Invalid training set accepted at batch {t}")
        predictions, diagnostic = predict_batch(history, target, t)
        assert predictions.shape == (len(target), 6)
        assert "truth" not in predictions
        assert (diagnostic is not None) == (t == 9)
        if diagnostic is not None:
            assert "truth" not in diagnostic
            np.testing.assert_array_equal(diagnostic.raw, predictions.rbf_svm)
            np.testing.assert_array_equal(diagnostic.full, predictions.corrected)
    print("All eight synthetic split and label-boundary checks passed.")


if __name__ == "__main__":
    main()
