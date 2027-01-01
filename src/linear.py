"""One-vs-rest L2 squared-hinge SVM with a regularized unit intercept."""

import numpy as np
from scipy.linalg import solve


def _fit(x, y, c):
    # Minimize ||w||^2/2 + C sum(max(0, 1-y*xw)^2).
    a = x * y[:, None]
    w = np.zeros(a.shape[1])
    eye = np.eye(len(w))
    for _ in range(200):
        residual = 1.0 - a @ w
        active = residual > 0
        b = a[active]
        grad = w - 2 * c * (b.T @ residual[active])
        norm = np.linalg.norm(grad)
        if norm < 1e-7:
            return w, norm
        # Newton minimizer of the current piecewise quadratic.
        h = eye + 2 * c * (b.T @ b)
        direction = solve(h, -grad, assume_a="pos")
        loss = 0.5 * (w @ w) + c * (residual[active] @ residual[active])
        alpha = 1.0
        for _ in range(50):
            candidate = w + alpha * direction
            r = np.maximum(1.0 - a @ candidate, 0.0)
            value = 0.5 * (candidate @ candidate) + c * (r @ r)
            if value <= loss + 1e-4 * alpha * (grad @ direction) + 1e-14 * max(
                1.0, loss
            ):
                w = candidate
                break
            alpha *= 0.5
        else:
            raise RuntimeError("SVM line search failed")
    raise RuntimeError(f"SVM did not converge: {norm}")


def linear_predict(x, y, z, c=1.0):
    labels = np.unique(y)
    x = np.column_stack((x, np.ones(len(x))))
    z = np.column_stack((z, np.ones(len(z))))
    fits = [_fit(x, np.where(y == label, 1.0, -1.0), c) for label in labels]
    scores = z @ np.column_stack([w for w, _ in fits])
    top = np.partition(scores, -2, axis=1)[:, -2:]
    gap = top[:, 1] - top[:, 0]
    # The unit L2 penalty bounds the distance to the optimum by the
    # gradient norm (in exact arithmetic). Check both competing scores.
    bound = 2 * max(n for _, n in fits) * np.linalg.norm(z, axis=1)
    if np.any(gap <= bound):
        raise RuntimeError("Decision too close to certify at this tolerance")
    return labels[scores.argmax(axis=1)]
