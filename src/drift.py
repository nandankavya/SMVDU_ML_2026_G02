"""Partial covariance alignment using only unlabelled target features."""

import numpy as np


def covariance_power(x, power):
    # For C = Q diag(d) Q.T, (C + rI)^p = Q diag((d+r)^p) Q.T.
    d, q = np.linalg.eigh(np.cov(x, rowvar=False))
    return (q * (np.maximum(d, 0) + 0.1) ** power) @ q.T


def correct(source, target):
    # Whiten the target batch, then restore the training covariance and mean.
    # Apply only a quarter of the shift because gas proportions can change too.
    transform = covariance_power(target, -0.5) @ covariance_power(source, 0.5)
    aligned = (target - target.mean(axis=0)) @ transform + source.mean(axis=0)
    return target + 0.25 * (aligned - target)
