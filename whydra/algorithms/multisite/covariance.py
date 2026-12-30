"""Gaussian EM covariance completion for partially overlapping views."""

import warnings
from dataclasses import dataclass

import numpy as np

from ._graph import co_observed
from ._validation import validate_multisite


def _standardize(data):
    return (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-12)


def _nearest_pd(matrix, *, floor=1e-3):
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return (vectors * np.maximum(values, floor)) @ vectors.T


def _correlation_blocks(datasets):
    blocks = []
    for data in datasets:
        correlation = np.atleast_2d(np.corrcoef(_standardize(data), rowvar=False))
        blocks.append(correlation)
    return blocks


def _max_determinant(completed, variables, *, sweeps, tol=1e-9):
    """Complete covariance with iterative proportional max-det scaling."""
    p = completed.shape[0]
    precision = np.eye(p)
    converged = False
    for _ in range(sweeps):
        step = 0.0
        for view in variables:
            covariance = np.linalg.inv(precision)
            update = np.linalg.inv(completed[np.ix_(view, view)]) - np.linalg.inv(
                covariance[np.ix_(view, view)]
            )
            precision[np.ix_(view, view)] += update
            step = max(step, float(np.abs(update).max(initial=0.0)))
        if step < tol:
            converged = True
            break
    if not converged:
        warnings.warn(
            "max-det IPS did not converge within the requested sweeps",
            RuntimeWarning,
            stacklevel=2,
        )
    covariance = np.linalg.inv(precision)
    return 0.5 * (covariance + covariance.T)


def estimate_correlation(
    datasets,
    variables,
    *,
    method="maxdet",
    lam=0.01,
    max_iter=40,
    tol=1e-4,
    ips_sweeps=100,
):
    """Estimate a shared correlation matrix from multisite data.

    ``method='maxdet'`` uses iterative proportional scaling in the M-step.
    ``method='glasso'`` applies the reference graphical-lasso penalty.
    """
    arrays, views, names = validate_multisite(datasets, variables)
    if method not in ("maxdet", "glasso"):
        msg = "method must be 'maxdet' or 'glasso'"
        raise ValueError(msg)
    if not isinstance(max_iter, int) or max_iter < 1:
        msg = "max_iter must be a positive integer"
        raise ValueError(msg)
    if not isinstance(ips_sweeps, int) or ips_sweeps < 1:
        msg = "ips_sweeps must be a positive integer"
        raise ValueError(msg)
    if not np.isfinite(lam) or lam < 0:
        msg = "lam must be a nonnegative finite number"
        raise ValueError(msg)
    if not np.isfinite(tol) or tol < 0:
        msg = "tol must be a nonnegative finite number"
        raise ValueError(msg)

    p = len(names)
    blocks = _correlation_blocks(arrays)
    sample_sizes = np.array([len(data) for data in arrays], dtype=float)
    initial = np.zeros((p, p))
    weights = np.zeros((p, p))
    for block, size, view in zip(blocks, sample_sizes, views, strict=True):
        initial[np.ix_(view, view)] += size * block
        weights[np.ix_(view, view)] += size
    covariance = _nearest_pd(
        np.where(weights > 0, initial / np.maximum(weights, 1), 0.0)
    )
    np.fill_diagonal(covariance, 1.0)
    covariance = _nearest_pd(covariance)

    for _ in range(max_iter):
        expected = np.zeros((p, p))
        for block, size, view in zip(blocks, sample_sizes, views, strict=True):
            observed = list(view)
            missing = [node for node in range(p) if node not in set(view)]
            full = np.zeros((p, p))
            full[np.ix_(observed, observed)] = block
            if missing:
                coefficients = covariance[np.ix_(missing, observed)] @ np.linalg.pinv(
                    covariance[np.ix_(observed, observed)]
                )
                conditional = (
                    covariance[np.ix_(missing, missing)]
                    - coefficients @ covariance[np.ix_(observed, missing)]
                )
                cross = coefficients @ block
                full[np.ix_(missing, observed)] = cross
                full[np.ix_(observed, missing)] = cross.T
                full[np.ix_(missing, missing)] = (
                    coefficients @ block @ coefficients.T + conditional
                )
            expected += size * full
        completed = _nearest_pd(expected / sample_sizes.sum())
        if not np.isfinite(completed).all():
            msg = "EM produced a nonfinite covariance matrix"
            raise RuntimeError(msg)
        updated = completed
        if method == "maxdet":
            updated = _max_determinant(completed, views, sweeps=ips_sweeps)
        elif lam > 0:
            try:
                from sklearn.covariance import graphical_lasso  # type: ignore[import-untyped]
            except ImportError as exc:
                msg = "glasso covariance completion requires scikit-learn"
                raise ImportError(msg) from exc
            try:
                updated, _ = graphical_lasso(
                    completed, alpha=lam, max_iter=200, tol=1e-3
                )
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                updated = completed
        if not np.isfinite(updated).all():
            msg = "EM M-step produced a nonfinite covariance matrix"
            raise RuntimeError(msg)
        delta = float(np.abs(updated - covariance).max())
        covariance = updated
        if tol > 0 and delta < tol:
            break

    scale = np.sqrt(np.diag(covariance))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        msg = "EM produced a covariance matrix with an invalid diagonal"
        raise RuntimeError(msg)
    correlation = covariance / np.outer(scale, scale)
    correlation = 0.5 * (correlation + correlation.T)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def sample_size_matrix(datasets, variables):
    """Return pairwise observed sample sizes and conservative never-pair sizes."""
    arrays, views, names = validate_multisite(datasets, variables)
    p = len(names)
    co = co_observed(views, p)
    sizes = np.zeros((p, p))
    for data, view in zip(arrays, views, strict=True):
        sizes[np.ix_(view, view)] += len(data)
    sizes[~co] = min(len(data) for data in arrays)
    return sizes


@dataclass(frozen=True)
class EMCovarianceEstimator:
    """Estimate shared correlations with a configured EM M-step."""

    method: str = "maxdet"
    lam: float = 0.01
    max_iter: int = 40
    tol: float = 1e-4
    ips_sweeps: int = 100

    def estimate(self, datasets, variables):
        """Estimate a correlation matrix for the supplied multisite views."""
        return estimate_correlation(
            datasets,
            variables,
            method=self.method,
            lam=self.lam,
            max_iter=self.max_iter,
            tol=self.tol,
            ips_sweeps=self.ips_sweeps,
        )

    def sample_size_matrix(self, datasets, variables):
        """Compute pairwise and conservative never-pair sample sizes."""
        return sample_size_matrix(datasets, variables)
