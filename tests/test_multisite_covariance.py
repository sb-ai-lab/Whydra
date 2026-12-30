import numpy as np
import pytest

from whydra.algorithms.multisite.covariance import (
    EMCovarianceEstimator,
    estimate_correlation,
    sample_size_matrix,
)

A = np.array(
    [
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 0.0],
        [3.0, 2.0],
        [4.0, 1.0],
        [5.0, 3.0],
        [6.0, 2.0],
        [7.0, 5.0],
    ]
)
B = np.array(
    [
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [2.0, 0.0],
        [1.0, 2.0],
        [3.0, 1.0],
        [2.0, 3.0],
        [5.0, 2.0],
    ]
)
VIEWS = [[0, 1], [1, 2]]


def test_maxdet_preserves_a_complete_observed_block():
    result = estimate_correlation([A], [[0, 1]], method="maxdet")
    standardized = (A - A.mean(axis=0)) / (A.std(axis=0) + 1e-12)
    expected = np.corrcoef(standardized, rowvar=False)
    assert np.allclose(result, expected)


def test_maxdet_matches_the_reference_fixture():
    result = estimate_correlation([A, B], VIEWS, method="maxdet", max_iter=200)
    expected = np.array(
        [
            [1.0, 0.83862787, 0.31205696],
            [0.83862787, 1.0, 0.37210420],
            [0.31205696, 0.37210420, 1.0],
        ]
    )
    assert np.allclose(result, expected, atol=1e-7)
    assert np.array_equal(result, result.T)
    assert np.array_equal(np.diag(result), np.ones(3))
    assert np.linalg.eigvalsh(result).min() > 0


def test_glasso_matches_the_reference_fixture():
    result = estimate_correlation([A, B], VIEWS, method="glasso")
    expected = np.array(
        [
            [1.0, 0.81879489, 0.31350172],
            [0.81879489, 1.0, 0.35334836],
            [0.31350172, 0.35334836, 1.0],
        ]
    )
    assert np.allclose(result, expected, atol=1e-5)


def test_sample_size_matrix_uses_conservative_never_pair_size():
    result = sample_size_matrix([A, B], VIEWS)
    expected = np.full((3, 3), 8.0)
    assert np.array_equal(result, expected)


def test_covariance_rejects_unknown_method():
    with pytest.raises(ValueError, match="method"):
        estimate_correlation([A], [[0, 1]], method="unknown")


def test_covariance_oop_estimator_matches_function_facade():
    estimator = EMCovarianceEstimator(method="maxdet", max_iter=200)
    oop = estimator.estimate([A, B], VIEWS)
    facade = estimate_correlation([A, B], VIEWS, method="maxdet", max_iter=200)
    assert np.allclose(oop, facade)
