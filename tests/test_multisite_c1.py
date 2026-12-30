import numpy as np
import pandas as pd
import pytest

from tests.test_multisite_covariance import VIEWS, A, B
from whydra.algorithms.multisite.c1 import (
    BASE_FEATURES,
    H12_FEATURES,
    MODEL_FEATURES,
    C1GraphBuilder,
    _model_matrix,
)


class AllEdgesClassifier:
    def __init__(self):
        self.inputs = []

    def predict_proba(self, values):
        self.inputs.append(np.asarray(values).copy())
        return np.tile([0.0, 1.0], (len(values), 1))


class InvalidClassifier:
    def predict_proba(self, values):
        return np.ones((len(values), 1))


def test_model_feature_order_and_transformations():
    assert len(MODEL_FEATURES) == 37
    assert BASE_FEATURES + [f"h_{name}" for name in H12_FEATURES] == MODEL_FEATURES
    frame = pd.DataFrame([dict.fromkeys(MODEL_FEATURES, 1.0)])
    matrix = _model_matrix(frame)
    assert matrix.shape == (1, 37)
    assert matrix[0, 0] == pytest.approx(np.log10(1.0 + 1e-5))
    assert matrix[0, 2] == 1.0
    assert matrix[0, 3] == pytest.approx(np.log1p(1.0))
    assert matrix[0, 4] == 1.0
    assert matrix[0, 6] == pytest.approx(np.log10(1.0 + 1e-5))
    assert matrix[0, 11] == pytest.approx(np.log1p(1.0))
    log_h_index = MODEL_FEATURES.index("h_absr")
    raw_h_index = MODEL_FEATURES.index("h_co")
    assert matrix[0, log_h_index] == pytest.approx(np.log10(1.0 + 1e-5))
    assert matrix[0, raw_h_index] == 1.0


def test_c1_without_classifier_returns_bridge_without_feature_computation():
    result = C1GraphBuilder().build([A, B], VIEWS)
    assert not result.classifier_used
    assert result.probabilities is None
    assert result.features.empty
    assert result.n_added == 0
    assert result.n_pairs == 1
    assert np.array_equal(result.graph, result.bridge)


def test_c1_accepts_an_external_binary_classifier():
    classifier = AllEdgesClassifier()
    result = C1GraphBuilder(classifier=classifier).build([A, B], VIEWS)
    assert result.classifier_used
    assert len(classifier.inputs) == 1
    assert classifier.inputs[0].shape == (1, 37)
    assert np.array_equal(result.probabilities, np.array([1.0]))
    assert result.n_added == 1
    assert result.graph[0, 2] == -1
    assert result.graph[2, 0] == -1


def test_c1_rejects_invalid_classifier_output():
    with pytest.raises(ValueError, match="predict_proba"):
        C1GraphBuilder(classifier=InvalidClassifier()).build([A, B], VIEWS)


def test_c1_without_never_pairs_skips_classifier():
    classifier = AllEdgesClassifier()
    data = np.array([[0.0], [1.0], [2.0], [4.0], [3.0], [6.0]])
    result = C1GraphBuilder(classifier=classifier).build([data], [[0]])
    assert not result.co.any()
    assert np.array_equal(result.bridge, result.graph)
    assert result.n_pairs == 0
    assert result.probabilities.size == 0
    assert not classifier.inputs


def test_c1_external_classifier_is_deterministic_for_fixed_seed():
    first = C1GraphBuilder(classifier=AllEdgesClassifier()).build([A, B], VIEWS, seed=3)
    second = C1GraphBuilder(classifier=AllEdgesClassifier()).build(
        [A, B], VIEWS, seed=3
    )
    assert np.array_equal(first.co, second.co)
    assert np.array_equal(first.bridge, second.bridge)
    assert np.array_equal(first.graph, second.graph)
    assert np.allclose(first.probabilities, second.probabilities)
