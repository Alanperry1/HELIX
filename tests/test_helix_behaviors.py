import matplotlib.pyplot as plt
import numpy as np
import pytest

from helix import HELIX


def make_dataset(n=20):
    x1 = np.linspace(1.0, 5.0, n)
    x2 = np.linspace(5.0, 1.0, n)
    X = np.column_stack([x1, x2])
    y = 2.0 + 1.5 * x1 - 0.8 * x2
    return X, y


def test_plot_diagnostics_can_reuse_precomputed_local_result():
    X, y = make_dataset()
    tester = HELIX(X, y)
    local = tester.local_bp()

    fig = tester.plot_diagnostics(local_result=local)

    assert fig is not None
    plt.close(fig)


def test_helix_rejects_non_2d_features():
    with pytest.raises(ValueError, match="2D"):
        HELIX(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))


def test_helix_rejects_mismatched_feature_and_target_lengths():
    X, y = make_dataset()

    with pytest.raises(ValueError, match="same number of rows"):
        HELIX(X, y[:-1])


def test_local_bp_rejects_window_sizes_that_produce_no_windows():
    X, y = make_dataset(n=3)
    tester = HELIX(X, y)

    with pytest.raises(ValueError, match="window size"):
        tester.local_bp(window_size=0.3)


def test_neural_bp_uses_one_training_budget_for_observed_and_null_models(monkeypatch):
    class DummyMLP:
        created_max_iters = []

        def __init__(self, hidden_layer_sizes, max_iter, random_state):
            self.max_iter = max_iter
            DummyMLP.created_max_iters.append(max_iter)

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(X.shape[0])

    monkeypatch.setattr("helix.MLPRegressor", DummyMLP)

    X, y = make_dataset(n=8)
    tester = HELIX(X, y)
    tester.neural_bp(n_bootstrap=3, random_state=7)

    assert DummyMLP.created_max_iters == [500, 500, 500, 500]
