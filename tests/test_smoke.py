import math

import numpy as np

from helix import HELIX


def test_core_methods_return_expected_shapes_and_keys():
    x1 = np.linspace(1.0, 5.0, 12)
    x2 = np.linspace(5.0, 1.0, 12)
    X = np.column_stack([x1, x2])
    y = 2.0 + 1.5 * x1 - 0.8 * x2

    tester = HELIX(X, y)

    bp = tester.breusch_pagan()
    white = tester.white_test()
    local = tester.local_bp(window_size=0.5, sort_col=0)

    assert set(bp) == {"test", "LM", "p_value"}
    assert set(white) == {"test", "LM", "p_value"}
    assert local["test"] == "Local BP"
    assert local["sort_col"] == 0
    assert local["windows"]
    assert all(math.isfinite(window["LM"]) for window in local["windows"])
