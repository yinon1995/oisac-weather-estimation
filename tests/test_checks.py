import numpy as np
import pytest
import torch
from oisac.checks import cell_check, independent_scores
from oisac.model import estimator, scores


def test_oracle_and_controlled_state():
    traces = cell_check()
    assert max(r["abs_error"] for r in traces) < 1e-6
    assert any(r["case"] == "carry" and r["expected"] > 0.19 for r in traces)


def test_oracle_rejects_channel_or_scale_change():
    y = [0.0, 2.0, 5.0]
    u = [-1.0, 1.0, 5.5]
    calculated = independent_scores(y, u)
    for k, v in calculated.items():
        assert scores(y, u)[k] == pytest.approx(v)
    assert calculated["nbias"] < 0 < independent_scores(u, y)["nbias"]


def test_model_initialization_is_matched():
    scales = [np.zeros(4), np.ones(4), np.zeros(3), np.ones(3)]
    a, b = estimator(11, scales), estimator(11, scales)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
