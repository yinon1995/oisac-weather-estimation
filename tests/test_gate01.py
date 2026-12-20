import math

import numpy as np
import pytest
import torch

from oisac.model import estimator, predict, scores, weighted_loss


def test_error_units_sign_and_dry_denominator():
    m = scores([0, 1, 2], [0.2, 0.8, 1.7])
    assert m["rmse"] == pytest.approx(math.sqrt(0.17 / 3))
    assert m["nbias"] == pytest.approx(-0.1)
    assert scores([0], [0.2])["nrmse"] is None
    assert scores([0, 0, 0, 2], [2, 0, 0, 2])["nrmse"] == 2
    with pytest.raises(ValueError):
        scores([1, 2], [3])
    with pytest.raises(ValueError):
        scores([1], [np.nan])


def test_loss_reduction_and_gradient():
    u = torch.tensor([1.0, 0.0], dtype=torch.double, requires_grad=True)
    loss = weighted_loss(u, torch.tensor([0.0, 1.0], dtype=torch.double))
    w = 1 - 0.95 * math.exp(-5)
    assert loss.item() == pytest.approx((0.05 + w) / 2)
    loss.backward()
    assert u.grad.tolist() == pytest.approx([0.05, -w])


def test_two_layers_and_history():
    net = estimator(11, [np.zeros(4), np.ones(4), np.zeros(3), np.ones(3)])
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 38545
    x, m = torch.randn(3, 7, 4), torch.randn(3, 3)
    for training in (True, False):
        net.train(training)
        y, h = predict(net, x, m, "carry")
        assert y.shape == (3, 7) and h.shape == (2, 3, 64)
        _, state = predict(net, x[:, :4], m, "carry")
        tail, _ = predict(net, x[:, 4:], m, "carry", state)
        torch.testing.assert_close(tail, y[:, 4:])
        reset, _ = predict(net, x, m, "reset", h)
        single = torch.cat([net(t[:, None], m, net.init_state(3))[0] for t in x.unbind(1)], dim=1)
        torch.testing.assert_close(reset, single.squeeze(-1))
        reset.sum().backward()
        for layer in range(2):
            assert net.bb.rnn.get_parameter(f"weight_hh_l{layer}").grad.count_nonzero() == 0


def test_lanes_are_independent_and_detachment_preserves_values():
    net = estimator(29, [np.zeros(4), np.ones(4), np.zeros(3), np.ones(3)])
    x, meta = torch.randn(4, 25, 4), torch.randn(4, 3)
    changed, static = x.clone(), meta.clone()
    changed[1:] += 10
    static[1:] *= -1
    for mode in ("carry", "reset"):
        for training in (True, False):
            net.train(training)
            y, _ = predict(net, x, meta, mode)
            other, _ = predict(net, changed, static, mode)
            assert torch.equal(y[0], other[0])
            _, h = predict(net, x[:, :24], meta, mode)
            last, _ = predict(net, x[:, 24:], meta, mode, h)
            detached, _ = predict(net, x[:, 24:], meta, mode, h.detach() if h is not None else None)
            assert torch.equal(last, detached)
            torch.testing.assert_close(detached, y[:, 24:])
