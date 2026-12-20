import numpy as np
import pandas as pd
import pytest

from oisac.train import batches, segments, split_data


def test_boundaries_and_normalization():
    data = pd.DataFrame(
        dict(
            time=[0, 600, 1800, 2400, 3000, 0, 600, 1200, 3000],
            y=[1.0] * 9,
            sublink=[1] * 5 + [2] * 4,
            split=["train"] * 4 + ["validation"] + ["train"] * 3 + ["validation"],
        )
    )
    for c in ["pmin", "pmax", "tmin", "tmax", "f", "length", "vertical"]:
        data[c] = data.sublink
    data.loc[4, "pmin"] = 999.0
    train, val, scales = split_data(data)
    assert scales[0][0] == 10 / 7 and scales[2][0] == 1.5
    assert [list(v) for v in segments(train)] == [[0, 1], [2, 3], [4, 5, 6]]
    assert len(val) == 2
    data.loc[4, "split"] = "test"
    with pytest.raises(ValueError):
        split_data(data)


def test_separate_lanes_and_gap_restarts():
    frame = pd.DataFrame(
        dict(sublink=[1] * 26 + [2] * 2, time=[i * 600 for i in range(25)] + [16200, 0, 600])
    )
    plan = list(batches(frame))
    assert [[list(row) for _, row, _ in step] for step in plan] == [
        [list(range(24)), [26, 27]],
        [[24]],
        [[25]],
    ]
    assert [[restart for _, _, restart in step] for step in plan] == [[True, True], [False], [True]]


def test_gap_and_label_boundaries_in_inference_and_fitting():
    from oisac.train import epoch, schedule, infer, DYNAMIC, STATIC
    from oisac.model import estimator
    import torch

    frame = pd.DataFrame(
        dict(
            sublink=[1] * 4 + [2] * 2,
            time=[0, 600, 1200, 2400, 0, 600],
            y=[1.0, np.nan, 0.0, 0.0, 0.0, 0.0],
        )
    )
    for col in DYNAMIC + STATIC:
        frame[col] = 0.0
    frame.loc[0, "pmin"] = np.log(3)
    net = estimator(11, [np.zeros(4), np.ones(4), np.zeros(3), np.ones(3)])
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad:
                p.zero_()
        net.bb.rnn.weight_ih_l0[128, 0] = net.bb.rnn.weight_ih_l1[128, 0] = 1
        net.rh.fc.weight[0, 0] = 1
    for mode in ("carry", "reset"):
        u = infer(net, mode, frame)
        assert (u[1] > 0) == (mode == "carry")
        assert (u[2] > 0) == (mode == "carry")
        assert np.all(u[3:] == 0)
        lr0 = torch.optim.SGD(net.parameters(), lr=0)
        actual = epoch(net, mode, list(schedule(frame)), lr0)
        expected = ((u[0] - 1) ** 2 * (1 - 0.95 * np.exp(-5)) + 0.05 * u[2] ** 2) / 5
        assert actual == pytest.approx(expected, abs=1e-7)


def test_bptt_derivative_and_detach():
    from oisac.model import estimator, predict, weighted_loss
    import torch

    net = estimator(47, [np.zeros(4), np.ones(4), np.zeros(3), np.ones(3)]).double()
    x = torch.randn(1, 4, 4, dtype=torch.double, requires_grad=True)
    m = torch.randn(1, 3, dtype=torch.double)
    y = torch.tensor([[0.1, 0.2, 0.0, 1.0]], dtype=torch.double)

    def objective():
        u, _ = predict(net, x, m, "carry", torch.zeros(2, 1, 64, dtype=torch.double))
        return weighted_loss(u, y)

    objective().backward()
    pos = (0, 0, 0)
    analytical = x.grad[pos].item()
    with torch.no_grad():
        x[pos] += 1e-5
        plus = objective().item()
        x[pos] -= 2e-5
        minus = objective().item()
        x[pos] += 1e-5
    assert analytical == pytest.approx((plus - minus) / 2e-5, abs=1e-9)
    x.grad = None
    _, state = predict(net, x[:, :2], m, "carry", torch.zeros(2, 1, 64, dtype=torch.double))
    tail, _ = predict(net, x[:, 2:], m, "carry", state.detach())
    tail.sum().backward()
    assert torch.count_nonzero(x.grad[:, :2]) == 0
    assert torch.count_nonzero(x.grad[:, 2:]) > 0
