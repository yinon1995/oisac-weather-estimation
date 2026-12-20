import numpy as np
import pandas as pd
import pytest

from oisac.contrasts import band, draws, effects, pool, samples
from oisac.physical import coefficients
from oisac.resolution import quantize


@pytest.mark.parametrize("edge", [-15, 15])
def test_reported_grid(edge):
    for w in [60, 120, 240]:
        lower = edge - 89 * w
        p = np.array([lower - 1, lower, lower + 1, lower + w - 1, lower + w, np.nan]) / 100
        mids = (lower + w * np.array([-0.5, 0.5, 0.5, 0.5, 1.5, np.nan])) / 100
        assert quantize(p, 0) is p
        np.testing.assert_array_equal(quantize(p, w, edge), mids)
    x = np.arange(-1000, 1) / 10
    for w in (120, 240):
        np.testing.assert_array_equal(
            quantize(quantize(x, w // 2, edge), w, edge), quantize(x, w, edge)
        )
    with pytest.raises(ValueError):
        quantize(np.array([-0.1234]), 60)


def test_block_sums_and_dry():
    y = np.array([0.0, 2.0, 1.0])
    e = np.array([[1.0], [0.0], [-1.0]])
    weights = np.array([[1, 1], [2, 1], [0, 1], [1, 0]])
    r, b, n, a, _ = pool(y, e, np.array([0, 1, 1]), weights)
    assert np.allclose(r[:, 0], np.sqrt([2 / 3, 3 / 4, 0.5, 1]))
    assert b[1, 0] == 0.25 and a[1, 0] == pytest.approx(1 / 3)
    assert np.isnan(n[-1, 0]) and np.isnan(a[-1, 0])
    assert band(np.array([[1, 2], [1, 2], [3, 1], [0, 7]])) == 5
    assert np.isnan(band(np.array([[1], [1], [1]])))
    z = draws(25)
    assert np.all(z[-10000:].sum(1) == 25)
    assert np.array_equal(draws(25), z)


def test_gain_and_memory_direction():
    v = np.repeat([0.4, 0.55, 0.5, 0.6, 0.5, 0.72, 0.56, 0.65], 3)[None, :]
    x = effects(v, ["N", "F60", "M60", "S60"])
    np.testing.assert_allclose(x["IF", "both", 60], 0.07)
    np.testing.assert_allclose(x["IM", "both", 60], -0.04)
    for b in "CR":
        np.testing.assert_allclose(x["DM", b, 60], x["DF", b, 60] - x["gain", b, 60])


def test_matched_controls_no_reuse_and_early_tie():
    d = pd.DataFrame(
        dict(
            time=np.arange(7) * 600,
            y=[0, 1, 0, 2, 1, 2, 3],
            sublink=1,
            tmin=0,
            tmax=[0, 0, 0, 0, 0, 0, 1],
            pmin=-50.1,
            pmax=-49.8,
            q120min=-49.95,
            q120max=[-49.95] * 5 + [-48.75, -49.95],
        )
    )
    wet, pairs = samples(d, 120)
    assert np.flatnonzero(wet).tolist() == [1, 3, 4]
    assert pairs.tolist() == [[1, 0], [3, 2]]


def test_itu_table_five():
    for f, expected in [
        (28, [0.2051, 0.9679, 0.1964, 0.9277]),
        (29, [0.2224, 0.9580, 0.2124, 0.9203]),
        (38, [0.4001, 0.8816, 0.3844, 0.8552]),
    ]:
        np.testing.assert_allclose(
            coefficients(f, 0) + coefficients(f, 1), expected, rtol=0, atol=5e-5
        )
