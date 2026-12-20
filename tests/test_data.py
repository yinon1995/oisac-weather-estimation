import numpy as np
import pytest

from oisac.data import distances, calendar, windows, intervals


def test_endpoint_distance():
    assert distances(
        np.array([0.0, 0.0]), np.array([4.0, 0.0]), np.array([[-3.0, 4.0], [2.0, 1.0], [5.0, 0.0]])
    ).tolist() == [5, 1, 1]


def test_crossing_and_isolated_unknown():
    d = np.zeros((160, 2))
    d[[1, 45, 92, 159], 1] = 1
    d[20, 1] = np.nan
    events, cuts = calendar(d)
    assert cuts == [69, 126]
    assert events[1] == events[45] != events[92] != events[159]


def test_pairs_and_native_hook():
    p = np.tile([-50.0, -49.0], 60)
    t = np.tile([10.0, 12.0], 60)
    gauge = np.array([[0.2, 0.4], [0.0, 0.0]])
    x, y, valid = windows(p, t, gauge)
    assert x[0].tolist() == [-50.0, -49.0, 10.0, 12.0]
    assert valid.all() and y == pytest.approx([1.8, 0])
    p[7] = np.nan
    gauge[1, 0] = np.nan
    assert not windows(p, t, gauge)[2].any()


def test_minutes_end_and_duplicate_detection():
    seconds = np.arange(60, 1201, 60)
    x = np.arange(20).reshape(-1, 1)
    assert intervals(seconds, x, 0, 2).ravel().tolist() == [45, 145]
    seconds[-1] = seconds[-2]
    with pytest.raises(ValueError):
        intervals(seconds, x, 0, 2)


def test_outage_uses_end_labels_and_independent_witnesses():
    import pandas as pd
    from oisac.data import outages

    city = pd.DataFrame(np.zeros((2880, 10)), columns=list("abcdefghij"))
    city.iloc[[1439, 1440], :9] = 0.2
    smhi = pd.DataFrame({"Pvol_mm": np.zeros(192), "Pvol_QC": "G"})
    smhi.loc[[95, 96], "Pvol_mm"] = 2
    smhi.loc[96, "Pvol_QC"] = "Y"
    assert outages(city, smhi) == [(0, "j")]
