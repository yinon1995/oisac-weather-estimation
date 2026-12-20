"""Independent arithmetic checks on the local replay. No fitting or model selection."""

from pathlib import Path
import numpy as np
import pandas as pd
from measurements import read_cache

DIR = Path(__file__).parent / "evidence"


def read(name):
    return pd.read_csv(DIR / (name + ".csv"), dtype={"link": str})


def same(x, y):
    np.testing.assert_allclose(x, y, atol=3e-9, rtol=2e-8, equal_nan=True)


def diagnostics():
    a = read("a_history")
    same(a.delta, a[["seed11", "seed29", "seed47"]].mean(axis=1))
    h = a[a.rmse.notna()]
    same(h.delta, h.rmse - h.base_rmse)
    for subset, v in a[a.rule == "swap"].groupby("subset"):
        assert v.n.nunique() == 1
        expected = v.delta.values[1:] - v.delta.values[0]
        same(expected, a[(a.subset == subset) & (a.rule == "swap_shift")].delta)
    c = read("c_diagnostics")
    same(c.gain, c.ce_current - c.ce_history)
    same(c.mse_gain, c.rmse_current**2 - c.rmse_history**2)
    k = c[c.current == "extrema"].set_index(["width", "k"])
    for row in read("c_bands").itertuples():
        if row.family == "state":
            same(
                row.value, k.loc[(int(row.width), row.k), ["state11", "state29", "state47"]].mean()
            )
            continue
        w, _, other = row.width.partition("-")
        val = k.loc[(int(w), row.k), row.family]
        if other:
            val -= k.loc[(0, row.k), row.family]
        same(val, row.value)
    # Independently reconstruct the 2-hour categorical gain from the frozen
    # sequence with dictionary counts. Only training responses update counts.
    from collections import defaultdict, deque

    rows = pd.read_csv("results/gate02/windows.csv")
    for tag, w in [("p", 0), ("q60", 60), ("q120", 120)]:
        counts = defaultdict(lambda: np.zeros(3))
        gains = []
        for (_, split), g in rows.groupby(["sublink", "split"], sort=False):
            if split == "validation":
                continue
            history = deque(maxlen=12)
            for obs in g.itertuples():
                if obs.radio_missing:
                    history.clear()
                    continue
                key = (
                    obs.sublink,
                    getattr(obs, tag + "min"),
                    getattr(obs, tag + "max"),
                    obs.tmin,
                    obs.tmax,
                )
                high = round((obs.tmax - key[1]) * 100)
                if len(history) == 12 and obs.valid:
                    keys = [(obs.sublink,), key, (*key, np.sign(max(history) - high))]
                    cat = int(obs.y > 0) + int(obs.y > 2.4 + 1e-12)
                    if split == "train":
                        for name in keys:
                            counts[name][cat] += 1
                    else:
                        probs = []
                        prior = np.full(3, 0.5)
                        for name in keys:
                            total = counts[name] + prior
                            probs.append(total[cat] / total.sum())
                            prior = 3 * total / total.sum()
                        gains.append(np.log2(probs[2] / probs[1]))
                history.append(high)
        same(len(gains), k.loc[(w, 12), "test"])
        same(np.mean(gains), k.loc[(w, 12), "gain"])


def transfer():
    scores = read("transfer_scores")
    bands = (
        read("transfer_paired")
        .query("family=='memory' & cluster=='block' & subset=='all'")
        .set_index("case")
    )
    m = read("transfer_paths")
    dev = {}
    for tag in ("SE", "SE20", "SE10half30", "SE60half30", "SEmean30", "IT", "CH20", "CH4"):
        # Only use the cache produced locally by transfer.py.
        full = read_cache(tag)
        keys = full.set_index(["link", "time"]).y
        assert keys.index.is_unique and keys.ge(0).all()
        if tag.startswith("SE") and tag.endswith("30"):
            if tag == "SE10half30":
                ref = keys
            else:
                pd.testing.assert_series_equal(ref, keys)
        if tag == "CH20":
            swiss = keys
        if tag == "CH4":
            pd.testing.assert_series_equal(swiss, keys)
        sets = {tag: full}
        if tag == "SE":
            sets = {
                k: full[full.link.isin(tab.link)]
                for k, tab in m[m.dataset == "SE"].groupby("group")
            }
            sets["unseen"] = full[~full.link.isin(sets["seen"].link)]
            pd.testing.assert_series_equal(
                keys.loc[sets["seen"].set_index(["link", "time"]).index],
                read_cache("SE20").set_index(["link", "time"]).y,
            )
        for case, a in sets.items():
            if "local100" in a:
                sets_local = {
                    case + "_local": a.dropna(subset=["centered", "local10", "local50", "local100"])
                }
            else:
                sets_local = {}
            for name, t in {case: a, **sets_local}.items():
                for row in scores[scores.case == name].itertuples():
                    y = t.y
                    valid = dict(
                        all=y >= 0,
                        dry=y == 0,
                        wet=y > 0,
                        light=(y > 0) & (y < 2.400000000001),
                        stronger=y >= 2.400000000001,
                    )[row.subset]
                    y = y[valid].to_numpy()
                    assert len(y) == row.n
                    if row.model in t:
                        cols = [row.model]
                    else:
                        cell = row.model[1:] or "N0"
                        cols = [f"{row.model[0]}_{cell}_{s}" for s in [11, 29, 47]]
                    e = t.loc[valid, cols].values.T - y
                    rmse = np.linalg.norm(e, axis=1).mean() / np.sqrt(len(y))
                    same([rmse, abs(e).mean(), e.mean()], [row.rmse, row.mae, row.bias])
                    if y.mean() > 0:
                        same([rmse / y.mean(), e.mean() / y.mean()], [row.nrmse, row.nbias])
                    else:
                        assert np.isnan(row.nrmse) and np.isnan(row.nbias)
            cols = [f"{mode}_N0_{s}" for mode in "CR" for s in [11, 29, 47]]
            stats = (a[cols].sub(a.y, axis=0) ** 2).groupby(a.block).sum()
            counts = a.groupby("block").size().values
            n = len(counts)
            samples = np.random.default_rng(20261217).integers(n, size=(10000, n))
            rms = np.sqrt(stats.values[samples].sum(1) / counts[samples].sum(1)[:, None])
            gap = (rms[:, :3] - rms[:, 3:]).mean(1)
            row = bands.loc[case]
            single = np.sqrt(stats.sum(axis=0).values / len(a)).reshape(2, 3)
            same(single[0] - single[1], [row.s11, row.s29, row.s47])
            same(single[0].mean() - single[1].mean(), row.value)
            dev[case] = abs(gap - row.value)
            # Post hoc descriptors of event concentration and dry offsets.
            mass = a.y.groupby(a.block).sum()
            dry = a[a.y == 0]
            print(
                case,
                "rain-equivalent blocks",
                round(mass.sum() ** 2 / (mass @ mass), 2),
                "negative fractions",
                (a[cols + ["pooled", "spread"]] < 0).mean().values.round(3),
                "dry >1",
                (dry[cols].values.reshape(-1, 2, 3) > 1).mean((0, 2)).round(3),
            )
    dev["shared"] = dev["new"] = np.maximum(dev["shared"], dev["new"])
    for case, errors in dev.items():
        same(
            np.quantile(errors, 0.95, method="inverted_cdf"),
            bands.loc[case].high - bands.loc[case].value,
        )
    u = read("transfer_units").query("case=='unseen' & unit=='link'")
    paths = u.pivot(index="id", columns="model", values="rmse")
    paths.index = paths.index.astype(str)
    joined = paths.join(m.query("dataset=='SE'").set_index("link"))
    assert len(joined) == 109 and joined.radio_shift.notna().all()
    print(
        "Unseen rank correlations with median input shift",
        joined[["C", "R", "pooled", "radio_shift"]].corr(method="spearman").radio_shift.round(3),
    )


if __name__ == "__main__":
    diagnostics()
    transfer()
    print("Independent checks passed")
