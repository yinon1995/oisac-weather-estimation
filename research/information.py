"""Exploratory information diagnostics, specified before scoring.

* Original four directions, native and the two primary grids. Each k uses a
  complete radio history in one split and direction. No label-history inputs.
  Compare exact extrema and a last-slot snapshot. Both retain full prior extrema.
  Also score each fitted predictor on the common test intersection (144 prior windows).
* Z is the sign of (largest preceding loss envelope - current envelope).
  Preserve ties, especially on the added grids. Direction identifies metadata.
* Estimate three rainfall class probabilities and continuous means in saturated
  training cells with three pseudo-observations from the parent (direction,
  then current). No hyperparameter search. Evaluate unclipped on identical keys.
* Primary exploratory family: log-score gain for extrema at each q,k and
  its two changes from native (35 entries). Separate sensitivity family for
  the cross-storm history control. Other comparisons remain descriptive.
  Draw 10,000 whole blocks jointly. Require at least ten wet blocks and
  finite nondegenerate replicates. No claim of identifying continuous CMI.
* Post-score descriptive check only: exclude histories reaching into another
  weather block to gauge sensitivity to dependence between adjacent blocks.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("results/gate02")
OUT = Path(__file__).resolve().parent / "evidence"
WIDTHS = (0, 60, 120)
K = (1, 3, 6, 12, 24, 48, 144)
PRIOR = 3
DRAWS = np.random.default_rng(20261217).integers(25, size=(10000, 25))
WEIGHTS = np.zeros((10000, 25))
np.add.at(WEIGHTS, (np.arange(10000)[:, None], DRAWS), 1)
W = np.vstack([np.ones(25), 1 - np.eye(25), WEIGHTS])


def targets(y):
    # Dry, light through 2.4 mm/h, stronger. The mean uses the original rates.
    return (y > 0).astype(int) + (y > 2.4 + 1e-12)


def cellfit(ids, y, tr, parent=None):
    """Categorical frequencies and first moment fitted to training labels only."""
    n = ids.max() + 1 if parent is None else len(parent[0])
    count = np.bincount(ids[tr], minlength=n)
    total = np.bincount(ids[tr], weights=y[tr], minlength=n)
    c = 3 * ids[tr] + targets(y[tr])
    freq = np.bincount(c, minlength=3 * n).reshape(n, 3)
    if parent is None:
        assert np.all(count > 0)
        p = (freq + 0.5) / (count[:, None] + 1.5)
        mean = total / count
    else:
        p0, m0, _ = parent
        p = (freq + PRIOR * p0) / (count[:, None] + PRIOR)
        mean = (total + PRIOR * m0) / (count + PRIOR)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-13, rtol=0)
    return p, mean, count


def forecast(link, x, z, y, tr):
    meta = cellfit(link, y, tr)
    parent = np.zeros(x.max() + 1, int)
    parent[x] = link
    np.testing.assert_array_equal(parent[x], link)
    cur = cellfit(x, y, tr, tuple(a[parent] for a in meta))
    # Provide probabilities for all cue alternatives, including unobserved ones.
    child = tuple(np.repeat(a, 3, axis=0) for a in cur)
    ids = 3 * x + z
    his = cellfit(ids, y, tr, child)
    return (
        tuple(a[link] for a in meta),
        tuple(a[x] for a in cur),
        tuple(a.reshape((x.max() + 1, 3) + a.shape[1:])[x] for a in his),
    )


def entropy(x, c):
    """Descriptive empirical conditional entropy with no empty-cell terms."""
    vals = np.bincount(3 * x + c)[3 * x + c] / np.bincount(x)[x]
    return -np.log2(vals).mean()


def substitution(x, z, logp, b, resample=True):
    """Ordered cross-block pairs sharing X. Compute all swaps using block totals."""
    groups = x * 25 + b
    n = (x.max() + 1) * 25
    counts = np.bincount(groups * 3 + z, minlength=3 * n).reshape(-1, 25, 3)
    delta = logp[np.arange(len(z)), z, None] - logp
    totals = np.stack([np.bincount(groups, weights=a, minlength=n) for a in delta.T], 1)
    # For each receiver block, sum true-minus-donor log scores by donor block.
    cost = totals.reshape(-1, 25, 3).transpose(1, 0, 2).reshape(25, -1)
    donor = counts.transpose(1, 0, 2).reshape(25, -1)
    num = cost @ donor.T
    den = counts.sum(2).T @ counts.sum(2)
    np.fill_diagonal(num, 0)
    np.fill_diagonal(den, 0)

    # A resampled copy of the same storm is never its own independent donor.
    def paired(a):
        return ((W @ a) * W).sum(1) if resample else np.array([a.sum()])

    same = counts.sum(2)
    donors = same.sum(1)[x] - same[x, b]
    different = donors > (counts.sum(1)[x, z] - counts[x, b, z])
    supported = donors > 0
    assert np.isclose(den.sum(), (same.sum(1)[x] - same[x, b]).sum())
    return paired(num) / paired(den), supported, different, int(den.sum())


def synthetic():
    """Balanced binary cells with conditional independence or a known information gain."""
    checks = []
    for shift in (0.0, 0.15):
        # Each block has identical proportions. Class-1 risks are 0.25 or 0.75 ± shift.
        x, z, b, r = np.indices((2, 2, 26, 100)).reshape(4, -1)
        p = 0.25 + 0.5 * x + shift * (2 * z - 1)
        y = (r + 0.5 < p * 100).astype(float)
        train = b == 25
        _, current, hist = forecast(0 * x, x, z, y, train)
        # Replacing held-out responses must leave the training forecasts unchanged.
        _, _, other = forecast(0 * x, x, z, np.where(train, y, 1 - y), train)
        np.testing.assert_array_equal(hist[0], other[0])
        i = np.where(~train)[0]
        lp = np.log2(hist[0][i, :, targets(y[i])])
        gain = np.mean(lp[np.arange(len(i)), z[i]] - np.log2(current[0][i, targets(y[i])]))
        swap, _, _, _ = substitution(x[i], z[i], lp, b[i])
        # Verify the block-matrix calculation by directly enumerating donor scores.
        brute = np.mean(
            [
                lp[j, z[t]] - lp[j, z[i[(x[i] == x[t]) & (b[i] != b[t])]]].mean()
                for j, t in enumerate(i)
                if b[t] == 0
            ]
        )
        np.testing.assert_allclose(swap[0], brute, atol=1e-12)

        def h(p):
            return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

        truth = h(0.25) - 0.5 * (h(0.25 - shift) + h(0.25 + shift))
        plugin = entropy(x[i], targets(y[i])) - entropy(3 * x[i] + z[i], targets(y[i]))
        np.testing.assert_allclose(plugin, truth, atol=1e-12)
        assert abs(gain - truth) < 0.0001 and (abs(swap[0]) < 1e-12 if not shift else swap[0] > 0)
        checks.append(dict(shift=shift, truth=truth, plugin=plugin, gain=gain, swap=swap[0]))
    return checks


def radio(w, width):
    """Integer hundredths of a dB. Validate all extrema against saved windows."""
    with np.load(SOURCE / "slots.npz") as f:
        ids = sorted(w.sublink.unique())
        p = np.vstack([f[str(i)] for i in ids]).astype(float)
        t = np.vstack([f["t" + str(i)] for i in ids]).astype(float)
    ix = w.valid.to_numpy()
    p, t = (np.rint(100 * a[ix]).astype(int) for a in (p, t))
    if width:
        p = -15 + width * ((p + 15) // width) + width // 2
    tag = f"q{width}" if width else "p"
    channels = np.c_[p.min(1), p.max(1), t.min(1), t.max(1)]
    expected = w.loc[ix, [tag + "min", tag + "max", "tmin", "tmax"]].to_numpy()
    np.testing.assert_array_equal(channels, np.rint(expected * 100))
    return channels, np.c_[p[:, -1], t[:, -1]]


def state_exchange(rows, cell, blocks, width, pairs):
    """Post hoc bridge, fixed before its own scoring. All and only the k=12
    cross-block class-control pairs, at each corresponding current grid.
    Use full incoming matched Carry states, no conditioning on rain.
    Donor minus true MSE jointly across three grids, no cross-grid subtraction
    because eligible pairs change. Reset is the negative control.
    """
    p = pd.read_csv(SOURCE / "predictions.csv").set_index(["sublink", "time"])
    p = p.loc[pd.MultiIndex.from_frame(rows[["sublink", "time"]])]
    y = p.y.to_numpy()
    np.testing.assert_array_equal(y, rows.y)
    grid = f"M{width}" if width else "N"

    # For exact current matches f(X_i,h_j)=f(X_j,h_j). Ordered
    # pairs have equal weight in each direction, so quadratic terms cancel.
    def totals(a):
        return np.bincount(25 * cell + blocks, weights=a, minlength=25 * (cell.max() + 1)).reshape(
            -1, 25
        )

    n = totals(np.ones(len(y)))
    sy = totals(y)
    den = n.T @ n
    np.fill_diagonal(den, 0)
    assert den.sum() == pairs
    mass = (W @ den * W).sum(1)
    wet = totals(y > 0).T @ n
    np.fill_diagonal(wet, 0)
    effects = []
    for seed in (11, 29, 47):
        r = p[f"R_{grid}_{seed}"].to_numpy()
        assert pd.Series(r).groupby(cell).agg(np.ptp).max() < 1e-5
        f = p[f"C_{grid}_{seed}"].to_numpy()
        # Independent summation of directed squared losses verifies the symmetry.
        a = totals(y * f).T @ n - sy.T @ totals(f)
        num = a + a.T
        direct = (
            totals(y * y).T @ n
            + n.T @ totals(f * f)
            - 2 * sy.T @ totals(f)
            - totals((y - f) ** 2).T @ n
        )
        np.testing.assert_allclose(num, (direct + direct.T) / 2, atol=1e-7)
        np.fill_diagonal(num, 0)
        effects.append((W @ num * W).sum(1) / mass)
    return np.array(effects), wet.sum() / pairs


def diagnostics(d, X, past, train, test, common, summary, strata, families, key):
    """Forecast rainfall and assess three different log-score contrasts."""
    use = train | test
    subset = d[use]
    link = pd.factorize(subset.sublink)[0]
    x = np.unique(np.c_[link, X[use]], axis=0, return_inverse=True)[1].ravel()
    z = np.sign(past[use] - (X[use, -1] - X[use, 0])).astype(int) + 1
    rates = subset.y.to_numpy()
    i = np.where(test[use])[0]
    meta, cur, his = forecast(link, x, z, rates, train[use])
    x, z, y, link = x[i], z[i], rates[i], subset.sublink.to_numpy()[i]
    c = targets(y)
    lp0 = np.log2(cur[0][i, c])
    lp1 = np.log2(his[0][i, :, c])
    gain = lp1[np.arange(len(c)), z] - lp0
    m0, m1 = cur[1][i], his[1][i, z]
    delta = (m0 - y) ** 2 - (m1 - y) ** 2
    blocks = subset.storm.to_numpy()[i] - 51
    assert np.all((blocks >= 0) & (blocks < 25))
    n = np.bincount(blocks, minlength=25)
    g = (W @ np.bincount(blocks, weights=gain, minlength=25)) / (W @ n)
    np.testing.assert_allclose(g[0], gain.mean(), atol=1e-12)
    swap, matched, different, pairs = substitution(x, z, lp1, blocks)
    oracle = entropy(x, c)

    def support(mask):
        return len(np.unique(blocks[mask & (y > 0)]))

    counts = support(y >= 0)
    bridge = {}
    if key["current"] == "extrema" and key["k"] == 12:
        effects, wet_share = state_exchange(subset.iloc[i], x, blocks, key["width"], pairs)
        families["state"][(key["width"], 12)] = (effects.mean(0), support(matched))
        bridge = dict(
            wet_pair_fraction=wet_share,
            **dict(zip(["state11", "state29", "state47"], effects[:, 0])),
        )
    fixed = common[test]
    prev = subset.time.to_numpy()[i] - 600 * key["k"]
    min_time = d.attrs["block_start"][blocks]
    inside = prev >= min_time
    interior_swap = substitution(x[inside], z[inside], lp1[inside], blocks[inside], False)[0][0]

    def scores(mask):
        out = {}
        for label, m in [("current", m0), ("history", m1)]:
            e = (m - y)[mask]
            mean = y[mask].mean()
            out["rmse_" + label] = np.sqrt(np.mean(e**2))
            out["bias_" + label] = e.mean()
            out["mae_" + label] = np.abs(e).mean()
            out["nrmse_" + label] = out["rmse_" + label] / mean if mean else np.nan
            out["nbias_" + label] = e.mean() / mean if mean else np.nan
        return out

    summary.append(
        dict(
            **key,
            **bridge,
            train=train.sum(),
            test=len(y),
            common_n=fixed.sum(),
            common_wet_blocks=support(fixed),
            common_gain=gain[fixed].mean(),
            within_n=inside.sum(),
            within_gain=gain[inside].mean(),
            within_swap=interior_swap,
            wet=sum(y > 0),
            wet_blocks=counts,
            cells=len(np.unique(x)),
            seen_current=np.mean(cur[2][i] > 0),
            seen_context=np.mean(his[2][i, z] > 0),
            ce_link=-np.log2(meta[0][i, c]).mean(),
            ce_current=-lp0.mean(),
            ce_history=-lp0.mean() - gain.mean(),
            gain=gain.mean(),
            oracle_entropy=oracle,
            oracle_gain=oracle + lp0.mean() + gain.mean(),
            plugin=oracle - entropy(3 * x + z, c),
            swap=swap[0],
            swap_pairs=pairs,
            matched=matched.sum(),
            different=different.sum(),
            matched_wet_blocks=support(different),
            mse_gain=delta.mean(),
            **scores(y >= 0),
            mean=y.mean(),
        )
    )
    if key["current"] != "extrema":
        return
    idx = (key["width"], key["k"])
    families["gain"][idx] = (g, counts)
    families["swap"][idx] = (swap, support(different))
    masks = {"dry": c == 0, "wet": c > 0, "light": c == 1, "stronger": c == 2}
    masks.update({str(j): link == j for j in np.unique(link)})
    for label, m in masks.items():
        strata.append(
            dict(
                **key,
                group=label,
                n=m.sum(),
                blocks=len(np.unique(blocks[m])),
                gain=gain[m].mean(),
                mse_gain=delta[m].mean(),
                **scores(m),
            )
        )


def bands(families):
    out = []
    for name, fam in families.items():
        # Native and coarse scores share keys at each k. Use the same draws for changes.
        if name == "gain":
            for (w, k), (v, n) in list(fam.items()):
                if w:
                    fam[(f"{w}-native", k)] = (v - fam[(0, k)][0], n)
        good = [
            v for v, n in fam.values() if n >= 10 and np.isfinite(v).all() and np.ptp(v[26:]) > 0
        ]
        radius = np.sort(np.max([abs(v[26:] - v[0]) for v in good], axis=0))[9499]
        for (w, k), (v, n) in fam.items():
            r = radius if any(v is a for a in good) else np.nan
            out.append(
                dict(
                    family=name,
                    width=w,
                    k=k,
                    wet_blocks=n,
                    value=v[0],
                    low=v[0] - r,
                    high=v[0] + r,
                    omit_min=v[1:26].min(),
                    omit_max=v[1:26].max(),
                )
            )
    return out


def main():
    checks = synthetic()
    w = pd.read_csv(SOURCE / "windows.csv")
    d = w[w.valid].reset_index(drop=True)
    assert (
        w.equals(w.sort_values(["sublink", "time"])) and not w.duplicated(["sublink", "time"]).any()
    )
    assert w.groupby("storm").split.nunique().max() == 1
    starts = w[w.split == "test"].groupby("storm").time.min()
    np.testing.assert_array_equal(starts.index, np.arange(51, 76))
    d.attrs["block_start"] = starts.to_numpy()
    # Gauge gaps do not erase observable radio history.
    whole = w[~w.radio_missing].copy()
    new = (
        whole.time.diff().ne(600) | whole.split.ne(whole.split.shift()) | whole.sublink.diff().ne(0)
    )
    records = new.cumsum()
    common = whole.groupby(records).cumcount()[whole.valid].to_numpy() >= max(K)
    summary, strata, families = [], [], {"gain": {}, "swap": {}, "state": {}}
    for width in WIDTHS:
        extrema, snapshot = radio(w, width)
        tag = f"q{width}" if width else "p"
        loss = (100 * (whole.tmax - whole[tag + "min"])).round()
        for k in K:
            past = loss.groupby(records).transform(lambda a: a.shift().rolling(k).max())
            h = past[whole.valid].to_numpy()
            train = (d.split == "train").to_numpy() & np.isfinite(h)
            test = (d.split == "test").to_numpy() & np.isfinite(h)
            for name, X in [("extrema", extrema), ("snapshot", snapshot)]:
                diagnostics(
                    d,
                    X,
                    h,
                    train,
                    test,
                    common,
                    summary,
                    strata,
                    families,
                    dict(current=name, width=width, k=k),
                )
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, rows in [
        ("diagnostics", summary),
        ("strata", strata),
        ("bands", bands(families)),
        ("synthetic", checks),
    ]:
        pd.DataFrame(rows).to_csv(OUT / f"c_{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
