"""Paired inference. Every contrast reuses the same whole-block multiplicities."""

from itertools import product

import numpy as np
import pandas as pd

from .heldout import CELLS, OUT, WIDTHS, SEEDS, predictions, read

REPS = 10_000
METRICS = ["rmse", "bias", "nrmse", "nbias"]
REGIMES = ["onset", "interior", "recession", "steady"]


def samples(d, w):
    """Select after prediction. Never splice histories at a selected time."""
    label = d[f"q{w}min"]
    ok = (d.tmin == d.tmax) & (d.pmin < d.pmax) & (label == d[f"q{w}max"])
    wet = ok & (d.y > 0)
    dry = ok & (d.y == 0)
    pool = {}
    for i in d.index[dry]:
        pool.setdefault((d.sublink[i], d.tmin[i], label[i]), []).append(i)
    pairs = []
    times = d.time.to_numpy()
    for i in d[wet].sort_values(["time", "sublink"]).index:
        candidates = pool.get((d.sublink[i], d.tmin[i], label[i]))
        if candidates:
            j = min(candidates, key=lambda k: (abs(times[k] - times[i]), times[k]))
            candidates.remove(j)
            pairs.append((i, j))
    return wet.to_numpy(), np.array(pairs, dtype=int).reshape(-1, 2)


def groups(d):
    y = d.y.to_numpy()
    past = np.column_stack(
        [
            d.groupby("sublink")
            .y.shift(j)
            .where(d.time - d.groupby("sublink").time.shift(j) == 600 * j)
            for j in range(1, 7)
        ]
    )
    prior = past[:, 0]
    max_prior = past.max(axis=1)
    masks = dict(
        all=np.ones(len(d), bool),
        light=(y > 0) & (y <= 2.4 + 1e-12),
        stronger=y > 2.4 + 1e-12,
        dry=y == 0,
        wet=y > 0,
        onset=(y > 0) & (prior == 0),
        interior=(y > 0) & (prior > 0),
        recession=(y == 0) & (max_prior > 0),
        steady=(y == 0) & (max_prior == 0),
        firstdry=(y == 0) & (prior > 0),
    )
    for w in WIDTHS:
        wet, pairs = samples(d, w)
        masks[f"within{w}"] = wet
        masks[f"control{w}"] = d.index.isin(pairs[:, 1])
    return masks


def draws(n):
    """Row 0 observed, then individual blocks, omissions, bootstrap draws."""
    rng = np.random.Generator(np.random.PCG64(20261217))
    ids = rng.integers(n, size=(REPS, n))
    b = np.zeros((REPS, n), int)
    np.add.at(b, (np.arange(REPS)[:, None], ids), 1)
    return np.vstack([np.ones(n), np.eye(n), 1 - np.eye(n), b])


def pool(y, errors, idx, weights):
    """Sufficient statistics by block and fit. Recompute ratios inside each draw."""
    n = weights.shape[1]
    count = weights @ np.bincount(idx, minlength=n)
    rain = weights @ np.bincount(idx, weights=y, minlength=n)
    sums = np.zeros((n, 2 * errors.shape[1]))
    np.add.at(sums, idx, np.column_stack([errors, errors**2]))
    total, squared = np.split(weights @ sums, 2, axis=1)
    count, rain = count[:, None], rain[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        mse = squared / count
        base = np.sqrt(mse), total / count
        mean = np.where(rain > 0, rain / count, np.nan)
        return (*base, base[0] / mean, base[1] / mean, mse)


def effects(values, cells):
    """Return one vector per contrast, with draws by start."""
    v = values.reshape(len(values), 2, len(cells), len(SEEDS))
    out = {}
    for i, b in enumerate("CR"):
        z = dict(zip(cells, v[:, i].transpose(1, 0, 2)))
        out["native", b, 0] = z["N"]
        for w in WIDTHS:
            if f"M{w}" not in cells:
                continue
            f, m, s = [z[f"{k}{w}"] for k in "FMS"]
            for key, x in [("F", f), ("M", m), ("S", s)]:
                out[key, b, w] = x
                out["D" + key, b, w] = x - z["N"]
            out["gain", b, w] = f - m
            out["shift", b, w] = m - f
            out["phase", b, w] = s - f
    for k in "MFS":
        for w in WIDTHS:
            if (k, "C", w) in out:
                out["I" + k, "both", w] = out["D" + k, "R", w] - out["D" + k, "C", w]
    return out


def band(values):
    """Columns are family members, first row observed, remaining rows resampled."""
    if not np.isfinite(values).all() or (np.ptp(values[1:], axis=0) == 0).any():
        return np.nan
    dist = abs(values[1:] - values[0]).max(axis=1)
    return np.sort(dist)[int(np.ceil(0.95 * len(dist))) - 1]


def summarize(group, metric, results, events, support):
    n = len(events)
    stats, families, rows, blocks = {}, {}, [], []
    for key, x in results.items():
        kind, b, w = key
        family = (
            "onset" if kind in ("DF", "DM") and b == "C" and metric == "nrmse" else kind,
            b,
            "primary" if w in WIDTHS[:2] else str(w),
        )
        families.setdefault(family, []).append(key)
        stats[key] = x.mean(1)
    for fam, keys in families.items():
        draws_ = np.column_stack([np.r_[stats[k][0], stats[k][-REPS:]] for k in keys])
        radius = band(draws_) if support >= 10 else np.nan
        for key in keys:
            kind, b, w = key
            v = stats[key]
            if not np.isfinite(v[0]):
                continue
            one, loo = v[1 : n + 1], v[n + 1 : 2 * n + 1]
            low, high = v[0] - radius, v[0] + radius
            status = "supported" if low > 0 else "contradicted" if high < 0 else "unresolved"
            base = dict(group=group, metric=metric, effect=kind, mode=b, width=w)
            rows.append(
                dict(
                    **base,
                    value=v[0],
                    low=low,
                    high=high,
                    blocks=support,
                    family=fam[0],
                    direction=status if kind not in ("F", "M", "S", "native") else "score",
                    loo_min=np.nanmin(loo),
                    loo_max=np.nanmax(loo),
                    **{f"seed{s}": val for s, val in zip(SEEDS, results[key][0])},
                )
            )
            blocks.extend(
                dict(**base, storm=e, single=a, omit=c) for e, a, c in zip(events, one, loo)
            )
    return rows, blocks


def analyze():
    d = read(OUT / "predictions.csv").query("valid").reset_index(drop=True)
    events, idx = np.unique(d.storm, return_inverse=True)
    if len(events) != 25:
        raise ValueError("Unexpected weather blocks")
    weights = draws(len(events))
    masks = groups(d)
    y = d.y.to_numpy()
    summaries, blocks, counts, dry, classes, regimes = [], [], [], [], {}, {}
    for name, mask in masks.items():
        if name == "firstdry":
            continue
        w0 = next((w for w in WIDTHS if name in (f"within{w}", f"control{w}")), None)
        cells = CELLS if not w0 else ["N", f"F{w0}", f"M{w0}", f"S{w0}"]
        columns = [c for b, k in product("CR", cells) for c in predictions(b, k)]
        u = d.loc[mask, columns].to_numpy()
        a = y[mask]
        support = len(np.unique(idx[mask & (y > 0)])) if a.any() else len(np.unique(idx[mask]))
        counts.append(
            dict(
                group=name,
                pairs=len(a),
                blocks=len(np.unique(idx[mask])),
                support=support,
                mean=a.mean() if len(a) else np.nan,
            )
        )
        if not len(a):
            continue
        if not a.any():
            for col, v in zip(columns, u.T):
                dry.append(
                    dict(
                        group=name,
                        fit=col,
                        n=len(v),
                        positive=(v > 0).mean(),
                        mean_positive=np.maximum(v, 0).mean(),
                        negative=(v < 0).mean(),
                    )
                )
        scores = pool(a, u - a[:, None], idx[mask], weights)
        for metric, values in zip([*METRICS, "mse"], scores):
            if metric.startswith("n") and not a.any():
                continue
            if metric == "mse" and name not in REGIMES:
                continue
            res = effects(values, cells)
            if metric == "mse":
                res = {k: v for k, v in res.items() if k[0] == "IM"}
                regimes[name] = {k: v[0].mean() for k, v in res.items()}
            rows, sub = summarize(name, metric, res, events, support)
            summaries.extend(rows)
            blocks.extend(sub)
            if name == "light":
                classes[metric] = res, support
            if name == "stronger":
                light, other = classes.pop(metric)
                delta = {k: light[k] - res[k] for k in light}
                rows, sub = summarize("light-stronger", metric, delta, events, min(support, other))
                summaries.extend(rows)
                blocks.extend(sub)
    for file, data in [
        ("contrasts", summaries),
        ("blocks", blocks),
        ("counts", counts),
        ("dry", dry),
    ]:
        pd.DataFrame(data).to_csv(OUT / f"{file}.csv", index=False)
    total = sum(masks[g].sum() for g in REGIMES)
    pd.DataFrame(
        [
            dict(
                group=g,
                width=k[2],
                mse_interaction=x,
                contribution=x * masks[g].sum() / total,
                unclassified=len(d) - total,
            )
            for g, res in regimes.items()
            for k, x in res.items()
        ]
    ).to_csv(OUT / "regimes.csv", index=False)


if __name__ == "__main__":
    analyze()
