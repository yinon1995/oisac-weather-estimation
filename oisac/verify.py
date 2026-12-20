"""Reconstruct test measurements, scores and simultaneous bands by other routes."""

import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd
import torch

from .checks import independent_scores, numpy_trace, require
from .contrasts import groups
from .data import digest
from .heldout import CELLS, OUT, SEEDS, WIDTHS, read
from .model import estimator
from .resolution import BASE, KEYS, check_protocol
from .train import DYNAMIC, STATIC


def observations(d):
    masks = read(BASE / "masks.csv")
    keys = masks.loc[(masks.split == "test") & masks.valid, KEYS + ["storm"]]
    pd.testing.assert_frame_equal(keys.sort_values(KEYS).reset_index(drop=True), d[keys.columns])
    require(masks.groupby("storm").split.nunique().max() == 1, "Split overlap")
    with ZipFile("data/raw/OpenMRG.zip") as z:
        g = pd.read_csv(z.open("gauges/city/CityGauges-2015JJA.csv"))
    g.index = pd.to_datetime(g.pop("Time_UTC"), utc=True).to_numpy("datetime64[s]").astype(int)
    largest = 0.0
    with h5py.File("data/raw/cml/cml.nc") as file, np.load(OUT / "slots.npz") as slots:
        clock = file["time"][:]
        for sub, part in d.groupby("sublink"):
            times = part.time.to_numpy()[:, None]
            ix = np.searchsorted(clock, times) + np.arange(60)
            np.testing.assert_array_equal(clock[ix], times + 10 * np.arange(60))
            j = int(np.flatnonzero(file["sublink"][:] == sub).item())
            for channel, tag in [("rsl", "p"), ("tsl", "t")]:
                start = ix.min()
                x = file[channel][start:, j][ix - start]
                np.testing.assert_array_equal(
                    x,
                    slots[("" if tag == "p" else "t") + str(sub)][(times[:, 0] - clock[6]) // 600],
                )
                for side, fun in [("min", np.min), ("max", np.max)]:
                    np.testing.assert_array_equal(
                        fun(x, axis=1), part[tag + side].astype("float32")
                    )
                if tag == "t":
                    continue
                for w in WIDTHS:
                    for offset, name in [(-15, "q"), (15, "s")]:
                        edges = np.arange(-1000, 1001) * w + offset
                        right = np.searchsorted(
                            edges, np.round(x.astype(float) * 100), side="right"
                        )
                        q = (edges[right - 1] + edges[right]) / 200
                        np.testing.assert_array_equal(q.min(1), part[f"{name}{w}min"])
                        np.testing.assert_array_equal(q.max(1), part[f"{name}{w}max"])
            minutes = (times + np.arange(60, 601, 60)).ravel()
            wet = g.loc[minutes, part.gauges.iloc[0].split(",")].to_numpy().reshape(-1, 10, 2)
            np.testing.assert_allclose(wet.sum(1) * 6, part[["g1", "g2"]], atol=1e-12, rtol=0)
            largest = max(largest, abs(wet.sum((1, 2)) * 3 - part.y).max())
    require(largest < 1e-12, "Target mismatch")
    return float(largest)


def boundaries(d):
    # Check each stream at every fresh start and up to two subsequent steps.
    records = d.groupby((d.time.diff().ne(600) | d.sublink.diff().ne(0)).cumsum())
    examples = [r.head(3) for _, r in records]
    maximum, n = 0.0, 0
    for fit in read(OUT / "fits.csv").itertuples():
        folder = Path(fit.folder)
        require(digest(folder / "selected.pt") == fit.checkpoint, "Checkpoint drift")
        net = estimator(
            fit.seed, [np.array(s) for s in json.loads((folder / "fit.json").read_text())["scales"]]
        )
        net.load_state_dict(torch.load(folder / "selected.pt", weights_only=True))
        for cell in CELLS:
            if (int(cell[1:]) if cell.startswith("M") else 0) != fit.width:
                continue
            tag = "p" if cell == "N" else ("s" if cell.startswith("S") else "q") + cell[1:]
            for r in examples:
                x = r[[tag + "min", tag + "max", *DYNAMIC[2:]]].to_numpy(np.float32)
                m = r[STATIC].iloc[0].to_numpy(np.float32)
                if fit.mode == "C":
                    predicted = [u for u, _ in numpy_trace(net, x, m)]
                else:
                    predicted = [next(numpy_trace(net, a[None], m))[0] for a in x]
                actual = r[f"{fit.mode}_{cell}_{fit.seed}"].to_numpy()
                np.testing.assert_allclose(predicted, actual, rtol=5e-5, atol=5e-5)
                maximum = max(maximum, abs(actual - predicted).max())
                n += len(actual)
    return n, float(maximum)


def recompute(d, summary):
    table = {}
    masks = groups(d)
    for group, mask in masks.items():
        if not mask.any() or group == "firstdry":
            continue
        part = d[mask]
        for mode in "CR":
            for cell in CELLS:
                if (
                    group.startswith(("control", "within"))
                    and cell != "N"
                    and not group.endswith(cell[1:])
                ):
                    continue
                values = [independent_scores(part.y, part[f"{mode}_{cell}_{s}"]) for s in SEEDS]
                for metric in ("rmse", "nrmse", "bias", "nbias", "mse"):
                    a = [v["rmse"] ** 2 if metric == "mse" else v[metric] for v in values]
                    if a[0] is not None:
                        table[group, metric, mode, cell] = np.array(a)

    def contrast(row, group, b):
        def at(c):
            return table[group, row.metric, b, c]

        if not row.width:
            return at("N")
        f, m, s = (at(k + str(row.width)) for k in "FMS")
        return dict(
            F=f,
            M=m,
            S=s,
            DF=f - at("N"),
            DM=m - at("N"),
            DS=s - at("N"),
            IM=m - at("N"),
            IF=f - at("N"),
            IS=s - at("N"),
            gain=f - m,
            shift=m - f,
            phase=s - f,
        )[row.effect]

    largest = 0.0
    for r in summary.itertuples():

        def val(g):
            if r.mode == "both":
                return contrast(r, g, "R") - contrast(r, g, "C")
            return contrast(r, g, r.mode)

        v = val("light") - val("stronger") if r.group == "light-stronger" else val(r.group)
        largest = max(
            largest, abs(v - [r.seed11, r.seed29, r.seed47]).max(), abs(v.mean() - r.value)
        )
        require(r.blocks >= 10 or np.isnan(r.low), "Sparse inference")
    require(largest < 1e-12, "Metric discrepancy")
    require(summary.query("group=='dry' and metric in ['nbias','nrmse']").empty, "Dry ratio")
    return float(largest)


def intervals(d, summary):
    # Directly gather the sampled blocks instead of using matrix multiplicities.
    batches = list(d.groupby("storm", sort=True))
    ids = np.random.default_rng(20261217).integers(len(batches), size=(10000, len(batches)))
    counts = np.array([len(r) for _, r in batches])[ids].sum(1)
    totals = np.array([r.y.sum() for _, r in batches])[ids].sum(1)

    def score(mode, cell):
        cols = [f"{mode}_{cell}_{s}" for s in SEEDS]
        squares = np.array(
            [((r[cols].values - r.y.values[:, None]) ** 2).sum(0) for _, r in batches]
        )
        return np.sqrt(squares[ids].sum(1) * counts[:, None]).mean(1) / totals

    data = summary.query("group=='all' and metric=='nrmse'").set_index(["effect", "mode", "width"])
    native = {b: score(b, "N") for b in "CR"}
    families = {}
    for w in (60, 120):
        for k in "FM":
            delta = {b: score(b, k + str(w)) - native[b] for b in "CR"}
            families.setdefault("onset", {})["D" + k, "C", w] = delta["C"]
            families.setdefault(k, {})["I" + k, "both", w] = delta["R"] - delta["C"]
    error = 0.0
    for family in families.values():
        dev = np.array([abs(v - data.at[key, "value"]) for key, v in family.items()])
        rad = np.partition(dev.max(0), 9499)[9499]
        for key in family:
            row = data.loc[key]
            require(np.isfinite(row.low + row.high), "Missing pooled band")
            error = max(error, abs(row.low + rad - row.value), abs(row.high - rad - row.value))
    require(error < 1e-12, "Paired bands differ")
    return float(error)


def diagnostics(d):
    counts = read(OUT / "counts.csv").set_index("group")
    regimes = read(OUT / "regimes.csv")
    matches = read(OUT / "matches.csv")
    dry = read(OUT / "dry.csv")
    masks = groups(d)
    for group, r in counts.iterrows():
        z = d[masks[group]]
        require(len(z) == r.pairs and z.storm.nunique() == r.blocks, "Counts")
        if len(z):
            np.testing.assert_allclose(z.y.mean(), r["mean"], rtol=0, atol=1e-12)
    classified = np.sum([masks[g] for g in regimes.group.unique()], axis=0)
    require(classified.max() == 1, "Regime overlap")
    part = d[classified == 1]
    lookup = d.set_index(KEYS)
    for w in WIDTHS:
        # Reconstruct the whole classified-set MSE interaction without regime weighting.
        def mse(mode, cell):
            cols = [f"{mode}_{cell}_{s}" for s in SEEDS]
            return np.mean((part[cols].values - part.y.values[:, None]) ** 2)

        total = mse("R", f"M{w}") - mse("R", "N") - mse("C", f"M{w}") + mse("C", "N")
        sub = regimes[regimes.width == w]
        np.testing.assert_allclose(total, sub.contribution.sum(), rtol=0, atol=1e-12)
        require((sub.unclassified == len(d) - len(part)).all(), "Context exclusions")
        pairs = matches[matches.width == w]
        require(not pairs.duplicated(["sublink", "dry"]).any(), "Reused dry time")
        require(not pairs.duplicated(["sublink", "wet"]).any(), "Reused wet time")
        require(len(pairs) == counts.at[f"control{w}", "pairs"], "Unmatched dry control")
        for row in pairs.itertuples():
            a = lookup.loc[row.sublink, row.wet]
            b = lookup.loc[row.sublink, row.dry]
            require(a.y > 0 and b.y == 0 and a.tmin == a.tmax == b.tmin == b.tmax, "TSL match")
            require(a.pmin < a.pmax and b.pmin < b.pmax, "No native variation")
            require(a[f"q{w}min"] == a[f"q{w}max"] == b[f"q{w}min"] == b[f"q{w}max"], "Bin match")
    for r in dry.itertuples():
        u = d.loc[masks[r.group], r.fit].to_numpy()
        require(len(u) == r.n and (u > 0).mean() == r.positive, "Dry signs")
        np.testing.assert_allclose(u.clip(min=0).mean(), r.mean_positive, rtol=0, atol=1e-12)
    return len(matches)


def verify():
    check_protocol()
    d = read(OUT / "predictions.csv")
    require(d.valid.all() and not d.duplicated(KEYS).any(), "Unexpected support")
    summary = read(OUT / "contrasts.csv")
    n, err = boundaries(d)
    stats = dict(
        pairs=len(d),
        streams=60,
        target_max=observations(d),
        dry_matches=diagnostics(d),
        forward_checks=n,
        forward_max=err,
        contrast_rows=len(summary),
        score_max=recompute(d, summary),
        band_max=intervals(d, summary),
    )
    stats["sha256"] = {
        f"{name}.csv": digest(OUT / f"{name}.csv")
        for name in (
            "fits",
            "windows",
            "grid",
            "predictions",
            "counts",
            "contrasts",
            "blocks",
            "dry",
            "regimes",
            "matches",
            "event",
            "scales",
            "links",
            "failures",
            "traces",
            *(f"dev-{w}" for w in WIDTHS),
        )
    }
    (OUT / "verification.json").write_text(json.dumps(stats, indent=2))
    print({k: v for k, v in stats.items() if k != "sha256"})


if __name__ == "__main__":
    verify()
