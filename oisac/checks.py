"""Independent native-resolution checks. Run with python -m oisac.checks."""

import csv
import itertools
import json
import math
from datetime import datetime
from decimal import Decimal
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd
import pynncml as pnc
import torch

from .data import digest
from .model import estimator, predict
from .train import DYNAMIC, STATIC, INPUT, OUTPUT, POLICIES, SEEDS, infer, split_data


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def independent_scores(y, u):
    pairs = list(zip(y, u, strict=True))
    errors = [b - a for a, b in pairs]
    n = len(errors)
    depth = math.fsum(y)
    squared = math.fsum(e * e for e in errors)
    return dict(
        rmse=math.sqrt(squared / n),
        bias=math.fsum(errors) / n,
        nrmse=math.sqrt(n * squared) / depth if depth else None,
        nbias=math.fsum(u) / depth - 1 if depth else None,
    )


def cell_check():
    """Two analytically soluble layers, Eq. 18. Tolerance covers float32 tanh and sums."""
    net = estimator(13, [np.zeros(4), np.ones(4), np.zeros(3), np.ones(3)])
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad:
                p.zero_()
        net.bb.rnn.weight_ih_l0[128, 0] = 1
        net.bb.rnn.weight_ih_l1[128, 0] = 1
        net.rh.fc.weight[0, 0] = 1
    rows = []
    m = torch.zeros(1, 3)
    x = torch.zeros(1, 2, 4)
    x[0, 0, 0] = math.log(3)
    a = 0.5 * math.tanh(0.4)
    for training, mode in itertools.product((True, False), POLICIES):
        net.train(training)
        y, _ = predict(net, x, m, mode)
        blank, _ = predict(net, 0 * x, m, mode)
        _, previous = predict(net, x[:, :1], m, "carry")
        tail, state = predict(net, x[:, 1:], m, mode, previous.detach())
        expect = 0.5 * (math.tanh(0.2) + a) if mode == "carry" else 0.0
        values = [
            (mode, 0, a, y[0, 0]),
            (mode, 1, expect, y[0, 1]),
            ("zero-history", 1, 0.0, blank[0, 1]),
            ("chunk", 1, expect, tail[0, 0]),
            ("layer1", 0, 0.4, previous[0, 0, 0]),
            ("layer2", 0, a, previous[1, 0, 0]),
        ]
        if state is not None:
            values.append(("layer1", 1, 0.2, state[0, 0, 0]))
        for case, step, expected, actual in values:
            value = actual.item()
            err = abs(value - expected)
            require(err <= 8 * np.finfo(np.float32).eps, "Two-step scalar recurrence")
            rows.append(
                dict(
                    training=training,
                    policy=mode,
                    case=case,
                    step=step,
                    expected=expected,
                    observed=value,
                    abs_error=err,
                )
            )
        if mode == "reset":
            require(torch.equal(y[:, 1], blank[:, 1]), "Hidden history in reset")
    return rows


def numpy_trace(net, x, meta):
    """Independent float64 expansion of reset-after-projection equations, one stream."""
    w = {k: v.detach().numpy().astype(float) for k, v in net.state_dict().items()}

    def scale(a, name):
        base = "bb.normalization."
        return (a - w[base + "mean_" + name].ravel()) / w[base + "std_" + name].ravel()

    embed = np.maximum(w["bb.fc_meta.weight"] @ scale(meta, "metadata") + w["bb.fc_meta.bias"], 0)
    h = np.zeros((2, 64))
    for row in scale(x, "dynamic"):
        v = row
        for layer in range(2):

            def projection(branch, value):
                key = f"{branch}_l{layer}"
                return np.split(w["bb.rnn.weight_" + key] @ value + w["bb.rnn.bias_" + key], 3)

            ir, iz, inc = projection("ih", v)
            jr, jz, rec = projection("hh", h[layer])
            r = 1 / (1 + np.exp(-ir - jr))
            z = 1 / (1 + np.exp(-iz - jz))
            candidate = np.tanh(inc + r * rec)
            h[layer] = candidate + z * (h[layer] - candidate)
            v = h[layer]
        rate = w["rh.fc.weight"][0] @ np.r_[v, embed] + w["rh.fc.bias"][0]
        yield rate, h.copy()


def original_and_adapted(frame, scales):
    """Use the bundled network only on a synthetic example in its own coordinate system."""
    base = pnc.scm.rain_estimation.one_step_network(
        2, pnc.neural_networks.RNNType.GRU, pretrained=True
    )
    norm = base.bb.normalization
    x = norm.mean_dynamic.detach().reshape(1, 4).repeat(3, 1)
    x[1, 1] -= 1
    m = norm.mean_metadata.detach().reshape(5)
    local = estimator(11, scales)
    examples = [
        ("bundled", base, x, m),
        (
            "adapted",
            local,
            torch.Tensor(frame[DYNAMIC].iloc[:3].to_numpy(float, copy=True)),
            torch.Tensor(frame[STATIC].iloc[0].to_numpy(float, copy=True)),
        ),
    ]
    rows = []
    for case, net, values, metadata in examples:
        state = net.init_state(1)
        for t, (expected, hidden) in enumerate(numpy_trace(net, values.numpy(), metadata.numpy())):
            u, state = net(values[None, t : t + 1], metadata[None], state)
            err = abs(u.item() - expected)
            state_err = np.max(np.abs(state.detach().numpy()[:, 0] - hidden))
            # Three short recurrent steps with up to 80 terms per dot product.
            np.testing.assert_allclose(state.detach().numpy()[:, 0], hidden, atol=5e-5, rtol=5e-5)
            np.testing.assert_allclose(u.item(), expected, atol=5e-5, rtol=5e-5)
            rows.append(
                dict(
                    case=case,
                    step=t,
                    expected=expected,
                    observed=u.item(),
                    abs_error=err,
                    state_max=state_err,
                )
            )
    return rows


def raw_check(frame, raw=Path("data/raw")):
    """Rebuild training and validation via HDF5, CSV decimal sums and explicit UTC keys."""
    folder = INPUT.parent
    calendar = pd.read_csv(folder / "calendar.csv")
    require(calendar.time.is_unique and (calendar.time.diff().dropna() == 600).all(), "Clock")
    require(calendar.groupby("storm").split.nunique().max() == 1, "Storm overlap")
    require(frame.merge(calendar, on=["time", "storm", "split"]).shape[0] == len(frame), "Calendar")
    # Consecutive non-overlapping supports imply no shared samples across partitions.
    boundaries = calendar.loc[calendar.split.ne(calendar.split.shift()), "time"].tolist()[1:]
    require(len(boundaries) == 2, "Split count")
    support = []
    groups = list(calendar.groupby("split", sort=False))
    for (a, left), (b, right) in itertools.combinations(groups, 2):

        def shared_times(offsets):
            first = (left.time.to_numpy()[:, None] + offsets).ravel()
            second = (right.time.to_numpy()[:, None] + offsets).ravel()
            return np.intersect1d(first, second).size

        overlap = dict(
            storms=len(set(left.storm) & set(right.storm)),
            radio_slots=shared_times(np.arange(0, 600, 10)),
            gauge_minutes=shared_times(np.arange(60, 601, 60)),
        )
        require(not any(overlap.values()), "Overlapping observation supports")
        support.append(dict(earlier=a, later=b, **overlap))
    pd.DataFrame(support).to_csv(OUTPUT / "overlap.csv", index=False)
    with ZipFile(raw / "OpenMRG.zip") as z:
        with z.open("gauges/city/CityGauges-2015JJA.csv") as f:
            records = csv.DictReader(TextIOWrapper(f))
            daily = {}
            depths = {}
            names = records.fieldnames[1:]
            for r in records:
                sec = int(datetime.fromisoformat(r["Time_UTC"]).timestamp())
                depths[sec] = {g: Decimal(r[g]) if r[g] != "NA" else None for g in names}
                seen = daily.setdefault((sec - 1) // 86400, set())
                seen.update(g for g in names if depths[sec][g])
        national = {}
        with z.open("gauges/smhi/GbgA-71420-2015JJA.csv") as f:
            for r in csv.DictReader(TextIOWrapper(f)):
                if r["Pvol_QC"] == "G" and r["Pvol_mm"] != "NA":
                    day = (int(datetime.fromisoformat(r["Time_UTC"]).timestamp()) - 1) // 86400
                    national[day] = national.get(day, 0) + Decimal(r["Pvol_mm"])
        missing = {
            (day, g)
            for day, seen in daily.items()
            if len(seen) >= 5 and national.get(day, 0) >= 2
            for g in set(names) - seen
        }
        flagged = pd.read_csv(folder / "outages.csv")
        require(
            missing == {(min(daily) + r.day_since_june_1, r.gauge) for r in flagged.itertuples()},
            "Gauge-day mismatch",
        )
    m = pd.read_csv(folder / "masks.csv")
    rows = []
    with h5py.File(raw / "cml/cml.nc") as f:
        clock = f["time"][:]
        for cut in boundaries:
            require(
                cut in depths and cut + 60 in depths and cut in clock and cut - 10 in clock,
                "Cut boundary records",
            )
        ids = sorted(frame.sublink.unique())
        columns = [int(np.flatnonzero(f["sublink"][:] == sub).item()) for sub in ids]
        end = np.searchsorted(clock, boundaries[-1])

        def read(name):
            return np.vstack(
                [f[name][lo : min(lo + 12000, end)][:, columns] for lo in range(0, end, 12000)]
            )

        received, transmitted = read("rsl"), read("tsl")
        for sub, data in frame.groupby("sublink"):
            p, t = received[:, ids.index(sub)], transmitted[:, ids.index(sub)]
            observed = data.set_index("time")
            gauges = data.gauges.iloc[0].split(",")
            max_err, n, wet = 0.0, 0, 0
            for k in m.loc[(m.sublink == sub) & (m.split != "test")].itertuples():
                begin = np.searchsorted(clock, k.time)
                sl = slice(begin, begin + 60)
                require(clock[begin] == k.time and clock[begin + 59] == k.time + 590, "Radio time")
                mm = [depths[k.time + 60 * j][g] for j in range(1, 11) for g in gauges]
                radio = p[sl].max() < 1e10 and t[sl].max() < 1e10
                labeled = None not in mm and not any(
                    (k.time // 86400, g) in missing for g in gauges
                )
                require(
                    radio == (k.time in observed.index) and (radio and labeled) == k.valid,
                    "Support mismatch",
                )
                if not radio:
                    continue
                require(np.isfinite(observed.at[k.time, "y"]) == labeled, "Outage mask")
                if labeled:
                    n += 1
                    amount = float(sum(mm) / len(gauges))
                    wet += amount > 0
                    max_err = max(max_err, abs(observed.at[k.time, "y"] / 6 - amount))
                for col, val in zip(DYNAMIC, [min(p[sl]), max(p[sl]), min(t[sl]), max(t[sl])]):
                    require(np.float32(observed.at[k.time, col]) == val, "Channel mismatch")
            require(n == data.y.count() and max_err < 1e-12, "Pair count or depth mismatch")
            rows.append(dict(sublink=int(sub), pairs=n, wet=wet, dry=n - wet, max_mm=max_err))
    return rows


def boundary_trace(net, val, u):
    """Reconstruct the first output after each split, direction change and radio gap."""
    starts = val.loc[val.sublink.ne(val.sublink.shift()) | val.time.diff().ne(600)]
    for i, row in starts.iterrows():
        x = row[DYNAMIC].to_numpy(np.float32)[None]
        meta = row[STATIC].to_numpy(np.float32)
        expected, _ = next(numpy_trace(net, x, meta))
        np.testing.assert_allclose(u[i], expected, atol=5e-5, rtol=5e-5)
        yield dict(
            sublink=row.sublink,
            time=row.time,
            expected=expected,
            observed=u[i],
            abs_error=abs(expected - u[i]),
        )


def verify_fit(val, mode, seed, folder):
    from pynncml.metrics.regression import rmse

    run = json.loads((folder / "fit.json").read_text())
    require(
        run["input_sha256"] == digest(INPUT)
        and run["policy"] == mode
        and run["seed"] == seed
        and run["checkpoint_sha256"] == digest(folder / "selected.pt"),
        "Fit provenance",
    )
    saved = pd.read_csv(folder / "validation.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(val, saved[val.columns], check_exact=True)
    u, y = saved.prediction.to_numpy(), saved.y.to_numpy()
    require(np.isfinite(u).all() and np.ptp(u) > 0, "Nonfinite or constant prediction")
    net = estimator(seed, [np.array(s) for s in run["scales"]])
    net.load_state_dict(torch.load(folder / "selected.pt", weights_only=True))
    reconstructed = infer(net, mode, val)
    np.testing.assert_array_equal(reconstructed, u)
    pd.DataFrame(boundary_trace(net, val, u)).to_csv(folder / "boundaries.csv", index=False)
    valid = np.isfinite(y)
    y, u = y[valid], u[valid]
    metrics = independent_scores(y, u)
    hist = pd.read_csv(folder / "history.csv", float_precision="round_trip")
    best = hist.loc[hist.rmse.idxmin()]
    require(best.epoch == run["selected"] and len(hist) == run["epochs"], "Selection mismatch")
    delta = max(abs(best[k] - v) for k, v in metrics.items())
    require(delta < 1e-12 and abs(rmse(u, y) - metrics["rmse"]) < 1e-12, "Arithmetic mismatch")
    dry = y == 0
    row = dict(
        policy=mode,
        seed=seed,
        epoch=run["selected"],
        n=len(y),
        **metrics,
        dry_rmse=independent_scores(y[dry], u[dry])["rmse"],
        dry_bias=float(np.mean(u[dry])),
        wet_rmse=independent_scores(y[~dry], u[~dry])["rmse"],
        negative=float((u < 0).mean()),
        low=u.min(),
        high=u.max(),
        std=u.std(),
        metric_delta=delta,
        prediction_delta=float(abs(reconstructed[valid] - u).max()),
        sha256=run["checkpoint_sha256"],
    )
    return row


def verify():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pairs = pd.read_csv(INPUT, float_precision="round_trip")
    train, val, scales = split_data(pairs)
    pd.DataFrame(raw_check(pairs)).to_csv(OUTPUT / "alignment.csv", index=False)
    pd.DataFrame(cell_check()).to_csv(OUTPUT / "controlled.csv", index=False)
    pd.DataFrame(original_and_adapted(train, scales)).to_csv(OUTPUT / "network.csv", index=False)
    rows, replay = [], []
    for seed in SEEDS:
        fits = [OUTPUT / f"{mode}-{seed}" for mode in POLICIES]
        require(digest(fits[0] / "initial.pt") == digest(fits[1] / "initial.pt"), "Unpaired start")
        for mode, folder in zip(POLICIES, fits):
            fit = json.loads((folder / "fit.json").read_text())
            for expected, actual in zip(scales, fit["scales"], strict=True):
                np.testing.assert_array_equal(expected, actual)
            rows.append(verify_fit(val, mode, seed, folder))
            if seed == SEEDS[0]:
                repeat = OUTPUT / (folder.name + "-repeat")
                for item in (
                    "initial.pt",
                    "history.csv",
                    "selected.pt",
                    "validation.csv",
                    "fit.json",
                ):
                    original, repeated = digest(folder / item), digest(repeat / item)
                    require(original == repeated, f"Replay {mode} {item}")
                    replay.append(
                        dict(
                            policy=mode,
                            seed=seed,
                            artifact=item,
                            original=original,
                            repeated=repeated,
                        )
                    )
    pd.DataFrame(replay).to_csv(OUTPUT / "replay.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / "scores.csv", index=False)
    print("All validation keys, selected weights, metrics and same-seed replays agree.")


if __name__ == "__main__":
    verify()
