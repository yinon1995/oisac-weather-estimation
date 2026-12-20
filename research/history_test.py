"""Exploratory history interventions. Run from repository root. No fitting.

Fixed before computing new scores. Native and 0.6/1.2 dB matched models, original
starts. A length k counts past inputs only. Keep the current input last. Truncate
to min(k, uninterrupted age), include k=0 and all available history. Reverse
only the preceding 24 (or fewer available) for the corruption diagnostic.

Primary substitution: same link, same four native extrema, same constant TSL
over the last 24 inputs plus current, both ages >=24. Use exactly those 24
preceding windows with zero state at their start. The donor bank is prior
validation radio only, never rainfall. Average losses uniformly over eligible
donor blocks then times within a block. Require at least three distinct donor
blocks. Keep targets and donors identical across widths. Secondary swaps:
full available state using matching dyadic prior-length bands starting at 24,
and past 24 with matching at deployed resolution only. Separate selection
diagnostics. Do not compare different support as a quantization effect.

Primary contrasts: donor minus true RMSE, and increase in this difference from
native, one simultaneous family (3 levels + 2 interactions). Secondary families
separate by comparison, subset and supported widths. Fixed-bank inference,
10,000 shared 25-block draws PCG64(20261217), centered 95% max deviations,
>=10 wet blocks or dry blocks on dry subsets, leave one target and (for
primary) one donor block out, keeping primary eligibility fixed. Report seed
contrasts separately. No outcome-based tuning.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path.cwd()))
from oisac.data import digest
from oisac.model import estimator
from oisac.train import SEEDS, STATIC, infer

G = Path("results/gate02")
OUT = Path(__file__).resolve().parent / "evidence"
WIDTHS = (0, 60, 120)
K = 24
LAGS = (0, 1, 3, 6, 12, 24, 48, 144)


@torch.no_grad()
def limited(net, frame, full, k, reverse=False):
    # Avoid allocating padded histories. Short chronological records already
    # have the right predictions. Short reversed histories need explicit replay.
    out = full.copy()
    x = torch.tensor(frame[["pmin", "pmax", "tmin", "tmax"]].values, dtype=torch.float32)
    meta = torch.tensor(frame[STATIC].values, dtype=torch.float32)
    age = np.minimum(frame.age.to_numpy(), k)
    starts = np.arange(len(frame)) - age
    np.testing.assert_array_equal(frame.sublink.values[starts], frame.sublink)
    np.testing.assert_array_equal(frame.time.values[starts] + age * 600, frame.time)
    for lag in range(2, k + 1) if reverse else [k]:
        ix = np.flatnonzero(age == lag)
        past = np.arange(-lag, 0)
        offsets = np.r_[past[::-1] if reverse else past, 0]
        for start in range(0, len(ix), 512):
            i = ix[start : start + 512]
            sample = x[i[:, None] + offsets]
            torch.testing.assert_close(sample[:, -1], x[i], rtol=0, atol=0)
            y, _ = net(sample, meta[i], net.init_state(len(i)))
            out[i] = y[:, -1, 0].numpy()
    return out


def inputs(width):
    p = f"q{width}" if width else "p"
    return [p + "min", p + "max", "tmin", "tmax"]


@torch.no_grad()
def verify_swap(net, frame, expected):
    # Literal two-layer state transfer on one representative of every eligible stratum.
    keys = ["sublink", *inputs(0)]
    bank = frame[frame.eligible & frame.split.eq("validation")]
    viable = bank.groupby(keys).storm.transform("nunique") >= 3
    donors = bank[viable].reset_index().drop_duplicates(keys)
    targets = frame[frame.eligible & frame.split.eq("test")].reset_index().drop_duplicates(keys)
    pairs = donors.merge(targets, on=keys)
    j, i = pairs.index_x.to_numpy(copy=True), pairs.index_y.to_numpy(copy=True)
    x = torch.tensor(frame[inputs(0)].values, dtype=torch.float32)
    meta = torch.tensor(frame[STATIC].values[i], dtype=torch.float32)
    _, state = net(x[j[:, None] + np.arange(-K, 0)], meta, net.init_state(len(i)))
    swapped, _ = net(x[i, None, :], meta, state)
    np.testing.assert_allclose(swapped[:, 0, 0].numpy(), expected[j], atol=3e-6, rtol=0)


def predictions(bank, target, width):
    cell = f"M{width}" if width else "N"
    fits = pd.read_csv(G / "fits.csv").query("width==@width and mode=='C'").set_index("seed")
    frame = pd.concat([bank, target], ignore_index=True)
    frame[inputs(0)] = frame[inputs(width)].to_numpy()
    features = frame.iloc[len(bank) :].reset_index(drop=True)
    arrays = {}
    for seed in SEEDS:
        fit = fits.loc[seed]
        path = Path(fit.folder)
        assert digest(path / "selected.pt") == fit.checkpoint
        scales = json.loads((path / "fit.json").read_text())["scales"]
        net = estimator(seed, [np.array(s) for s in scales])
        net.load_state_dict(torch.load(path / "selected.pt", weights_only=True, map_location="cpu"))
        net.eval()
        val = pd.read_csv(path / "validation.csv")
        np.testing.assert_array_equal(val[["sublink", "time"]], bank[["sublink", "time"]])
        both = np.r_[val.prediction, target[f"C_{cell}_{seed}"]]
        full = both[len(bank) :]
        for v, y in [
            (frame.iloc[: len(bank)].reset_index(drop=True), both[: len(bank)]),
            (features, full),
        ]:
            np.testing.assert_allclose(infer(net, "carry", v), y, rtol=0, atol=1e-6)
        out = dict(full=full, reset=target[f"R_{cell}_{seed}"].values, bank=both[: len(bank)])
        for lag in LAGS:
            if lag == K:
                u = limited(net, frame, both, K)
                verify_swap(net, frame, u)
                out[lag], out["bank24"] = u[len(bank) :], u[: len(bank)]
            else:
                out[lag] = limited(net, features, full, lag)
        out["reverse"] = limited(net, features, full, K, True)
        for name, u in out.items():
            arrays.setdefault(name, []).append(u)
        print(width, seed, "checkpoint and histories verified", flush=True)
    return {name: np.column_stack(rows) for name, rows in arrays.items()}


def load():
    torch.set_num_threads(1)
    hashes = json.loads((G / "verification.json").read_text())["sha256"]
    for f in ("windows.csv", "predictions.csv", "fits.csv"):
        assert hashes[f] == digest(G / f)
    v = (
        pd.read_csv(G / "windows.csv")
        .query("split=='validation' and not radio_missing")
        .reset_index(drop=True)
    )
    t = pd.read_csv(G / "predictions.csv")
    assert t.valid.all() and v.time.max() < t.time.min() and len(t) == 10648
    for d in [v, t]:
        assert not d.duplicated(["sublink", "time"]).any()
        d["age"] = d.groupby((d.sublink.diff().ne(0) | d.time.diff().ne(600)).cumsum()).cumcount()
        d["eligible"] = (d.age >= K) & (d.tmin.rolling(K + 1).min() == d.tmax.rolling(K + 1).max())
        d["age_band"] = np.floor(np.log2(d.age.clip(lower=K) / K))
    assert pd.concat([v, t]).groupby("sublink")[STATIC].nunique().eq(1).all().all()
    return v, t


def losses(y, u):
    err = u - y[:, None]
    return np.stack([err**2, abs(err), err], axis=-1)


def substitute(v, t, pred, w, rule):
    """Exact endpoint matching. The donor's final prediction is exactly a
    substitution of its incoming state since current features coincide."""
    full = rule == "full_swap"
    keys = ["sublink", *inputs(w if rule == "grid_swap" else 0)]
    if full:
        keys.append("age_band")
    bank = v[v.eligible].groupby(keys).groups
    groups = t[t.eligible].groupby(keys).groups
    u = pred["full" if full else K]
    a = pred["bank" if full else "bank24"]
    y = t.y.to_numpy()
    mask = np.zeros(len(t), bool)
    alt = np.zeros((len(t), len(SEEDS), 3))
    bank_ids, iv = np.unique(v.storm, return_inverse=True)
    donor_deltas = np.zeros((len(bank_ids), len(t), len(SEEDS)))
    mass = np.zeros((len(t), len(bank_ids)))
    # Distribution of one-step physical changes, retained only as diagnostics.
    tags = inputs(w)
    vx, tx = v[tags].values, t[tags].values
    vprev, tprev = v[tags[:2]].shift().values, t[tags[:2]].shift().values
    diagnostics = []
    for key, idx in groups.items():
        if key not in bank:
            continue
        candidates = bank[key].to_numpy()
        blocks = np.unique(iv[candidates])
        if len(blocks) < 3:
            continue
        i = idx.to_numpy()
        np.testing.assert_array_equal(
            vx[candidates], np.broadcast_to(tx[i[0]], vx[candidates].shape)
        )
        assert np.all(tx[i] == tx[i[0]]) and not set(v.storm.iloc[candidates]) & set(
            t.storm.iloc[i]
        )
        mask[i] = True
        for b in blocks:
            j = candidates[iv[candidates] == b]
            # Average losses over times, then over donor blocks. Do not score a mean prediction.
            err = a[j][None, :, :] - y[i, None, None]
            sq = (err**2).mean(1)
            alt[i] += np.stack([sq, abs(err).mean(1), err.mean(1)], axis=-1) / len(blocks)
            mass[i, b] = 1 / len(blocks)
            donor_deltas[b, i] = -sq
            diagnostics.append(
                [
                    len(i) / len(blocks),
                    ((u[i, None, :] - a[None, j, :]) ** 2).mean(),
                    ((tprev[i, None, :] - vprev[None, j, :]) ** 2).mean(),
                ]
            )
        # On deleting a donor event, recompute weights on the remaining blocks
        # without dropping recipient rows. Each still has at least two donors.
        for b in blocks:
            donor_deltas[b, i] = (donor_deltas[b, i] + alt[i, :, 0]) / (len(blocks) - 1)
        check = losses(np.full(len(candidates), y[i[0]]), a[candidates])
        ww = 1 / np.bincount(iv[candidates])[iv[candidates]]
        np.testing.assert_allclose(
            np.average(check, axis=0, weights=ww), alt[i[0]], rtol=1e-12, atol=1e-12
        )
    np.testing.assert_allclose(mass.sum(1), mask)
    weights, power, prev = np.array(diagnostics).T
    shares = mass.sum(0) / mask.sum()
    tv = t.groupby(keys).size() / len(t)
    matched = t[mask].groupby(keys).size().reindex(tv.index, fill_value=0) / mask.sum()
    wet_counts = t.loc[mask & (y > 0), "storm"].value_counts()
    row = dict(
        width=w,
        rule=rule,
        history_eligible=t.eligible.sum(),
        matched=mask.sum(),
        wet=(y[mask] > 0).sum(),
        stronger=(y[mask] > 2.4 + 1e-12).sum(),
        rain_fraction=y[mask].sum() / y.sum(),
        largest_wet_block=wet_counts.max(),
        effective_wet_blocks=wet_counts.sum() ** 2 / (wet_counts**2).sum(),
        mean_y=y[mask].mean(),
        outside_y=y[~mask].mean(),
        endpoint_tv=abs(tv - matched).sum() / 2,
        donor_blocks=(shares > 0).sum(),
        donor_eff=1 / (shares**2).sum(),
        largest_donor=shares.max(),
        output_rms=np.sqrt(np.average(power, weights=weights)),
        prior_rsl_rms=np.sqrt(np.average(prev, weights=weights)),
    )
    return mask, losses(y, u), alt, donor_deltas, row


def bootstrap(t):
    ids, ix = np.unique(t.storm, return_inverse=True)
    assert len(ids) == 25
    draws = np.random.default_rng(20261217).integers(25, size=(10000, 25))
    freq = np.eye(25)[draws].sum(1)
    return ix, np.vstack([np.ones(25), 1 - np.eye(25), freq])


def evaluate(v, t, data):
    ix, weights = bootstrap(t)
    y = t.y.values
    records, coverage, band_inputs, donor_change = [], [], {}, {}
    wet = y > 0

    def compare(w, rule, name, eligible, truth, alternate, donor=None):
        for group, keep in [("all", eligible), ("wet", eligible & wet), ("dry", eligible & ~wet)]:
            events = ix[keep]
            n = keep.sum()
            support = len(np.unique(ix[keep] if group == "dry" else ix[keep & wet]))
            counts = np.bincount(events, minlength=25)
            den = weights @ counts

            def stats(loss):
                a = loss[keep]
                aggregate = np.zeros((25, len(SEEDS)))
                np.add.at(aggregate, events, a[:, :, 0])
                with np.errstate(divide="ignore", invalid="ignore"):
                    score = np.sqrt((weights @ aggregate) / den[:, None])
                np.testing.assert_allclose(
                    score[0], np.sqrt(a[:, :, 0].mean(0)), atol=1e-12, rtol=0
                )
                m = y[keep].mean()
                rmse = score[0].mean()
                bias = a[:, :, 2].mean()
                return dict(
                    rmse=rmse,
                    mae=a[:, :, 1].mean(),
                    bias=bias,
                    nrmse=rmse / m if m else np.nan,
                    nbias=bias / m if m else np.nan,
                ), score

            before, base = stats(truth)
            after, changed = stats(alternate)
            row = dict(
                width=w,
                rule=rule,
                alternative=name,
                subset=group,
                n=n,
                blocks=len(np.unique(events)),
                support=support,
                **{"base_" + k: x for k, x in before.items()},
                **after,
            )
            delta = changed - base
            if donor is not None:
                left = np.sqrt((alternate[keep, :, 0][None] + donor[:, keep]).mean(1))
                omit = (left - base[0]).mean(1)
                row.update(donor_min=omit.min(), donor_max=omit.max())
                donor_change[rule, group, w] = omit
            records.append(row)
            family = band_inputs.setdefault((rule, group), [])
            family.append((row, delta))

    all_rows = np.ones(len(t), bool)
    primary = None
    for w, p in data.items():
        full = losses(y, p["full"])
        for lag in LAGS:
            compare(w, "truncate", str(lag), all_rows, full, losses(y, p[lag]))
        compare(w, "reset", "trained", all_rows, full, losses(y, p["reset"]))
        compare(w, "reverse", "reverse24", all_rows, losses(y, p[K]), losses(y, p["reverse"]))
        for rule in ["swap", "full_swap", "grid_swap"]:
            if not w and rule == "grid_swap":
                continue
            mask, truth, alt, leave, audit = substitute(v, t, p, w, rule)
            if rule == "swap":
                if primary is None:
                    primary = mask
                np.testing.assert_array_equal(mask, primary)
            coverage.append(audit)
            compare(w, rule, "donor", mask, truth, alt, leave)
    for (rule, group), family in band_inputs.items():
        if rule == "swap":
            first, native = family[0]
            for row, delta in family[1:]:
                assert row["n"] == first["n"]
                interaction = {k: row[k] for k in ("width", "subset", "n", "blocks", "support")}
                interaction.update(rule="swap_shift", alternative="coarse minus native")
                omitted = donor_change[rule, group, row["width"]] - donor_change[rule, group, 0]
                interaction.update(donor_min=omitted.min(), donor_max=omitted.max())
                records.append(interaction)
                family.append((interaction, delta - native))
        values = np.array([d.mean(1) for r, d in family])
        supported = np.array([r["support"] >= 10 for r, d in family])
        valid = supported & np.isfinite(values).all(1) & (np.ptp(values[:, 26:], axis=1) > 0)
        if valid.any():
            deviations = np.abs(values[valid, 26:] - values[valid, :1]).max(0)
            radius = np.sort(deviations)[9499]
        for (row, delta), val, ok in zip(family, values, valid, strict=True):
            row.update(
                delta=val[0],
                low=val[0] - radius if ok else np.nan,
                high=val[0] + radius if ok else np.nan,
                loo_min=np.nanmin(val[1:26]),
                loo_max=np.nanmax(val[1:26]),
                **{f"seed{s}": x for s, x in zip(SEEDS, delta[0])},
            )
    return pd.DataFrame(records), pd.DataFrame(coverage)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    v, t = load()
    results = evaluate(v, t, {w: predictions(v, t, w) for w in WIDTHS})
    for name, table in zip(["history", "matching"], results):
        path = OUT / f"a_{name}.csv"
        text = table.to_csv(index=False, float_format="%.10g")
        if path.exists():
            if path.read_text() != text:
                raise ValueError(f"Refusing to replace unequal evidence in {path}")
        else:
            path.write_text(text)
