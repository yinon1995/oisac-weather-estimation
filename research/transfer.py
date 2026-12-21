"""Exploratory transfer to unseen links and external networks.

OpenMRG test dates. One direction per path by frozen training coverage rank.
Use at least two stations within 3 km, >=90% complete paired windows separately
in train and test. Classify by overlap with the four original gauge sets,
endpoint within 50 m, midpoint >=5 km and standardized nearest metadata
distance (frequency, length, polarization), split at 1 and 3. Preserve original
masks on 20 s and 60 s controls, first observation per bin. JJA Swiss 2011 at
20 s primary and 4 s secondary. JJA Italy 2022 uses three predictions and two
complete quarter-hour gauge depths per 30 min, ending timestamps primary,
starting secondary. Fit optional local diagnostics on previous JJA (Italy) or
original train period (Sweden) only. Absolute clocks, never fill missing data.

Primary comparison Carry minus Reset RMSE on identical observations.
Joint centered deviations for the two new Swedish gauge strata. Other families
within cohort: two grids of matched interaction, two fixed interactions and
three linear competitors versus each neural policy. No simultaneous inference
across countries or outcome strata. 10k global paired weather-block draws;
external checks also use synchronized week blocks. Leave out each station,
link or block. No iid spatial inference. Keep all raw predictions local.
"""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from oisac import model, data
from oisac.train import SEEDS, split_data
from oisac.resolution import quantize

from replay import forward
from measurements import SEEN, X, META, sweden, italian_year, acquire, radio, extrema

G = Path("results/gate02")
CACHE = Path("results/extension")
GRIDS = (60, 120)
MODES = {"C": "carry", "R": "reset"}


def fit_linear(x, y):
    design = np.c_[np.ones(len(x)), x]
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    assert rank == design.shape[1]
    q, r = np.linalg.qr(design)
    np.testing.assert_allclose(beta, np.linalg.solve(r, q.T @ y), atol=1e-10)
    return beta


def loss_features(x):
    p, P, t, T = x.T
    return np.stack([T - p, t - P], axis=-1)


def load_models():
    train, _, scales = split_data(
        pd.read_csv("data/processed/gate01/pairs.csv", float_precision="round_trip")
    )
    nets = {}
    for fit in pd.read_csv(G / "fits.csv").itertuples():
        if fit.width not in (0, *GRIDS):
            continue
        path = Path(fit.folder) / "selected.pt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == fit.checkpoint
        net = model.estimator(fit.seed, scales)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[fit.width, fit.mode, fit.seed] = net.eval()
    assert len(nets) == 18
    m = train[META].values
    h = loss_features(train[X].values)
    y = train.y.values
    # A transferable simple predictor of within-window spread cancels static offsets.
    spread = h[:, 0] - h[:, 1]
    design = np.c_[h, m]
    coef = dict(
        pooled=fit_linear(h, y),
        adjusted=fit_linear(design, y),
        spread=fit_linear(spread, y),
        mean=y.mean(),
    )
    centered = h.copy()
    for _, ids in train.groupby("sublink").indices.items():
        centered[ids] -= np.median(h[ids], axis=0)
    coef["centered"] = fit_linear(centered, y)
    print("Training coefficients", coef, flush=True)
    return nets, coef, scales


@torch.inference_mode()
def neural(net, mode, x, m):
    """Parallel physical streams with lane-specific restarts and immutable current inputs."""
    valid = np.isfinite(x).all(2)
    v = torch.from_numpy(np.nan_to_num(x).astype("f4"))
    meta = torch.tensor(m, dtype=torch.float32)
    if mode == "R":
        y = torch.cat(
            [model.predict(net, b, meta, "reset")[0] for b in torch.split(v, 512, dim=1)], dim=1
        )
    else:
        state = net.init_state(len(v))
        y = torch.empty(v.shape[:2])
        for j in range(v.shape[1]):
            p, state = model.predict(net, v[:, j : j + 1], meta, "carry", state)
            y[:, j] = p[:, 0]
            state[:, ~valid[:, j]] = 0
    out = y.numpy().astype(float)
    out[~valid] = np.nan
    assert np.array_equal(np.isfinite(out), valid)
    # Independent recurrence equations on one complete stream per model and cohort.
    f = pd.DataFrame(x[0], columns=X)
    f[META] = np.tile(m[0], (len(f), 1))
    f = f.assign(sublink=1, time=600 * np.arange(len(f))).dropna()
    params = {k: v.numpy().astype(float) for k, v in net.state_dict().items()}
    ref = forward(f, params, "p", mode == "C")
    np.testing.assert_allclose(out[0, f.index], ref, atol=1e-4, rtol=1e-5)
    return out


def quantify(frames, tag, nets, coef, scales, grid=False):
    print(tag, len(frames), flush=True)
    idx = frames[0][2].index
    assert (np.diff(idx) == 600).all() and all(d.index.equals(idx) for _, _, d, *_ in frames)
    m = pd.DataFrame([a for a, *_ in frames])
    assert m.link.is_unique
    meta = m[META].values.astype(float)
    x = np.stack([d[X].values for _, _, d, *_ in frames])
    matrices = {0: x}
    if grid:
        for width in GRIDS:
            mat = x.copy()
            # Monotone floor quantization commutes with complete extrema. Cross-check raw Swedish reports.
            mat[:, :, :2] = quantize(mat[:, :, :2], width)
            if tag == "SE":
                for j, (_, _, _, pair) in enumerate(frames):
                    np.testing.assert_allclose(radio(*pair, width=width), mat[j], atol=1e-5)
            matrices[width] = mat
    outputs = {}
    for w, mat in matrices.items():
        for kind in ("F", "M") if w else ("N",):
            for mode in MODES:
                for seed in SEEDS:
                    net = nets[w if kind == "M" else 0, mode, seed]
                    outputs[f"{mode}_{kind}{w}_{seed}"] = neural(net, mode, mat, meta)
    result = []
    for j, (a, training, d, *_) in enumerate(frames):
        h = loss_features(x[j])
        z = d.copy()
        z["link"] = a["link"]
        z["time"] = idx
        z["zero"] = 0.0
        z["mean"] = coef["mean"]
        z["pooled"] = np.c_[np.ones(len(h)), h] @ coef["pooled"]
        z["adjusted"] = np.c_[np.ones(len(h)), h, np.tile(meta[j], (len(h), 1))] @ coef["adjusted"]
        z["spread"] = coef["spread"][0] + coef["spread"][1] * (h[:, 0] - h[:, 1])
        a["min_distance"] = np.linalg.norm((meta[j] - scales[4]) / scales[3], axis=1).min()
        a["radio_shift"] = np.max(abs((np.nanmedian(x[j], axis=0) - scales[0]) / scales[1]))
        a["radio_n"] = np.isfinite(h).all(1).sum()
        a["median_loss"] = np.nanmedian(h[:, 0])
        a["p_levels"] = len(np.unique(x[j, :, 0][np.isfinite(x[j, :, 0])]))
        a["median_t"] = np.nanmedian(x[j, :, 2])
        for k, v in outputs.items():
            z[k] = v[j]
        half = tag.startswith("IT") or tag.endswith("30")
        if half:
            # Aggregate rates only over complete triples on a fixed UTC half-hour clock.
            z = z.loc[z.time // 1800 * 1800 >= idx[0]].copy()
            z = z.iloc[: len(z) // 3 * 3]
            assert np.all(z.time.values[::3] % 1800 == 0)
            rates = [*outputs, "zero", "mean", "pooled", "spread", "adjusted"]
            group = z.iloc[::3].copy()
            group[rates] = z[rates].values.reshape(-1, 3, len(rates)).mean(1)
            h = loss_features(z[X].values).reshape(-1, 3, 2).mean(1)
            if tag.startswith("SE"):
                group["y"] = z.y.values.reshape(-1, 3).mean(1)
                group.loc[np.ptp(z.block.values.reshape(-1, 3), axis=1) > 0, "y"] = np.nan
            z = group
        if training is not None:
            a0 = loss_features(training[X].values)
            labels = training.y.values
            if half:
                a0 = a0.reshape(-1, 3, 2).mean(1)
                labels = labels[::3]
            valid = np.isfinite(a0).all(1) & np.isfinite(labels)
            z["centered"] = np.c_[np.ones(len(h)), h - np.nanmedian(a0, axis=0)] @ coef["centered"]
            for frac in (10, 50, 100):
                use = valid & (np.arange(len(valid)) < len(valid) * frac / 100)
                if np.linalg.matrix_rank(np.c_[np.ones(use.sum()), a0[use]]) == 3:
                    beta = fit_linear(a0[use], labels[use])
                    z[f"local{frac}"] = np.c_[np.ones(len(h)), h] @ beta
                    a[f"train{frac}"] = use.sum()
        z = z.loc[np.isfinite(z.C_N0_11) & np.isfinite(z.y)].copy()
        if "alternative" in z:
            z = z[z.alternative.notna()]
        if tag == "SE" and int(a["link"]) in SEEN:
            p = pd.read_csv(G / "predictions.csv", float_precision="round_trip")
            p = p[p.sublink == int(a["link"])]
            np.testing.assert_array_equal(z.time, p.time)
            np.testing.assert_allclose(z.y, p.y)
            for k in outputs:
                np.testing.assert_allclose(z[k], p[k.replace("N0", "N")], atol=2e-5)
        result.append(z.drop(columns=X))
    r = pd.concat(result, ignore_index=True)
    assert not r.duplicated(["link", "time"]).any()
    if "block" not in r:
        # Global weather episodes on the scored network, with no splitting on unknowns.
        seconds = 1800 if tag.startswith("IT") else 600
        clocks = np.arange(idx[0], idx[-1] + 1, seconds)
        wet = r.groupby("time").y.max().reindex(clocks)
        events, _ = data.calendar(wet.values[:, None], 21600 // seconds)
        r["block"] = pd.Series(events, index=clocks).loc[r.time].values
        r["week"] = (r.time - idx[0]) // 604800
    # Cache only numeric and Unicode arrays. No executable deserialization.
    arrays = {k: r[k].to_numpy(dtype=str if k == "link" else None) for k in r}
    assert not any(a.dtype.hasobject for a in arrays.values())
    np.savez(CACHE / (tag + ".npz"), **arrays)
    pd.DataFrame([a for a, *_ in frames]).to_csv(CACHE / (tag + ".csv"), index=False)


def run():
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    nets, coef, scales = load_models()
    scales.append(
        pd.read_csv("data/processed/gate01/links.csv")
        .eval("vertical = Polarization=='Vertical'")[["Frequency_GHz", "Length_km", "vertical"]]
        .values.astype(float)
    )
    se = sweden()
    quantify(se, "SE", nets, coef, scales, True)
    for tag, step in [("SE20", 2), ("SE10half30", 1), ("SE60half30", 6), ("SEmean30", 6)]:
        control = []
        for meta, _, d, pair in se:
            if int(meta["link"]) in SEEN:
                y = d.copy()
                if tag == "SEmean30":
                    y[X] = extrema(*[v.astype(float).reshape(-1, 10, 6).mean(2) for v in pair])
                else:
                    y[X] = radio(*pair, step=step)
                control.append((meta.copy(), None, y))
        quantify(control, tag, nets, coef, scales, tag == "SE20")
    external(nets, coef, scales)


def external(nets, coef, scales):
    acquire()
    train = italian_year(2021)
    test = italian_year(2022)
    italy = []
    for key, (meta, d) in test.items():
        a = None
        if key in train:
            old, prev = train[key]
            if all(meta[k] == old[k] for k in ["channel", *META]):
                a = prev
        italy.append((meta, a, d))
    quantify(italy, "IT", nets, coef, scales)
    import swiss

    for seconds in (20, 4):
        vals = swiss.load(seconds)
        other = swiss.load(seconds, end_label=True)
        ch = []
        for (key, f, length, v, d), (name, *_, alt) in zip(vals, other, strict=True):
            assert name == key
            meta = dict(link=key, f=f, length=length, vertical=v, group="CH", path=1, gauges="RG03")
            ch.append((meta, None, d.assign(alternative=alt.y)))
        quantify(ch, f"CH{seconds}", nets, coef, scales, seconds == 20)


if __name__ == "__main__":
    run()
