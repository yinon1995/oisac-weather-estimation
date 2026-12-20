"""Physical scales and diagnostics. Gauge agreement does not establish path truth."""

import numpy as np
import pandas as pd

from .contrasts import groups, samples
from .heldout import OUT, SEEDS, WIDTHS, predictions, read
from .resolution import KEYS


def coefficients(f, vertical):
    """ITU-R P.838-3, Tables 1-4. Near-horizontal propagation, GHz."""
    x = np.log10(f)

    def fit(m, c, terms):
        return m * x + c + sum(a * np.exp(-(((x - b) / s) ** 2)) for a, b, s in terms)

    if vertical:
        k = fit(
            -0.16398,
            0.63297,
            [
                (-3.80595, 0.56934, 0.81061),
                (-3.44965, -0.22911, 0.51059),
                (-0.39902, 0.73042, 0.11899),
                (0.50167, 1.07319, 0.27195),
            ],
        )
        alpha = fit(
            -0.053739,
            0.83433,
            [
                (-0.07771, 2.33840, -0.76284),
                (0.56727, 0.95545, 0.54039),
                (-0.20238, 1.14520, 0.26809),
                (-48.2991, 0.791669, 0.116226),
                (48.5833, 0.791459, 0.116479),
            ],
        )
    else:
        k = fit(
            -0.18961,
            0.71147,
            [
                (-5.33980, -0.10008, 1.13098),
                (-0.35351, 1.26970, 0.45400),
                (-0.23789, 0.86036, 0.15354),
                (-0.94158, 0.64552, 0.16817),
            ],
        )
        alpha = fit(
            0.67849,
            -1.95537,
            [
                (-0.14318, 1.82442, -0.55187),
                (0.29591, 0.77564, 0.19822),
                (0.32177, 0.63773, 0.13164),
                (-5.37610, -0.96230, 1.47828),
                (16.1721, -3.29980, 3.43990),
            ],
        )
    return 10**k, alpha


def physical(full):
    records = []
    slots = np.load(OUT / "slots.npz")
    for sub, d in full.groupby("sublink"):
        p, t = slots[str(sub)].astype(float), slots["t" + str(sub)].astype(float)
        guard = d.y.eq(0).rolling(37).sum().eq(37)
        mask = (guard & d.valid & d.split.eq("train") & d.tmin.eq(d.tmax)).to_numpy()
        baseline = np.median(t[mask] - p[mask])
        sigma = np.sqrt(p[mask].var(axis=1).mean())
        row = d.iloc[0]
        k, alpha = coefficients(row.f, row.vertical)
        records.append(
            dict(
                sublink=sub,
                GHz=row.f,
                km=row.length,
                vertical=row.vertical,
                k=k,
                alpha=alpha,
                dry_n=mask.sum(),
                baseline=baseline,
                sigma=sigma,
                **{f"R{w}": (w / 100 / (k * row.length)) ** (1 / alpha) for w in WIDTHS},
            )
        )
    return pd.DataFrame(records).set_index("sublink")


def representative(d, wet, pairs):
    ref = d.loc[wet, "y"].median()
    candidates = d.loc[pairs[:, 0]].copy()
    times = set(zip(d.sublink, d.time))
    complete = [
        i
        for i, r in candidates.iterrows()
        if all((r.sublink, r.time + j * 600) in times for j in (-2, -1, 1, 2))
    ]
    if complete:
        candidates = candidates.loc[complete]
    elif candidates.empty:
        candidates = d.loc[wet].copy()
    chosen = (
        candidates.assign(distance=abs(candidates.y - ref).round(10))
        .sort_values(["distance", "time", "sublink"])
        .index[0]
    )
    return chosen, ref, len(complete)


def diagnose():
    full = read(OUT / "windows.csv")
    scales = physical(full)
    scales.to_csv(OUT / "scales.csv")
    d = read(OUT / "predictions.csv").query("valid").reset_index(drop=True)
    masks = groups(d)
    matched, failures, traces, links = [], [], [], []
    for w in WIDTHS:
        wet, pairs = samples(d, w)
        for i, j in pairs:
            matched.append(dict(width=w, sublink=d.sublink[i], wet=d.time[i], dry=d.time[j]))
        if w == 120:
            i, median, n = representative(d, wet, pairs)
            pd.DataFrame(
                [dict(sublink=d.sublink[i], time=d.time[i], median=median, candidates=n)]
            ).to_csv(OUT / "event.csv", index=False)
    pd.DataFrame(matched).to_csv(OUT / "matches.csv", index=False)
    for sub, r in d.groupby("sublink"):
        onset = masks["onset"][r.index]
        first = masks["firstdry"][r.index]
        dry = r.y.eq(0)
        for cell in ["N"] + [f"{k}{w}" for k in "FM" for w in WIDTHS]:
            w = 0 if cell == "N" else int(cell[1:])
            for mode in "CR":
                for seed, col in zip(SEEDS, predictions(mode, cell)):
                    u = r[col]
                    err = abs(u - r.y)
                    change = err - abs(r[f"{mode}_N_{seed}"] - r.y)
                    key = dict(sublink=sub, cell=cell, mode=mode, seed=seed)
                    links.append(
                        dict(
                            **key,
                            n=len(r),
                            rmse=np.sqrt((err**2).mean()),
                            bias=(u - r.y).mean(),
                            onset_n=onset.sum(),
                            firstdry_n=first.sum(),
                            dry_n=dry.sum(),
                        )
                    )
                    for label, severity in [
                        ("error", err),
                        ("increase", change[change > 0]),
                        ("miss", err[onset & (u <= 0)]),
                        ("delay", err[first & (u > 0)]),
                        ("false", err[dry & ~first & (u > 0)]),
                    ]:
                        if label == "increase" and not w:
                            continue
                        item = dict(**key, failure=label, count=len(severity))
                        if len(severity):
                            i = severity.idxmax()
                            t = r.time[i]
                            item.update(time=t, storm=r.storm[i], severity=severity[i])
                            traces.append(dict(**key, failure=label, center=t, width=w))
                        failures.append(item)
    pd.DataFrame(links).to_csv(OUT / "links.csv", index=False)
    pd.DataFrame(failures).to_csv(OUT / "failures.csv", index=False)
    # Join at exact UTC times so gaps never get replaced by the next available record.
    z = pd.DataFrame(traces).merge(pd.DataFrame({"offset": range(-2, 3)}), how="cross")
    z["time"] = z.center + 600 * z.offset
    fields = [
        *KEYS,
        "storm",
        "g1",
        "g2",
        "y",
        "pmin",
        "pmax",
        "tmin",
        "tmax",
        "valid",
        "radio_missing",
        "gauge_missing",
    ] + [f"q{w}{k}" for w in WIDTHS for k in ("min", "max")]
    z = z.merge(full.loc[full.split == "test", fields], on=KEYS, how="left", validate="many_to_one")
    z = z.join(scales, on="sublink")
    z["peak_excess_proxy"] = z.tmax - z.pmin - z.baseline
    z["rain_proxy"] = z.k * z.km * z.y**z.alpha
    z["ratio"] = z.rain_proxy * 100 / z.width.replace(0, np.nan)
    m = d.set_index(KEYS)
    for (mode, cell, seed), g in z.groupby(["mode", "cell", "seed"]):
        z.loc[g.index, "estimate"] = (
            m[f"{mode}_{cell}_{seed}"].reindex(pd.MultiIndex.from_frame(g[KEYS])).to_numpy()
        )
    z.to_csv(OUT / "traces.csv", index=False)


if __name__ == "__main__":
    diagnose()
