"""Rebuild only the frozen directions and change reported RSL before extrema."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .data import COUNT, START, calendar, digest, read_archive, windows

BASE = Path("data/processed/gate01")
OUT = Path("results/gate02")
PROTOCOL = Path("docs/results/protocol.md")
WIDTHS = (60, 120, 240)  # hundredths of a dB
KEYS = ["sublink", "time"]
DYNAMIC = ["pmin", "pmax", "tmin", "tmax"]


def check_protocol():
    if digest(PROTOCOL) != "c3cb29dac8e09a5ce6ab7720fe8153b9b7f93f4afbddc65aae26ff59c02ff4cc":
        raise ValueError("Protocol changed")


def quantize(p, width, edge=-15):
    if width == 0:
        return p
    if width not in WIDTHS or edge not in (-15, 15):
        raise ValueError("Unregistered grid")
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(p)
    codes = np.rint(p[mask] * 100).astype(np.int64)
    if np.any(abs(p[mask] - codes / 100) > 1e-5):
        raise ValueError("Unexpected reporting precision")
    out = p.copy()
    out[mask] = (edge + width * ((codes - edge) // width) + width // 2) / 100
    return out


def read_directions():
    nc, links, gauges, depths, _ = read_archive(Path("data/raw"))
    timeline = pd.read_csv(BASE / "calendar.csv")
    time = START + np.arange(COUNT) * 600
    events, cuts = calendar(depths)
    np.testing.assert_array_equal(time, timeline.time)
    np.testing.assert_array_equal(events, timeline.storm)
    np.testing.assert_array_equal(
        np.searchsorted(cuts, np.arange(COUNT), side="right"),
        timeline.split.map(dict(train=0, validation=1, test=2)),
    )
    if timeline.groupby("storm").split.nunique().max() != 1:
        raise ValueError("Shared storms")
    assigned = pd.read_csv(BASE / "coverage.csv").query("split=='train'").set_index("sublink")
    ids = sorted(assigned.index)
    if ids != [527, 529, 569, 651]:
        raise ValueError("Changed cohort")
    with xr.open_dataset(nc, decode_times=False) as ds:
        data = ds.isel(time=slice(6, -1)).sel(sublink=ids).load()
    np.testing.assert_array_equal(data.time, START + np.arange(COUNT * 60) * 10)
    for sub in ids:
        row = links.loc[sub]
        raw = data.sel(sublink=sub)
        p, t = raw.rsl.values.reshape(-1, 60), raw.tsl.values.reshape(-1, 60)
        names = assigned.at[sub, "gauges"]
        cols = gauges.index.get_indexer(names.split(","))
        if len(cols) != 2 or min(cols) < 0:
            raise ValueError("Unexpected reference")
        g = depths[:, cols]
        x, y, valid = windows(p, t, g)
        frame = timeline.assign(
            sublink=sub,
            path=row.Link,
            gauges=names,
            f=row.Frequency_GHz,
            length=row.Length_km,
            vertical=int(row.Polarization == "Vertical"),
            y=y,
            g1=6 * g[:, 0],
            g2=6 * g[:, 1],
            valid=valid,
            radio_missing=~np.isfinite(x).all(1),
            gauge_missing=~np.isfinite(y),
        )
        frame[DYNAMIC] = x
        yield frame, p, t


def prepare():
    check_protocol()
    OUT.mkdir(parents=True, exist_ok=True)
    frames, radio, audit = [], {}, []
    for d, p, t in read_directions():
        sub = int(d.sublink.iloc[0])
        raw = p.copy()
        np.testing.assert_array_equal(quantize(p, 0), raw)
        train = d.split.eq("train").to_numpy()
        z = p[train].astype(float)
        z = z[np.isfinite(z)]
        if abs(z - z.round(1)).max() > 1e-5:
            raise ValueError("Native training grid")
        levels = np.unique(z.round(1))
        gaps = np.diff(np.rint(levels * 10))
        for edge, tag in [(-15, "q"), (15, "s")]:
            prev = p
            for w in WIDTHS:
                u = quantize(p, w, edge)
                np.testing.assert_array_equal(np.isnan(u), np.isnan(p))
                np.testing.assert_array_equal(quantize(prev, w, edge), u)
                prev = u
                error = np.nanmax(abs(u - p))
                codes = len(np.unique(quantize(levels, w, edge)))
                if error > w / 200 + 1e-5 or not 1 < codes < len(levels):
                    raise ValueError("Grid validation")
                audit.append(
                    dict(
                        sublink=sub,
                        edge=edge,
                        width=w,
                        native=len(levels),
                        gap03=sum(gaps == 3),
                        gap04=sum(gaps == 4),
                        coarse=codes,
                        max_error=error,
                    )
                )
                d[f"{tag}{w}min"] = u.min(1)
                d[f"{tag}{w}max"] = u.max(1)
        np.testing.assert_array_equal(p, raw)
        frames.append(d)
        radio[str(sub)] = p
        radio["t" + str(sub)] = t
    full = pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    masks = pd.read_csv(BASE / "masks.csv").sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(full[masks.columns], masks)
    good = full.loc[~full.radio_missing].reset_index(drop=True)
    original = pd.read_csv(BASE / "pairs.csv", float_precision="round_trip")
    dev = good[good.split != "test"].reset_index(drop=True)
    # Native float32 power codes were written at shortest round-trip precision.
    for col in DYNAMIC:
        np.testing.assert_array_equal(original[col].astype("float32"), dev[col].astype("float32"))
    rest = original.columns.difference(DYNAMIC)
    pd.testing.assert_frame_equal(original[rest], dev[rest], check_exact=True)
    for w in WIDTHS:
        adapted = original.copy()
        adapted[["pmin", "pmax"]] = dev[[f"q{w}min", f"q{w}max"]].values
        adapted.to_csv(OUT / f"dev-{w}.csv", index=False)
    np.savez_compressed(OUT / "slots.npz", **radio)
    full.to_csv(OUT / "windows.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "grid.csv", index=False)
    manifest = {
        str(f): digest(f)
        for f in [
            PROTOCOL,
            BASE / "pairs.csv",
            BASE / "masks.csv",
            BASE / "calendar.csv",
            OUT / "windows.csv",
            OUT / "slots.npz",
            *(OUT / f"dev-{w}.csv" for w in WIDTHS),
        ]
    }
    (OUT / "inputs.json").write_text(json.dumps(manifest, indent=2))
    print("Gate 01 native pairs and masks agree. Grid checks passed.")


if __name__ == "__main__":
    prepare()
