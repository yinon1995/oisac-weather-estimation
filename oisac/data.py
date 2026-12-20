"""OpenMRG v1.1. Timestamps are integer UTC seconds. No test inputs are exported."""

import hashlib
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import utm
import xarray as xr


ARCHIVE = "4e074968619f633b3fc5e5206c929e1ea38fbe02300765d781b1441ff961497a"
RADIO = "be1861ebd7da0a73ba19d82e188c7b3f880f22c38e7bab73b542dd111a9bde9f"
START = int(np.datetime64("2015-06-01T00:00:00", "s").astype(int))
COUNT = 92 * 144
SPLITS = ("train", "validation", "test")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def intervals(seconds, depths, start, count):
    """Right-labelled increments. Reject a corrupt archive clock or duplicate."""
    if not np.array_equal(seconds, start + 60 * np.arange(1, count * 10 + 1)):
        raise ValueError("Unexpected City clock")
    x = np.where(np.isfinite(depths) & (depths >= 0), depths, np.nan)
    return x.reshape(count, 10, -1).sum(1)


def calendar(depths, separation=36):
    wet = (depths > 0).any(1)
    dry = (depths == 0).all(1)
    # A dry run is eligible only between storms. Unknowns cannot split a storm.
    edges = np.flatnonzero(np.diff(np.r_[False, dry, False])).reshape(-1, 2)
    boundaries = []
    for i, j in zip(np.flatnonzero(wet)[:-1], np.flatnonzero(wet)[1:]):
        runs = [(b - a, a) for a, b in edges if i < a and b <= j and b - a >= separation]
        if runs:
            length, left = min(runs, key=lambda x: (-x[0], x[1]))
            boundaries.append(left + length // 2)
    if len(boundaries) < 2:
        raise ValueError("Insufficient distinct weather blocks")
    n = len(depths)
    cuts = min(
        itertools.combinations(boundaries, 2),
        key=lambda c: abs(5 * c[0] - 3 * n) + abs(5 * c[1] - 4 * n),
    )
    return 1 + np.searchsorted(boundaries, np.arange(n), side="right"), list(cuts)


def distances(a, b, points):
    v = b - a
    if not v @ v:
        raise ValueError("Coincident endpoints")
    return np.linalg.norm(
        points - a - np.clip((points - a) @ v / (v @ v), 0, 1)[:, None] * v, axis=1
    )


def xy(lat, lon):
    return np.array(utm.from_latlon(lat, lon, force_zone_number=33)[:2]) / 1000


def native(rsl):
    return rsl


def windows(rsl, tsl, depths, resolution=native):
    r = resolution(rsl).reshape(-1, 60)
    t = tsl.reshape(-1, 60)
    x = np.column_stack((r.min(1), r.max(1), t.min(1), t.max(1)))
    y = 6 * depths.mean(1)
    return x, y, np.isfinite(x).all(1) & np.isfinite(y)


def outages(city, national):
    """Daily accumulated depth uses the day in which the interval began."""
    days = np.arange(len(city)) // 1440
    silent = ~city.gt(0).groupby(days).any()
    other_wet = (~silent).sum(axis=1) >= 5
    smhi = national.Pvol_mm.where(national.Pvol_QC.eq("G") & national.Pvol_mm.ge(0))
    rainy = smhi.groupby(np.arange(len(smhi)) // 96).sum() >= 2
    return silent.loc[rainy & other_wet].stack().loc[lambda x: x].index.tolist()


def read_archive(raw):
    archive = raw / "OpenMRG.zip"
    if digest(archive) != ARCHIVE:
        raise ValueError("Unexpected Zenodo archive")
    with ZipFile(archive) as z:
        links = pd.read_csv(z.open("cml/cml_metadata.csv")).set_index("Sublink")
        base = "gauges/city/CityGauges-"
        meta = pd.read_csv(z.open(base + "metadata.csv")).set_index("Name")
        if not links.index.is_unique or not meta.index.is_unique:
            raise ValueError("Ambiguous sensor IDs")
        rain = pd.read_csv(z.open(base + "2015JJA.csv"))
        national = pd.read_csv(z.open("gauges/smhi/GbgA-71420-2015JJA.csv"))
        nc = raw / "cml/cml.nc"
        if not nc.exists():
            z.extract("cml/cml.nc", raw)
    if digest(nc) != RADIO or not meta.Unit.eq("millimetre").all():
        raise ValueError("Unexpected NetCDF or gauge units")
    clock = pd.to_datetime(rain.pop("Time_UTC"), utc=True).to_numpy("datetime64[s]").astype(int)
    national_time = (
        pd.to_datetime(national.Time_UTC, utc=True).to_numpy("datetime64[s]").astype(int)
    )
    if not np.array_equal(national_time, START + 900 * np.arange(1, 92 * 96 + 1)):
        raise ValueError("National clock")
    flagged = outages(rain, national)
    for day, gauge in flagged:
        rain.loc[day * 1440 : (day + 1) * 1440 - 1, gauge] = np.nan
    depths = intervals(clock, rain[meta.index].to_numpy(), START, COUNT)
    return nc, links, meta, depths, flagged


def select(ds, links, gauges, depths, end, radius=3.0, limit=4):
    points = np.array([xy(g.Latitude_DecDeg, g.Longitude_DecDeg) for g in gauges.itertuples()])
    candidates = []
    for row in links.itertuples():
        if row.Polarization not in ("Vertical", "Horizontal") or not (
            row.Length_km > 0 and row.Frequency_GHz > 0
        ):
            continue
        d = distances(
            xy(row.NearLatitude_DecDeg, row.NearLongitude_DecDeg),
            xy(row.FarLatitude_DecDeg, row.FarLongitude_DecDeg),
            points,
        )
        ids = np.flatnonzero(d <= radius)
        if len(ids) >= 2:
            candidates.append(
                dict(
                    sublink=row.Index,
                    path=row.Link,
                    direction=row.Direction,
                    ids=ids,
                    distances=d[ids],
                    distance=round(d[ids].mean(), 10),
                    frequency=row.Frequency_GHz,
                    length=row.Length_km,
                    vertical=int(row.Polarization == "Vertical"),
                )
            )
    # Only read training coverage for the ranking. Chunk along time for contiguous IO.
    if not candidates:
        raise ValueError("No eligible geometry")
    idx = ds.indexes["sublink"].get_indexer([r["sublink"] for r in candidates])
    masks = []
    for start in range(0, end, 240):
        sl = slice(start * 60, min(end, start + 240) * 60)
        good = np.isfinite(ds.rsl[sl].values[:, idx]) & np.isfinite(ds.tsl[sl].values[:, idx])
        masks.append(good.reshape(-1, 60, len(idx)).all(1))
    for row, mask in zip(candidates, np.concatenate(masks).T):
        y = depths[:end, row["ids"]].mean(1)
        usable = y[mask & np.isfinite(y)]
        row.update(valid=len(usable), eligible=bool((usable > 0).any() and (usable == 0).any()))
    # Reciprocal paths differ by floating-point roundoff only. Break ties by ID.
    ranking = pd.DataFrame(candidates).sort_values(
        ["valid", "distance", "sublink"], ascending=[False, True, True]
    )
    return ranking, ranking[ranking.eligible].drop_duplicates("path").head(limit)


def spacing(x, step):
    # Tenths of a dB are used for describing the support only. Inputs stay untouched.
    x = x[np.isfinite(x)]
    levels = np.unique(np.rint(10 * x).astype(int))
    diff, count = np.unique(np.diff(levels), return_counts=True)
    vec = np.exp(2j * np.pi * x.astype(float) / step).mean()
    anchor = step * (np.angle(vec) / (2 * np.pi) % 1)
    residual = abs((0.1 * levels - anchor + step / 2) % step - step / 2)
    return dict(
        hypothesis_max_db=float(residual.max()),
        anchor_db=anchor,
        levels=len(levels),
        low=levels.min() / 10,
        high=levels.max() / 10,
        step_counts={str(k / 10): int(n) for k, n in zip(diff, count)},
        max_roundoff=float(abs(x.astype(float) - np.round(x.astype(float), 1)).max()),
    )


def prepare(raw, out):
    nc, links, gauges, depths, flagged = read_archive(raw)
    events, cuts = calendar(depths)
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(flagged, columns=["day_since_june_1", "gauge"]).to_csv(
        out / "outages.csv", index=False
    )
    time = START + 600 * np.arange(COUNT)
    part = np.searchsorted(cuts, np.arange(COUNT), side="right")
    for a, b in itertools.combinations(range(3), 2):
        if set(events[part == a]) & set(events[part == b]):
            raise ValueError("Storm overlap")
    timeline = pd.DataFrame(dict(time=time, storm=events, split=np.array(SPLITS)[part]))
    timeline.to_csv(out / "calendar.csv", index=False)
    rows, support, grids, masks, runs = [], [], {}, [], []
    counts = {name: {} for name in SPLITS}
    with xr.open_dataset(nc, decode_times=False) as ds:
        if not (
            np.array_equal(ds.time, np.arange(START - 60, START + 600 * COUNT + 1, 10))
            and ds.rsl.units == ds.tsl.units == "dBm"
            and sorted(ds.sublink.values) == sorted(links.index)
        ):
            raise ValueError("Radio clock, units or direction IDs changed")
        ds = ds.isel(time=slice(6, -1))
        ranking, chosen = select(ds, links, gauges, depths, cuts[0])
        ranking.drop(columns=["ids", "distances"]).to_csv(out / "ranking.csv", index=False)
        if len(chosen) == 0:
            raise ValueError("No training support")
        links.loc[chosen.sublink].to_csv(out / "links.csv")
        gauges.to_csv(out / "gauges.csv")
        block = ds.sel(sublink=chosen.sublink.tolist()).load()
        for row in chosen.itertuples():
            radio = block.sel(sublink=row.sublink)
            p, t = radio.rsl.values, radio.tsl.values
            x, y, valid = windows(p, t, depths[:, row.ids])
            gauge_ids = ",".join(gauges.index[row.ids])
            bad_radio = ~np.isfinite(x).all(1)
            masks.append(
                timeline.assign(
                    sublink=row.sublink,
                    radio_missing=bad_radio,
                    gauge_missing=~np.isfinite(y),
                    valid=valid,
                )
            )
            grids[row.sublink] = {
                name: spacing(v[: cuts[0] * 60], 0.3 if name == "rsl" else 1.0)
                for name, v in (("rsl", p), ("tsl", t))
            }
            for name in SPLITS:
                m = (timeline.split == name).to_numpy()
                keep = valid & m
                good = np.flatnonzero(~bad_radio & m)
                records = np.split(good, np.where(np.diff(good) != 1)[0] + 1)
                past = np.zeros(COUNT, bool)
                for record in records:
                    if record.size:
                        past[record[24:]] = True
                        runs.append(
                            dict(
                                sublink=row.sublink,
                                split=name,
                                time=time[record[0]],
                                intervals=record.size,
                            )
                        )
                for label, condition in [
                    ("all", keep),
                    ("wet", keep & (y > 0)),
                    ("light", keep & (y > 0) & (y <= 2.4 + 1e-12)),
                    ("stronger", keep & (y > 2.4 + 1e-12)),
                    ("dry", keep & (y == 0)),
                ]:
                    group = counts[name].setdefault(label, [])
                    group.extend(events[condition])
                support.append(
                    dict(
                        path=row.path,
                        sublink=row.sublink,
                        direction=row.direction,
                        gauges=gauge_ids,
                        km=",".join(f"{d:.5f}" for d in row.distances),
                        split=name,
                        offered=m.sum(),
                        valid=keep.sum(),
                        prior24=(past & keep).sum(),
                        radio_complete=len(good),
                        wet=(keep & (y > 0)).sum(),
                        dry=(keep & (y == 0)).sum(),
                        missing_radio=(m & bad_radio).sum(),
                        missing_gauge=(m & ~np.isfinite(y)).sum(),
                        storms=len(np.unique(events[keep])),
                    )
                )
            good = ~bad_radio & (part < 2)
            frame = timeline.assign(
                sublink=row.sublink,
                path=row.path,
                gauges=gauge_ids,
                f=row.frequency,
                length=row.length,
                vertical=row.vertical,
                y=y,
                pmin=x[:, 0],
                pmax=x[:, 1],
                tmin=x[:, 2],
                tmax=x[:, 3],
            )
            rows.append(frame.loc[good])
    pd.DataFrame(runs).to_csv(out / "records.csv", index=False)
    classes = [
        dict(split=name, kind=label, pairs=len(ids), blocks=len(set(ids)))
        for name, by_class in counts.items()
        for label, ids in by_class.items()
    ]
    pd.DataFrame(classes).to_csv(out / "classes.csv", index=False)
    if any(2 * r["prior24"] < r["valid"] for r in support if r["split"] == "train"):
        raise ValueError("Review insufficient history before fitting")
    pd.concat(rows).sort_values(["sublink", "time"]).to_csv(out / "pairs.csv", index=False)
    pd.concat(masks).to_csv(out / "masks.csv", index=False)
    pd.DataFrame(support).to_csv(out / "coverage.csv", index=False)
    (out / "grid.json").write_text(json.dumps(grids, indent=2))
    print("Chronological cuts", pd.to_datetime(time[cuts], unit="s"), "blocks", events.max())
    print(pd.DataFrame(support).to_string(index=False))


if __name__ == "__main__":
    prepare(Path("data/raw"), Path("data/processed/gate01"))
