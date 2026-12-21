"""Cohorts defined without model outcomes. Start times in UTC seconds, rate in mm/h."""

from pathlib import Path
import gzip
import hashlib
import json
import subprocess
import numpy as np
import pandas as pd
import netCDF4 as nc
from oisac import data
from oisac.resolution import quantize

RAW = Path("data/raw")
SEEN = (527, 529, 569, 651)
X = ["pmin", "pmax", "tmin", "tmax"]
META = ["f", "length", "vertical"]
URL = "https://zenodo.org/api/records/10610886"


def read_cache(tag):
    with np.load(Path("results/extension") / (tag + ".npz"), allow_pickle=False) as arrays:
        return pd.DataFrame(dict(arrays))


def acquire():
    root = RAW / "openrainer"
    root.mkdir(exist_ok=True)

    def fetch(url, p):
        if not p.exists():
            subprocess.run(
                [
                    "curl", "-fsSL", "--retry", "5", "--retry-all-errors",
                    "--speed-limit", "10240", "--speed-time", "60",
                    url, "-o", str(p) + ".part",
                ],
                check=True,
            )
            Path(str(p) + ".part").rename(p)

    fetch(URL, root / "record.json")
    z = json.loads((root / "record.json").read_text())
    assert z["metadata"]["license"]["id"] == "cc-by-4.0"
    for item in z["files"]:
        k = item["key"]
        if Path(k).name != k or not k.endswith(".nc.gz"):
            continue
        if k.startswith("CML_") and k[8:10] == "09":
            continue
        if k.startswith(("AWS_", "CML_")) and k[8:10] in ("06", "07", "08", "09"):
            p = root / k
            fetch(URL + "/files/" + k + "/content", p)
            assert "md5:" + hashlib.md5(p.read_bytes()).hexdigest() == item["checksum"]


def extrema(r, t):
    return np.stack([r.min(-1), r.max(-1), t.min(-1), t.max(-1)], axis=-1)


def radio(r, t, step=1, width=0):
    # A control may thin valid readings, never repair a missing source window.
    r, t = r.astype(float), t.astype(float)
    valid = np.isfinite(r + t).all(-1)
    out = extrema(quantize(r[..., ::step], width), t[..., ::step])
    out[~valid] = np.nan
    return out


def sweden():
    ncpath, links, stations, depths, _ = data.read_archive(RAW)
    block, (end, cut) = data.calendar(depths)
    rank = pd.read_csv("data/processed/gate01/ranking.csv")
    assert not rank.sublink.duplicated().any()
    xy = data.xy
    points = np.stack([xy(g.Latitude_DecDeg, g.Longitude_DecDeg) for g in stations.itertuples()])

    def ends(r):
        return np.stack(
            [
                xy(r.NearLatitude_DecDeg, r.NearLongitude_DecDeg),
                xy(r.FarLatitude_DecDeg, r.FarLongitude_DecDeg),
            ]
        )

    locations = np.stack([ends(links.loc[i]) for i in SEEN])
    gauges = {}
    for i, r in links.iterrows():
        g = np.flatnonzero(data.distances(*ends(r), points) <= 3)
        if len(g) >= 2:
            gauges[i] = g
    assert set(rank.sublink) == set(gauges)
    known = set(np.concatenate([gauges[i] for i in SEEN]))
    # One direction per physical path. Preserve the original ranking on training coverage.
    chosen = rank.drop_duplicates("path").copy()
    assert set(SEEN) <= set(chosen.sublink)
    chosen = chosen[chosen.valid >= 0.90 * end]
    ids = sorted(chosen.sublink)
    with nc.Dataset(ncpath) as ds:
        pos = np.array([np.flatnonzero(ds["sublink"][:] == i).item() for i in ids])
        assert np.all(np.diff(pos) > 0)
        time = ds["time"][6:-1].data.reshape(-1, 60)
        np.testing.assert_array_equal(time.ravel(), data.START + np.arange(len(depths) * 60) * 10)
        raw = []
        for var in ("rsl", "tsl"):
            z = ds[var]
            assert z.units == "dBm"
            buf = np.empty((len(time) * 60, len(ids)), np.float32)
            for j in range(0, len(buf), 12000):
                n = min(len(buf) - j, 12000)
                buf[j : j + n] = z[j + 6 : j + 6 + n, :][:, pos].filled(np.nan)
            raw.append(buf.T.reshape(len(ids), -1, 60))
    frames = []
    for j, i in enumerate(ids):
        g = gauges[i]
        row = links.loc[i]
        coords = ends(row)
        distance = np.linalg.norm(locations.mean(1) - coords.mean(0), axis=1).min()
        common = bool(known.intersection(g))
        endpoint = np.linalg.norm(locations[:, :, None] - coords, axis=-1).min() < 0.05
        label = "seen" if i in SEEN else ("shared" if common else "new")
        y = depths[:, g].mean(1) * 6
        d = pd.DataFrame(radio(raw[0][j], raw[1][j]), columns=X, index=time[:, 0])
        assert (d.iloc[:end].notna().all(axis=1) & np.isfinite(y[:end])).sum() == chosen.loc[
            chosen.sublink == i, "valid"
        ].item()
        if (d.iloc[cut:].notna().all(axis=1) & np.isfinite(y[cut:])).mean() < 0.9:
            continue
        test = d.iloc[cut:].copy()
        test["y"] = y[cut:]
        test["block"] = block[cut:]
        train = d.iloc[:end].copy()
        train["y"] = y[:end]
        meta = dict(
            link=str(i),
            path=int(row.Link),
            f=row.Frequency_GHz,
            length=row.Length_km,
            vertical=int(row.Polarization == "Vertical"),
            group=label,
            gauges="-".join(map(str, g)),
            km=distance,
            endpoint=int(endpoint),
            reference=len(g),
        )
        frames.append((meta, train, test, tuple(x[j, cut:] for x in raw)))
    assert len({m["path"] for m, *_ in frames}) == len(frames)
    return frames


def summer(year, seconds):
    def sec(day):
        return int(pd.Timestamp(f"{year}-{day}", tz="UTC").timestamp())

    return np.arange(sec("06-01"), sec("09-01"), seconds, dtype=np.int64)


def italian_year(year):
    """Check the numeric length against the great-circle distance before using km."""
    files = RAW / "openrainer"
    times = summer(year, 60)
    AWS = []
    stations = {}
    paths = {}
    series = {}
    for month in (6, 7, 8, 9):
        with nc.Dataset(
            "gauge", memory=gzip.open(files / f"AWS_{year}{month:02d}.nc.gz").read()
        ) as f:
            assert f["rainfall_amount"].units == "mm" and np.all(np.diff(f["time"][:]) == 900)
            ids = f["id"][:]
            assert len(set(ids)) == len(ids)
            stations.update(zip(ids, zip(f["latitude"][:], f["longitude"][:])))
            AWS.append(
                pd.DataFrame(
                    f["rainfall_amount"][:].filled(np.nan).T, index=f["time"][:], columns=ids
                )
            )
        if month == 9:
            continue
        (path,) = files.glob(f"CML_{year}{month:02d}*.nc.gz")
        with nc.Dataset("radio", memory=gzip.open(path).read()) as f:

            def v(k):
                return f[k][:]

            assert f["frequency"].units == "MHz" and f["rsl"].units == f["tsl"].units == "dBm"
            stamp = v("time").data
            assert (np.diff(stamp) > 0).all() and (stamp % 60 == 0).all()
            pos = np.searchsorted(times, stamp)
            np.testing.assert_array_equal(times[pos], stamp)
            p, t = [v(k).filled(np.nan) for k in ("rsl", "tsl")]
            # Gross invalid records in which reported transmit power is below -20 dBm.
            bad = (t < -20) | (p >= 0) | (t - p <= 0)
            p[bad] = t[bad] = np.nan
            field = {
                k: v(k)
                for k in (
                    "site_0_lat",
                    "site_0_lon",
                    "site_1_lat",
                    "site_1_lon",
                    "frequency",
                    "polarization",
                    "length",
                )
            }
            for j, key in enumerate(v("cml_id")):
                ends = np.array(
                    [[field[f"site_{s}_{k}"][j] for k in ("lat", "lon")] for s in (0, 1)]
                )
                a, b = np.radians(ends)
                h = np.sin((a - b) / 2) ** 2
                length = field["length"][j]
                assert (
                    abs(
                        12742
                        * np.arcsin(np.sqrt(h[0] + np.cos(a[0]) * np.cos(b[0]) * h[1]))
                        / length
                        - 1
                    )
                    < 0.01
                )
                for c in range(2):
                    polar = field["polarization"][j, c]
                    freq = field["frequency"][j, c] / 1000
                    if polar not in ("vertical", "horizontal") or not (24 < freq < 26):
                        continue
                    idc = (key, c)
                    info = np.r_[ends.ravel(), freq, length, int(polar == "vertical")]
                    if idc in paths and not np.allclose(paths[idc], info):
                        paths[idc][:] = np.nan
                    else:
                        paths[idc] = info
                    if idc not in series:
                        series[idc] = np.full((2, len(times)), np.nan, dtype="f4")
                    series[idc][:, pos] = np.array([p[j, c], t[j, c]])
    rain = pd.concat(AWS, verify_integrity=True).reindex(np.r_[times[::15], times[-1] + 60])
    assert rain.min().min() >= 0
    # Require two complete independent gauges, each within 3 km of the line segment.
    keep = rain.columns[rain.notna().mean() >= 0.9]
    locations = np.array([stations[k] for k in keep])
    eligible = {}
    for idc, info in paths.items():
        if not np.isfinite(info).all():
            continue
        ends = info[:4].reshape(2, 2)
        origin = ends.mean(0)
        scale = np.array([111.2, 111.2 * np.cos(np.radians(origin[0]))])
        dist = data.distances(*((ends - origin) * scale), (locations - origin) * scale)
        g = np.argsort(dist)[:2]
        if dist[g[-1]] > 3:
            continue
        x = extrema(*series[idc].reshape(2, -1, 10))
        valid = np.isfinite(x).all(1)
        if valid.mean() < 0.9:
            continue
        d = pd.DataFrame(x, index=times[::10], columns=X)
        pair = rain[keep[g]].to_numpy().mean(1)
        for offset, name in [(1, "y"), (0, "alternative")]:
            # mm accumulated over two quarters converted directly to half-hour mean rate.
            d[name] = pd.Series(
                2 * pair[offset : offset + len(pair) - 1].reshape(-1, 2).sum(1), index=d.index[::3]
            )
        key = idc[0]
        meta = dict(
            link=str(key),
            channel=idc[1],
            f=info[4],
            length=info[5],
            vertical=int(info[6]),
            group="IT",
            gauges="-".join(map(str, sorted(np.searchsorted(sorted(stations), keep[g])))),
            reference=2,
        )
        if key not in eligible or valid.sum() > eligible[key][0]:
            eligible[key] = (valid.sum(), meta, d)
    print(
        year,
        "OpenRainER",
        len(set(k[0] for k in paths)),
        "paths with metadata,",
        len(eligible),
        "eligible",
    )
    return {k: (m, d) for k, (_, m, d) in eligible.items()}


if __name__ == "__main__":
    acquire()
    for y in (2021, 2022):
        print(list(italian_year(y)))
    d = pd.DataFrame([m for m, *_ in sweden()])
    print(d.groupby("group").agg({"link": "size", "km": ["min", "max"], "endpoint": "sum"}))
