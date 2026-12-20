"""Swiss CoMMon summer 2011, DOI 10.5281/zenodo.4923125, CC BY 4.0.

Špačková et al. (2021), doi:10.5194/essd-13-4219-2021, §§2.3–2.5.
One unshielded 1.85 km path. Site 5 (Wangen) transmits the lower pair.
"""

from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ARCHIVE = Path("data/raw/dubendorf/Common_dataset.zip")
DAYS = pd.date_range("2011-06-01", "2011-08-31", tz="UTC")
START = int(DAYS[0].timestamp())
GRID = START + 600 * np.arange(len(DAYS) * 144)
CHANNELS = (
    ("W->D", "H", 37.3975),
    ("W->D", "V", 37.3905),
    ("D->W", "H", 38.6575),
    ("D->W", "V", 38.6505),
)


def _time(df):
    return (
        pd.to_datetime(df.iloc[:, 0], utc=True).astype("datetime64[s, UTC]").to_numpy(dtype="int64")
    )


def _radio(archive, seconds):
    # Require one paired observation in every UTC 4 s bin. Reject gaps and
    # duplicates even when a coarser sample would hide them. No interpolation.
    fields = [f"{v} ({d}), {pol} [dBm]" for d, pol, _ in CHANNELS for v in ("Tx", "Rx")]
    chunks = []
    names = set(archive.namelist())
    for day in DAYS:
        filename = f"Raw_datafiles/CML/CML_{day:%Y%m%d}.dat"
        if filename not in names:
            chunks.append(np.full((144, 150, 4, 2), np.nan))
            continue
        r = pd.read_csv(archive.open(filename), sep=" ")
        b = (_time(r) - int(day.timestamp())) // 4
        if not ((b >= 0) & (b < 21600)).all():
            raise ValueError("Unexpected UTC day")
        raw = np.full((21600, 8), np.nan)
        raw[b] = r[fields].to_numpy(dtype=float)
        raw[np.bincount(b, minlength=21600) != 1] = np.nan
        chunks.append(raw.reshape(144, 150, 4, 2))
    samples = np.concatenate(chunks)
    complete = np.isfinite(samples).all(axis=(1, 3))
    # One direction per polarization, most complete radio windows then lower GHz.
    counts = complete.sum(axis=0)
    for pol in ("H", "V"):
        i = min(
            (j for j, c in enumerate(CHANNELS) if c[1] == pol),
            key=lambda j: (-counts[j], CHANNELS[j][2]),
        )
        direction, _, freq = CHANNELS[i]
        tx, rx = samples[:, :: seconds // 4, i].transpose(2, 0, 1)
        frame = pd.DataFrame(
            dict(pmin=rx.min(1), pmax=rx.max(1), tmin=tx.min(1), tmax=tx.max(1)), index=GRID
        )
        frame.loc[~complete[:, i]] = np.nan
        label = "CH-" + direction.replace("->", "") + "-" + pol
        yield label, freq, 1.85, int(pol == "V"), frame


def _gauge(archive, end_label):
    # Site 2 only. RG02 has an outage, RG04 a blockage and a documented artefact.
    # Minute labels assumed starts. End-label sensitivity shifts times by -60 s.
    days = DAYS.union([DAYS[-1] + pd.Timedelta(days=1)]) if end_label else DAYS
    files = [f"Raw_datafiles/Rain_gauges/RG03/RG03_{day:%Y-%m-%d}.dat" for day in days]
    gauge = pd.concat([pd.read_csv(archive.open(name)) for name in files])
    amount = gauge["Rain.amount.per.time.step..mm."].to_numpy(dtype=float)
    minute = pd.Series(amount, index=_time(gauge) - 60 * int(end_label))
    if minute.index.has_duplicates or (minute.index % 60).any() or (amount < 0).any():
        raise ValueError("Unexpected RG03 time or amount")
    depth = minute.reindex(START + 60 * np.arange(len(GRID) * 10)).to_numpy()
    return depth.reshape(-1, 10).sum(axis=1) * 6


def load(seconds=20, *, end_label=False):
    """UTC 10-minute starts. Take the first observation per 20 s or all 4 s."""
    if seconds not in (4, 20):
        raise ValueError("Unsupported CoMMon cadence")
    with ARCHIVE.open("rb") as f:
        if file_digest(f, "md5").hexdigest() != "4d46a978f314065836fcee0b8d9a195f":
            raise ValueError("Unexpected CoMMon archive")
    with ZipFile(ARCHIVE) as archive:
        links = list(_radio(archive, seconds))
        y = _gauge(archive, end_label)
    return [(k, f, km, v, x.assign(y=y)) for k, f, km, v, x in links]
