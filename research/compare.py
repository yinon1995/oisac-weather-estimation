"""Paired aggregation for transfer.py. Positive C-R means lower Reset error."""

from pathlib import Path
import numpy as np
import pandas as pd
from measurements import read_cache

ROOT = Path("results/extension")
OUT = Path(__file__).parent / "evidence"
SEEDS = (11, 29, 47)
BASIC = ["zero", "mean", "pooled", "adjusted", "spread"]
LOCAL = ["centered", "local10", "local50", "local100"]
SCORES = []
CONTRAST = []
DETAIL = []
META = []
SPATIAL = []


def methods(d, grid=False, local=False):
    result = {}
    for mode in "CR":
        for cell in ["N0"] + (["F60", "F120", "M60", "M120"] if grid else []):
            result[mode + ("" if cell == "N0" else cell)] = d[
                [f"{mode}_{cell}_{s}" for s in SEEDS]
            ].values
    for name in BASIC + (LOCAL if local else []):
        result[name] = d[[name]].values
    assert all(np.isfinite(u).all() for u in result.values())
    return result


def metrics(d, models):
    y = d.y.values
    for name, u in models.items():
        err = u - y[:, None]
        rmse = np.sqrt(np.mean(err**2, 0)).mean()
        bias = err.mean()
        yield dict(
            model=name,
            n=len(y),
            wet=sum(y > 0),
            blocks=d.block.nunique(),
            wet_blocks=d.block[y > 0].nunique(),
            mean=y.mean(),
            rmse=rmse,
            mae=abs(err).mean(),
            bias=bias,
            nrmse=rmse / y.mean() if y.mean() else None,
            nbias=bias / y.mean() if y.mean() else None,
        )


def weights(n):
    draws = np.random.default_rng(20261217).integers(n, size=(10000, n))
    a = np.zeros((10000, n))
    np.add.at(a, (np.arange(len(a))[:, None], draws), 1)
    return np.vstack([np.ones(n), 1 - np.eye(n), a])


def paired(d, models, case, cluster, subset):
    y = d.y.values
    ids, inv = np.unique(d[cluster], return_inverse=True)
    n = len(ids)
    if n < 2:
        return
    w = weights(n)
    total = w @ np.bincount(inv)
    rain = w @ np.bincount(inv, weights=y)
    wet = np.unique(inv[y > 0]).size
    valid = (n if subset == "dry" else wet) >= 10 and total.min() > 0
    values = {}
    singles = {}
    for name, p in models.items():
        e = p - y[:, None]
        sse = np.zeros((n, p.shape[1]))
        np.add.at(sse, inv, e**2)
        r = np.sqrt((w @ sse) / total[:, None])
        singles[name] = r[0]
        values[name] = r.mean(1)
        np.testing.assert_allclose(r[0], np.sqrt(np.mean(e**2, 0)), atol=1e-10, rtol=0)

    def family(items, key):
        diff = np.stack([v - v[0] for v, _ in items.values()])
        radius = np.sort(abs(diff[:, 1 + n :]).max(0))[9499] if valid else np.nan
        for name, (v, seeds) in items.items():
            CONTRAST.append(
                dict(
                    case=case,
                    cluster=cluster,
                    subset=subset,
                    family=key,
                    effect=name,
                    blocks=n,
                    wet_blocks=wet,
                    value=v[0],
                    low=v[0] - radius,
                    high=v[0] + radius,
                    omit_min=v[1 : 1 + n].min(),
                    omit_max=v[1 : 1 + n].max(),
                    **dict(zip(["s11", "s29", "s47"], seeds)),
                    _dev=abs(v[1 + n :] - v[0]),
                )
            )

    def delta(a, b):
        return values[a] - values[b], singles[a] - singles[b]

    family({"C-R": delta("C", "R")}, "memory")
    if subset != "all":
        return
    family({a + "-" + b: delta(a, b) for a in BASIC[2:] for b in "CR"}, "linear")
    if "local100" in models:
        family({a + "-" + b: delta(a, b) for a in LOCAL for b in "CR"}, "calibration")
    if "CM60" in models:
        for policy in ("M", "F"):
            effects = {}
            for width in ["60", "120"]:
                c = policy + width
                curr = delta("R" + c, "C" + c)
                native = delta("R", "C")
                effects[c] = tuple(x - y for x, y in zip(curr, native))
            family(effects, policy + "_mm")
            if (rain > 0).all():
                family(
                    {k: (v * total / rain, s / y.mean()) for k, (v, s) in effects.items()},
                    policy + "_norm",
                )


def evaluate(case, d, local=False, short=False):
    for cls, mask in dict(
        all=d.y >= 0,
        wet=d.y > 0,
        dry=d.y == 0,
        light=(d.y > 0) & (d.y <= 2.4 + 1e-12),
        stronger=d.y > 2.4 + 1e-12,
    ).items():
        if short and cls != "all" or not mask.any():
            continue
        a = d[mask]
        models = methods(a, cls == "all" and not short and "C_M60_11" in a, local)
        for x in metrics(a, models):
            SCORES.append(dict(case=case, subset=cls, **x))
        paired(a, models, case, "block", cls)
        if "week" in a and cls == "all" and not short:
            paired(a, models, case, "week", cls)


def detail(case, d, m):
    for axis in ("link", "block"):
        for key, a in d.groupby(axis):
            for x in metrics(a, methods(a)):
                DETAIL.append(dict(case=case, unit=axis, id=key, **x))
    # Delete all paths sharing a station, and single links, without refitting.
    meta = m[m.link.isin(d.link.unique())]
    groups = meta.gauges.astype(str).str.split("-")
    totals = {}
    for k, u in methods(d).items():
        totals[k] = (
            pd.DataFrame((u - d.y.values[:, None]) ** 2, index=d.link).groupby(level=0).sum()
        )
    sizes = d.groupby("link").size()
    for axis, items in [("gauge", sorted(set(groups.sum()))), ("link", list(meta.link))]:
        for item in items:
            remove = (
                meta.loc[groups.map(lambda r: item in r), "link"] if axis == "gauge" else [item]
            )
            keep = sizes.index.difference(remove)
            if len(keep):
                row = {
                    k: np.sqrt(t.loc[keep].sum() / sizes[keep].sum()).mean()
                    for k, t in totals.items()
                }
                SPATIAL.append(
                    dict(
                        case=case,
                        axis=axis,
                        id=item,
                        left=len(keep),
                        gap=row["C"] - row["R"],
                        **row,
                    )
                )


def main():
    for tag in ("SE", "SE20", "SE10half30", "SE60half30", "SEmean30", "CH20", "CH4", "IT"):
        d = read_cache(tag)
        m = pd.read_csv(ROOT / (tag + ".csv"), dtype={"link": str, "gauges": str})
        assert d.link.nunique() == len(m)
        if tag == "SE":
            META.append(m.assign(dataset=tag))
            groups = {k: list(x.link) for k, x in m.groupby("group")}
            u = m[m.group != "seen"]
            groups.update(
                unseen=u.link,
                remote=u[(u.km >= 5) & (u.group == "new")].link,
                no_endpoint=u[u.endpoint == 0].link,
            )
            for name, mask in {
                "near": u.min_distance <= 1,
                "middle": u.min_distance.between(1, 3, inclusive="right"),
                "far": u.min_distance > 3,
                "short": u.length < 1.28298,
                "long": u.length > 2.87101,
                "lowband": u.f < 29.1865,
                "inband": u.f.between(29.1865, 38.318),
                "highband": u.f > 38.318,
            }.items():
                groups[name] = u[mask].link
        else:
            groups = {tag: m.link}
            if tag in ("CH20", "IT"):
                META.append(m.assign(dataset=tag))
        for k, links in groups.items():
            a = d[d.link.isin(links)]
            if not len(a):
                continue
            main = k in (
                "seen",
                "shared",
                "new",
                "unseen",
                "IT",
                "CH20",
                "CH4",
                "SE20",
                "SEmean30",
                "SE60half30",
                "SE10half30",
            )
            evaluate(k, a, short=not main)
            if k in ("seen", "shared", "new", "unseen", "IT", "CH20"):
                detail(k, a, m)
            if "alternative" in a:
                evaluate(k + "_clock", a.assign(y=a.alternative), short=True)
            if k in ("seen", "unseen", "new", "shared", "IT") and all(name in a for name in LOCAL):
                b = a.dropna(subset=LOCAL)
                if len(b):
                    evaluate(k + "_local", b, True, True)
    for family in ("memory", "linear", "M_mm", "M_norm", "F_mm", "F_norm"):
        rows = [
            r
            for r in CONTRAST
            if r["case"] in ("new", "shared") and r["family"] == family and r["subset"] == "all"
        ]
        if rows and all(np.isfinite(r["low"]) for r in rows):
            half = np.sort(np.max([r["_dev"] for r in rows], axis=0))[9499]
            for row in rows:
                row.update(low=row["value"] - half, high=row["value"] + half)
    for r in CONTRAST:
        del r["_dev"]
    for name, rows in [
        ("scores", SCORES),
        ("paired", CONTRAST),
        ("units", DETAIL),
        ("delete", SPATIAL),
        ("paths", pd.concat(META)),
    ]:
        pd.DataFrame(rows).to_csv(
            OUT / ("transfer_" + name + ".csv"), index=False, float_format="%.10g"
        )


if __name__ == "__main__":
    main()
