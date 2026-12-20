"""Exploratory: every estimator against trivial predictions, from the cached transfer outputs.

MSE skill relative to always-zero, S = 1 - MSE_model / MSE_zero. Zero has no dry error, so
S = (wet gain - dry cost) / MSE_zero with wet gain = (SSE_wet,zero - SSE_wet,model)/n and
dry cost = SSE_dry,model / n. Neural scores average the three starts' MSE before forming S.
Intervals resample weather blocks 10,000 times (percentile 95%), all models together.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from measurements import read_cache

OUT = Path(__file__).parent / "evidence" / "baselines.csv"
SEEDS = (11, 29, 47)
STRONG = 2.4 + 1e-12


def populations():
    se = read_cache("SE")
    m = pd.read_csv("results/extension/SE.csv", dtype={"link": str})
    yield "seen", se[se.link.isin(m[m.group == "seen"].link)]
    yield "unseen", se[se.link.isin(m[m.group != "seen"].link)]
    yield "new", se[se.link.isin(m[m.group == "new"].link)]
    for tag in ("CH20", "IT"):
        d = read_cache(tag)
        yield tag, d
        yield tag + "_clock", d.assign(y=d.alternative)


def predictions(d):
    out = {m: d[[f"{m}_N0_{s}" for s in SEEDS]].to_numpy() for m in "CR"}
    out |= {"range": d[["spread"]].to_numpy(), "mean": d[["mean"]].to_numpy(), "zero": d[["zero"]].to_numpy()}
    return out


def block_weights(n, rng):
    a = np.zeros((10000, n))
    np.add.at(a, (np.arange(10000)[:, None], rng.integers(n, size=(10000, n))), 1)
    return a


def describe(case, d, rng):
    y = d.y.to_numpy()
    wet, dry = y > 0, y == 0
    ids, inv = np.unique(d.block, return_inverse=True)
    w = block_weights(len(ids), rng)
    count = w @ np.bincount(inv, minlength=len(ids))
    top = wet & (y >= np.quantile(y[wet], 0.99))
    rows = []
    preds = predictions(d)
    sse_zero = np.bincount(inv, weights=y**2, minlength=len(ids))
    mse_zero = (w @ sse_zero) / count
    for name, u in preds.items():
        e2 = (u - y[:, None]) ** 2
        mse = e2.mean(0).mean()
        sse = np.stack([np.bincount(inv, weights=c, minlength=len(ids)) for c in e2.T], 1)
        boot = 1 - ((w @ sse) / count[:, None]).mean(1) / mse_zero
        f = u.mean(1) if name in "CR" else u[:, 0]
        wet_mse = e2[wet].mean(0).mean()
        values = dict(
            n=len(y),
            wet=int(wet.sum()),
            wet_blocks=int(np.unique(inv[wet]).size),
            rmse=float(np.sqrt(e2.mean(0)).mean()),
            skill=float(1 - mse / np.mean(y**2)),
            skill_low=float(np.percentile(boot, 2.5)),
            skill_high=float(np.percentile(boot, 97.5)),
            wet_gain=float((np.sum(y[wet] ** 2) - e2[wet].sum(0).mean()) / len(y) / np.mean(y**2)),
            dry_cost=float(e2[dry].sum(0).mean() / len(y) / np.mean(y**2)),
            wet_skill=float(1 - wet_mse / np.mean(y[wet] ** 2)),
            dry_rmse=float(np.sqrt(e2[dry].mean(0)).mean()),
            wet_rmse=float(np.sqrt(wet_mse)),
            light_rmse=float(np.sqrt(e2[wet & (y <= STRONG)].mean(0)).mean()),
            strong_rmse=float(np.sqrt(e2[y > STRONG].mean(0)).mean()),
            dry_bias=float(f[dry].mean()),
            wet_bias=float((f - y)[wet].mean()),
            light_bias=float((f - y)[wet & (y <= STRONG)].mean()),
            strong_bias=float((f - y)[y > STRONG].mean()),
            false_rain=float((f[dry] >= 0.1).mean()),
            dry_volume=float(np.clip(f[dry], 0, None).sum() / y.sum()),
            wet_volume=float(f[wet].sum() / y[wet].sum()),
            wet_corr=float(np.corrcoef(f[wet], y[wet])[0, 1]) if f[wet].std() > 0 else np.nan,
            peak_ratio=float(np.median(f[top] / y[top])),
            peak_n=int(top.sum()),
        )
        rows.append(dict(case=case, model=name, **values))
    return rows


def main():
    rng = np.random.default_rng(20261221)
    rows = [r for case, d in populations() for r in describe(case, d, rng)]
    pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
