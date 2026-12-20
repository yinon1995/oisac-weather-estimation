"""Generate manuscript rows and inline quantities from the compact evidence."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT / "evidence" / (name + ".csv"))


def fmt(x, n=3):
    return f"{x:.{n}f}"


def band(r, n=3):
    return f"{r.value:+.{n}f}\\;[{r.low:.{n}f},{r.high:.{n}f}]"


def render():
    text = []

    def define(key, s):
        text.append(r"\expandafter\def\csname v:" + key + r"\endcsname{" + s + "}")

    def table(key, rows):
        define(key, "\n" + "\n".join(" & ".join(row) + r"\\" for row in rows) + "\n")

    def put(key, x, n=3):
        define(key, fmt(x, n) if n else f"{x:,.0f}")

    for k, x in read("study").values:
        put(k, x, 0 if int(x) == x else 5 if k in ("intercept", "slope") else 3)
    scores = read("transfer_scores").set_index(["case", "subset", "model"]).sort_index()
    paired = (
        read("transfer_paired")
        .query("cluster=='block' & subset=='all'")
        .set_index(["case", "effect", "family"])
    )
    for mode in "CR":
        define("pathFit" + mode, band(paired.loc[("seen_local", "local100-" + mode, "calibration")]))
    units = (
        read("transfer_units")
        .query("unit=='link'")
        .pivot(index=["case", "id"], columns="model", values="rmse")
    )
    labels = {
        "seen": "Sweden, familiar",
        "unseen": "Sweden, unseen",
        "new": "Disjoint gauges",
        "CH20": "Switzerland",
        "IT": "Italy",
    }
    paths = read("transfer_paths")
    base = read("baselines").set_index(["case", "model"])
    rows = []
    for key, title in labels.items():
        a = scores.loc[key, "all", :]
        assert a.n.nunique() == a.wet.nunique() == a["mean"].nunique() == 1
        s = base.loc[key, "range"]
        np.testing.assert_allclose(s.rmse, a.at["spread", "rmse"], atol=1e-6)
        rows.append(
            [
                title,
                f"{a.n.iloc[0]:,}",
                *[fmt(a.at[k, "rmse"]) for k in ["zero", "C", "R", "spread"]],
                f"${s.skill:+.2f}\\;[{s.skill_low:.2f},{s.skill_high:.2f}]$",
            ]
        )
        for k, name in [("C", "C"), ("R", "R"), ("range", "Range")]:
            b = base.loc[key, k]
            put(key + "skill" + name, b.skill, 2)
            if k != "range":
                dry, wet = b.dry_cost - s.dry_cost, s.wet_gain - b.wet_gain
                put(key + "dryshare" + name, 100 * dry / (dry + wet), 0)
        for k in "CR":
            put(key + "wetskill" + k, base.loc[key, k].wet_skill, 2)
            define(key + "RangeMinus" + k, band(paired.loc[key, "spread-" + k, "linear"]))
        for m in ["wet_gain", "dry_cost", "wet_skill", "wet_corr", "wet_volume", "dry_volume", "false_rain", "peak_ratio"]:
            put(key + "Range" + m.replace("_", ""), s[m], 2)
        put(key + "Rangeconsumed", 100 * s.dry_cost / s.wet_gain, 0)
        define(key + "gap", band(paired.loc[key, "C-R", "memory"]))
        for k in ["C", "R", "spread", "adjusted", "pooled", "zero", "mean"]:
            put(key + k, a.at[k, "rmse"])
        for name in ["wet", "blocks", "wet_blocks"]:
            put(key + name, a[name].iloc[0], 0)
        if key in ("unseen", "IT", "CH20"):
            u = units.loc[key]
            for k in "CR":
                put(key + "wins" + k, (u.spread < u[k]).sum(), 0)
    table("main", rows)
    shares = [
        100 * (base.loc[c, k].dry_cost - base.loc[c, "range"].dry_cost)
        / (base.loc[c, k].dry_cost - base.loc[c, "range"].dry_cost
           + base.loc[c, "range"].wet_gain - base.loc[c, k].wet_gain)
        for c in ["unseen", "new", "CH20", "IT"]
        for k in "CR"
    ]
    put("dryshareMin", min(shares), 0)
    put("dryshareMax", max(shares), 0)
    peaks = [base.loc[c, "range"].peak_ratio for c in ["unseen", "new", "CH20", "IT"]]
    put("peakMin", 100 * min(peaks), 0)
    put("peakMax", 100 * max(peaks), 0)
    bias = read("transfer_units").query("unit=='link' & case=='unseen'").pivot(index="id", columns="model", values="bias")
    shift = paths.query("dataset=='SE'").assign(id=lambda t: t.link.astype(str)).set_index("id").radio_shift
    bias.index = bias.index.astype(str)
    joined = bias.join(shift, how="inner")
    assert len(joined) == 109
    put("shiftRhoC", joined.radio_shift.corr(joined.C, method="spearman"), 2)
    put("shiftRhoR", joined.radio_shift.corr(joined.R, method="spearman"), 2)
    c = base.loc["IT_clock", "range"]
    put("ITclockRangeskill", c.skill, 2)
    define("ITRangeband", f"{base.loc['IT', 'range'].skill_low:.2f}, {base.loc['IT', 'range'].skill_high:.2f}")
    u = units.loc["unseen"]
    put("wins", (u.C < u.R).sum(), 0)
    for tag in ["shared", "new"]:
        put(tag + "paths", sum(paths.group == tag), 0)
        define(tag + "memory", band(paired.loc[tag, "C-R", "memory"]))
    for name in [
        "near",
        "middle",
        "far",
        "remote",
        "no_endpoint",
        "SE20",
        "CH4",
        "CH20_clock",
        "SE10half30",
        "SE60half30",
        "SEmean30",
        "IT_clock",
    ]:
        vals = [scores.at[(name, "all", k), "rmse"] for k in "CR"]
        define(name, " / ".join(map(fmt, vals)))
        put(name + "gap", vals[0] - vals[1])
    rows = []
    for k in ("seen", "unseen", "CH20", "IT"):
        for name in ("C", "R", "spread"):
            a = scores.loc[k, "all", name]
            rows.append(
                [
                    labels[k] if name == "C" else "",
                    dict(C="Carry", R="Reset", spread="Range")[name],
                    fmt(a.mae),
                    fmt(a.bias),
                    fmt(a.nrmse, 2),
                    fmt(a.nbias, 2),
                    *[
                        fmt(scores.at[(k, g, name), "rmse"])
                        for g in ("dry", "wet", "light", "stronger")
                    ],
                ]
            )
    table("errors", rows)
    rows = []
    for key in ("seen", "unseen", "IT"):
        a = scores.loc[key + "_local", "all", :]
        rows.append(
            [
                labels[key],
                f"{a.n.iloc[0]:,}",
                *[
                    fmt(a.at[m, "rmse"])
                    for m in ["spread", "pooled", "centered", "local10", "local50", "local100"]
                ],
            ]
        )
    table("local", rows)
    q = read("quantization").set_index(["group", "metric", "mode", "width", "effect"])

    def get(mode, w, e, m="nrmse", g="all"):
        return q.loc[g, m, mode, w, e]

    rows = []
    for mode in "CR":
        for w in (60, 120, 240):
            change, gain, res = [get(mode, w, e).value for e in ["DF", "gain", "DM"]]
            np.testing.assert_allclose(change, gain + res, atol=1e-8)
            rows.append(
                [
                    ("Carry" if mode == "C" else "Reset") if w == 60 else "",
                    fmt(w / 100, 1),
                    *[fmt(get(mode, w, e, "rmse").value) for e in ["F", "M"]],
                    *[f"{x:+.3f}" for x in (change, gain, res)],
                ]
            )
            if mode == "C":
                for e in ("DF", "DM", "gain", "DS"):
                    define(e + str(w), band(get(mode, w, e)))
                    define(e + "abs" + str(w), band(get(mode, w, e, "rmse"), 4))
                for e in ("IM", "IF"):
                    r = get("both", w, e)
                    np.testing.assert_allclose(
                        r.value,
                        get("R", w, "D" + e[1]).value - get("C", w, "D" + e[1]).value,
                        atol=1e-8,
                    )
                    define(e + str(w), band(r))
                    put(e + "v" + str(w), r.value)
                define("light" + str(w), band(get("both", w, "IM", g="light")))
    table("change", rows)
    rows = []
    for mode in "CR":
        for w, e in [(0, "native")] + [(w, e) for w in (60, 120, 240) for e in ("F", "M")]:
            rows.append(
                [
                    ("Carry" if mode == "C" else "Reset") if not w else "",
                    "Native" if not w else fmt(w / 100, 1) + " " + e,
                    *[
                        fmt(get(mode, w, e, m, g).value)
                        for g in ("all", "light", "stronger")
                        for m in ("nrmse", "nbias")
                    ],
                ]
            )
    table("rates", rows)
    h = (
        read("a_history")
        .rename(columns={"delta": "value"})
        .query("subset=='all'")
        .set_index(["rule", "width", "alternative"])
    )
    for w in [0, 60, 120]:
        define("donor" + str(w), band(h.loc["swap", w, "donor"], 4))
    define("reverse", band(h.loc["reverse", 0, "reverse24"]))
    for step in (60, 120):
        for key, label in [("unseen", "unseen"), ("CH20", "swiss")]:
            define(label + str(step), band(paired.loc[key, "M" + str(step), "M_norm"]))
    for lag in ("0", "1", "3", "144"):
        put("lag" + lag, h.at[("truncate", 0, lag), "rmse"])
    a = read("a_matching").query("rule=='swap' & width==0").iloc[0]
    for k in ("matched", "wet", "stronger", "donor_blocks"):
        put("match" + k, a[k], 0)
    put("fraction", 100 * a.rain_fraction, 2)
    b = read("c_bands").query("k==12").set_index(["family", "width"])
    for key, f, w in [
        ("class", "gain", "120"),
        ("extra", "gain", "120-native"),
        ("native", "gain", "0"),
        ("cue", "swap", "120"),
        ("state", "state", "120"),
    ]:
        define(key, band(b.loc[f, w], 6 if f == "state" else 5))
    c = read("c_diagnostics").query("k==12 & width==120 & current=='extrema'").iloc[0]
    for k in [
        "test",
        "wet",
        "wet_blocks",
        "ce_link",
        "ce_current",
        "ce_history",
        "rmse_current",
        "rmse_history",
    ]:
        put("info" + k, c[k], 0 if int(c[k]) == c[k] else 3)
    put("wetFraction", 100 * c.wet_pair_fraction, 2)
    put("bits", c.gain, 5)
    source = (ROOT / "report.tex").read_text()
    used = [t for t in text if "{" + t.split("v:", 1)[1].split("\\endcsname", 1)[0] + "}" in source]
    (ROOT / "values.tex").write_text("\n".join(used) + "\n")


if __name__ == "__main__":
    render()
