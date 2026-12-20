"""Vector plates from the reviewed aggregates. No raw data required."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "plates"
OUT.mkdir(exist_ok=True)
INK, C, R, BLUE, GRAY = "#142f46", "#126864", "#aa4b22", "#4067a1", "#647688"
Q = [("0", "Native", INK), ("60", "0.6 dB", BLUE), ("120", "1.2 dB", "#9a4467")]
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#a6b2ba",
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "axes.axisbelow": True,
        "grid.color": "#dde5e8",
        "grid.linewidth": 0.65,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
    }
)


def load(tag):
    return pd.read_csv(
        HERE / "evidence" / (tag + ".csv"), dtype={"width": str, "link": str, "id": str}
    )


def panels(left, right, ratio=1, h=2.6):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.6, h), width_ratios=[ratio, 1], layout="constrained"
    )
    for ax, title in [(a, left), (b, right)]:
        ax.set_title(title, loc="left", pad=9)
    return fig, a, b


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def history():
    fig, a, b = panels("Carry with limited history", "Matched donor minus true", 1.35)
    d = load("a_history").query("subset=='all'")
    for w, label, c in Q:
        t = d[(d.width == w) & (d.rule == "truncate")]
        a.plot([*t.rmse, t.base_rmse.iloc[0]], "o-", color=c, ms=3, label=label)
    a.set_xticks(range(9), [*t.alternative, "Full"])
    a.set(xlabel="Prior windows retained (10 min each)", ylabel="RMSE (mm/h)", ylim=(0.56, 0.92))
    a.grid(axis="y")
    a.legend(loc="upper right", ncol=1, borderaxespad=0.25)
    b.axvline(0, color=GRAY, lw=1)
    for i, (w, label, c) in enumerate(Q):
        v = d[(d.width == w) & (d.rule == "swap")].iloc[0]
        b.errorbar(v.delta, 2 - i, xerr=v.high - v.delta, fmt="o", capsize=4, color=c, ms=5)
    b.set_yticks([2, 1, 0], [q[1] for q in Q])
    b.set(xlabel="RMSE change (mm/h)", ylim=(-0.6, 2.6), xlim=(-0.022, 0.022))
    b.grid(axis="x")
    save(fig, "history")


def spatial():
    fig, a, b = panels("Within-path error difference", "Range regression versus Carry", 1, h=2.95)
    m = load("transfer_paths").query("group in ['shared','new']").set_index("link")
    scores = (
        load("transfer_units")
        .query("unit=='link' & case=='unseen'")
        .pivot(index="id", columns="model", values="rmse")
    )
    values = m.join(scores)
    for k, label, c, marker in [
        ("shared", "Shared gauge", BLUE, "o"),
        ("new", "Disjoint gauges", R, "^"),
    ]:
        x = values[values.group == k]
        opts = dict(
            color=c, alpha=0.8, marker=marker, s=18, edgecolor="white", linewidth=0.35, label=label
        )
        a.scatter(x.min_distance, x.C - x.R, **opts)
        b.scatter(x.C, x.spread, **opts)
    a.axhline(0, color=GRAY, lw=0.85)
    a.set(
        xscale="log",
        xlabel="Nearest metadata distance (log scale)",
        ylabel="Carry − Reset RMSE (mm/h)",
    )
    a.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    b.plot([0.3, 6], [0.3, 6], color=GRAY, lw=1, ls="--", zorder=0)
    b.set(xlabel="Carry RMSE (mm/h)", ylabel="Range RMSE (mm/h)")
    b.legend(loc="upper left", handletextpad=0.15)
    for ax in (a, b):
        ax.grid()
    save(fig, "spatial")


def information():
    d = load("c_bands").query("family=='gain' & k<144")
    fig, a, b = panels("Gain over current extrema", "Extra gain relative to native", 1, h=2.95)
    for ax, series in [(a, Q), (b, Q[1:])]:
        ax.axhline(0, color=GRAY, lw=1)
        ax.grid(axis="y")
        for i, (w, label, c) in enumerate(series):
            u = d[d.width == (w if ax == a else w + "-native")]
            ax.errorbar(
                np.arange(len(u)) + 0.20 * (i - (len(series) - 1) / 2),
                u.value * 1000,
                yerr=(u.high - u.value) * 1000,
                fmt="o",
                ms=4,
                capsize=2,
                color=c,
                label=label,
            )
        ax.set_xticks(range(len(u)), u.k)
        ax.set(xlabel="Prior windows (10 min each)", ylim=(-13, 27))
        ax.legend(
            ncol=len(series),
            loc="upper left",
            columnspacing=0.6,
            handlelength=0.9,
            handletextpad=0.35,
        )
    a.set_ylabel("Log-score gain (millibits/window)")
    save(fig, "information")


def resolution():
    fig, a, b = panels("Added error in Carry", "Relative benefit of memory", h=2.8)
    d = load("quantization").query("group=='all'").set_index(["metric", "effect", "mode", "width"])
    for i, (label, code, color) in enumerate([("Fixed", "F", GRAY), ("Refitted", "M", C)]):
        for ax, metric, effect, mode in [(a, "rmse", "D", "C"), (b, "nrmse", "I", "both")]:
            rows = d.loc[[(metric, effect + code, mode, w) for w in ("60", "120", "240")]]
            ax.errorbar(
                np.arange(3) + (i - 0.5) * 0.18,
                rows.value,
                yerr=rows.high - rows.value,
                fmt="os"[i],
                color=color,
                ms=4.8,
                capsize=4,
                lw=1.5,
                label=label,
            )
    for ax in [a, b]:
        ax.set_xticks(range(3), ["0.6", "1.2", "2.4*"])
        ax.set(xlim=(-0.5, 2.5), xlabel="Added step (dB)")
        ax.grid(axis="y")
        ax.axhline(0, color=INK, lw=0.85)
    a.set_ylabel("Change in RMSE (mm/h)")
    b.set_ylabel("Change in Reset − Carry NRMSE")
    a.legend(loc="upper left")
    save(fig, "quantization")


def networks():
    scores = (
        load("transfer_scores")
        .query("subset=='all'")
        .pivot(index="case", columns="model", values="rmse")
    )
    base = load("baselines").set_index(["case", "model"])
    cases = ["seen", "unseen", "CH20", "IT"]
    names = ["Sweden · familiar", "Sweden · unseen", "Switzerland", "Italy"]
    fig, a, b = panels(
        "Error on identical observations", "Range skill over always-zero", ratio=1.25, h=3.3
    )
    y = np.arange(4) * 1.25
    for i, (name, color, label) in enumerate(
        [
            ("zero", GRAY, "Always zero"),
            ("C", C, "Carry GRU"),
            ("R", R, "Reset GRU"),
            ("spread", BLUE, "Range regression"),
        ]
    ):
        bars = a.barh(
            y + 0.24 * (i - 1.5), scores.loc[cases, name], color=color, height=0.2, label=label
        )
        a.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
    a.set_yticks(y, names)
    a.set(xlim=(0, 8.6), ylim=(4.3, -0.55), xlabel="Rain-rate RMSE (mm/h), lower is better")
    a.grid(axis="x")
    a.legend(loc="upper right", fontsize=7.5, handlelength=1)
    for j, case in enumerate(cases):
        r = base.loc[case, "range"]
        b.barh(y[j] - 0.17, r.wet_gain, height=0.3, color=BLUE, label="Wet gain" if j == 0 else None)
        b.barh(y[j] + 0.17, -r.dry_cost, height=0.3, color=GRAY, label="Dry cost" if j == 0 else None)
        b.errorbar(
            r.skill, y[j], xerr=[[r.skill - r.skill_low], [r.skill_high - r.skill]],
            fmt="o", color=INK, ms=5, capsize=2, lw=1, label="Skill, 95%" if j == 0 else None,
        )
        nn = base.loc[case]
        b.annotate(
            f"Carry {nn.at['C', 'skill']:+.1f} / Reset {nn.at['R', 'skill']:+.1f}".replace("-", "\u2212"),
            (1.0, y[j] + 0.47), fontsize=7.5, ha="right", color=GRAY,
        )
    b.axvline(0, color=INK, lw=0.8)
    b.set_yticks(y, [])
    b.set(xlim=(-0.85, 1.0), ylim=(4.3, -0.55), xlabel="Fraction of always-zero MSE")
    b.grid(axis="x")
    b.legend(loc="upper left", fontsize=7.5, handlelength=1)
    save(fig, "networks")


if __name__ == "__main__":
    networks()
    resolution()
    information()
    history()
    spatial()
