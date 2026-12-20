"""Vector manuscript plates and the paired score table, from verified outputs."""

import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import digest
from .heldout import OUT, WIDTHS, predictions, read
from .resolution import quantize

INK, TEAL, RUST, SLATE = "#142F46", "#126864", "#AC4C20", "#607482"
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b6c5cd",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.6,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)


def verified():
    for name, h in json.loads((OUT / "verification.json").read_text())["sha256"].items():
        if digest(OUT / name) != h:
            raise ValueError("Unverified changes to " + name)
    return (
        read(OUT / "contrasts.csv")
        .set_index(["group", "metric", "effect", "mode", "width"])
        .sort_index()
    )


def save(fig, name):
    for kind in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{kind}", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#d8e1e6", lw=0.65)


def sensitivity(t):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25, 2.65), layout="constrained")
    a.set_title("A   Test error")
    b.set_title("B   Change from native")
    grid(a)
    grid(b)
    a.axvspan(2.6, 3.3, color="#f3f5f6")
    b.axhline(0, color=INK, lw=0.9)
    for mode, col, label, offset in [("C", TEAL, "Carry", -0.08), ("R", RUST, "Reset", 0.08)]:
        for k, symbol, style, kind in [("F", "s", "--", "fixed"), ("M", "o", "-", "retrained")]:
            rows = [t.loc["all", "nrmse", k if w else "native", mode, w] for w in (0, *WIDTHS)]
            a.plot(
                range(4),
                [r.value for r in rows],
                color=col,
                ls=style,
                marker=symbol,
                mfc=col if k == "M" else "white",
                ms=4,
                label=label + " " + kind,
            )
            changes = [t.loc["all", "nrmse", "D" + k, mode, w] for w in WIDTHS[:2]]
            b.errorbar(
                (0 if k == "F" else 2) + np.arange(2) + offset,
                [r.value for r in changes],
                yerr=[r.high - r.value for r in changes],
                fmt=symbol,
                ms=5,
                mfc=col if k == "M" else "white",
                color=col,
                elinewidth=1.25,
                capsize=3,
            )
    a.set_xticks(range(4), ["Native", "0.6", "1.2", "2.4*"])
    a.set_xlabel("RSL step (dB)")
    a.set_ylabel("NRMSE")
    b.set_xticks(range(4), ["0.6", "1.2", "0.6", "1.2"])
    b.set_xlim(-0.5, 3.5)
    b.axvline(1.5, color="#d8e1e6", lw=0.7)
    b.set_ylabel("Δ NRMSE")
    b.set_xlabel("Fixed (dB)          Retrained (dB)")
    fig.legend(*a.get_legend_handles_labels(), ncol=4, loc="outside lower center", fontsize=8)
    save(fig, "sensitivity")


def interaction(t):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.65), layout="constrained")
    for ax, g, title in zip(
        axes, ["all", "light", "stronger"], ["All intervals", "Light rain", "Stronger rain"]
    ):
        ax.set_title(title)
        grid(ax, "x")
        ax.axhspan(-0.48, 0.46, color="#f3f5f6")
        ax.axvline(0, color=INK, lw=0.9)
        for k, col, label, dy, marker in [
            ("IM", TEAL, "Retrained", 0.105, "o"),
            ("IF", RUST, "Fixed", -0.105, "s"),
        ]:
            for i, w in enumerate(WIDTHS):
                row = t.loc[g, "nrmse", k, "both", w]
                err = row.high - row.value
                ax.errorbar(
                    row.value,
                    2 - i + dy,
                    xerr=err if np.isfinite(err) else None,
                    color=col,
                    fmt=marker,
                    ms=4.5,
                    capsize=3,
                    elinewidth=1.3,
                    label=label if not i else None,
                )
        ax.set_yticks([2, 1, 0], ["0.6", "1.2", "2.4*"])
        ax.set_ylim(-0.48, 2.51)
        ax.locator_params(axis="x", nbins=4)
        ax.margins(x=0.12)
    axes[0].set_ylabel("Step (dB)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        loc="outside lower center",
        title="Reset minus carry change in NRMSE",
        fontsize=8,
    )
    save(fig, "interaction")


def event():
    ev = read(OUT / "event.csv").iloc[0]
    d = read(OUT / "predictions.csv")
    d = d[(d.sublink == ev.sublink) & (abs(d.time - ev.time) <= 1200)]
    if len(d) != 5:
        raise ValueError("Trace requires five valid windows")
    slots = np.load(OUT / "slots.npz")
    full = read(OUT / "windows.csv")
    raw = slots[str(int(ev.sublink))][((d.time - full.time.min()) // 600).to_numpy()].flatten()
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.25, 3.55), sharex=True, layout="constrained")
    for ax in (a, b):
        grid(ax)
        ax.axvspan(20, 30, color="#faefd7")
        for x in (10, 20, 30, 40):
            ax.axvline(x, color="#c7d0d3", lw=0.6, zorder=0)
    a.plot(np.arange(300) / 6, raw, color=SLATE, lw=0.9, label="Reported")
    a.step(
        np.arange(301) / 6,
        quantize(np.r_[raw, raw[-1]], 120),
        where="post",
        color=INK,
        lw=1.6,
        label="1.2 dB",
    )
    a.set_ylabel("RSL (dBm)")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, borderaxespad=0)
    b.bar(np.arange(5) * 10 + 5, d.y, width=9.6, color="#bfd0db", label="Gauges")
    for mode, col, label in [("C", TEAL, "Carry"), ("R", RUST, "Reset")]:
        u = d[predictions(mode, "M120")].mean(axis=1).to_numpy()
        b.step(np.arange(6) * 10, np.r_[u, u[-1]], where="post", color=col, label=label, lw=2)
    b.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, borderaxespad=0)
    b.set_ylabel("Rain (mm/h)")
    b.set_xlim(0, 50)
    b.set_xticks(
        np.arange(6) * 10,
        [
            datetime.fromtimestamp(int(d.time.min()) + 600 * i, timezone.utc).strftime("%H:%M")
            for i in range(6)
        ],
    )
    b.set_xlabel(
        datetime.fromtimestamp(ev.time, timezone.utc).strftime("%d %B %Y")
        + "   ·   UTC   ·   Direction "
        + str(int(ev.sublink))
    )
    save(fig, "trace")


def score_table(t):
    rows = []
    for b, label in zip("CR", ["Carry", "Reset"]):
        if rows:
            rows.append(r"\midrule")
        for w in (0, *WIDTHS):
            for k in ["F", "M"] if w else ["native"]:

                def value(metric, kind):
                    return t.loc[("all", metric, kind, b, w), "value"]

                step = ("%.1f" % (w / 100) if w else "Native") if k != "M" else ""
                fields = [label if not w else "", step, k if w else "N"]
                fields += [f"{value(m, k):.3f}" for m in ("rmse", "bias", "nrmse", "nbias")]
                fields += [
                    f"{value('nrmse', 'D' + k):+.3f}" if w else "---",
                    f"{value('nrmse', 'gain'):+.3f}" if k == "M" else "---",
                ]
                rows.append(" & ".join(fields) + r"\\")
    (OUT / "table.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    frame = verified()
    sensitivity(frame)
    interaction(frame)
    event()
    score_table(frame)
