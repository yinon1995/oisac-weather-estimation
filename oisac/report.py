"""Render native results from verified local files only. No model calls or fitting."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/gate01")
DATA = Path("data/processed/gate01")
COLORS = {"carry": "#096979", "reset": "#be5418"}
INK = "#1b3149"


def table(headings, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headings, ["---"] * len(headings), *rows]
    )


def save(fig, name):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b5c5cf")
        ax.grid(axis="y", color="#e1e7ea", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.savefig(ROOT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curves(scores):
    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 5.8), layout="constrained", sharex=True, sharey="row"
    )
    for col, (mode, color) in enumerate(COLORS.items()):
        for i, row in enumerate(scores[scores.policy == mode].itertuples()):
            history = pd.read_csv(ROOT / f"{mode}-{row.seed}/history.csv")
            for ax, key in zip(axes[:, col], ("train_weighted_mse", "rmse")):
                ax.plot(
                    history.epoch,
                    history[key],
                    color=color,
                    ls=["-", "--", ":"][i],
                    lw=1.6,
                    label=f"Seed {row.seed}",
                )
                ax.set_xlim(0, 61)
                ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
            axes[1, col].scatter(row.epoch, row.rmse, facecolor="white", edgecolor=color, zorder=5)
        axes[0, col].set_title(mode.capitalize(), loc="left", weight="bold", color=color)
        axes[0, col].legend(ncol=3, fontsize=8, frameon=False, loc="upper right")
        axes[1, col].set_xlabel("Epoch")
        for ax in axes[:, col]:
            for n in (30.5, 45.5):
                ax.axvline(n, color=INK, lw=0.7, alpha=0.45)
    axes[0, 0].set_ylabel("Training loss   (mm/h)²")
    axes[1, 0].set_ylabel("Validation RMSE   mm/h")
    save(fig, "learning.png")


def traces(predictions):
    # One direction per gauge pair. Peak centered on the gauges alone.
    frame = predictions[("carry", 11)]
    selection = frame.sort_values("sublink").drop_duplicates("gauges")
    fig, axes = plt.subplots(
        len(selection), 1, figsize=(10.5, 5.7), layout="constrained", squeeze=False
    )
    for ax, item in zip(axes[:, 0], selection.itertuples()):
        d = frame[frame.sublink == item.sublink]
        peak = int(d.time.loc[d.y.idxmax()])
        window = np.arange(peak - 6 * 3600, peak + 6 * 3600 + 1, 600)
        dt = pd.to_datetime(window, unit="s", utc=True)
        ax.plot(dt, d.set_index("time").y.reindex(window), color=INK, lw=2.1, label="Gauge mean")
        for mode, color in COLORS.items():
            q = predictions[mode, 11]
            u = q[q.sublink == item.sublink].set_index("time").prediction.reindex(window)
            ax.plot(
                dt,
                u,
                color=color,
                lw=1.6,
                ls="-" if mode == "carry" else "--",
                label=mode.capitalize(),
            )
        ax.set_title(
            f"Direction {item.sublink}   /   {item.gauges.replace(',', ' and ')}   /   "
            f"{pd.to_datetime(peak, unit='s'):%d %b %Y}",
            loc="left",
            weight="bold",
        )
        ax.set_ylabel("Rain rate   mm/h")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlim(dt[0], dt[-1])
        ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("Start of ten-minute interval, UTC")
    save(fig, "rainfall.png")


def diagnostics(predictions):
    records = []
    for (mode, seed), frame in predictions.items():
        for link, g in [("all", frame), *frame.groupby("sublink")]:
            d = g.dropna(subset=["y"])
            e = d.prediction - d.y
            dry = d.y == 0
            records.append(
                dict(
                    policy=mode,
                    seed=seed,
                    sublink=link,
                    mean=d.y.mean(),
                    peak=d.y.max(),
                    zero_rmse=np.sqrt(np.mean(d.y**2)),
                    wet_bias=e[~dry].mean(),
                    dry_bias=e[dry].mean(),
                    dry_part=e[dry].sum() / len(d),
                    wet_part=e[~dry].sum() / len(d),
                    wet_sse_share=(e[~dry] ** 2).sum() / (e**2).sum(),
                    peak_estimate=d.prediction.loc[d.y.idxmax()],
                    peak_rows=d.y.eq(d.y.max()).sum(),
                    peak_times=d.time[d.y.eq(d.y.max())].nunique(),
                    peak_sse_share=(e[d.y.eq(d.y.max())] ** 2).sum() / (e**2).sum(),
                    negative=(d.prediction < 0).mean(),
                    rmse=np.sqrt((e**2).mean()),
                )
            )
    result = pd.DataFrame(records)
    result.to_csv(ROOT / "diagnostics.csv", index=False)
    return result[result.sublink == "all"]


def report():
    scores = pd.read_csv(ROOT / "scores.csv")
    if len(scores) != 6 or not scores.prediction_delta.eq(0).all():
        raise ValueError("Six verified fits required")
    predictions = {
        (r.policy, r.seed): pd.read_csv(ROOT / f"{r.policy}-{r.seed}/validation.csv")
        for r in scores.itertuples()
    }
    reference = predictions["carry", 11]
    peak = reference[reference.y == reference.y.max()].sort_values("sublink")
    if (
        peak.time.nunique() != 1
        or peak.sublink.tolist() != [527, 529, 569]
        or not peak.tmin.eq(peak.tmax).all()
    ):
        raise ValueError("Recheck the shared gauge peak before drawing conclusions")
    spans = (peak.pmax - peak.pmin).to_numpy()
    curves(scores)
    traces(predictions)
    diag = diagnostics(predictions)
    coverage = pd.read_csv(DATA / "coverage.csv")
    train = coverage[coverage.split == "train"]
    counts = pd.read_csv(DATA / "classes.csv").set_index(["split", "kind"])
    grid = json.loads((DATA / "grid.json").read_text())
    network = pd.read_csv(ROOT / "network.csv")
    state = pd.read_csv(ROOT / "controlled.csv")
    starts = pd.concat(
        [pd.read_csv(ROOT / f"{r.policy}-{r.seed}/boundaries.csv") for r in scores.itertuples()]
    )
    alignment = pd.read_csv(ROOT / "alignment.csv")
    summary = scores.groupby("policy").mean(numeric_only=True)
    parts = diag.groupby("policy").mean(numeric_only=True)
    settings = json.loads((ROOT / "carry-11/fit.json").read_text())
    history = pd.concat(
        [pd.read_csv(ROOT / f"carry-{seed}/history.csv") for seed in scores.seed.unique()]
    )
    change = history.assign(bias2=history.bias**2, mse=history.rmse**2).groupby("epoch").mean()
    before, after = change.loc[30], change.loc[35]
    by_fit = table(
        ["Mode", "Seed", "Epoch", "RMSE", "Bias", "NRMSE", "NBIAS", "Dry RMSE", "Wet RMSE"],
        [
            [
                r.policy.title(),
                r.seed,
                r.epoch,
                f"{r.rmse:.4f}",
                f"{r.bias:+.4f}",
                f"{r.nrmse:.3f}",
                f"{r.nbias:+.3f}",
                f"{r.dry_rmse:.3f}",
                f"{r.wet_rmse:.3f}",
            ]
            for r in scores.itertuples()
        ],
    )
    decomposition = table(
        ["Mode", "Dry bias", "Wet bias", "Dry term", "Wet term", "Wet share of SSE", "Negative"],
        [
            [
                m.title(),
                f"{r.dry_bias:+.3f}",
                f"{r.wet_bias:+.3f}",
                f"{r.dry_part:+.3f}",
                f"{r.wet_part:+.3f}",
                f"{r.wet_sse_share:.1%}",
                f"{r.negative:.1%}",
            ]
            for m, r in parts.iterrows()
        ],
    )
    support = table(
        ["Partition", "Eligible", "Dry", "Wet", "Blocks", "Wet blocks", "Light / stronger blocks"],
        [
            [
                s.title(),
                *[counts.loc[(s, k), "pairs"] for k in ("all", "dry", "wet")],
                counts.loc[(s, "all"), "blocks"],
                counts.loc[(s, "wet"), "blocks"],
                f"{counts.loc[(s, 'light'), 'blocks']} / {counts.loc[(s, 'stronger'), 'blocks']}",
            ]
            for s in ("train", "validation", "test")
        ],
    )
    paths = table(
        [
            "Path",
            "Direction",
            "Gauges",
            "Distances (km)",
            "Train pairs",
            "4 h history",
            "Grid error (dB)",
        ],
        [
            [
                r.path,
                r.sublink,
                r.gauges.replace(",", ", "),
                r.km.replace(",", ", "),
                r.valid,
                f"{r.prior24 / r.valid:.1%}",
                f"{grid[str(r.sublink)]['rsl']['hypothesis_max_db']:.3f}",
            ]
            for r in train.itertuples()
        ],
    )
    n = int(scores.n.iloc[0])
    mean = diag["mean"].iloc[0]
    zero = diag.zero_rmse.iloc[0]
    c, r = summary.loc["carry"], summary.loc["reset"]
    text = f"""---
title: "Gate 01 · Native rainfall estimation"
subtitle: "OpenMRG 2015 · Gothenburg · Validation only"
format:
  html:
    embed-resources: true
    toc: true
    toc-depth: 2
    theme: cosmo
    page-layout: article
    link-external-icon: false
execute:
  enabled: false
---

## Native reference

On {n:,} eligible validation pairs, the mean of three separately scored fits was
**{c.rmse:.3f} mm/h for carry** and **{r.rmse:.3f} mm/h for reset**.
Always predicting zero would give {zero:.3f} mm/h on those same pairs.
Both learned models were selected on validation. These scores describe the development
sample. They cannot establish generalization or mitigation of quantization loss.

**KPI 03.1 · Native validation.** The target is the ten-minute mean rate across assigned
gauges. RMSE and signed estimate-minus-gauge bias are in mm/h. NRMSE and NBIAS
divide by the same pooled gauge mean of {mean:.5f} mm/h. They are ratios.
Every valid link and time pair receives equal weight. Dry rows contribute to the pooled
errors and have no separate normalized score.

{by_fit}

### Why the normalized scores are large

Only {counts.loc[("validation", "wet"), "pairs"] / n:.1%} of eligible pairs are wet.
An RMSE of 0.6 mm/h therefore corresponds to a ratio of {0.6 / mean:.2f}.
The denominator alone cannot explain the signed bias. The following decomposition
uses each group's mean residual multiplied by its fraction of pairs.
The two terms add to pooled bias. SSE is the sum of squared errors.

{decomposition}

Dry overestimation and wet underestimation can coexist. Rain-weighted fitting gives a
dry residual only 5% of the weight of an equal residual at a high rain rate.
That asymmetry is a plausible contributor, not a causal finding.
The largest gauge mean was {diag.peak.max():.1f} mm/h. The six prediction ranges span
{scores.low.min():.2f} to {scores.high.max():.2f} mm/h. A linear head permits negative rates.
Clipping them would change the comparison. The smallest within-fit standard deviation
was {scores["std"].min():.3f} mm/h, ruling out constant outputs.

### Training and validation

![The upper panels track weighted loss during training. The lower panels show unweighted validation error after each epoch. Circles mark the earliest minima and vertical lines mark learning-rate changes.](learning.png)

The two rows have different units. Falling training loss need not imply better validation
RMSE. Across carry starts, mean validation RMSE changed from {before.rmse:.3f} to
{after.rmse:.3f} mm/h between epoch 30, immediately before the first learning-rate reduction, and epoch 35. Signed bias shifted from {before.bias:+.3f} to {after.bias:+.3f} mm/h.
The reduction in mean squared bias accounts for
{(before.bias2 - after.bias2):+.3f} of the
{(before.mse - after.mse):+.3f} (mm/h)² drop in mean validation MSE.
The schedule was fixed before fitting. This time association alone cannot isolate its effect.
The selected epochs range from {scores.epoch.min()} to {scores.epoch.max()}.
Two carry fits selected the final epoch. The curves do not establish convergence. The observed RMSE ranges across starts are
{scores[scores.policy == "carry"].rmse.min():.4f}–{scores[scores.policy == "carry"].rmse.max():.4f}
for carry and {scores[scores.policy == "reset"].rmse.min():.4f}–{scores[scores.policy == "reset"].rmse.max():.4f}
mm/h for reset.

### Rainfall over time

![Validation observations and unclipped estimates for the first paired start. Each panel spans twelve hours around the largest gauge rate for one gauge pair. The vertical scales differ.](rainfall.png)

The lowest direction ID per gauge pair and seed 11 fix the display independently
of prediction quality. Peak-centered examples emphasize failure at high rates.
They are not a random sample of weather. Gaps are left unfilled.

**One peak has a large influence.** The {diag.peak.max():.1f} mm/h gauge maximum
appears in {int(diag.peak_rows.iloc[0])} rows at one time because paths 527, 529
and 569 share the same gauges. Those rows account for
{parts.loc["carry", "peak_sse_share"]:.1%} of carry squared error and
{parts.loc["reset", "peak_sse_share"]:.1%} of reset squared error, averaging shares
across starts. The received power spans were {spans[0]:.1f}, {spans[1]:.1f} and {spans[2]:.1f} dB respectively,
each under constant transmit power. These spans describe variation within the
interval. They cannot establish how much rain fell along each path.
The three rows remain in the pooled score, but they represent one weather episode.

## Measurements and partitions

**KPI 01.1 · Alignment.** Each ten-minute UTC window includes the 60 radio slots
from its start through second 590 and the ten gauge increments ending at minutes 1 to 10.
Mean accumulated depth times six gives mm/h. Independent HDF5 and decimal CSV
reconstruction matched all {alignment.pairs.sum():,} scored training and validation pairs.
The largest depth discrepancy was {alignment.max_mm.max():.2e} mm. Missing radio samples
break state. A missing label suppresses loss and scoring while preserving radio history.

{paths}

Distances use WGS84 UTM zone 33N as a local metric approximation to SWEREF 99 TM.
At least two gauges must be within 3 km of the segment. Training coverage, mean distance
and direction ID determine rank. Reciprocal distances tie at ten decimal places in km.
Three paths share Jarn and Askim. These are dependent observations.
Each pair includes one 0.1 mm weighing gauge and one 0.2 mm tipping bucket.
With equal weights, their smallest nonzero increments contribute 0.3 and 0.6 mm/h
respectively. A gauge mean approximates path rainfall and can miss a localized shower.

::: {{.callout-warning}}
**Grid limitation.** All four directions show both 0.3 and 0.4 dB gaps between
adjacent observed levels. The last column is the largest training distance from the
nominal 0.3 dB lattice after fitting its phase. The deviations exceed float encoding
error. A 1 dB transmit grid is compatible with the observations, but three transmitters
are constant. Native values were preserved. The added grids nest in each other. Hardware thresholds remain unknown.
:::

**KPI 01.2 · Isolation.** A shared calendar separates storms after six complete
dry hours. The chosen boundaries are 26 July at 17:50 and 13 August at 09:30 UTC.
Time supports are disjoint, including the gauge closing minute. The three pairwise intersections each contain zero shared storms,
radio slots and gauge increments. Counts below use coverage and gauge labels only. Gate 01 exported no test features
for inference. Test predictions and scores belong to Gate 02.

{support}

The daily outage screen uses at least 2 mm of approved national-gauge depth and
at least five other wet City stations. It flagged Barl on 2 June and Drakeg on
29 July. The latter removes 144 labels from direction 651. Local dryness can
mimic a gauge outage. Rain classes use a proposed boundary of 2.4 mm/h with
equality on the light side. Stronger rain has only six held-out wet blocks,
below the proposed ten-block minimum for interval inference.

## Estimator and reproducibility

**KPI 02.1 · Fidelity.** The pinned [PyNNcml release](https://pypi.org/project/pynncml/0.3.7/)
provides normalization, two 64-unit GRUs, a 16-unit static ReLU branch and the linear
rain head. Min/max received and then min/max transmitted powers replace the helper's
max-first order. Frequency, length and vertical polarization replace five descriptors
because antenna heights are unavailable. Native training scales are fixed.
The resulting network has 38,545 trainable parameters. Each start uses Xavier
initialization separately for every gate matrix, with zero biases.
The optional temporal normalizer would carry extra state and is disabled.
The one-step architecture follows Fig. 1 and Section V of Habi and Messer (2021).
Their Eq. 4 weights new content, while the library gate weights old content.
Complementing the gate translates the mixture. Eq. 5 applies reset before
recurrent mixing. Both local policies use the library's reset after mixing.
The paper specifies uniform bounds of ±1/√(input width) and at least 32
samples per sequence. Here short records restart from zero and remain eligible.

For a gauge rate *y* in mm/h, each squared error is weighted by
1 − 0.95 exp(−5*y*) and averaged over valid pairs. Eq. 18 sums over time before dividing by batch
size. Both use the same rain weight, with different scaling. The output is a rate in mm/h.

A three-step float64 reconstruction of both layers and the head matched the
bundled pretrained network on synthetic inputs and a fresh adapted network on
real inputs. Largest hidden and output errors were {network.state_max.max():.2e} and
{network.abs_error.max():.2e} respectively. The synthetic run checks the five-field
network only. No missing height or unverified pretrained split is assumed.

**KPI 02.2 · Memory.** Every reset input becomes a separate length-one sequence in
training and evaluation. With the same present input, the constructed two-layer
case produced {state.loc[(state.case == "carry") & (state.step == 1), "observed"].iloc[0]:.7f} mm/h
after a nonzero history and zero after the blank history. Reset produced zero for both.
The largest scalar error was {state.abs_error.max():.2e}. Detachment preserves the value
across 24-step gradient boundaries. Radio gaps, direction changes and splits clear it.
Across all six fits, {len(starts)} validation record starts agreed with a fresh
zero-state calculation to within {starts.abs_error.max():.2e} mm/h.

**KPI 03.2 · Replay.** Both seed-11 repeats reproduced initial and selected weights,
all 60 epochs, validation predictions and settings byte for byte. Re-scoring from
the saved rows with independent sums differed by at most {scores.metric_delta.max():.2e}.
All six reloaded checkpoints reproduced their prediction vectors exactly.
The spread across starts describes fit variability. It does not quantify storm uncertainty.

### External comparisons

| Source | Protocol | Reported result |
|---|---|---|
| [Habi thesis, 2019](https://www.academia.edu/85764470/Rain_Detection_and_Estimation_Using_Recurrent_Neural_Network_and_Commercial_Microwave_Links), Table 3.5 | Swedish validation, 15-minute extrema, redistributed and smoothed labels, 80/20 split, 600 epochs | Weighted-fit one-step RMSE 0.432 mm/h, two-step 0.430 mm/h |
| [Habi and Messer, 2021](https://doi.org/10.1109/TGRS.2020.3010305), Table III | Sweden 2017, 40 full-duplex links, nearby gauges, 15-minute extrema, 80/20 validation, 600 epochs | Weighted one-step RMSE in mm/h, all 0.432, wet 1.02, dry 0.038 |
| Jacoby, Ostrometzky, Zussman and Messer, *Rainfall Retrieval from Wireless Links via Hybrid Learning with Dynamic Gating Approach*, ICASSP 2026 manuscript, Table 1 | OpenMRG, one-minute inputs, nearby gauges, 70/15/15, real-data GRU test | NRMSE 0.96, NBIAS −0.50 |
| This adaptation | OpenMRG 2015, ten-minute extrema, unsmoothed labels, chronological blocks, native validation | Carry NRMSE {c.nrmse:.3f}, NBIAS {c.nbias:+.3f}. Reset NRMSE {r.nrmse:.3f}, NBIAS {r.nbias:+.3f} |

The rain prevalence, gauge geometry, interval, loss, split and normalization affect
these figures. Published numbers provide context only. Figures 3–4 of the paper use wet intensity
classes. Equation 27 takes gauge minus estimate. On identical pairs its NBIAS is
the negative of the project NBIAS. RMSE and NRMSE keep the same sign and magnitude.
The paper's Table VII quantization robustness error of 0.07 summarizes changes
to both powers across severities. The Gate 02 comparison isolates RSL and
measures the interaction with recurrent history. The revised proposal was
approved on 17 December 2026.

### Scope and provenance

One chronological lane per direction, {settings["updates_per_epoch"]} updates per epoch,
24-step truncation, Adam at 0.001, 0.0001 and 0.00001 for 30, 15 and 15 epochs.
Shorter runs are grouped by length within the same update. This gives the valid
positions the same loss weights as masking padded tails and avoids extra state steps.
Starts 11, 29 and 47 share their initialization across modes. CPU float32 fitting,
float64 scoring. The comparison plan fixes paired keys, scales, starts, loss, budget,
validation rule and storm blocks. The Gate 02 protocol records the additional grids.

Data adapted from J. C. M. Andersson, J. Olsson, C. Z. van de Beek, J. Hansryd, H. Andersson and J. Persson,
[OpenMRG v1.1](https://doi.org/10.5281/zenodo.7107689),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Changes include alignment, gauge averaging, masking, selection and derived plots.
Data-derived material is shared under the same license.
"""
    (ROOT / "gate-01.qmd").write_text(text)


if __name__ == "__main__":
    report()
