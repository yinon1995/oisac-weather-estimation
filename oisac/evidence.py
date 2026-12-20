"""Build an offline engineering supplement with full precision companion tables."""

import json
from html import escape

import numpy as np
import pandas as pd

from .figures import verified
from .heldout import OUT, WIDTHS, predictions, read


def table(d):
    return (
        '<div class="scroll">'
        + d.to_html(index=False, border=0, na_rep="—", float_format=lambda v: f"{v:.5f}")
        + "</div>"
    )


def file(name):
    return read(OUT / f"{name}.csv")


def trace_data():
    # Pair by the exact keys, never a nearest prediction time.
    d = file("predictions").set_index(["sublink", "time"])
    rows = []
    for pair in file("matches").itertuples():
        for k in ("wet", "dry"):
            r = d.loc[pair.sublink, getattr(pair, k)]
            w = pair.width
            row = dict(
                width=w,
                link=pair.sublink,
                pair=pair.Index,
                kind=k,
                time=r.name[1],
                TSL=r.tmin,
                low=r.pmin,
                high=r.pmax,
                code=r[f"q{w}min"],
                g1=r.g1,
                g2=r.g2,
                y=r.y,
            )
            for mode in "CR":
                for cell in ["N", f"F{w}", f"M{w}"]:
                    row[mode + cell] = r[predictions(mode, cell)].mean()
            rows.append(row)
    z = pd.DataFrame(rows)
    for w in WIDTHS:
        a = z[z.width == w]
        for col in ("link", "TSL", "code"):
            np.testing.assert_array_equal(a[a.kind == "wet"][col], a[a.kind == "dry"][col])
        if a.duplicated(["link", "time"]).any():
            raise ValueError("Reused matched control")
    z.to_csv(OUT / "paired.csv", index=False)
    return z


def details(title, body):
    return f"<details><summary>{escape(title)}</summary>{body}</details>"


def report():
    t = verified().reset_index()
    checks = json.loads((OUT / "verification.json").read_text())
    paired = trace_data()
    counts = file("counts")
    fits = file("fits")
    reg = file("regimes")
    t["reversal"] = (t[["seed11", "seed29", "seed47"]].min(axis=1) < 0) & (
        t[["seed11", "seed29", "seed47"]].max(axis=1) > 0
    )
    t["step"] = t.width / 100
    t = t.drop(columns=["width"])
    focus = t.query(
        "group=='all' and metric=='nrmse' and (effect in ['IM','IF','gain'] or (mode=='C' and effect in ['DF','DM','DS']))"
    )
    fcols = [
        "effect",
        "mode",
        "step",
        "value",
        "low",
        "high",
        "direction",
        "seed11",
        "seed29",
        "seed47",
        "reversal",
        "loo_min",
        "loo_max",
    ]
    intro = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>OISAC | Paired storm evidence</title>
<style>
body{{font:16px/1.52 system-ui;color:#142f46;max-width:1120px;margin:4% auto;padding:0 2%}}
h1,h2{{font-family:Georgia,serif;line-height:1.15}}h2{{margin-top:2em;border-bottom:1px solid #96bcb9;padding-bottom:.4em}}
a,summary,strong{{color:#126864}}p{{max-width:84ch}}summary{{cursor:pointer;font-weight:600;padding:.5em 0}}
table{{border-collapse:collapse;font:13px/1.5 ui-monospace,monospace;white-space:nowrap;min-width:70%}}
th,td{{padding:4px 9px;text-align:right}}th{{background:#17394c;color:white;position:sticky;top:0}}
tr:nth-child(even){{background:#eff5f6}}.scroll{{overflow:auto;max-height:32em;margin:.6em 0}}
</style><body><strong>OISAC &nbsp; / &nbsp; GATE 02 &nbsp; / &nbsp; TECHNICAL SUPPLEMENT</strong>
<h1>Paired storm evidence</h1>
<p>The primary carry bands include zero at both widths with and without retraining. Matched history effects also span zero. This supplement retains negative effects, sparse
subsets and sensitivity to individual weather blocks. Tables scroll horizontally. Expand any
group for all its comparisons. Linked files retain precision. Times are UTC seconds since 1970.</p>
<h2>1 &nbsp; Measurements and pairing</h2>
<p>Four directions share one chronological test period. The 25 blocks include dry margins.
Support counts blocks with positive reference rain for pooled or wet metrics and contributing
blocks for dry metrics. The light boundary is inclusive at 2.4 mm/h. Groups overlap except
within the disjoint intensity partition or the four regimes.</p>
{table(counts)}
<p>Sealed fits use the first minimum of validation RMSE in mm/h, with starts 11, 29 and 47.
Every selected power series preserves the same targets, clock and transmit power. All streams
restart at the split and across radio gaps. Reset also clears both layers for each input.</p>
{details("Checkpoint selections and byte-identical repeat checks", table(fits.drop(columns=["folder", "checkpoint"])))}
{details("Grid audit on training codes and maximum displacement over all splits", table(file("grid")))}
<h2>2 &nbsp; Primary comparisons and sensitivity</h2>
<p>Steps in this report use dB. CSV width and edge fields use hundredths.
C and R mean carry and reset. F keeps native weights, M retrains, S shifts the fixed grid.
DF, DM and DS subtract native. Gain is F minus M, shift is M minus F and phase is S minus F.
IM, IF and IS subtract carry change from reset change. Positive interaction means less loss
with carry when degradation exists. For bias, a positive change simply raises the signed error.</p>
<p>Each value averages three separate scores. Bounds use 10,000 common draws of 25 blocks and the
9,500th maximum absolute deviation when sorted ascending. The primary onset
family joins the four carry changes at 0.6 and 1.2 dB. Matched interaction forms its own family.
Other families are exploratory within group, metric, policy and effect, with stress separate.
Supported and contradicted refer to a positive contrast. Blank bounds mean insufficient or
degenerate support. The omission range drops one block at a time. Symmetric bands on absolute scores can extend below the physical floor of zero. Only changes enter the onset decision. Reversal flags opposite
signs among starts, independently of the storm bands.</p>
{table(focus[fcols])}
<h2>3 &nbsp; All scores and contrasts</h2>
<p>RMSE and estimate-minus-gauge bias use mm/h. Normalized scores divide by the subset mean.
Light minus stronger uses each class's own denominator. Dry subsets have no ratios.
The native score uses step zero as an index only. Signed estimates remain unclipped.</p>"""
    body = [intro]
    for name, group in t.groupby("group", sort=True):
        body.append(details(name, table(group[["metric", *fcols, "blocks", "family"]])))
    blocks = file("blocks")
    sparse = blocks.query(
        "metric=='nrmse' and effect in ['IM','IF'] and (group=='stronger' or group.str.startswith('within'))",
        engine="python",
    )
    body.append(
        details(
            "Individual storms and omissions for sparse interactions",
            table(sparse.dropna(subset=["single"])),
        )
    )
    body.append("""<p>All single-block effects and leave-one-out results, including undefined cases, appear in
<a href="blocks.csv">blocks.csv</a>. For the class contrast, the individual effect requires both classes in the same block.</p>
<h2>4 &nbsp; Identical instantaneous coarse inputs</h2>
<p>Wet windows have varying reported power under constant TSL and only one coarse code.
Controls match direction, TSL and code without replacement. All wet cases remain in the
score even without a control. Only these illustrative traces average predictions.
The positive fraction counts any estimate above zero. Mean positive part includes zeros
for nonpositive predictions. Neither defines a calibrated rain detector.</p>""")
    body.append(details("Wet and dry matches with gauge rates and mean predictions", table(paired)))
    body.append(details("Dry signs and positive part by fit", table(file("dry"))))
    body.append("""<h2>5 &nbsp; Storm phase and failure mechanisms</h2>
<p>Onset follows an adjacent zero. Interior follows rain. Recession means dry with rain in the
preceding hour. Steady dry needs a full dry hour. Missing context remains unclassified.
Contribution is the matched MSE interaction times its fraction of classified pairs in
(mm/h)². The contributions add on the squared-error scale only.</p>""")
    body.append(table(reg))
    body.append("""<p>At 1.2 dB the positive recession contribution partly offsets losses in storm
interiors. A positive recession interaction could reflect different persistence in the two fits.
Storm interiors have too little support for a directional claim. Across the four regimes
the counts exclude 269 windows without the required recent context from this partition alone.</p>""")
    body.append("""<p>For near-horizontal paths the ITU-R P.838-3 coefficients give the uniform rate
R corresponding to kL R<sup>α</sup> = q. The dry baseline is median TSL minus RSL loss
over constant-TSL training windows after six dry hours. Sigma is RMS within-window
fluctuation in dB. The equivalent rates in mm/h provide physical context only.</p>""")
    body.append(table(file("scales")))
    body.append("""<p>Direction 529 has the lowest 1.2 dB equivalent rate. Its longer path gives a
larger integrated fade at a fixed uniform rate than on 569 at similar frequency.
The higher frequency on 651 partly compensates for its shorter path. Frequency,
polarization, geography and length vary together, so this comparison cannot isolate
one cause. Every dry RMS is below 0.6 dB, but a small drift can cross a nearby edge.</p>""")
    z = file("traces")
    z["UTC"] = pd.to_datetime(z.time, unit="s", utc=True).dt.strftime("%m-%d %H:%M")
    fields = [
        "sublink",
        "cell",
        "mode",
        "seed",
        "failure",
        "UTC",
        "storm",
        "g1",
        "g2",
        "y",
        "estimate",
        "tmin",
        "tmax",
        "pmin",
        "pmax",
        "peak_excess_proxy",
        "rain_proxy",
        "ratio",
        "sigma",
    ]
    body.append("""<p>Error ranks absolute misses and increase ranks positive growth in absolute error from native.
Miss marks nonpositive output at onset, delay marks a positive first dry estimate, and false
marks other positive dry estimates. Counts can overlap. A zero count has no ranked trace.
Traces show the earliest worst case with two adjacent windows either side. Blank fields flag
gaps or split limits. A large difference between gauge 1 and 2 weakens a path interpretation.
Peak excess in dB uses maximum TSL minus minimum RSL less the baseline, an upper envelope
if the extrema occur apart. The rain proxy uses the gauge as uniform path rain and ratio
divides it by the added width. Excess can include antenna wetting and baseline drift.
Persistent predictions after recovery may reflect recurrent state or gauge timing.
None of these diagnostics identifies a unique cause.</p>""")
    body.append("""<p>For example, at 1.2 dB on 651 the largest absolute carry error for start 11
occurred with gauges at 6.6 and 2.4 mm/h. The estimated 14.0 mm/h and 20.1 dB peak
excess are consistent with stronger local fading than the gauge mean suggests.
On 569 both gauges agreed at 22.8 mm/h yet both modes underestimated strongly.
A large excursion in one ten-minute window gives little information about its duration.</p>""")
    body.append(details("Error, bias and exposure by direction", table(file("links"))))
    body.append(details("Failure counts and peak severity by fit", table(file("failures"))))
    for label, part in z.groupby("failure"):
        body.append(
            details(
                f"{label} · worst cases by direction and fit",
                table(part.loc[part.offset == 0, fields]),
            )
        )
    body.append(f"""<p>All neighboring measurements and flags are in <a href="traces.csv">traces.csv</a>.
Match direction, condition, seed, failure and center. Offset zero marks the selected case.</p>
<h2>6 &nbsp; Independent verification</h2>
<p>{checks["pairs"]:,} eligible observations × {checks["streams"]} streams, each evaluated twice.
Maximum absolute errors were {checks["target_max"]:.3g} mm/h for raw targets,
{checks["forward_max"]:.3g} mm/h for {checks["forward_checks"]:,} short double-precision GRU checks,
{checks["score_max"]:.3g} across {checks["contrast_rows"]:,} rows of independently summed scores and contrasts,
and {checks["band_max"]:.3g} for the pooled primary bands reconstructed by direct block indexing.
These are automated checks. Independent author review remains pending.</p>
<p>Machine-readable records include provenance and SHA-256 digests. The full predictions
file contains the pairing keys and every estimate.</p>""")
    files = [*checks["sha256"], "paired.csv", "inputs.json", "verification.json"]
    body.append(" · ".join(f'<a href="{f}">{f}</a>' for f in files))
    body.append("""<p>Adapted from J. C. M. Andersson, J. Olsson, C. Z. van de Beek, J. Hansryd,
H. Andersson and J. Persson, <a href="https://doi.org/10.5281/zenodo.7107689">OpenMRG v1.1</a>.
Alignment, gauge averaging, masking, binning, predictions and derived results under
<a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.
Physical coefficients from <a href="https://www.itu.int/rec/R-REC-P.838-3-200503-I/en">ITU-R P.838-3</a>
(2005), Tables 1–4.</p></body></html>""")
    (OUT / "engineering.html").write_text("\n".join(body))


if __name__ == "__main__":
    report()
