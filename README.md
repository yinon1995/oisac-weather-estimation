# Does temporal recurrence justify its complexity?

**[Research paper (PDF)](research/report.pdf)** · [LaTeX](research/report.tex) · [Mathematical model](docs/mathematical-model/mathematical-model.tex) · [Frozen protocol](docs/results/protocol.md)

**Yinon Coscas · Tel Aviv University · Integrated Communication and Sensing**

Can past microwave signal levels help estimate rainfall when a receiver reports coarser power levels? A two-hour radio cue improved rain-class prediction at an added 1.2 dB step by **0.01067 bits per window** (joint 95% interval 0.00203–0.01931). The recurrent model did not consistently turn that information into more accurate rain rates. Neither primary step established a degradation threshold under the original normalized-error test.

## Transfer without local calibration

Carry retains state between ten-minute inputs. Reset was trained to clear state at each input. Range is an intercept and a slope fitted to the sum of the transmit and receive power ranges. All three used Swedish training observations. Lower root mean square error (RMSE, mm/h) is better.

| Population | Paired observations | Always zero | Carry GRU | Reset GRU | Range | Range skill vs zero (95%) |
|---|---:|---:|---:|---:|---:|---:|
| Sweden, familiar paths | 10,648 | 0.994 | 0.618 | **0.484** | 0.714 | +0.48 [0.17, 0.59] |
| Sweden, unseen paths | 288,832 | 0.954 | 2.256 | 2.509 | **0.789** | +0.32 [−0.50, 0.42] |
| Sweden, disjoint gauges¹ | 57,997 | 1.068 | 1.920 | 2.040 | **0.844** | +0.38 [−0.53, 0.47] |
| Switzerland | 24,990 | 1.054 | 7.200 | 6.558 | **0.827** | +0.38 [0.21, 0.48] |
| Italy | 126,377 | 0.839 | 4.694 | 6.394 | **0.798** | +0.10 [−0.71, 0.32] |

¹ A subset of the 109 unseen Swedish paths. Each comparison uses identical targets within a row. Italy uses half-hour rates, other cohorts ten-minute rates. The Swiss channels share one path. Skill is 1 − MSE/MSE of always-zero, with weather-block intervals ([evidence](research/evidence/baselines.csv)).

Both neural models are worse than always predicting zero in every unfamiliar population, Reset as much as Carry, so that failure is not specific to recurrence. Range transfers better, but 92–98% of its advantage over the networks comes from dry windows. As an estimator it is modest: its skill over zero is resolved only on familiar Swedish links and in Switzerland, a quarter-hour gauge shift makes it negative in Italy, and it recovers only 22–31% of the strongest wet rates on unfamiliar links. On familiar links Range minus Carry is unresolved (+0.096 [−0.124, 0.316] mm/h). The evidence therefore challenges the deployment value of the 38,545-parameter Carry model here without establishing Range as an effective rainfall estimator.

The [primary experiment](docs/results/protocol.md) was frozen at [8319143](https://github.com/yinon1995/oisac-weather-estimation/commit/8319143d17b1aee21e813a938be308ffbacb1e6a). The later history, information, regression and transfer investigations are exploratory. Range was included before external scoring and highlighted after comparing the candidates. See the [paired intervals](research/evidence/transfer_paired.csv) and [all scores](research/evidence/transfer_scores.csv).

## Reproduction

Use Linux x86-64, Python 3.12, uv, curl, and TeX Live with latexmk, LuaLaTeX and Latin Modern. Run from the repository root. CPU inference and training are sufficient. The GPU smoke test skips if CUDA is unavailable.

```sh
uv sync --locked --python 3.12
source .venv/bin/activate
uv pip check
export PYTHONPATH=.:research OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

### Rebuild the paper from aggregate evidence

No measurements or checkpoints are required. The linked PDF and vector figures are already built. These commands regenerate the numerical inserts, plots and paper. The last command builds the supporting derivations.

```sh
python research/tables.py
python research/figures.py
(cd research && latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode report.tex)
latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode -outdir=build docs/mathematical-model/mathematical-model.tex
```

### Reproduce the original experiment from measurements

Use a fresh checkout with several GiB free for measurements in addition to the Python environment. Existing training directories are protected against replacement. The following steps include training and can take substantial CPU time. Keep the original splits, seeds and validation selection fixed.

```sh
set -eu
mkdir -p data/raw/dubendorf
curl -fLsS --retry 3 'https://zenodo.org/records/7107689/files/OpenMRG.zip?download=1' -o data/raw/OpenMRG.zip
echo '4e074968619f633b3fc5e5206c929e1ea38fbe02300765d781b1441ff961497a  data/raw/OpenMRG.zip' | sha256sum -c -
python -m oisac.data
for mode in carry reset; do
  for seed in 11 29 47; do
    python -m oisac.train "$mode" "$seed"
  done
  python -m oisac.train "$mode" 11 --repeat
done
python -m oisac.checks
python -m oisac.resolution
python -m oisac.matched --workers 2
python -m oisac.heldout
python -m oisac.contrasts
python -m oisac.physical
python -m oisac.verify
```

### Reproduce the exploratory analyses and verify the paper

With the original processed inputs, fitted checkpoints and verified results available, run the following without retraining. Transfer checks the Swiss archive digest and fetches the required OpenRainER files from Zenodo, checking the published file digests. September gauge files close the last August interval.

```sh
mkdir -p data/raw/dubendorf
curl -fLsS --retry 3 'https://zenodo.org/records/4923125/files/Common_dataset.zip?download=1' -o data/raw/dubendorf/Common_dataset.zip
python research/history_test.py
python research/information.py
python research/transfer.py
python research/compare.py
python research/baselines.py
python research/check.py
python research/summarize.py
python research/tables.py
git diff --exit-code -- research/evidence research/values.tex
```

Repeat the paper build above. The last check detects changes from the recorded numerical evidence. Review any differences before interpreting a new run. Numerical libraries and CPU builds can affect fitting. PDF creation metadata can change on rebuild.

## Repository map

- [oisac/](oisac/) contains the measurement preparation, estimation, state controls, paired comparisons and independent checks. The implementation adapts [Habi and Messer (2021)](https://doi.org/10.1109/TGRS.2020.3010305) using the locked [PyNNcml 0.3.7](https://pypi.org/project/pynncml/0.3.7/) wheel.
- [research/](research/) contains the extension, the paper, [five vector figures](research/plates/) and [aggregate evidence](research/evidence/). CSV widths are hundredths of a dB. C/R denote Carry/Reset, F/M fixed/matched weights. Blank intervals indicate insufficient support or undefined quantities. The CSV label `spread` denotes Range. The `_local` cohorts use prior calibration periods.
- [docs/](docs/) contains the original comparison protocol and mathematical derivations. [tests/](tests/) covers input integrity, recurrent state, metrics and replay. Measurements and trained weights stay outside version control.

## Data, software and attribution

- [OpenMRG v1.1](https://doi.org/10.5281/zenodo.7107689), J. C. M. Andersson, J. Olsson, C. Z. van de Beek, J. Hansryd, H. Andersson and J. Persson, 2022. [Data paper](https://doi.org/10.5194/essd-14-5411-2022). [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [CoMMon](https://doi.org/10.5281/zenodo.4923125), A. Špačková, J. Jaffrain, Z. Wang, M. Schleiss, M. Fencl, V. Bareš, A. Berne and J. Rieckermann, 2021. [Data paper](https://doi.org/10.5194/essd-13-4219-2021). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [OpenRainER v1.0.0](https://doi.org/10.5281/zenodo.10610886), E. Covi and G. Roversi, 2024. [Data paper](https://doi.org/10.5194/essd-18-9647-2026). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The analyses select, align, aggregate and compare these measurements. Derived tables and original figures are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The project imports [PyNNcml](https://github.com/haihabi/PyNNcml) by H. V. Habi and contributors (MIT). Dependencies retain their respective licenses. No additional software license is granted here.

## AI assistance and verification

OpenAI ChatGPT/Codex assisted with literature review, implementation, data preparation, verification, statistical analysis, figures and writing. Anthropic Claude assisted with exploratory diagnostics, the earlier analysis of temporal memory and the final review against trivial baselines. Automated checks include independent power and gauge alignment, GRU equations, matched windows, score recomputation and block resampling. The author's personal verification and academic sign-off remain pending.
