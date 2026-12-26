# Does Temporal Recurrence Justify Its Complexity?

**Quantization and Rainfall Estimation Across Microwave Networks**

Yinon Coscas · Tel Aviv University · [Read the paper (PDF)](research/report.pdf)

**Use of AI tools**

I used GPT and Claude within a structured research workflow I developed for my R&D work. I defined the research objectives, experimental architecture and performance criteria, and personally verified the mathematical formulation. The tools generated, refined, executed and tested code, ran simulations, and assisted with data analysis, visualization and documentation. Their ability to implement experiments rapidly allowed me to investigate substantially more hypotheses than I could have explored manually. The resulting observations raised further engineering questions, which guided subsequent experiments and my assessment of whether the methods achieved their intended objectives.

Rain weakens microwave signals, but a receiver can round different power readings to the same level. Can earlier readings help estimate rainfall, and does a model trained in Sweden still work on unfamiliar links?

- At 1.2 dB, two hours of history improved rain-class prediction by **0.01067 bits per window**. The recurrent model did not reliably reduce rain-rate degradation at 0.6 or 1.2 dB.
- On familiar links, clearing the neural network’s memory every ten minutes (**Reset**) beat retaining it (**Carry**). Both models had higher error than always predicting zero in every unfamiliar population.
- **Range regression** used two coefficients fitted in Sweden to predict rain from power fluctuations. Dry windows accounted for 92–98% of its transfer advantage over the networks. It underestimated peaks, and its advantage over zero was uncertain on unseen Swedish links and in Italy.

### Rain-rate RMSE (mm/h) without local calibration

| Population | Pairs | Carry | Reset | Range regression | Always zero |
|---|---:|---:|---:|---:|---:|
| Sweden, familiar | 10,648 | 0.618 | **0.484** | 0.714 | 0.994 |
| Sweden, unseen | 288,832 | 2.256 | 2.509 | **0.789** | 0.954 |
| Sweden, disjoint gauges | 57,997 | 1.920 | 2.040 | **0.844** | 1.068 |
| Switzerland | 24,990 | 7.200 | 6.558 | **0.827** | 1.054 |
| Italy | 126,377 | 4.694 | 6.394 | **0.798** | 0.839 |

Lower is better. Each row compares the same observations. Disjoint gauges form a subset of unseen Sweden. Switzerland covers one path. Rates span 30 minutes in Italy and 10 minutes elsewhere. Transfer comparisons are exploratory. [Scores and uncertainty](research/evidence/baselines.csv) · [Network comparison (Figure 5)](research/plates/networks.pdf)

## Reproduce the study

Use Bash on x86-64 Linux with Python 3.12. Run the steps in one shell. The quick checks and paper build require no measurements or trained weights.

<details>
<summary>Prerequisites for Ubuntu 24.04</summary>

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates git curl pipx latexmk texlive-luatex texlive-latex-extra texlive-fonts-recommended texlive-pictures lmodern
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || pipx install uv==0.11.2
```

TeX packages are only needed for the paper. The locked environment includes PyTorch with CUDA libraries. CPU training works without a GPU.

</details>

### Quick verification

```bash
git clone https://github.com/yinon1995/oisac-weather-estimation.git
cd oisac-weather-estimation
uv sync --locked --python 3.12
source .venv/bin/activate
uv pip check
export PYTHONPATH=.:research OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -rs
```

The suite has 25 tests. One skips when CUDA is unavailable. To run only CPU tests or explicitly require a working NVIDIA GPU, choose the corresponding line.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -k 'not test_cuda'
REQUIRE_CUDA=1 python -m pytest -q -s tests/test_environment.py::test_cuda
```

<details>
<summary>Rebuild the paper from the published tables</summary>

```bash
python research/tables.py
python research/figures.py
git diff --exit-code -- research/values.tex research/plates
(cd research && latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode -outdir=../build report.tex)
```

Expect five vector figures, `research/values.tex` and `build/report.pdf`. The published PDF stays untouched. PDF timestamps can vary.

</details>

<details>
<summary>Full scientific reproduction from public measurements</summary>

Start in the newly configured clone. Allow at least 15 GiB free including the environment. Existing run directories are protected. Reduce `-P 8` and `--workers 10` if memory is limited. If a transfer stops, rerun the interrupted download before continuing.

**1. Prepare Swedish data and fit both memory policies.** The eight native runs include two repeatability checks. Matched training adds 20 runs. Model selection uses validation data.

```bash
set -euo pipefail
mkdir -p data/raw
curl -fLsS --retry 5 --retry-all-errors --speed-limit 10240 --speed-time 60 -C - 'https://zenodo.org/records/7107689/files/OpenMRG.zip?download=1' -o data/raw/OpenMRG.zip
echo '4e074968619f633b3fc5e5206c929e1ea38fbe02300765d781b1441ff961497a  data/raw/OpenMRG.zip' | sha256sum -c -
python -m oisac.data
printf '%s\n' 'carry 11' 'carry 29' 'carry 47' 'carry 11 --repeat' \
             'reset 11' 'reset 29' 'reset 47' 'reset 11 --repeat' |
  xargs -P 8 -L 1 python -m oisac.train
python -m oisac.checks
python -m oisac.resolution
python -m oisac.matched --workers 10
python -m oisac.heldout
python -m oisac.contrasts
python -m oisac.physical
python -m oisac.verify
```

Expect `results/gate02/verification.json` with 60 prediction streams and 10,648 paired observations.

**2. Reproduce history, information, transfer and baseline comparisons.** The transfer script retrieves and checks the Italian radio and gauge files. The Swiss archive and Swedish measurements are checked before use.

```bash
mkdir -p data/raw/dubendorf
curl -fLsS --retry 5 --retry-all-errors --speed-limit 10240 --speed-time 60 -C - 'https://zenodo.org/records/4923125/files/Common_dataset.zip?download=1' -o data/raw/dubendorf/Common_dataset.zip
echo '6c67546ab687519197577f6c8275445966ae45cce2f73812db1ddd888e279581  data/raw/dubendorf/Common_dataset.zip' | sha256sum -c -
python research/history_test.py
python research/information.py
python research/transfer.py
python research/compare.py
python research/baselines.py
python research/check.py
python research/summarize.py
git diff --exit-code -- research/evidence
```

**3. Run the paper build above.** The two Git checks should show no differences. Investigate any discrepancy before comparing scores. CPU and numerical library differences can affect training.

In the [evidence tables](research/evidence/), widths are hundredths of a dB. `C` and `R` identify Carry and Reset. `F` keeps native weights, `M` retrains at the measurement resolution, and `spread` denotes Range regression. Blank intervals indicate insufficient support or undefined quantities.

</details>

[oisac/](oisac/) contains data preparation, training and evaluation. [tests/](tests/) checks the implementation. [research/](research/) contains the analyses, evidence and [manuscript source](research/report.tex). [docs/](docs/) holds the [protocol](docs/results/protocol.md) and [mathematical model](docs/mathematical-model/mathematical-model.tex).

## Sources and attribution

- [OpenMRG 1.1](https://doi.org/10.5281/zenodo.7107689) · Andersson et al. (2022) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- [CoMMon](https://doi.org/10.5281/zenodo.4923125) · Špačková et al. (2021) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [OpenRainER 1.0.0](https://doi.org/10.5281/zenodo.10610886) · Covi and Roversi (2024) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The study aligns and aggregates these measurements. Derived tables and figures use CC BY-SA 4.0. The estimator adapts [Habi and Messer (2021)](https://doi.org/10.1109/TGRS.2020.3010305) using [PyNNcml 0.3.7](https://github.com/haihabi/PyNNcml) (MIT). Dependencies retain their licenses. No additional software license is granted.

## Verification status

Automated checks cover alignment, recurrent states, scores and resampling. The author has yet to verify the implementation and results personally. Final academic sign-off is pending.
