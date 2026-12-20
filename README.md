# Integrated Communication and Sensing for Weather Estimation via Wireless Communication Networks

*Impact of Received Signal Power Quantization and Temporal Memory on Rainfall Estimation Using Commercial Microwave Links*

This Tel Aviv University course project evaluates a recurrent estimator of rainfall from commercial microwave links. Gate 01 covers native-resolution training, validation and independent verification. Gate 02 tests added quantization, retraining and temporal memory. Data, checkpoints and generated reports are local.

## Environment

Use Linux x86-64 (including WSL2), Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root run

```sh
uv sync --locked --python 3.12
source .venv/bin/activate
uv pip check
python -m pytest -q
```

Select the virtual environment as the Python kernel in a notebook client. The GPU check skips when CUDA is unavailable. For a required GPU check run `REQUIRE_CUDA=1 python -m pytest -q -s`. The locked PyTorch build requires a compatible NVIDIA host driver for CUDA acceleration.

## Gate 01 on native OpenMRG readings

Use the locked environment above. Training runs on one CPU thread per fit with deterministic PyTorch operations. The GPU smoke check is independent. Run these commands from a fresh working copy. Preparation and fitting refuse to overwrite existing result directories. Keep a completed run together with its processed inputs before making a new run.

### 1. Acquire and validate

The [Zenodo revision](https://doi.org/10.5281/zenodo.7107689) is 317,994,487 bytes. Allow about 5 GiB for it and the extracted NetCDF file. The published MD5 is `4e4cdf6ced4d45a084c348f245b8d690`. The independent SHA-256 check below also runs inside the reader. The loader verifies the extracted radio file before reading any observations.

```sh
set -eu
mkdir -p data/raw
if [ ! -f data/raw/OpenMRG.zip ]; then
  curl -fLsS --retry 3 https://zenodo.org/api/records/7107689 -o data/raw/zenodo-7107689.json
  curl -fLsS --retry 3 https://zenodo.org/records/7107689/files/OpenMRG.zip -o data/raw/OpenMRG.zip.part
  echo '4e4cdf6ced4d45a084c348f245b8d690  data/raw/OpenMRG.zip.part' | md5sum -c -
  mv -n data/raw/OpenMRG.zip.part data/raw/OpenMRG.zip
fi
echo '4e074968619f633b3fc5e5206c929e1ea38fbe02300765d781b1441ff961497a  data/raw/OpenMRG.zip' | sha256sum -c -
python -m oisac.data
```

`data/processed/gate01` contains the source geometry, ranking, training grid diagnostics, gauge outages, interval masks, complete record lengths, common calendar, class counts and the train/validation table. The test partition has coverage counts and time keys only. Test inference is separate in Gate 02.

### 2. Fit the paired native references

```sh
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in carry reset; do
  for seed in 11 29 47; do
    python -m oisac.train "$mode" "$seed"
  done
  python -m oisac.train "$mode" 11 --repeat
done
python -m oisac.checks
```

The output folder is `results/gate01`. Each fit keeps initial and selected weights, epoch history, unrounded validation predictions, source keys, scales, hashes and selection settings. A missing target stays blank and is never scored. The independent checker reads raw CSV and HDF5, compares a scalar GRU example and a separate double-precision expansion, reloads every selected checkpoint and verifies the repeated starts. It writes `overlap.csv`, `alignment.csv`, `controlled.csv`, `replay.csv`, `network.csv`, per-fit `boundaries.csv` and finally `scores.csv`. Replays require identical histories, prediction and checkpoint files on the locked execution path. No limit is inferred from the difference between distinct starts.

### 3. Render the local engineering report

With Quarto 1.9 available, run

```sh
python -m oisac.report
quarto render results/gate01/gate-01.qmd --to html
```

Open `results/gate01/gate-01.html`. The report uses saved files only. It includes separate learning curves, peak-centered validation traces, dry and wet bias contributions and the comparison with published work. Numerical data and figures are local derivatives of OpenMRG and subject to CC BY-SA 4.0. The software and results have different distribution scopes.

### Reference and experimental choices

- The upstream [source inspected](https://github.com/haihabi/PyNNcml/tree/eb8e2e1152af500978bcaf33d2435fd371544ae3) and the PyPI wheel both say 0.3.7. Their code differs. Upstream uses DNNType and a reorganized backbone. Its data-driven tutorial uses a two-step estimator, RAdam and a wet/dry task. The locked wheel supplies the original one-step constructor, tensor normalization, two GRU layers, metadata branch, linear head and an independent RMSE check. The bundled pretrained five-field estimator is exercised only for numerical fidelity. This is an adaptation of the [2021 one-step network](https://doi.org/10.1109/TGRS.2020.3010305), Fig. 1. Both policies use the library GRU with reset after recurrent mixing. The printed Eq. 5 applies reset before mixing. The Mathematical Model also compares initialization, loss scaling and the training protocol. Project bias is estimate minus gauge, the reverse of Eq. 27.
- The standard loader smooths gauge depth and fills gaps. Its extrema tensor puts maxima before minima. Here raw readings are combined by direction into four extrema in the paper's Eq. 8 order every ten minutes. City gauge depths are summed over the preceding ten minutes, averaged over all stations within 3 km of the segment and converted to mm/h. Two or more gauges are required. Metric geometry uses forced UTM 33N. Suspected silent days use the independent daily gauge screen described in the report.
- Complete power history survives missing labels. Radio gaps reset both layers. A shared dry separation of six hours defines the weather calendar. When unknowns divide the gap between wet intervals, the longest qualifying dry run sets one cut, breaking ties early. The two chronological split boundaries minimize displacement from 60% and 80% of elapsed time. Ranking uses only geometry, metadata and training coverage.
- Each of up to four directions occupies its own lane. Equal-length pieces are grouped for a forward pass and contribute to one pooled update, avoiding padded states. The gradient spans at most 24 steps and carry values survive detachment. Reset uses independent length-one sequences. Both use identical training-only scales, gate-wise Xavier weights, zero biases, Adam and 60 epochs. Selection is by earliest minimum validation RMSE. Predictions remain unclipped.
- Absolute tolerances are 1e−12 for depth reconstruction and independent score sums, well below gauge precision and above float64 rounding at this scale. The scalar sequence allows eight float32 epsilons. The short dense forward comparison uses absolute and relative tolerances of 5e−5 to cover rounding in multiple dot products of up to 80 terms and three time steps. Exact codes, keys, reset controls and deterministic replays are checked separately.
- The native RSL hook is the identity before feature construction. Observed reporting gaps include both 0.3 and 0.4 dB. The added bins operate on recorded powers without assuming a uniform native transfer function.

## Gate 02 on the paired held-out measurements

The revised proposal was approved on 17 December 2026. The [comparison protocol](docs/results/protocol.md) separates the assignment, instructor guidance, approved extension and engineering controls. Its commit `8319143d17b1aee21e813a938be308ffbacb1e6a` precedes test predictions. The test set is now used. Reproduction must keep the settings fixed.

Start after the Gate 01 checks, with the archive, calendar and native fits in place. The reference run used Linux x86-64, Python 3.12.3, PyNNcml 0.3.7, PyTorch 2.15.0, NumPy 2.5.5, pandas 3.1.2 and Matplotlib 3.11.2. Use the lockfile for the full environment. Each fit uses one CPU thread. Adjust the number of concurrent processes for available memory. A completed fit is reused and checked. Preserve any incomplete directory separately before restarting its fit.

```sh
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m oisac.resolution
python -m oisac.matched --workers 10
python -m oisac.heldout
python -m oisac.contrasts
python -m oisac.physical
python -m oisac.verify
python -m oisac.figures
python -m oisac.evidence
latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode -outdir=build docs/results/results.tex
```

1. The input check reconstructs the calendar, masks and native pair table. Only received power changes, before extrema. Half-open bins start on the −0.15 dBm grid. The +0.15 dBm origin checks sensitivity with native weights. File widths 60, 120 and 240 are hundredths of a dB. Only the first two enter the onset search.
2. The same three starts and native training scales apply throughout. The checkpoint check requires exact hashes, identical keys, minimum validation RMSE and repeatability at native and 1.2 dB for seed 11. It precedes inference on the 60 streams. C/R denote carry/reset, N native, F fixed, M matched retraining and S shifted fixed.
3. Preserve full histories through scoring. Pair errors across all conditions before analysis. Bootstrap 25 whole blocks 10,000 times with PCG64 seed 20261217, including dry margins. The registered families, support rule and matching algorithm are in the protocol. There is no hyperparameter search on the test data.
4. Independent verification checks HDF5 and gauge CSV records, bin edges, state boundaries, every score and contrast, and the primary bands. The verification file binds the numerical tables to their hashes. Rebuild the evidence and figures after reproducing the numbers. The results manuscript reports the original locked run. Check any numerical differences before reusing its interpretation.

Read `build/results.pdf` and `results/gate02/engineering.html`. Keep the latter with its CSV files. All derived data, figures, models and generated reports remain local. The LaTeX results source needs the generated vector figures and score table. The two earlier documents are independent.

## Documents

With TeX Live, latexmk, LuaLaTeX, Latin Modern Roman and Latin Modern Math installed, run either command independently from the repository root.

```sh
latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode -outdir=build docs/project-definition/project-definition.tex
latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode -outdir=build docs/mathematical-model/mathematical-model.tex
```

The optional English logo comes from the [TAU graphics office](https://finance.tau.ac.il/graphics/gellery-TAU_logo_download_2493_2811). Save the [English PDF](https://finance.tau.ac.il/sites/finance.tau.ac.il/files/media_server/graphic-design/TAU%20NEW%20LOGO/Eng_BW.pdf) locally as `docs/tau-english.pdf`. The documents also compile without the logo.

PDFs appear under `build/`. The results document uses a compact reference list.

## Sources and scope

- [Reference article](https://doi.org/10.1109/TGRS.2020.3010305) and [PyNNcml](https://github.com/haihabi/PyNNcml).
- [OpenMRG v1.1](https://doi.org/10.5281/zenodo.7107689) and [dataset description](https://doi.org/10.5194/essd-14-5411-2022). The dataset is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit the creators, link the license, indicate changes and share distributed adaptations under compatible terms.

Git ignores new paths by default. Extend the allowlist deliberately when adding reviewed sources.

OpenAI Codex assisted with source review, mathematical exposition, implementation, data processing, tests, execution, statistical analysis, visualization and report writing. Automated verification is documented above. The author's personal review is pending. Before submission, independently inspect the implementation, explain the memory contrast and its uncertainty, check the reported figures against the saved scores and confirm citations, licensing and AI disclosure.
