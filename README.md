# Integrated Communication and Sensing for Weather Estimation via Wireless Communication Networks

*Impact of Received Signal Power Quantization and Temporal Memory on Rainfall Estimation Using Commercial Microwave Links* (provisional)

This repository contains the development environment and two title pages for a Tel Aviv University engineering course project. The checks use temporary files and synthetic infrastructure inputs only. No data, model weights, experiments or results are included.

## Environment

Use Linux x86-64 (including WSL2), Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root run

```sh
uv sync --locked --python 3.12
source .venv/bin/activate
uv pip check
python -m pytest -q
```

Select the virtual environment as the Python kernel in a notebook client. The GPU check skips when CUDA is unavailable. For a required GPU check run `REQUIRE_CUDA=1 python -m pytest -q -s`. The locked PyTorch build requires a compatible NVIDIA host driver for CUDA acceleration.

## Documents

With TeX Live, latexmk, LuaLaTeX, TeX Gyre Termes and its math fonts installed, run either command independently from the repository root.

```sh
latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode -outdir=build docs/project-definition/project-definition.tex
latexmk -norc -lualatex -halt-on-error -interaction=nonstopmode -outdir=build docs/mathematical-model/mathematical-model.tex
```

PDFs appear under `build/`. Each source supports numbered equations, figures, tables and IEEE-style BibTeX references.

## Sources and scope

- [Reference article](https://doi.org/10.1109/TGRS.2020.3010305) and [PyNNcml](https://github.com/haihabi/PyNNcml).
- [OpenMRG v1.1](https://doi.org/10.5281/zenodo.7107689) and [dataset description](https://doi.org/10.5194/essd-14-5411-2022). The dataset is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit the creators, link the license, indicate changes and share distributed adaptations under compatible terms.

Git ignores new paths by default. Extend the allowlist deliberately when adding reviewed sources.

OpenAI Codex assisted with environment setup, smoke checks and document formatting. No scientific implementation or validation has taken place.
