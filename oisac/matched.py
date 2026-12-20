"""Train matched-resolution controls with the Gate 01 optimizer and native scales."""

import argparse
import json
import multiprocessing
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import torch

from .data import digest
from .resolution import OUT, WIDTHS, check_protocol
from .train import INPUT, OUTPUT, POLICIES, SEEDS, fit, split_data


def tasks():
    for width in WIDTHS:
        for seed in SEEDS:
            for policy in POLICIES:
                yield width, policy, seed, ""
                if width == 120 and seed == 11:
                    yield width, policy, seed, "-repeat"


def run(task):
    w, policy, seed, suffix = task
    folder = OUT / f"{w}-{policy}-{seed}{suffix}"
    source = OUT / f"dev-{w}.csv"
    native = OUTPUT / f"{policy}-{seed}"
    reference = json.loads((native / "fit.json").read_text())
    if digest(INPUT) != reference["input_sha256"]:
        raise ValueError("Native input changed")
    _, _, scales = split_data(pd.read_csv(INPUT, float_precision="round_trip"))
    for a, b in zip(scales, reference["scales"], strict=True):
        np.testing.assert_array_equal(a, b)
    if not folder.exists():
        with folder.with_suffix(".log").open("w") as log, redirect_stdout(log):
            fit(policy, seed, folder, input_path=source, native_scales=scales)
    if digest(native / "initial.pt") != digest(folder / "initial.pt"):
        raise ValueError("Unpaired initialization")
    if json.loads((folder / "fit.json").read_text())["input_sha256"] != digest(source):
        raise ValueError("Training grid changed")
    return folder.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    check_protocol()
    torch.set_num_threads(1)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for item in pool.imap_unordered(run, tasks()):
            print(item, flush=True)
