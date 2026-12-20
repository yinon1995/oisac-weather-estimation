"""Freeze the selected models, then run the complete held-out streams once."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import digest
from .model import estimator, scores
from .resolution import BASE, KEYS, OUT, WIDTHS, check_protocol
from .train import EPOCHS, INPUT, OUTPUT, POLICIES, SEEDS, infer, split_data

CELLS = ["N"] + [f"{k}{w}" for k in "FMS" for w in WIDTHS]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def predictions(mode, cell):
    return [f"{mode}_{cell}_{s}" for s in SEEDS]


def seal():
    check_protocol()
    sources = json.loads((OUT / "inputs.json").read_text())
    if any(digest(f) != h for f, h in sources.items()):
        raise ValueError("Changed inputs")
    original = read(INPUT)
    _, _, scales = split_data(original)
    records = []
    for w in (0, *WIDTHS):
        source = OUT / f"dev-{w}.csv" if w else INPUT
        data = read(source)
        keep = original.columns.difference(["pmin", "pmax"])
        pd.testing.assert_frame_equal(original[keep], data[keep], check_exact=True)
        _, val, _ = split_data(data)
        for seed in SEEDS:
            for mode in POLICIES:
                native = OUTPUT / f"{mode}-{seed}"
                folder = OUT / f"{w}-{mode}-{seed}" if w else native
                cfg = json.loads((folder / "fit.json").read_text())
                history = read(folder / "history.csv")
                saved = read(folder / "validation.csv")
                pd.testing.assert_frame_equal(saved[val.columns], val, check_exact=True)
                chosen = history.loc[history.rmse.idxmin()]
                valid = saved.y.notna()
                met = scores(saved.y[valid], saved.prediction[valid])
                for name in ["rmse", "nrmse", "bias", "nbias"]:
                    np.testing.assert_allclose(met[name], chosen[name], atol=1e-12, rtol=0)
                if not (
                    len(history) == EPOCHS == cfg["epochs"]
                    and cfg["selected"] == chosen.epoch
                    and cfg["scales"] == [s.tolist() for s in scales]
                    and cfg["policy"] == mode
                    and cfg["seed"] == seed
                    and cfg["updates_per_epoch"] == 339
                    and cfg["input_sha256"] == digest(source)
                    and digest(folder / "initial.pt") == digest(OUTPUT / f"carry-{seed}/initial.pt")
                    and digest(folder / "selected.pt") == cfg["checkpoint_sha256"]
                ):
                    raise ValueError(f"Unpaired fit {folder}")
                replay = seed == 11 and w in (0, 120)
                if replay:
                    for f in (
                        "history.csv",
                        "validation.csv",
                        "initial.pt",
                        "selected.pt",
                        "fit.json",
                    ):
                        if digest(folder / f) != digest(Path(str(folder) + "-repeat") / f):
                            raise ValueError(f"Determinism failed for {folder}/{f}")
                records.append(
                    dict(
                        width=w,
                        mode=mode[0].upper(),
                        seed=seed,
                        folder=str(folder),
                        epoch=cfg["selected"],
                        validation=met["rmse"],
                        checkpoint=cfg["checkpoint_sha256"],
                        replay=replay,
                    )
                )
    fits = pd.DataFrame(records)
    target = OUT / "fits.csv"
    if target.exists() and target.read_text() != fits.to_csv(index=False):
        raise ValueError("Attempt to replace sealed fits")
    fits.to_csv(target, index=False)
    return fits, scales


def evaluate():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fits, scales = seal()
    d = (
        read(OUT / "windows.csv")
        .query("split=='test' and not radio_missing")
        .reset_index(drop=True)
    )
    expected = read(BASE / "masks.csv").query("split=='test' and valid").sort_values(KEYS)
    pd.testing.assert_frame_equal(
        d.loc[d.valid, KEYS].reset_index(drop=True), expected[KEYS].reset_index(drop=True)
    )
    if d.duplicated(KEYS).any() or not d.valid.equals(d.y.notna()):
        raise ValueError("Test support")
    streams = {}
    for row in fits.itertuples():
        net = estimator(row.seed, scales)
        net.load_state_dict(torch.load(Path(row.folder) / "selected.pt", weights_only=True))
        cells = [f"M{row.width}"] if row.width else [k for k in CELLS if k[0] != "M"]
        for cell in cells:
            x = d.copy()
            if cell != "N":
                tag = ("s" if cell[0] == "S" else "q") + cell[1:]
                x[["pmin", "pmax"]] = d[[tag + "min", tag + "max"]].values
            mode = "carry" if row.mode == "C" else "reset"
            u = infer(net, mode, x)
            if not np.isfinite(u).all():
                raise ValueError("Invalid predictions")
            np.testing.assert_array_equal(u, infer(net, mode, x))
            streams[f"{row.mode}_{cell}_{row.seed}"] = u
    if len(streams) != 60:
        raise ValueError("Incomplete matrix")
    result = pd.concat([d, pd.DataFrame(streams)], axis=1)
    target = OUT / "predictions.csv"
    if target.exists() and target.read_text() != result.to_csv(index=False):
        raise ValueError("Unexpected change in replay")
    result.to_csv(target, index=False)
    print(len(streams), "replayed streams", sum(d.valid), "paired observations")


if __name__ == "__main__":
    evaluate()
