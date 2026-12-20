"""Native experiment. The only score used for selection is validation RMSE."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import digest
from .model import estimator, predict, scores, weighted_loss


DYNAMIC = ["pmin", "pmax", "tmin", "tmax"]
STATIC = ["f", "length", "vertical"]
SEEDS = (11, 29, 47)
POLICIES = ("carry", "reset")
EPOCHS = 60
INPUT = Path("data/processed/gate01/pairs.csv")
OUTPUT = Path("results/gate01")


def split_data(frame):
    if set(frame.split) != {"train", "validation"} or frame.duplicated(["sublink", "time"]).any():
        raise ValueError("Only unique training and validation pairs are permitted")
    train, val = [
        frame[frame.split == group].sort_values(["sublink", "time"]).reset_index(drop=True)
        for group in ("train", "validation")
    ]
    if train.time.max() >= val.time.min() or set(train.sublink) != set(val.sublink):
        raise ValueError("Unexpected split coverage")
    scales = []
    for a in (train.loc[train.y.notna(), DYNAMIC], train.drop_duplicates("sublink")[STATIC]):
        values = a.to_numpy(float)
        sd = values.std(0)
        scales.extend([values.mean(0), np.where(sd > 0, sd, 1.0)])
    return train, val, scales


def segments(frame):
    starts = (frame.sublink.diff() != 0) | (frame.time.diff() != 600)
    return np.split(np.arange(len(frame)), np.flatnonzero(starts)[1:])


def batches(frame, steps=24):
    """One chronological lane per direction, with a restart at each new record."""
    lanes = {}
    for record in segments(frame):
        key = frame.sublink.iloc[record[0]]
        lane = lanes.setdefault(key, [])
        for pos in range(0, len(record), steps):
            lane.append((key, record[pos : pos + steps], pos == 0))
    for group in itertools.zip_longest(*lanes.values()):
        yield [chunk for chunk in group if chunk is not None]


def tensors(frame):
    return tuple(
        torch.tensor(frame[c].to_numpy(float), dtype=torch.float32) for c in (DYNAMIC, STATIC, "y")
    )


def schedule(frame):
    # Precompute only input slices. Rows of equal length share a forward pass.
    x, meta, target = tensors(frame)
    for group in batches(frame):
        pieces = []
        for size in sorted({len(row) for _, row, _ in group}):
            ids, rows, restart = zip(*(item for item in group if len(item[1]) == size))
            index = torch.tensor(np.stack(rows))
            pieces.append((ids, restart, x[index], meta[index[:, 0]], target[index]))
        yield pieces


def epoch(model, policy, plan, optimizer):
    states = {}
    total = count = 0
    model.train()
    for pieces in plan:
        optimizer.zero_grad(set_to_none=True)
        predictions, targets = [], []
        for ids, restart, x, meta, y in pieces:
            state = None
            if policy == "carry":
                state = torch.cat(
                    [model.init_state(1) if clear else states[i] for i, clear in zip(ids, restart)],
                    dim=1,
                )
            u, last = predict(model, x, meta, policy, state)
            if last is not None:
                states.update(zip(ids, last.detach().split(1, dim=1)))
            predictions.append(u.flatten())
            targets.append(y.flatten())
        y = torch.cat(targets)
        u = torch.cat(predictions)
        valid = torch.isfinite(y)
        if not valid.any():
            continue
        loss = weighted_loss(u[valid], y[valid])
        loss.backward()
        optimizer.step()
        total += loss.item() * valid.sum().item()
        count += valid.sum().item()
    if not np.isfinite(total):
        raise ArithmeticError("Nonfinite training loss")
    return total / count


@torch.no_grad()
def infer(model, policy, frame):
    model.eval()
    x, meta, _ = tensors(frame)
    predictions = np.empty(len(x), float)
    for row in segments(frame):
        u, _ = predict(model, x[row][None], meta[row[:1]], policy)
        predictions[row] = u[0].numpy()
    return predictions


def fit(policy, seed, out, *, input_path=INPUT, native_scales=None):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, val, scales = split_data(pd.read_csv(input_path, float_precision="round_trip"))
    if native_scales is not None:
        scales = native_scales
    plan = list(schedule(train))
    model = estimator(seed, scales)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=False)
    torch.save(model.state_dict(), out / "initial.pt")
    best, history = float("inf"), []
    start = time.monotonic()
    for n in range(1, EPOCHS + 1):
        lr = 0.001 if n <= 30 else 0.0001 if n <= 45 else 0.00001
        optimizer.param_groups[0]["lr"] = lr
        loss = epoch(model, policy, plan, optimizer)
        u = infer(model, policy, val)
        valid = val.y.notna().to_numpy()
        metrics = scores(val.y[valid], u[valid])
        history.append(dict(epoch=n, train_weighted_mse=loss, lr=lr, **metrics))
        if metrics["rmse"] < best:
            best, chosen = metrics["rmse"], n
            torch.save(model.state_dict(), out / "selected.pt")
            val.assign(prediction=u).to_csv(out / "validation.csv", index=False)
        if n == 1 or n % 5 == 0:
            print(
                policy,
                seed,
                n,
                "validation RMSE",
                round(metrics["rmse"], 5),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    config = dict(
        seed=seed,
        policy=policy,
        epochs=EPOCHS,
        selected=chosen,
        input_sha256=digest(input_path),
        scales=[s.tolist() for s in scales],
        torch=torch.__version__,
        device="cpu",
        updates_per_epoch=len(plan),
        checkpoint_sha256=digest(out / "selected.pt"),
    )
    (out / "fit.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    name = f"{args.policy}-{args.seed}" + ("-repeat" if args.repeat else "")
    fit(args.policy, args.seed, OUTPUT / name)
