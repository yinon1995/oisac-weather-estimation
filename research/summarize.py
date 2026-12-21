"""Extract the original study and independently check the main engineering comparison."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oisac import model
from oisac.data import digest
from oisac.heldout import predictions
from oisac.train import infer, split_data, SEEDS

G = Path("results/gate02")
D = Path("data/processed/gate01")
OUT = Path(__file__).resolve().parent / "evidence"


def summarize():
    torch.set_num_threads(1)
    manifest = json.loads((G / "verification.json").read_text())
    for name, value in manifest["sha256"].items():
        assert digest(G / name) == value
    q = pd.read_csv(G / "contrasts.csv")
    q = q[
        q.group.isin(["all", "light", "stronger", "dry"])
        & q.effect.isin(["native", "DF", "DM", "gain", "F", "M", "IM", "IF", "DS"])
    ]
    q.to_csv(OUT / "quantization.csv", index=False, float_format="%.10g")
    counts = pd.read_csv(G / "counts.csv").set_index("group")
    p = pd.read_csv(G / "predictions.csv")
    pairs = pd.read_csv(G / "matches.csv").query("width == 120")
    assert len(pairs) == counts.at["control120", "pairs"]
    # The wet and dry times belong to the same row of the match table.
    lookup = p.set_index(["sublink", "time"])
    assert lookup.index.is_unique
    w, d = [
        lookup.loc[pd.MultiIndex.from_arrays([pairs.sublink, pairs[k]])].reset_index(drop=True)
        for k in ("wet", "dry")
    ]
    np.testing.assert_array_equal(w[["tmin", "q120min"]], d[["tmin", "q120min"]])
    assert (w.y > 0).all() and (d.y == 0).all()
    reset = predictions("R", "M120")
    carry = predictions("C", "M120")
    np.testing.assert_allclose(w[reset].mean(axis=1), d[reset].mean(axis=1), atol=1e-5)
    a = dict(
        matches=len(w),
        rainGap=(w.y - d.y).mean(),
        carryGap=(w[carry].mean(axis=1) - d[carry].mean(axis=1)).mean(),
        within=counts.at["within120", "pairs"],
        withinBlocks=counts.at["within120", "support"],
    )
    for row in pd.read_csv(D / "classes.csv").itertuples():
        if row.kind in ("all", "wet"):
            a[row.split + row.kind] = row.pairs
            a[row.split + row.kind + "Blocks"] = row.blocks
    physical = pd.read_csv(G / "scales.csv")
    for col in ("sigma", "R120"):
        a[col + "Min"] = physical[col].min()
        a[col + "Max"] = physical[col].max()
    train, _, scales = split_data(pd.read_csv(D / "pairs.csv"))
    h = train.pmax - train.pmin + train.tmax - train.tmin
    slope = h.cov(train.y) / h.var()
    intercept = train.y.mean() - slope * h.mean()
    a.update(slope=slope, intercept=intercept)
    expected = intercept + slope * (p.pmax - p.pmin + p.tmax - p.tmin)
    scored = pd.read_csv(OUT / "transfer_scores.csv")
    ref = scored.query("case=='seen' & model=='spread' & subset=='all'").iloc[0]
    np.testing.assert_allclose(np.sqrt(((expected - p.y) ** 2).mean()), ref.rmse, atol=1e-6)
    fits = pd.read_csv(G / "fits.csv").query("width==0")
    for mode, policy in [("C", "carry"), ("R", "reset")]:
        scores = []
        test = []
        for seed in SEEDS:
            fit = fits[(fits["mode"] == mode) & (fits.seed == seed)].iloc[0]
            net = model.estimator(seed, scales)
            file = Path(fit.folder) / "selected.pt"
            assert digest(file) == fit.checkpoint
            net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            weights = {k: v for k, v in net.named_parameters() if v.requires_grad}
            total = sum(v.numel() for v in weights.values())
            recurrent = sum(v.numel() for k, v in weights.items() if "weight_hh" in k)
            products = sum(v.numel() for v in weights.values() if v.ndim == 2)
            assert (
                total == 3 * 64 * (4 + 64 + 2 + 64 + 64 + 2) + 16 * 4 + 81
                and recurrent == 2 * 3 * 64**2
            )
            a[mode + "Entries"] = total - (recurrent if mode == "R" else 0)
            a[mode + "Products"] = products - (recurrent if mode == "R" else 0)
            net.eval()
            pred = infer(net, policy, train)
            scores.append(np.sqrt(((pred - train.y) ** 2).mean()))
            test.append((p[f"{mode}_N_{seed}"] - p.y) ** 2)
        a[mode + "Training"] = np.mean(scores)
        a[mode + "Validation"] = fits.loc[fits["mode"] == mode, "validation"].mean()
        p[mode] = np.mean(test, axis=0)
    excess = p.C - p.R
    a["halfCount"] = np.searchsorted(np.sort(excess)[::-1].cumsum(), excess.sum() / 2) + 1
    a["stormShare"] = 100 * excess[p.storm == 71].sum() / excess.sum()
    pd.Series(a, name="value").rename_axis("quantity").to_csv(
        OUT / "study.csv", float_format="%.10g"
    )


if __name__ == "__main__":
    summarize()
