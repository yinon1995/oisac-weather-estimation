"""Native estimator and scoring. Rain rates are in mm/h."""

import numpy as np
import pynncml as pnc
import torch


def estimator(seed, scales):
    torch.manual_seed(seed)
    norm = pnc.neural_networks.InputNormalizationConfig(*scales)
    model = pnc.scm.rain_estimation.one_step_network(
        2,
        pnc.neural_networks.RNNType.GRU,
        normalization_cfg=norm,
        rnn_input_size=4,
        rnn_n_features=64,
        metadata_input_size=3,
        metadata_n_features=16,
        enable_tn=False,
        pretrained=False,
    )
    with torch.no_grad():
        for key, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1:
                param.zero_()
            else:
                # Each GRU projection has three separately initialized gates.
                for matrix in param.chunk(3 if ".rnn." in key else 1):
                    torch.nn.init.xavier_uniform_(matrix)
    return model


def predict(model, x, metadata, policy, state=None):
    """Inputs [B,S,4] and [B,3]. Only carry permits a state edge."""
    batch, steps, _ = x.shape
    if policy == "reset":
        # Each item becomes its own length-one sequence in BOTH layers.
        values, _ = model(
            x.reshape(batch * steps, 1, 4),
            metadata.repeat_interleave(steps, 0),
            model.init_state(batch * steps),
        )
        return values.reshape(batch, steps), None
    if policy != "carry":
        raise ValueError(policy)
    if state is None:
        state = model.init_state(batch)
    values, state = model(x, metadata, state)
    return values.squeeze(-1), state


def weighted_loss(u, y):
    return ((1 - 0.95 * torch.exp(-5 * y)) * (u - y).square()).mean()


def scores(target, prediction):
    y, u = np.asarray(target, float), np.asarray(prediction, float)
    if (
        y.ndim != 1
        or y.size == 0
        or y.shape != u.shape
        or not (np.isfinite(y).all() and np.isfinite(u).all() and (y >= 0).all())
    ):
        raise ValueError("Expected finite, equally sized vectors and nonnegative targets")
    mean = y.mean()
    rmse = np.sqrt(np.mean((u - y) ** 2))
    bias = np.mean(u - y)
    return dict(
        n=len(y),
        mean=mean,
        rmse=rmse,
        bias=bias,
        nrmse=rmse / mean if mean else None,
        nbias=bias / mean if mean else None,
    )
