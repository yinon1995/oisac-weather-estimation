"""Independent double precision evaluation on each uninterrupted radio segment."""

import numpy as np
from scipy.special import expit

from measurements import META


def forward(d, params, tag, carry):
    """Independent float64 equations. Use float32 observations and stored coefficients."""

    def normalized(cols, what):
        mu, sd = (params["bb.normalization." + k + "_" + what].ravel() for k in ("mean", "std"))
        return (d[cols].to_numpy(np.float32) - mu) / sd

    x = normalized([tag + "min", tag + "max", "tmin", "tmax"], "dynamic")
    m = normalized(META, "metadata")
    starts = (d.sublink.diff().ne(0) | d.time.diff().ne(600)).values
    for layer in (0, 1):
        Wi, Wh, bi, bh = (
            params[f"bb.rnn.{k}_l{layer}"] for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
        )
        ir, iz, inn = np.split(x @ Wi.T + bi, 3, axis=1)
        if not carry:
            br, bz, bn = bh.reshape(3, -1)
            n = np.tanh(inn + expit(ir + br) * bn)
            x = expit(-iz - bz) * n
        else:
            h = np.zeros((len(d) + 1, 64))
            for j in range(len(d)):
                prev = h[-1] if starts[j] else h[j - 1]
                hr, hz, hn = (Wh @ prev + bh).reshape(3, -1)
                n = np.tanh(inn[j] + expit(ir[j] + hr) * hn)
                h[j] = prev + expit(-iz[j] - hz) * (n - prev)
            x = h[:-1]
    static = np.maximum(0, m @ params["bb.fc_meta.weight"].T + params["bb.fc_meta.bias"])
    return np.c_[x, static] @ params["rh.fc.weight"].ravel() + params["rh.fc.bias"]
