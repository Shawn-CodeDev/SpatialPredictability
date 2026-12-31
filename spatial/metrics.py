from functools import lru_cache

import numpy as np


def ranks(x, y, valid=None):

    assert x.shape[:2] == y.shape and np.isfinite(x).all()
    pair = y[:, :, None] > y[:, None, :]
    if valid is not None:
        pair &= valid[:, :, None] & valid[:, None, :]
    n = pair.sum((1, 2))
    i, a, b = np.where(pair)
    delta = x[i, a] - x[i, b]
    total = np.zeros((len(y), *x.shape[2:]))
    np.add.at(total, i, 0.5 + 0.5 * np.sign(delta))
    return total[n > 0] / n[n > 0].reshape((-1,) + (1,) * (x.ndim - 2))


def select(x, y):
    assert x.shape == y.shape and np.isfinite(x).all()
    wins = x == x.max(1, keepdims=True)
    return (wins * y).sum(1) / wins.sum(1)


@lru_cache(maxsize=3)
def weights(n):
    return np.random.default_rng(502201).multinomial(n, np.full(n, 1 / n), size=10000)


def ci(x):
    x = np.asarray(x)
    b = weights(len(x)) @ x / len(x)
    return np.stack([x.mean(0), *np.quantile(b, [0.025, 0.975], axis=0)], axis=-1)


def swap_ci(x):
    idx = np.random.default_rng(20261220).integers(len(x), size=(10000, len(x)))
    return np.r_[x.mean(), np.quantile(x[idx].mean(1), [0.025, 0.975])]


def holm(p):
    value = 0
    ret = {}
    for i, k in enumerate(sorted(p, key=p.get)):
        value = max(value, min(1, (len(p) - i) * p[k]))
        ret[k] = value
    return ret


def effects(a, start=1):
    b = a[:, start:7, start:7]
    h = b.shape[1]
    d = b.diagonal(axis1=1, axis2=2).mean(1)
    return np.stack(
        [
            (b[:, -1] - b[:, 0]).mean(1),
            (b[:, :, -1] - b[:, :, 0]).mean(1),
            (d - b.mean((1, 2))) * h / (h - 1),
        ],
        axis=1,
    )


def geometry(r):
    boxes = r["boxes"]
    for bs in boxes.values():
        assert bs and max(b[4] for b in bs) == bs[0][4] and min(b[4] for b in bs) > 0.3
    if r["target"] not in boxes or r["reference"] not in boxes:
        return np.nan, np.nan
    xy = np.array([boxes[k][0][:4] for k in [r["target"], r["reference"]]]).reshape(2, 2, 2)
    u = xy.mean(1)
    d = u[0] - u[1]
    length = np.linalg.norm(d)
    g = (
        np.sign(d)
        * np.maximum(0, np.abs(d) - 0.1 * (xy[:, 1] - xy[:, 0]).sum(0))
        / (length if length else 1)
    )
    z = dict(zip(["left of", "right of", "above", "below"], [-g[0], g[0], -g[1], g[1]]))
    return z[r["direction"]], max(z.values())
