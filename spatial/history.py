import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import E
from .fit import folds


def pairs(x, y, ids):
    ix, a, b = np.where(y[ids, :, None] > y[ids, None, :])
    p = ids[ix]
    d = x[p, a] - x[p, b]
    assert (d[:, 1:] != 0).all()
    margin = np.abs(d[:, 6]) / x[p, :, 6].std(1)
    history = (np.sign(d[:, 1:6]) == np.sign(d[:, [6]])).mean(1)
    return p, (d[:, 6] > 0).astype(int), 1 / np.bincount(p)[p], margin, history


def regress(train, test, method):
    def basis(m):
        z = np.column_stack([np.ones(len(m)), m])
        if method == "spline":
            z = np.column_stack([z, np.maximum(0, m[:, None] - np.array([0.5, 1, 1.5, 2]))])
        return z

    _, t, w, m, h = train
    g, v, u, q, a = test
    x = basis(m)
    z = basis(q)
    if method != "plain":
        r = w[:, None] ** 0.5
        beta = np.linalg.lstsq(r * x, r[:, 0] * h, rcond=None)[0]
        h = h - x @ beta
        a = a - z @ beta
        assert np.max(abs(x.T @ (w * h))) < 1e-8
    out = []
    for add in (False, True):
        features = np.c_[x[:, 1:], h] if add else x[:, 1:]
        xtest = np.c_[z[:, 1:], a] if add else z[:, 1:]
        lr = LogisticRegression(C=1.0, max_iter=300).fit(features, t, sample_weight=w)
        l = -lr.predict_log_proba(xtest)[np.arange(len(v)), v]
        b = (lr.predict_proba(xtest)[:, 1] - v) ** 2
        out.extend(
            [
                np.bincount(g, weights=u * l)[np.unique(g)],
                np.bincount(g, weights=u * b)[np.unique(g)],
            ]
        )
    return np.unique(g), np.column_stack(out), len(g)


def run(model, out):
    dev = np.load(E / f"{model}_dev_layout.npz")
    test = np.load(E / f"{model}_result.npz")
    v = dev["y"]
    block = 8 if model == "sd35m" else 12
    z = dev["layout"][:, :, :, block]
    y, x = test["y"], test["layout"][:, :, :, block]
    keep = np.ptp(y, axis=1) > 0
    archive = {}
    for protocol in ("transfer", "crossfit"):
        parts = (
            [(np.arange(len(v)), np.arange(len(y)))]
            if protocol == "transfer"
            else folds(test["fold"])
        )
        for method in ("plain", "linear", "spline"):
            losses = np.full((len(y), 4), np.nan)
            for tr, te in parts:
                train = pairs(z, v, tr) if protocol == "transfer" else pairs(x, y, tr)
                g, values, _ = regress(train, pairs(x, y, te), method)
                losses[g] = values
            key = protocol + "_" + method
            archive[key] = losses
            assert np.array_equal(np.isfinite(losses[:, 0]), keep)

    name = f"{model}_history.npz"
    with np.load(E / name) as expected:
        for key, value in archive.items():
            np.testing.assert_allclose(value, expected[key], atol=1.0e-9, rtol=0, equal_nan=True)
    np.savez_compressed(out / name, **archive)
    print(model, "transfer and cross-fitted calibration losses verified")
