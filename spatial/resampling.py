import numpy as np

from .data import E, same
from .fit import fit_ranker
from .metrics import ranks

B = 2000


def contrasts(a):

    r = a.mean(2)
    c = a.mean(1)

    def match(x):
        h = x.shape[1]
        diag = x.diagonal(axis1=1, axis2=2).sum(1)
        return diag / h - (x.sum((1, 2)) - diag) / (h * (h - 1))

    b = a[:, 1:, 1:]
    step = np.arange(-2, 3)
    return np.column_stack(
        [
            r[:, 5] - r[:, 0],
            r[:, 1] - r[:, 0],
            r[:, 5] - r[:, 1],
            r[:, 5] - r[:, 1:5].mean(1),
            c[:, 5] - c[:, 0],
            match(a),
            r[:, 1:] @ step / 10,
            (b[:, -1] - b[:, 0]).mean(1),
            (b[:, :, -1] - b[:, :, 0]).mean(1),
            match(b),
            *r.T,
        ]
    )


KEYS = [
    "7-2",
    "3-2",
    "7-3",
    "7-mid",
    "U",
    "M",
    "slope3",
    "T3",
    "U3",
    "M3",
    *[str(i) for i in range(2, 8)],
]


def paired_refits(model, x, y, xt, yt, s, destination):
    xt = xt[:, :, 1:]
    mixed = np.ptp(yt, axis=1) > 0
    xt = xt[mixed]
    yt = yt[mixed]
    labels = yt[:, :, None] > yt[:, None, :]
    a, i, j = np.where(labels)
    n = np.bincount(a)
    assert n.min() > 0
    test = xt - xt.mean(1, keepdims=True)

    def apply(idx):
        train = x[idx]
        train = train - train.mean(1, keepdims=True)
        scale = np.maximum(train.std((0, 1)), 1e-7)
        z = np.clip(train / scale, -5, 5)
        factor = np.sqrt(64 / z.var((0, 1)).sum(-1))
        coef = []
        for step in range(6):
            coef.append(
                fit_ranker(z[:, :, step] * factor[step], y[idx], np.arange(len(idx)))
                * factor[step]
            )
        pred = np.stack([np.clip(test / scale[h], -5, 5) @ coef[h] for h in range(6)], axis=2)
        return pred

    def outcome(pred):
        d = pred[a, i] - pred[a, j]
        r = np.add.reduceat((d > 0) + 0.5 * (d == 0), np.cumsum(n) - n, axis=0) / n[:, None, None]
        return contrasts(r)

    base = apply(np.arange(len(y)))
    np.testing.assert_allclose(base, s[mixed, :, 1:, 1:], atol=1.0e-10)
    val = outcome(base)
    np.testing.assert_allclose(val, contrasts(ranks(base, yt)), atol=1.0e-12)

    rng = np.random.default_rng(2026121923)
    train_rep = rng.integers(0, len(y), (B, len(y)))
    test_rep = rng.integers(0, len(yt), (B, len(yt)))
    train = np.empty((B, len(KEYS)))
    joint = np.empty_like(train)
    for b, idx in enumerate(train_rep):
        v = outcome(apply(idx))
        train[b] = v.mean(0)
        joint[b] = v[test_rep[b]].mean(0)
        if (b + 1) % 500 == 0:
            print(model, b + 1, flush=True)
    informative = np.flatnonzero(np.ptp(y, axis=1) > 0)
    loo = np.stack([outcome(apply(np.delete(np.arange(len(y)), k))).mean(0) for k in informative])
    np.savez(
        destination,
        keys=KEYS,
        original=val,
        boot_train=train,
        boot_joint=joint,
        omit=informative,
        loo=loo,
        train_ids=train_rep,
        test_ids=test_rep,
    )


def run(model, out):
    dev = np.load(E / f"{model}_dev_layout.npz")
    test = np.load(E / f"{model}_result.npz")
    dest = out / f"{model}_refits.npz"
    paired_refits(
        model, dev["layout"][:, :, 1:], dev["y"], test["layout"], test["y"], test["scores"], dest
    )
    with np.load(dest) as new, np.load(E / dest.name) as archived:
        for tag in new.files:
            if tag == "keys":
                np.testing.assert_array_equal(new[tag], archived[tag])
            else:
                same(new[tag], archived[tag])
    print(model, "2000 training and joint resamples verified")
