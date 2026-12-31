import json

import numpy as np

from .data import PANEL, E, read, same
from .fit import apply_block, fit_block, folds
from .metrics import ci, ranks

RANK = 8
BUDGETS = (32, 64, 128, 200)
REPEATS = 10


def load_features(folder, panel, fields):
    values = {}
    for i, e in enumerate(panel):
        with np.load(folder / (e["id"] + ".npz")) as f:
            if f["uid"] != e["id"] or f["seeds"].tolist() != e["seeds"]:
                raise ValueError(f"Unexpected candidate order for {e['id']}")
            for tag in fields:
                x = f[tag]
                if not i:
                    values[tag] = np.empty((len(panel), *x.shape), x.dtype)
                values[tag][i] = x
    return values


def scores(x, y, tr, te):
    return apply_block(x[te], *fit_block(x[tr], y[tr]))


def procrustes(t, x, center):

    if center:
        t = t - t.mean(1, keepdims=True)
        x = x - x.mean(1, keepdims=True)
    u, v, w = np.linalg.svd(t.swapaxes(1, 2) @ x, full_matrices=False)
    rotation = u @ w
    assert np.max(np.abs(rotation @ rotation.swapaxes(1, 2) - np.eye(rotation.shape[2]))) < 1e-8
    return rotation, (v > 1.0e-8 * v[:, :1]).sum(1)


def maps(layer, tr, shuffled):

    def flat(a, ids):
        return a[ids].reshape(-1, *a.shape[-2:]).transpose(1, 0, 2)

    moment, diff, img, txt = layer.transpose(2, 0, 1, 3, 4).astype(np.float64)
    i = flat(moment, np.arange(len(layer)))
    t = flat(diff, np.arange(len(layer)))
    n, d = len(layer), layer.shape[-1]

    def score(a):
        return ((a * i).sum(2).mean(0) * 2.0 / np.sqrt(d)).reshape(n, 4)

    out = {"identity": score(t)}
    ranks = {}
    for key, a, b, center, ids in [
        ("global", txt, img, True, tr),
        ("role", diff, moment, False, tr),
        ("shuffled", diff, moment, False, shuffled),
    ]:
        rot, rank_ = procrustes(flat(a, ids), flat(b, tr), center)
        out[key] = score(t @ rot)
        ranks[key] = rank_
    return out, ranks


def alignment(model, panel, folder, reference):
    raw = load_features(folder, panel, ["z", "identity", "qk"])
    x = raw["z"]
    identity = raw["identity"].astype(float)
    mean = raw["qk"].astype(float)
    y, fold = reference["y"], reference["fold"]
    np.testing.assert_allclose(mean, reference["mean"][:, :, 6], atol=1e-6, rtol=1e-5)
    names = ["identity", "global", "role", "shuffled", "qk_mean"]
    prediction = np.full((*y.shape, len(names)), np.nan)
    rng = np.random.default_rng(2026121924)
    axes = np.array([e["position"]["direction"] for e in panel])
    all_ranks = []
    for ix, (tr, te) in enumerate(folds(fold)):
        assert np.array_equal(np.flatnonzero(fold == ix), te)
        shuffled = tr.copy()
        for d in np.unique(axes):
            idx = rng.permutation(np.flatnonzero(axes[tr] == d))
            shuffled[idx] = tr[np.roll(idx, 1)]
        assert np.all(shuffled != tr) and np.array_equal(axes[shuffled], axes[tr])
        block_scores = {k: np.empty_like(identity) for k in names[:-1]}
        for block in range(x.shape[3]):
            v, r = maps(x[:, :, :, block], tr, shuffled)
            for k, a in v.items():
                block_scores[k][:, :, block] = a
            all_ranks.append(np.stack([r[k] for k in names[1:4]]))
        np.testing.assert_allclose(block_scores["identity"], identity, atol=1.0e-5, rtol=1.0e-5)
        block_scores["qk_mean"] = mean

        for j, k in enumerate(names):
            prediction[te, :, j] = scores(block_scores[k], y, tr, te)
    return {
        "names": names,
        "prediction": prediction,
        "fold": fold,
        "y": y,
        "ranks": np.stack(all_ranks),
    }


def basis(g, idx):

    eigen, columns = np.linalg.eigh(g[np.ix_(idx, idx)])
    positive = eigen > eigen.max() * 1e-10
    return g[:, idx] @ (columns[:, positive] / np.sqrt(eigen[positive]))


def response(y, tr):
    mixed = tr[np.ptp(y[tr], 1) > 0]
    v = y[mixed]
    weights = v / v.sum(1, keepdims=True) - (1 - v) / (1 - v).sum(1, keepdims=True)
    return (4 * mixed[:, None] + np.arange(4)).ravel(), weights.ravel() / len(mixed)


def bilinear(gx, gt, idx, weights):
    a, b = basis(gx, idx), basis(gt, idx)
    w = (a[idx].T * weights) @ b[idx]
    u, s, v = np.linalg.svd(w, full_matrices=False)
    return ((a @ u[:, :RANK]) * s[:RANK] * (b @ v[:RANK].T)).sum(1)


def low_rank(channels, y, parts):
    n, _, _, layers, d = channels.shape
    out = {}
    for start, key in [(0, "raw8"), (2, "qk8")]:
        z = np.empty((len(parts), n, 4, layers))
        for j in range(layers):

            def gram(k, j=j):
                a = channels[:, :, k, j].reshape(4 * n, d).astype(float)
                a /= np.linalg.norm(a, axis=1, keepdims=True)
                return a @ a.T

            a, b = gram(start), gram(start + 1)
            for i, (tr, te) in enumerate(parts):
                z[i, :, :, j] = bilinear(a, b, *response(y, tr)).reshape(n, 4)
        pred = np.full_like(y, np.nan, dtype=float)
        for i, (tr, te) in enumerate(parts):
            pred[te] = scores(z[i], y, tr, te)
        out[key] = pred
        print(key, "completed", flush=True)
    return out


def rank_all(pred, y):
    result = {name: ranks(a, y) for name, a in pred.items()}
    result["random"] = np.mean([result.pop(f"rand{i}") for i in range(3)], axis=0)
    return result


def metrics(model, panel, folder, reference, out):
    raw = load_features(folder, panel, ["raw", "random", "identity"])
    y, fold = reference["y"], reference["fold"]
    channels = raw["raw"]
    x = {
        "value": reference["value"][:, :, 6],
        "qk": reference["mean"][:, :, 6],
        "identity": raw["identity"].astype(float),
    }
    for j in range(3):
        x[f"rand{j}"] = raw["random"][:, :, j].astype(float)
    parts = folds(fold)
    p = low_rank(channels, y, parts)
    for k, v in x.items():
        p[k] = np.full_like(y, np.nan, dtype=float)
        for i, (tr, te) in enumerate(parts):
            assert np.array_equal(np.flatnonzero(fold == i), te)
            p[k][te] = scores(v, y, tr, te)

    rng = np.random.default_rng(2026121931)
    curve = {n: [] for n in BUDGETS}
    for rep in range(REPEATS):
        orders = [rng.permutation(tr) for tr, te in parts]
        for budget in BUDGETS:
            pred = {k: np.full_like(y, np.nan, dtype=float) for k in x}
            for j, (_, te) in enumerate(parts):
                tr = orders[j][:budget]
                assert len(tr) == budget
                for k, v in x.items():
                    pred[k][te] = scores(v, y, tr, te)
            curve[budget].append(rank_all(pred, y))

    learning = {
        str(n): {key: ci(np.mean([r[key] for r in runs], axis=0)).tolist() for key in runs[0]}
        for n, runs in curve.items()
    }
    old = read(E / f"{model}_bilinear.json")["learning"]
    for n, summary in learning.items():
        for key, v in summary.items():
            same(v, old[n][key])
    (out / f"{model}_learning.json").write_text(json.dumps(learning, indent=2) + "\n")
    return dict(**p, y=y, fold=fold)


def run(model, features, out, kind):
    panel = read(PANEL)
    with np.load(E / f"{model}_result.npz") as r:
        assert r["ids"].tolist() == [v["id"] for v in panel]
        if kind == "alignment":
            result = alignment(model, panel, features / model, r)
        else:
            result = metrics(model, panel, features / model, r, out)
    filename = f"{model}_{kind}.npz"
    with np.load(E / filename) as expected:
        assert set(expected.files) == set(result)
        for tag, v in result.items():
            if tag == "names":
                np.testing.assert_array_equal(v, expected[tag])
            else:
                same(v, expected[tag], 1.0e-8)
    np.savez_compressed(out / filename, **result)
    print(model, kind, "verified")
