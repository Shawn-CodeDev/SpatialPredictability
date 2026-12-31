import numpy as np

from .data import PANEL, E, read, same
from .fit import apply_block
from .metrics import ci, ranks
from .representation import load_features


def run(m, features, out):
    g = read(PANEL)
    data = load_features(features / m, g, ["raw"])["raw"]
    q, k = data[:, :, 2], data[:, :, 3]
    result = np.load(E / f"{m}_result.npz")
    y, fold = result["y"], result["fold"]
    ref = np.load(E / f"{m}_cross_scores.npz")
    indices = np.flatnonzero(np.ptp(y, axis=1) > 0)
    same(indices, ref["index"])
    idx = int(ref["block"])
    cross = np.stack(
        [
            np.einsum("ibd,jbd->ijb", q[i].astype(float), k[i].astype(float))
            * 2
            / 24
            / (q.shape[-1] / 24) ** 0.5
            for i in indices
        ]
    )
    same(cross, ref["scores"], 1.0e-9)
    np.savez_compressed(out / f"{m}_swap.npz", index=indices, scores=cross)
    keys = np.load(E / f"{m}_probe.npz")
    names = [{e["position"]["target"], e["position"]["reference"]} for e in g]
    rng = np.random.default_rng(20261220)
    perm = np.tile(np.arange(len(g)), (100, 1))
    for r in range(len(perm)):
        for d in range(4):
            for f in range(5):
                ids = np.flatnonzero((np.arange(len(g)) % 4 == d) & (fold == f))
                for _ in range(10000):
                    order = rng.permutation(ids)
                    if all(names[i].isdisjoint(names[j]) for i, j in zip(ids, order)):
                        break
                else:
                    raise ValueError((d, f))
                perm[r, ids] = order

    def prod(q, k):
        return (q * k).sum(-1) * (2 / 24 / (q.shape[-1] / 24) ** 0.5)

    real = prod(q, k)
    np.testing.assert_allclose(real, result["mean"][:, :, 6], atol=1e-5, rtol=1.0e-5)

    def test(score):
        pred = apply_block(score.astype(float), keys["scales"][6], keys["coefs"][6])
        return np.stack([ranks(score[..., idx], y), ranks(pred, y)], axis=1)

    native = test(real)
    shuffled = np.stack([test(prod(q, k[v])) for v in perm])
    stats = read(E / f"{m}_role100.json")
    for j, key in enumerate(["single", "fixed"]):
        donor = shuffled[:, :, j].mean(0)
        same(ci(native[:, j]), stats[key]["native"])
        same(ci(donor), stats[key]["donor"])
        same(ci(native[:, j] - donor), stats[key]["gain"])
    np.savez_compressed(
        out / f"{m}_donors.npz", native=native, shuffled=shuffled, permutations=perm
    )
    q, k = q[:, :, idx].astype(float), k[:, :, idx].astype(float)
    keep = np.ptp(y, axis=1) > 0
    own = np.zeros(len(g))
    own[keep] = native[:, 0]
    row_scores = np.genfromtxt(E / f"{m}_paired.csv", delimiter=",", skip_header=1)
    direction = np.array([e["position"]["direction"] for e in g])
    rows = []
    for i in np.flatnonzero(keep):
        donors = [
            j
            for j in np.flatnonzero((direction == direction[i]) & (fold == fold[i]))
            if names[i].isdisjoint(names[j])
        ]
        assert donors

        a, b = np.where(y[i, :, None] > y[i, None, :])
        h = np.array([sorted(set(range(4)) - {u, v}) for u, v in zip(a, b)])
        diff = q[i, a] - q[i, b]

        def shared(ids, diff=diff, h=h):
            delta = np.einsum("pd,npkd->npk", diff, k[ids][:, h])
            return ((delta > 0) + 0.5 * (delta == 0)).mean()

        key_delta = np.einsum("pd,pkd->pk", k[i, a] - k[i, b], q[i, h])
        key_only = ((key_delta > 0) + 0.5 * (key_delta == 0)).mean()
        rows.append([i, own[i], shared([i]), shared(donors), key_only])

    same(rows, row_scores[:, :5])
    print(m, "all within-prompt substitutions, shared donors and 100 role permutations verified")
