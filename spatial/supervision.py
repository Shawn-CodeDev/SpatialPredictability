import numpy as np

from .data import E, same
from .fit import fit_ranker, folds
from .metrics import ranks
from .resampling import contrasts


def run(model, out):
    with np.load(E / f"{model}_result.npz") as f:
        x, y, old, fold = f["layout"][:, :, 1:], f["y"], f["scores"][:, :, 1:, 1:], f["fold"]
    with np.load(E / f"{model}_blocks.npz") as f:
        full = f["linear"][:, :, 1:, 1:]
    x = x - x.mean(1, keepdims=True)
    parts = folds(fold)
    mixed = np.ptp(y, axis=1) > 0
    target = 47 if model == "sd35m" else 23
    n = 100
    reps = 100
    rng = np.random.default_rng(2026121940)

    def measure(scores):
        a = ranks(scores, y)
        assert len(a) == mixed.sum()
        return np.c_[contrasts(a)[:, [0, 4, 5]], a[:, 5, 5]]

    fixed = measure(old)
    ref = measure(full)
    runs = []
    samples = []
    for rep in range(reps):
        s = np.full_like(full, np.nan)
        current = []
        for idx, (tr, te) in enumerate(parts):
            assert np.all(fold[te] == idx)

            def select(status, count, tr=tr):
                pool = tr[mixed[tr] == status]
                return rng.choice(pool, count, replace=False)

            sub = np.r_[select(True, target), select(False, n - target)]
            current.append(sub)
            assert mixed[sub].sum() == target and len(np.unique(sub)) == n
            for i in range(6):
                scale = np.maximum(x[sub, :, i].std((0, 1)), 1e-7)
                z = np.clip(x / scale, -5, 5)
                factor = np.sqrt(64 / z[sub, :, i].var((0, 1)).sum())
                beta = fit_ranker(z[:, :, i] * factor, y, sub) * factor
                s[te, :, i] = z[te] @ beta
        assert np.isfinite(s).all()
        runs.append(measure(s))
        samples.append(current)
    runs = np.array(runs)

    computed = {
        "sample": np.array(samples),
        "fold": fold,
        "runs": runs,
        "ref": ref,
        "original": fixed,
    }
    name = f"{model}_supervision.npz"
    with np.load(E / name) as expected:
        for key, value in computed.items():
            same(value, expected[key])
    np.savez_compressed(out / name, **computed)
    print(model, "100 matched training subsets verified")
