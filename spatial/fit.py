import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import PANEL, E, read, same
from .metrics import ci, effects, ranks


def folds(ids):
    ids = np.asarray(ids)
    if set(ids.tolist()) != set(range(5)):
        raise ValueError("Expected five prompt folds")
    return [(np.flatnonzero(ids != f), np.flatnonzero(ids == f)) for f in range(5)]


def fit_ranker(x, y, train):
    pos, win, lose = np.where(y[train, :, None] > y[train, None, :])
    w = 1 / np.bincount(pos)[pos]
    d = x[train[pos], win] - x[train[pos], lose]
    lr = LogisticRegression(C=0.01, fit_intercept=False, max_iter=300)
    lr.fit(np.vstack([d, -d]), np.repeat([1, 0], len(d)), sample_weight=np.tile(w * 0.5, 2))
    return lr.coef_[0]


def mlp(z, y, tr, te, i, seed):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    f = torch.nn.Sequential(
        torch.nn.Linear(z.shape[-1], 16), torch.nn.Tanh(), torch.nn.Linear(16, 1, bias=False)
    )
    opt = torch.optim.Adam(f.parameters(), lr=0.01, weight_decay=0.01, foreach=False)
    g, a, b = np.where(y[tr, :, None] > y[tr, None, :])
    w = torch.tensor(1 / np.bincount(g)[g], dtype=torch.float32)
    x = torch.tensor(z[tr, :, i], dtype=torch.float32)
    for _ in range(80):
        s = f(x).squeeze(-1)
        loss = (w * torch.nn.functional.softplus(s[g, b] - s[g, a])).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return f(torch.tensor(z[te], dtype=torch.float32)).squeeze(-1).numpy()


def fit_block(x, y):
    centered = x - x.mean(1, keepdims=True)
    scale = np.maximum(centered.reshape(-1, x.shape[-1]).std(0), 1.0e-7)
    z = np.clip(centered / scale, -5, 5)
    factor = np.sqrt(64 / z.var((0, 1)).sum())
    coef = fit_ranker(z * factor, y, np.arange(len(y))) * factor
    return scale, coef


def apply_block(x, scale, coef):
    return np.clip((x - x.mean(1, keepdims=True)) / scale, -5, 5) @ coef


def frozen(model, out):
    dev = np.load(E / f"{model}_dev_layout.npz")
    test = np.load(E / f"{model}_trajectory.npz")["layout"].astype(float)
    saved = np.load(E / f"{model}_probe.npz")
    r = np.load(E / f"{model}_result.npz")
    fit = [fit_block(dev["layout"][:, :, j], dev["y"]) for j in range(7)]
    scale, coef = map(np.stack, zip(*fit))
    same(scale, saved["scales"])
    same(coef, saved["coefs"], 1.0e-8)
    pred = np.stack([apply_block(test, s, w) for s, w in fit], axis=2)
    same(pred[:, :, :, :7], r["scores"], 1.0e-7)
    matrix = ranks(pred, r["y"]).mean(0)
    np.savez_compressed(
        out / f"{model}_frozen.npz", matrix=matrix, coefs=coef, scales=scale, scores=pred
    )
    print(model, "development fit verified")


def crossfit(raw, y, fold, kind, seeds=()):
    x = raw.astype(float)
    x -= x.mean(1, keepdims=True)
    n, k, h, _ = x.shape
    runs = len(seeds) if kind == "mlp" else 1
    if runs < 1:
        raise ValueError("Missing MLP seeds")
    scores = np.full((runs, n, k, h, h), np.nan)
    for tr, te in folds(fold):
        for j in range(h):
            scale = np.maximum(x[tr, :, j].std((0, 1)), 1.0e-7)
            training = np.clip(x[tr, :, j] / scale, -5, 5)
            factor = np.sqrt(64 / max(training.var((0, 1)).sum(), 1.0e-8))
            if kind == "mlp":
                z = np.clip(x / scale, -5, 5) * factor
                for r, seed in enumerate(seeds):
                    scores[r, te, :, j] = mlp(z, y, tr, te, j, int(seed))
            else:
                beta = fit_ranker(training * factor, y[tr], np.arange(len(tr)))
                scores[0, te, :, j] = (np.clip(x[te] / scale, -5, 5) * factor) @ beta
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete predictions")
    return scores


def run(model, kind, out, features):
    out.mkdir(exist_ok=True, parents=True)
    if kind == "frozen":
        frozen(model, out)
        return
    r = np.load(E / f"{model}_result.npz")
    y, fold = r["y"], r["fold"]
    groups = read(PANEL)
    for train, test in folds(fold):
        assert {groups[i]["prompt"] for i in train}.isdisjoint(groups[i]["prompt"] for i in test)
    seeds = np.load(E / f"{model}_blocks.npz")["seeds"]
    if kind in ("qk", "mlp"):
        x = np.load(E / f"{model}_trajectory.npz")["layout"]
    elif kind == "heads_linear":
        heads = np.load(features / model / "heads.npz")["heads"]
        same(heads.mean(-1), np.load(E / f"{model}_trajectory.npz")["layout"], 2.0e-5)
        x = heads.reshape(*heads.shape[:3], -1)
    elif kind == "noise":
        x = np.load(E / "noise.npz")["x"]
    else:
        x = np.load(E / f"{model}_readouts.npz")[kind]
    predictions = crossfit(x, y, fold, kind, seeds)
    reference = np.load(E / f"{model}_recomputed.npz")
    if kind == "noise":
        same(predictions[0, :, :, 0, 0], reference["noise"], 1.0e-7)
        np.savez_compressed(out / f"{model}_noise.npz", scores=predictions[0, :, :, 0, 0])
        print(model, "noise fit verified")
        return
    per_prompt = np.mean([ranks(s, y) for s in predictions], axis=0)
    same(per_prompt, reference["rank_" + kind])
    matrix = per_prompt.mean(0)
    estimates = ci(effects(per_prompt))
    np.savez_compressed(
        out / f"{model}_{kind}.npz",
        matrix=matrix,
        per_prompt=per_prompt,
        contrasts=estimates,
        scores=predictions,
    )
    print(model, kind, "28 x 28 verified. T, U, M in pp:", np.round(100 * estimates[:, 0], 3))
