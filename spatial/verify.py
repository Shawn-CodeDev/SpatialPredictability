import csv
from collections import Counter

import numpy as np
from scipy.stats import sem, t, ttest_1samp

from .data import PANEL, RESULTS, E, check_hashes, labels, panel_arrays, read, same
from .metrics import ci, effects, holm, ranks, select, swap_ci, weights


class Results:
    def __init__(self):
        with (RESULTS / "reported.csv").open() as f:
            self.records = list(csv.DictReader(f))
        self.computed = {}

    def record(self, table, row, values, offset=0):
        for col, value in enumerate(np.ravel(values), offset):
            key = (table, row, col)
            if key in self.computed:
                raise ValueError(f"Duplicate result {key}")
            self.computed[key] = float(value)

    def finish(self, destination):
        if len(self.computed) != len(self.records) or len(self.records) != 808:
            raise ValueError("Incomplete result set")
        errors = []
        for row in self.records:
            key = tuple(int(row[k]) for k in ["table", "row", "column"])
            value = self.computed.pop(key)
            token = row["reported"]
            precision = len(token.split(".")[1]) if "." in token else 0
            tolerance = 0.5 * 10 ** (-precision) if precision else 0
            row["computed"] = value
            if not np.isfinite(value) or abs(float(token) - value) > tolerance + 1.0e-9:
                errors.append(str(row))
        if destination is not None:
            destination.mkdir(parents=True, exist_ok=True)
            with (destination / "tables.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.records[0]))
                writer.writeheader()
                writer.writerows(self.records)
        if errors:
            raise ValueError("\n".join(errors))
        print(f"All {len(self.records)} values match the reported precision across 12 tables")


def old_transfer(paper, row, a):
    v = effects(a)
    adj = a[:, 1, 6] - a[:, 6, 1] - v[:, 1] + v[:, 0]
    paper.record(
        9,
        row,
        np.r_[
            len(a),
            100 * ci(v).ravel(),
            100 * a[:, 1, 6].mean(),
            100 * a[:, 6, 1].mean(),
            100 * ci(adj),
        ],
    )


def verify_temporal(m, k, paper, y, planned, groups):
    def load(s):
        return np.load(E / f"{m}_{s}.npz")

    r = load("result")
    probe = load("probe")
    fit = load("refits")
    z = load("recomputed")
    f = load("trajectory")
    full = f["layout"].astype(float)
    same(full[:, :, :7], r["layout"], 2e-5)
    full[:, :, :7] = r["layout"]
    assert (z["pixel_err"] == 0).all() and (z["delta"] == 0).all()
    assert set(probe["ids"]).isdisjoint(r["ids"])
    assert r["ids"].tolist() == [e["id"] for e in read(PANEL)]
    assert sorted(np.bincount(r["fold"])) == [51, 51, 51, 51, 52]
    for tag in ["blocks", "heads", "bilinear"]:
        same(load(tag)["fold"], r["fold"])
        same(load(tag)["y"], y)
    sub = load("supervision")
    for fold in range(5):
        assert not (r["fold"][sub["sample"][:, fold]] == fold).any()
    idx, u, v = np.where(y[:, :, None] > y[:, None, :])
    cnt = np.bincount(idx, minlength=len(y))
    keep = cnt > 0
    agree = np.zeros((len(y), 5, 2))
    for l, (w, scale) in enumerate(zip(probe["coefs"], probe["scales"])):
        x = np.clip((full - full.mean(1, keepdims=True)) / scale, -5, 5)
        pred = x @ w
        same(pred, f["scores"][:, :, l, :], 1e-9)
        if l:
            d = x[idx, u, 1:7] - x[idx, v, 1:7]
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            geo = 1 - np.arccos(np.clip((d[:, 1:] * d[:, :-1]).sum(-1), -1, 1)) / np.pi
            margins = pred[idx, u, 1:7] - pred[idx, v, 1:7]
            assert np.all(margins != 0)
            observed = margins[:, 1:] * margins[:, :-1] > 0
            np.add.at(agree, idx, np.stack([observed, geo], axis=2) / (6 * cnt[idx, None, None]))
    same(f["scores"][:, :, :, :7], r["scores"])
    aa = ranks(f["scores"], y)
    a = aa[:, :, :7]
    n = len(a)
    eff = effects(a)
    planned.update(
        {
            m + "_" + name: float(ttest_1samp(vec, 0).pvalue)
            for name, vec in zip(["train", "test"], eff.T)
        }
    )
    assert fit["keys"][[0, 4, 5, 7, 8, 9]].tolist() == ["7-2", "U", "M", "T3", "U3", "M3"]
    assert fit["boot_train"].shape == (2000, 16)
    for start, cols, base in [(1, [0, 4, 5], 1), (2, [7, 8, 9], 5)]:
        e = effects(a, start)
        same(e, fit["original"][:, cols])
        joint = np.quantile(fit["boot_joint"][:, cols], [0.025, 0.975], axis=0).T
        line = 7 * k + base
        paper.record(1, line, 100 * e.mean(0))
        if start == 1:
            test = ci(e)
            train = np.quantile(fit["boot_train"][:, cols], [0.025, 0.975], axis=0).T
            paper.record(1, line + 1, 100 * test[:, 1:])
            paper.record(1, line + 2, 100 * train)
        paper.record(1, line + (3 if start == 1 else 1), 100 * joint)
    print(
        m,
        "| informative",
        n,
        "pairs",
        len(idx),
        "| U>0 train resamples",
        int(sum(fit["boot_train"][:, 4] > 0)),
        "| below chance fits 2/3",
        (fit["boot_train"][:, 10:12] < 0.5).sum(0),
    )
    cv = load("blocks")
    for j, scores in enumerate([[cv["linear"]], [load("heads")["linear"]], cv["mlp"]]):
        ar = np.mean([ranks(s, y) for s in scores], 0)
        same(ar, z["rank_" + ["qk", "heads_linear", "mlp"][j]][:, :7, :7])
        if j == 0:
            for row, values in enumerate(ar.mean(0)):
                paper.record(2, 2 + row, 100 * values, offset=7 * k)
            base_t = effects(ar)[:, 0]
        cap = effects(ar)
        if j > 0:
            cap = np.c_[cap, cap[:, 0] - base_t]
        paper.record(2, 10 + 3 * k + j, 100 * ci(cap))

    dist, peak = panel_arrays(groups["new", m])[1:]
    common = np.logical_and.reduce(
        [np.any(dist > t, 1) & ~np.all(dist > t, 1) for t in [0.4, 0.5, 0.6]]
    )
    sets = [(y, np.isfinite(dist)), (y, peak > 0.5), (y, abs(dist) > 0.5)]
    sets.extend(
        [(dist > t, np.broadcast_to(common[:, None], dist.shape)) for t in [0.4, 0.5, 0.6]]
    )
    for j, (outcomes, valid) in enumerate(sets):
        a1 = ranks(r["scores"], outcomes, valid)
        gains = (a1[:, 1:, 6] - a1[:, 1:, 1]).mean(1)
        paper.record(4, j + 2, np.r_[len(a1), 100 * ci(gains)], offset=4 * k)
    steps = [1, 6, 13, 20, 26, 27]
    for j, tag in enumerate(["frozen", "qk", "heads_linear", "mlp", "value", "projected"]):
        if j == 0:
            profile = aa[:, 1:, :].mean((0, 1))
        else:
            rates = z["rank_" + tag]
            original = read(E / f"{m}_{tag}.json")
            same(rates.mean(0), original["matrix"])
            profile = rates.mean(0).diagonal()
            same(profile, original["diagonal"])
        paper.record(5, j + 2, 100 * profile[steps], offset=6 * k)
    paper.record(5, 8, z["sigma"][steps], offset=6 * k)
    for j, tag in enumerate(["projected", "value", "abss"]):
        contrasts = ci(effects(z["rank_" + tag]))
        d = read(E / f"{m}_{tag}.json")["effects"]
        same(contrasts, [d["2-7_" + key] for key in "TUM"])
        paper.record(12, 1 + 3 * k + j, 100 * contrasts)
    old_transfer(paper, 3 + k, a)
    matches = ranks(r["matched"], y)
    names = list(r["arms"])
    vals = matches[:, [names.index(x) for x in ["cosine", "hidden", "value", "mean", "layout"]]]
    gaps = ci(vals[:, 4, None] - vals[:, 1:3])
    paper.record(9, 6 + k, np.r_[r["multi"].sum(), 100 * vals.mean(0), 100 * gaps.ravel()])

    report = read(E / f"{m}_report.json")["agreement"]
    stats = agree[keep]
    for j in range(5):
        for name, vec in zip(
            ["fit", "geo", "gap"],
            [stats[:, j, 0], stats[:, j, 1], stats[:, j, 0] - stats[:, j, 1]],
        ):
            same(ci(vec), report[name + str(j + 2)])
    hist = load("history")
    effects_loss = []
    for tag in ["transfer_linear", "crossfit_linear"]:
        l = hist[tag]
        assert np.array_equal(np.isfinite(l[:, 0]), keep)
        delta = l[keep, 0] - l[keep, 2]
        effects_loss.append(delta.mean())
        if tag == "transfer_linear":
            effects_loss.extend(t.interval(0.9, n - 1, loc=delta.mean(), scale=sem(delta)))
    paper.record(
        10,
        k + 1,
        np.r_[
            len(idx),
            100 * stats[:, -1].mean(0),
            100 * ci(stats[:, -1, 0] - stats[:, -1, 1]),
            effects_loss,
        ],
    )
    return aa


def query_swaps(m, k, paper, y, both, tests):
    bank = np.load(E / f"{m}_cross_scores.npz")
    ids = bank["index"]
    same(ids, np.flatnonzero(np.ptp(y, axis=1)))
    same(y[ids], bank["labels"])
    same(both[ids], bank["both"])
    r = np.load(E / f"{m}_result.npz")
    a = bank["scores"]
    block = int(bank["block"])
    same(a[:, range(4), range(4)], r["mean"][ids, :, 6], 5e-5)
    rows = [[], []]
    for s, i in zip(a, ids):
        pairs = [
            (u, v, l)
            for u, v in zip(*np.where(y[i, :, None] > y[i, None, :]))
            for l in range(4)
            if l not in [u, v]
        ]
        for h in [0, 1]:
            d = np.array(
                [
                    [s[u, u] - s[v, v], s[u, l] - s[v, l], s[l, u] - s[l, v]]
                    for u, v, l in pairs
                    if not h or both[i, v]
                ]
            )
            if d.size:
                rows[h].append((0.5 + 0.5 * np.sign(d)).mean(0))
    for h, g in enumerate(rows):
        mat = np.asarray(g)
        _own, q, key = mat[:, :, block].T
        delta = q - key
        depth = (mat[:, 1] - mat[:, 2]).mean(1)
        row = np.r_[
            len(g), 100 * mat[:, :, block].mean(0), 100 * swap_ci(delta), 100 * swap_ci(depth)
        ]
        paper.record(3, 1 + 2 * k + h, row)
        tests[m + ("_layout" if h else "_query_minus_key")] = delta
        tests[m + "_blocks_" + str(h)] = depth
    cases = np.genfromtxt(E / f"{m}_paired.csv", delimiter=",", names=True)
    same(ids, cases["index"])
    for key, s in zip(["own7", "shared7", "key_only7"], np.array(rows[0])[:, :, block].T):
        same(cases[key], s)
    tests[m + "_shared_minus_unrelated"] = cases["shared7"] - cases["unrelated7"]
    tests[m + "_own_minus_shared"] = cases["own7"] - cases["shared7"]
    tests[m + "_key_only_vs_chance"] = cases["key_only7"] - 0.5
    z = np.load(E / f"{m}_recomputed.npz")
    diff = {}
    for tag, name in [("logit", "logit"), ("disp", "projected"), ("mass", "mass")]:
        v = ranks(z[name], y)
        for j in [2, 7, 28]:
            same(v[:, j - 1], cases[tag + str(j)])
        diff[tag] = v[:, 6] - v[:, 1]
    for tag in ["logit", "disp"]:
        tests[m + "_early_" + tag] = diff[tag]
        tests[m + "_" + tag + "_minus_mass"] = diff[tag] - diff["mass"]
    late = cases["disp28"] - cases["logit28"]
    change = late - (cases["disp7"] - cases["logit7"])
    tests[m + "_late_difference"] = change
    for j, vec in enumerate([diff["logit"], diff["disp"], late, change]):
        paper.record(6, j + 1, 100 * (ci(vec) if j == 2 else swap_ci(vec)), offset=3 * k)
    return ids


def policies(m, k, paper, y, policy):
    z = np.load(E / f"{m}_recomputed.npz")
    f = np.load(E / f"{m}_trajectory.npz")
    d = np.load(E / f"{m}_scores.npz")
    same(y, d["y"])
    frozen = f["scores"][:, :, 6]
    for j, step in enumerate([1, 2, 4, 7, 28]):
        row = [select(s[:, :, step - 1], y).mean() for s in (frozen, z["logit"], z["projected"])]
        paper.record(7, j + 2, 100 * np.array(row), offset=3 * k)
    for j, val in enumerate([y.mean(), select(z["noise"], y).mean(), y.max(1).mean()]):
        paper.record(7, 7 + j, [100 * val], offset=k)
    base = select(d["Spos"], y)
    for j, tag in enumerate(
        [
            "Spos",
            "Projected",
            "Distance",
            "ABSS",
            "Frozen7",
            "CLIP2",
            "VQA2",
            "CLIP4",
            "VQA4",
            "CLIP7",
            "VQA7",
            "CLIP28",
            "VQA28",
        ]
    ):
        delivery = select(d[tag], y)
        delta = base - delivery
        values = np.r_[delivery.mean(), ci(delta)] if j else np.array([delivery.mean()])
        size = len(values)
        paper.record(8, j + 2, 100 * values, offset=size * k)
        if tag in ["Projected", "CLIP28", "VQA28"]:
            v = np.rint(delta * 12).astype(int)
            same(v / 12, delta)
            distribution = np.ones(1)
            for a in abs(v[v != 0]):
                distribution = (
                    np.pad(distribution, (0, 2 * a)) + np.pad(distribution, (2 * a, 0))
                ) / 2
            policy[m + "_" + tag] = distribution[
                abs(np.arange(len(distribution)) - len(distribution) // 2) >= abs(v.sum())
            ].sum()
    p2, p7 = frozen[:, :, 1], frozen[:, :, 6]
    delta = select(p7, y) - select(p2, y)
    print(
        m,
        "| switches, gains, losses",
        np.sum(p2.argmax(1) != p7.argmax(1)),
        sum(delta > 0),
        sum(delta < 0),
        "| D4 gain (pp)",
        np.round(100 * ci(delta), 2),
    )


def development(m, k, paper, groups):
    group = groups["original", m]
    y, dist, _ = panel_arrays(group)
    both = np.isfinite(dist)
    f = np.load(E / f"{m}_dev.npz")
    original = np.load(E / (["sd", "flux"][k] + "_layout.npz"))
    same(original["y"], y)
    assert list(original["ids"]) == list(f["ids"]) == [r["id"] for r in group[::4]]
    old_transfer(paper, 1 + k, ranks(original["scores"], y))
    pool = y.max(1)
    mask = (y[:, :, None] > y[:, None, :]) & both[:, None, :]
    n = mask.sum((1, 2))
    assert [sum(n > 0), sum(n)] == [[33, 89], [15, 45]][k]
    for j, x in enumerate(f["scores"].transpose(2, 0, 1)):
        hit = select(x, y)
        miss = select(x, ~both) * pool
        wrong = pool - hit - miss
        wins = ((0.5 + 0.5 * np.sign(x[:, :, None] - x[:, None, :])) * mask).sum((1, 2))
        vals = [hit.mean(), hit.mean() - y.mean(), miss.mean(), wrong.mean(), wins.sum() / n.sum()]
        if j < 4:
            boot = weights(len(y)) @ np.stack([wins, n], axis=1)
            boot = boot[boot[:, 1] > 0]
            vals.extend(np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]))
        width = len(vals)
        paper.record(11, j + 2, 100 * np.array(vals), offset=k * width)
        if j == 4:
            same(y[np.arange(len(x)), x.argmax(1)].mean(), [0.40, 0.29][k])
    if k == 0:
        rows = groups["prior64", m]
        y, dist, _ = panel_arrays(rows)
        s = np.array([[r[t] for r in rows] for t in ["logit", "preview", "terminal"]]).reshape(
            3, -1, 4
        )
        same([select(x, y).sum() for x in s], [30, 21, 25])
        pair = (y[:, :, None] > y[:, None, :]) & np.isfinite(dist[:, None, :])
        assert pair.sum() == 63 and ((s[0, :, :, None] > s[0, :, None, :]) & pair).sum() == 51


def supplementary(m, k, y, aa, groups):

    name = ["sd_layout", "flux_layout"][k]
    v = np.load(E / f"{m}_dev_layout.npz")
    group = groups["original", m]
    old, dist, _ = panel_arrays(group)
    same(old, v["y"])
    i, a, b = np.where((old[:, :, None] > old[:, None, :]) & np.isfinite(dist[:, None, :]))
    gaps = v["layout"][i, a] - v["layout"][i, b]
    fixed = read(E / (name + ".json"))["fixed"]
    same((0.5 + 0.5 * np.sign(gaps)).mean(0).T, fixed["bind"])
    for base in [name, ["sd_pos_context", "sd_count_context"][k]]:
        f = np.load(E / (base + ".npz"))
        ref = read(E / (base + ".json"))
        same(ranks(f["scores"], f["y"]).mean(0), ref["matrix"])
        i, a, b = np.where(f["y"][:, :, None] > f["y"][:, None, :])
        margins = f["scores"][i, a, 1:, 5:7] - f["scores"][i, b, 1:, 5:7]
        agree = (margins[:, :, 0] * margins[:, :, 1] > 0).mean(1)
        ids = np.unique(i)
        obs = np.array([agree[i == j].mean() for j in ids])
        for tag in ["random", "permuted"]:
            same(ci(obs - f[tag][ids, -1]), ref["agreement"]["trained-" + tag][-1])
    panel = read(E / "events.json")[m]
    detected = np.array(
        [[r[obj] in r["boxes"] for obj in ["target", "reference"]] for r in group]
    ).reshape(-1, 4, 2)
    M = detected.any(1).all(1)
    B = detected.all(2).any(1)
    C = old.max(1).astype(bool)
    counts = [C.mean(), (B & ~C).mean(), (M & ~B).mean(), (~M).mean()]
    same(
        counts,
        [
            panel["event_decomposition"][x]
            for x in ["C4", "cooccur_no_relation", "never_cooccur", "missing_in_pool"]
        ],
    )
    dx = np.load(E / f"{m}_dev.npz")["scores"]
    if k == 0:
        dense = np.load(E / "sd35m_dense.npz")["dense"]
        original = dx[:, :, 3]
        same(
            np.sign(dense[:, :, None] - dense[:, None, :]),
            np.sign(original[:, :, None] - original[:, None, :]),
        )
    for j, key in [(3, "Internal/j7"), (6, "CLIP/final"), (7, "VQAScore/final")]:
        if j == 7 and k == 1:
            continue
        hit = select(dx[:, :, j], old)
        miss = select(dx[:, :, j], ~np.isfinite(dist)) * C
        same(
            [hit.mean(), miss.mean(), (C - hit - miss).mean()],
            [panel["selectors"][key][x] for x in ["D4", "L_miss", "L_wrong"]],
        )
    fit = np.load(E / f"{m}_bilinear.npz")
    pred = {key: ranks(fit[key], y) for key in ["raw8", "qk8", "identity", "qk", "value"]}
    pred["random"] = np.mean([ranks(fit["rand" + str(j)], y) for j in range(3)], 0)
    aligned = np.load(E / f"{m}_alignment.npz")
    same(y, aligned["y"])
    same(fit["fold"], aligned["fold"])
    for j, tag in enumerate(aligned["names"]):
        if tag in ["global", "role", "shuffled"]:
            pred[tag] = ranks(aligned["prediction"][:, :, j], y)
    pred["learned_gap"] = pred["qk8"] - pred["raw8"]
    pred["qk_minus_raw8"] = pred["qk"] - pred["raw8"]
    ref = read(E / f"{m}_bilinear.json")["full"]
    for tag, x in pred.items():
        same(ci(x), ref[tag])
    late = read(E / f"{m}_late.json")
    z = np.load(E / f"{m}_recomputed.npz")
    same(late["sigma"], z["sigma"][:28])
    diag = z["rank_qk"].diagonal(axis1=1, axis2=2)
    for tag, vals in [("frozen", aa[:, 1:, :].mean(1)), ("refit", diag)]:
        same(ci(vals), [late[tag][str(j)] for j in range(1, 29)])
    score = np.load(E / f"{m}_scores.npz")
    ext = read(E / f"{m}_external.json")["rank"]
    for j in [1, 2, 4, 7, 10, 14, 21, 28]:
        tag = "CLIP" + str(j)
        same(ci(ranks(score[tag], y)), ext[tag])
    loc = np.load(E / f"{m}_localization.npz")
    f = np.load(E / f"{m}_trajectory.npz")
    same(ranks(f["layout"], y).mean(0), loc["block"])
    if k == 0:
        assert [int((loc[t][-1] < loc[t][-2]).sum()) for t in ["block", "head"]] == [23, 517]
        v = f["layout"].astype(float)[:, :, -2:]
        v = (v - v.mean(1, keepdims=True)) / np.load(E / f"{m}_probe.npz")["scales"][6]
        same(np.sqrt(np.mean(v**2, (0, 1, 3))), [1.045, 1.033], 0.0005)
        same(100 * np.mean(abs(v) > 5, (0, 1, 3)), [0.34, 0.39], 0.005)
    print(
        m,
        "| rank-8 paired gap (pp)",
        np.round(100 * ci(pred["learned_gap"]), 2),
        "| last refit vs call 7 (pp)",
        np.round(100 * ci(diag[:, -1] - z["rank_qk"][:, 6, -1]), 2),
    )


def verify(destination=None):
    check_hashes()
    paper = Results()
    groups = labels()
    planned, policy, streams = {}, {}, {}
    indices = []
    models = ["sd35m", "fluxdev"]
    panel = read(PANEL)
    assert len({seed for e in panel for seed in e["seeds"]}) == 1024
    assert (
        len({tuple(sorted([e["position"]["reference"], e["position"]["target"]])) for e in panel})
        == 256
    )
    assert sorted(Counter(e["position"]["direction"] for e in panel).values()) == [64] * 4
    for k, m in enumerate(models):
        group = groups["new", m]
        assert [r["seed"] for r in group] == [seed for e in panel for seed in e["seeds"]]
        y, d, _ = panel_arrays(group)
        r = np.load(E / f"{m}_result.npz")
        same(y, r["y"])
        same(np.isfinite(d), r["both"])
        aa = verify_temporal(m, k, paper, y, planned, groups)
        supplementary(m, k, y, aa, groups)
        indices.append(query_swaps(m, k, paper, y, np.isfinite(d), streams))
        policies(m, k, paper, y, policy)
        development(m, k, paper, groups)
    _, i, j = np.intersect1d(*indices, return_indices=True)
    assert len(i) == 50
    for name, tag in [
        ("common_key_cost", "own_minus_shared"),
        ("common_late", "late_difference"),
        ("shared_prompts", "query_minus_key"),
    ]:
        streams[name] = streams["sd35m_" + tag][i] - streams["fluxdev_" + tag][j]
    central = read(E / "stream_tests.json")
    assert len(streams) == len(central) == 27
    for key, v in streams.items():
        same(100 * swap_ci(v), [central[key]["pp"], *central[key]["ci"]], 1e-7)
    for p, ref in [
        (planned, read(E / "holm.json")),
        (policy, read(E / "policy_tests.json")),
        ({key: ttest_1samp(v, 0).pvalue for key, v in streams.items()}, central),
    ]:
        assert set(p) == set(ref)
        for key, value in holm(p).items():
            if isinstance(ref[key], dict):
                same(p[key], ref[key]["p"])
                same(value, ref[key]["holm"])
            else:
                same(value, ref[key])
    print("Holm families verified | 4 temporal, 6 policy, 27 stream and readout tests")
    paper.finish(destination)
