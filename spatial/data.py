import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .metrics import geometry

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "prompts" / "pools.json"
RELATIONS = ROOT / "prompts" / "relations64.json"
INPUTS = (
    Path(os.environ.get("SPATIAL_INPUTS", ROOT.parent / "spatial-readability-inputs"))
    .expanduser()
    .resolve()
)
E = INPUTS / "data"
RESULTS = INPUTS / "results"
MODELS = ("sd35m", "fluxdev")


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def same(x, y, eps=1e-10):
    np.testing.assert_allclose(x, y, atol=eps, rtol=0, equal_nan=False)


def check_hashes():
    for path in (INPUTS / "SHA256SUMS").read_text().splitlines():
        expected, name = path.split("  ", 1)
        source = INPUTS / name
        if not source.resolve().is_relative_to(INPUTS) or digest(source) != expected:
            raise ValueError(f"Unexpected input {name}")
    for name, expected in read(E / "frozen_inputs.json").items():
        source = PANEL if name == PANEL.name else E / name
        if digest(source) != expected:
            raise ValueError(f"Frozen input differs: {name}")
    print("Data checksums verified")


def check_images(path):
    with (E / "trajectories.csv").open() as f:
        rows = list(csv.DictReader(f))
    total = 0
    for m in MODELS:
        folder = path / m
        if not folder.exists():
            continue
        for r in rows:
            if r["model"] != m:
                continue
            image = folder / r["prompt_id"] / ("c" + r["candidate"] + ".png")
            if digest(image) != r["png_sha256"]:
                raise ValueError(f"Incorrect image: {image}")
            total += 1
    if total == 0:
        raise FileNotFoundError(f"No model folders under {path}")
    print(total, "original images verified")


def labels():
    out = {}
    seen = set()
    for line in (E / "detections.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["panel"], r["model"]
        unique = (*key, r["id"], r["candidate"])
        assert unique not in seen
        seen.add(unique)
        dist, peak = geometry(r)
        assert (dist > 0.5) == r["label"]
        status = (
            "missing"
            if np.isnan(dist)
            else ("pass" if dist > 0.5 else ("other_direction" if peak > 0.5 else "no_direction"))
        )
        assert status == r["status"]
        out.setdefault(key, []).append(r)
    assert len(seen) == 3104
    c = Counter(r["status"] for (p, _), group in out.items() if p == "new" for r in group)
    assert c["no_direction"] == 448 and c["other_direction"] == 557
    with (E / "trajectories.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2048
    for m in ("sd35m", "fluxdev"):
        db = [r for r in rows if r["model"] == m]
        assert len(db) == len({r["png_sha256"] for r in db}) == 1024
        assert len({r["revision"] for r in db}) == 1
        for r, rec in zip(db, out["new", m], strict=True):
            assert (r["prompt_id"], int(r["seed"]), int(r["candidate"]), int(r["correct"])) == (
                rec["id"],
                rec["seed"],
                rec["candidate"],
                rec["label"],
            )
    prior = out["prior64", "sd35m"]
    texts = read(RELATIONS)
    assert len(texts) == len(prior) // 4 == 64
    for i, text in enumerate(texts):
        group = prior[4 * i : 4 * i + 4]
        assert text["seeds"] == [r["seed"] for r in group]
        for r in group:
            assert (r["id"], r["prompt"]) == (text["id"], text["prompt"])
            assert all(r[key] == value for key, value in text["position"].items())
    print("Labels | 3104 box decisions; 2048 candidate metadata joins")
    return out


def panel_arrays(group):
    assert all(
        r["candidate"] == i % 4 and r["id"] == group[4 * (i // 4)]["id"]
        for i, r in enumerate(group)
    )
    dist, peak = np.array([geometry(r) for r in group]).T.reshape(2, -1, 4)
    return (dist > 0.5).astype(float), dist, peak
