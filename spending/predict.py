import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import F, ROOT, digest

RUNS = {"report-reproduction": (0.3, 101), "written-protocol": (0.2, 42)}


def load(run):
    folder = ROOT / "runs" / run
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / "pipeline.joblib"
    if digest(path) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum differs from manifest")
    return joblib.load(path), manifest


def predict(model, profile):
    if set(profile) != set(F):
        raise ValueError("Provide all four named engagement measurements")
    row = pd.DataFrame([[float(profile[f]) for f in F]], columns=F)
    if not np.isfinite(row).all().all() or (row < 0).any().any():
        raise ValueError("Enter finite, nonnegative measurements")
    return float(model.predict(row)[0])


def contributions(model, first, second):
    slopes = model[-1].coef_ / model[0].scale_
    return pd.Series([b * (second[f] - first[f]) for f, b in zip(F, slopes)], index=F)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", choices=RUNS, default=next(iter(RUNS)))
    p.add_argument("--input", type=Path, required=True)
    a = p.parse_args()
    print(f"${predict(load(a.run)[0], json.loads(a.input.read_text())):,.2f}")
