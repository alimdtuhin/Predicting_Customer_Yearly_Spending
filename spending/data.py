"""Read the reference CSV without exposing customer identifiers."""
import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/customers.csv"
URL = "https://raw.githubusercontent.com/raulperezalejo/Data-Analytics-Ecommerce-Linear-Regression/HEAD/Ecommerce%20Customers"
HASH = "86346cd9d5f4082cc9f489c4f837f154cfe365ec71fc822eda9ea4103461f3d8"
F = ["Avg. Session Length", "Time on App", "Time on Website", "Length of Membership"]
Y = "Yearly Amount Spent"
UNITS = ["minute", "minute", "minute", "year"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path=None):
    path = Path(path or os.environ.get("SPENDING_DATA", DEFAULT))
    frame = pd.read_csv(path)
    if list(frame) != ["Email", "Address", "Avatar", *F, Y] or len(frame) != 500:
        raise ValueError("Expected the eight reference headers in order and 500 customers")
    if frame.isna().any().any() or frame.Email.str.strip().str.casefold().duplicated().any():
        raise ValueError("Missing value or repeated customer email")
    numeric = frame[F + [Y]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric).all().all() or numeric.duplicated().any():
        raise ValueError("Nonfinite or duplicated numeric observation")
    return numeric, digest(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.fetch:
        payload = urlopen(URL, timeout=60).read()
        if hashlib.sha256(payload).hexdigest() != HASH:
            raise ValueError("Mirror checksum changed. Supply a reviewed local CSV with --input.")
        DEFAULT.parent.mkdir(exist_ok=True)
        DEFAULT.write_bytes(payload)
    frame, checksum = read(args.input)
    print(len(frame), "validated rows. SHA-256", checksum)
