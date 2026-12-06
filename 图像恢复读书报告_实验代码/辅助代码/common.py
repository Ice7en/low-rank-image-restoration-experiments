"""Local experiment I/O and shared metric definitions."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for data in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error, dtype=np.float64))))


def sam(prediction, truth):
    products = np.einsum("...i,...i->...", prediction, truth, dtype=np.float64)
    a = np.einsum("...i,...i->...", prediction, prediction, dtype=np.float64)
    b = np.einsum("...i,...i->...", truth, truth, dtype=np.float64)
    valid = (a > 1e-16) & (b > 1e-16)
    return float(np.degrees(np.arccos(np.clip(products[valid] / np.sqrt(a[valid] * b[valid]), -1, 1))).mean())
