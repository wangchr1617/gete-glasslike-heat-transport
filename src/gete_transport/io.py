"""Paths, table I/O and HNEMD estimators shared by reproduction commands."""

import csv
import hashlib
from pathlib import Path

from gete_transport.paths import ROOT

TEMPERATURES = (300, 400, 500, 550, 585, 600, 650, 700, 800)
ALL_TEMPERATURES = (
    300,
    400,
    500,
    550,
    560,
    570,
    580,
    585,
    590,
    600,
    610,
    620,
    630,
    640,
    650,
    700,
    800,
)
IMPOSED = (
    (550, "cubic_metric"),
    (585, "rhombo_metric"),
    (585, "cubic_metric"),
    (650, "rhombo_metric"),
)


def read_csv(path):
    with Path(path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def native_kappa_path(t, direction):
    return ROOT / f"data/hnemd/raw/{t}K/{direction}/kappa.out"
