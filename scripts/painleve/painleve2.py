import csv
import os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "painleve2_anchors.csv"), encoding="utf-8") as f:
    ANCHORS = {int(r["z"]): (float(r["y"]), float(r["dy"])) for r in csv.DictReader(f)}


def taylor_step(z, y, dy, h, order=24):
    d = np.zeros(order + 1)
    sq = np.zeros(order + 1)
    d[0], d[1] = y, dy
    for m in range(order - 1):
        sq[m] = d[: m + 1] @ d[m::-1]
        cube = sq[: m + 1] @ d[m::-1]
        d[m + 2] = (2 * cube + z * d[m] + (d[m - 1] if m else 0.0)) / ((m + 2) * (m + 1))
    y1 = d[order]
    dy1 = order * d[order]
    for k in range(order - 1, -1, -1):
        y1 = y1 * h + d[k]
        if k:
            dy1 = dy1 * h + k * d[k]
    return float(y1), float(dy1)


def hastings_mcleod(z):
    if not min(ANCHORS) <= z <= max(ANCHORS):
        return float("nan"), float("nan")
    n = round(z)
    y, dy = ANCHORS[n]
    return taylor_step(float(n), y, dy, z - n) if z != n else (y, dy)
