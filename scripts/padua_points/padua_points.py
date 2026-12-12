import numpy as np
import pandas as pd


def rotate(x1, x2, family):
    if family == 0:
        return x1, x2
    if family == 1:
        return -x2, x1
    if family == 2:
        return -x1, -x2
    return x2, -x1


def unrotate(x1, x2, family):
    if family == 0:
        return x1, x2
    if family == 1:
        return x2, -x1
    if family == 2:
        return -x1, -x2
    return -x2, x1


def padua_table(n, family=0):
    c1 = np.cos(np.arange(n + 1) * np.pi / n)
    c2 = np.cos(np.arange(n + 2) * np.pi / (n + 1))
    rows = []
    for j in range(n + 1):
        for k in range(n + 2):
            if (j + k) % 2 == 1:
                rows.append((c1[j], c2[k], j in (0, n), k in (0, n + 1)))
    df = pd.DataFrame(rows, columns=["x1", "x2", "b1", "b2"])
    vertex = df["b1"] & df["b2"]
    edge = df["b1"] ^ df["b2"]
    df["type"] = np.where(vertex, "vertex", np.where(edge, "edge", "interior"))
    f = np.where(vertex, 0.5, np.where(edge, 1.0, 2.0))
    df["w"] = f / (n * (n + 1))
    r1, r2 = rotate(df["x1"].values, df["x2"].values, family)
    df["x1"], df["x2"] = r1, r2
    return df[["x1", "x2", "type", "w"]]


def basis(x1, x2, n):
    x1 = np.atleast_1d(x1)
    x2 = np.atleast_1d(x2)
    t1 = np.arccos(np.clip(x1, -1.0, 1.0))
    t2 = np.arccos(np.clip(x2, -1.0, 1.0))
    a = [np.ones_like(x1)] + [np.sqrt(2.0) * np.cos(k * t1) for k in range(1, n + 1)]
    b = [np.ones_like(x2)] + [np.sqrt(2.0) * np.cos(k * t2) for k in range(1, n + 1)]
    cols, idx = [], []
    for j1 in range(n + 1):
        for j2 in range(n + 1 - j1):
            cols.append(a[j1] * b[j2])
            idx.append((j1, j2))
    return np.column_stack(cols), idx


def interpolate(df, n, x1, x2, family=0):
    b1, b2 = unrotate(df["x1"].values, df["x2"].values, family)
    phi, idx = basis(b1, b2, n)
    c = phi.T @ (df["w"].values * df["f"].values)
    c[idx.index((n, 0))] *= 0.5
    e1, e2 = unrotate(np.atleast_1d(x1), np.atleast_1d(x2), family)
    pe, _ = basis(e1, e2, n)
    return pe @ c
