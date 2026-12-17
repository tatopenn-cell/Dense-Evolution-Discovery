"""Plots mellin_barnes against the double-word selector on the near-|z|=1 grid of map_near_one_confirmed.txt
(lerch_near_one_map.cpp: a in {0.3, 1, 5, 50}, s in 6 fixed values, abs(z) in [0.80, 1.20] over 21 steps, arg(z)
in [-180, 180] over 37 steps), for one slice (a = 1, s = 0.5), in polar coordinates (r = abs(z), angle = arg(z)):
left, which branch (if any) the double-word selector used; right, where mellin_barnes answers and how far it is
from the double-word value (or from mpmath.lerchphi where the double-word selector itself had no answer).

    python lerch_mb_near_one_map_plot.py map_near_one_confirmed.txt lerch_mb_near_one_map.png

Needs matplotlib, mpmath, numpy, pandas.
"""
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from lerch_mellin_barnes_check import lerch_mellin_barnes

mp.mp.dps = 50

A_SLICE, S_SLICE = 1.0, (0.5, 0.0)
BRANCHES = ["none", "direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion", "vepstas", "euler_maclaurin"]
COLORS = ["#dddddd", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#17becf", "#bcbd22"]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "map_near_one_confirmed.txt"
    out = sys.argv[2] if len(sys.argv) > 2 else "lerch_mb_near_one_map.png"
    cols = ["a", "s_re", "s_im", "z_abs", "z_arg_deg", "branch", "v_re", "v_im", "est"]
    rows = [ln.split() for ln in open(path, encoding="utf-8").read().strip().split("\n")]
    df = pd.DataFrame(rows, columns=cols)
    for c in ("a", "s_re", "s_im", "z_abs", "z_arg_deg", "v_re", "v_im", "est"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    sel = df[(df["a"] == A_SLICE) & (df["s_re"] == S_SLICE[0]) & (df["s_im"] == S_SLICE[1])].reset_index(drop=True)

    zabs_vals = np.sort(sel["z_abs"].unique())
    deg_vals = np.sort(sel["z_arg_deg"].unique())
    nr, nt = len(zabs_vals), len(deg_vals)
    r_idx = {v: i for i, v in enumerate(zabs_vals)}
    t_idx = {v: i for i, v in enumerate(deg_vals)}

    branch_mat = np.zeros((nr, nt), dtype=int)
    mb_log_err = np.full((nr, nt), np.nan)
    mb_refused = np.zeros((nr, nt), dtype=bool)

    s = complex(*S_SLICE)
    for _, row in sel.iterrows():
        i, j = r_idx[row["z_abs"]], t_idx[row["z_arg_deg"]]
        branch_mat[i, j] = BRANCHES.index(row["branch"])
        z = complex(math.cos(math.radians(row["z_arg_deg"])), math.sin(math.radians(row["z_arg_deg"]))) * row["z_abs"]
        val, kappa, est = lerch_mellin_barnes(z, s, A_SLICE)
        if not np.isfinite(val.real) or not np.isfinite(val.imag):
            mb_refused[i, j] = True
            continue
        if row["branch"] != "none":
            ref = complex(row["v_re"], row["v_im"])
        else:
            ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(A_SLICE)))
        err = abs(val - ref) / abs(ref) if abs(ref) > 0 else 0.0
        mb_log_err[i, j] = math.log10(max(err, 1e-17))

    theta = np.radians(np.append(deg_vals, deg_vals[0] + 360.0))
    r = zabs_vals
    T, R = np.meshgrid(theta, r)

    fig = plt.figure(figsize=(12, 5.4))
    ax0 = fig.add_subplot(1, 2, 1, projection="polar")
    bm_wrap = np.concatenate([branch_mat, branch_mat[:, :1]], axis=1)
    ax0.pcolormesh(T, R, bm_wrap, cmap=ListedColormap(COLORS), vmin=0, vmax=7, shading="auto")
    ax0.set_title(f"double-word selector, a={A_SLICE:g}, s={s}")
    for k, nm in enumerate(BRANCHES):
        ax0.plot([], [], "s", color=COLORS[k], label=nm if nm != "none" else "NaN")
    ax0.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.25, -0.1))

    ax1 = fig.add_subplot(1, 2, 2, projection="polar")
    err_wrap = np.concatenate([mb_log_err, mb_log_err[:, :1]], axis=1)
    ref_wrap = np.concatenate([mb_refused, mb_refused[:, :1]], axis=1)
    err_plot = np.where(ref_wrap, np.nan, err_wrap)
    pc = ax1.pcolormesh(T, R, err_plot, cmap="viridis", vmin=-16, vmax=-9, shading="auto")
    ax1.set_title("mellin_barnes: log10 relative error (white: refused)")
    fig.colorbar(pc, ax=ax1, shrink=0.75, label="log10(relative error)")

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print("answered", int((~ref_wrap).sum()), "of", ref_wrap.size, "refused", int(ref_wrap.sum()))


if __name__ == "__main__":
    main()
