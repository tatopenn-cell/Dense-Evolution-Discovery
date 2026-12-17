"""Branch map of the plain-double selector (lerch_phi_native.hpp) against the double-word selector (lerch_phi.hpp), on two
slices (a = 1; s = 0.5 and s = 20 + 2i, where the 2/3 lever of mellin_barnes acts) of the near-|z|=1 grid, in polar coordinates (r = abs(z), angle = arg(z)). Reads
near_one_native_result.txt (12 columns: a s_re s_im z_abs z_arg_deg old_branch old_v_re old_v_im old_est new_branch
new_v_re new_v_im, written by test_lerch_phi_native_near_one.cpp); no reference value is needed, it only draws which
branch answered, and grey where none did.

    python lerch_phi_native_near_one_map_plot.py near_one_native_result.txt out.png

Needs matplotlib, numpy, pandas.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

NAMES = ["none", "direct", "erdelyi", "hasse_dd", "mellin_barnes", "uniform_ml", "inversion", "inversion_general", "vepstas", "euler_maclaurin"]
COLORS = ["#dddddd", "#1f77b4", "#2ca02c", "#ff7f0e", "#e377c2", "#9467bd", "#d62728", "#8c564b", "#17becf", "#bcbd22"]
A_SLICE = 1.0
SLICES = [(0.5, 0.0), (20.0, 2.0)]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "near_one_native_result.txt"
    out = sys.argv[2] if len(sys.argv) > 2 else "lerch_phi_native_near_one.png"
    cols = ["a", "s_re", "s_im", "z_abs", "z_arg_deg", "old", "ov_re", "ov_im", "est", "new", "nv_re", "nv_im"]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
    fig = plt.figure(figsize=(12, 11))
    for row, (s_re, s_im) in enumerate(SLICES):
        sel = df[(df["a"] == A_SLICE) & (df["s_re"] == s_re) & (df["s_im"] == s_im)]
        rs = np.sort(sel["z_abs"].unique())
        ds = np.sort(sel["z_arg_deg"].unique())
        mats = {k: np.zeros((len(rs), len(ds)), dtype=int) for k in ("old", "new")}
        for _, r in sel.iterrows():
            i, j = int(np.searchsorted(rs, r["z_abs"])), int(np.searchsorted(ds, r["z_arg_deg"]))
            for k in ("old", "new"):
                mats[k][i, j] = NAMES.index(r[k])
        theta = np.radians(np.append(ds, ds[0] + 360.0))
        T, R = np.meshgrid(theta, rs)
        s_txt = f"{s_re:g}" + (f" + {s_im:g}i" if s_im else "")
        for col, (k, title) in enumerate((("old", "double-word selector (lerch_phi.hpp)"), ("new", "plain-double selector (lerch_phi_native.hpp)"))):
            ax = fig.add_subplot(len(SLICES), 2, 2 * row + col + 1, projection="polar")
            m = np.concatenate([mats[k], mats[k][:, :1]], axis=1)
            ax.pcolormesh(T, R, m, cmap=ListedColormap(COLORS), vmin=0, vmax=len(NAMES) - 1, shading="auto")
            ax.set_title(title + f"\na = {A_SLICE:g}, s = {s_txt}", fontsize=10)
            ax.set_xlabel(f"{int((mats[k] != 0).sum())} of {mats[k].size} points answered", fontsize=9)
            if row == 0 and col == 0:
                for c, nm in zip(COLORS, NAMES):
                    ax.plot([], [], "s", color=c, label=nm if nm != "none" else "NaN")
                ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.3, -0.12))
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main()
