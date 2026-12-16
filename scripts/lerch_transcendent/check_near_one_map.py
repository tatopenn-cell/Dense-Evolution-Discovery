"""Checks map_near_one_confirmed.txt (written by lerch_near_one_map.cpp, compiled against the header below) against
arb: how many of the points that lerch_phi_with_estimate answered none (NaN) before inversion and vepstas were wired
into the general lp_phi selector (for a = 1) are now answered, and how accurate they are.

    python check_near_one_map.py map_near_one_confirmed.txt

Needs python-flint. The grid is not random: a in {0.3, 1, 5, 50}, s in {0.5, -3.2, 2.5+i, -3.2+5i, 20+2i, 1.5-0.3i},
abs(z) in [0.80, 1.20] (21 steps), arg(z) in [-180, 180] degrees (37 steps), 18,648 points in total (lerch_near_one_map.cpp).
"""

import cmath
import math
import sys

import pandas as pd
from flint import acb, ctx

ctx.prec = 400

cols = ["a", "s_re", "s_im", "z_abs", "z_arg_deg", "branch", "v_re", "v_im", "est"]
rows = [l.split() for l in open(sys.argv[1], encoding="utf-8").read().strip().split("\n")]
df = pd.DataFrame(rows, columns=cols)
for c in ("a", "s_re", "s_im", "z_abs", "z_arg_deg", "v_re", "v_im", "est"):
    df[c] = pd.to_numeric(df[c], errors="coerce")

print("points:", len(df), " branch counts:")
print(df["branch"].value_counts().to_string())
print()
print("NaN (branch none):", (df["branch"] == "none").sum())

new = df[(df["a"] == 1.0) & (df["branch"].isin(["inversion", "vepstas"]))]
print()
print("a = 1, answered by inversion or vepstas (would have been NaN before this fix):", len(new))

worst = 0.0
bad = 0
for _, row in new.iterrows():
    s = complex(row["s_re"], row["s_im"])
    z = cmath.rect(row["z_abs"], math.radians(row["z_arg_deg"]))
    v = complex(row["v_re"], row["v_im"])
    truth = complex(acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(1.0)))
    err = abs(v - truth) / abs(truth) if truth != 0 else float("nan")
    worst = max(worst, err)
    bad += err > 1e-10

print("largest relative error against arb:", "%.3e" % worst, " points above 1e-10:", bad, "/", len(new))
