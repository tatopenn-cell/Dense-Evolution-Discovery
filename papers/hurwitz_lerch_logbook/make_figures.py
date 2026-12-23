"""Makes the figure of Section 7 of the paper from the points of the Python blind test of the Hurwitz zeta function
(scripts/hurwitz_zeta/python_blind_points_5701-5703.csv) and copies the region map of the Lerch page.

    python papers/hurwitz_lerch_logbook/make_figures.py
"""

import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "papers" / "assets" / "hurwitz_lerch"
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(REPO / "scripts" / "hurwitz_zeta" / "python_blind_points_5701-5703.csv")))

large = [r for r in rows if r["domain"] == "large_s"]
edges = np.arange(-100, 101, 10)
re_s = np.array([float(r["s_re"]) for r in large])
ans = np.array([r["rel_error"] != "nan" for r in large])
share, count = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (re_s >= lo) & (re_s < hi)
    count.append(int(m.sum()))
    share.append(100.0 * ans[m].sum() / max(1, m.sum()))

pts = [(float(r["kappa"]), float(r["rel_error"]), float(r["estimate"])) for r in rows if r["rel_error"] != "nan"]
kappa = np.array([p[0] for p in pts])
err = np.array([p[1] for p in pts])
floor = 1e-17
zero = err == 0.0
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].bar(edges[:-1] + 5, share, width=9, color="#3b6ea5")
ax[0].set_xlabel("Re s")
ax[0].set_ylabel("answered points (%)")
ax[0].set_title("Large s domain: share of answered points by Re s")
ax[0].set_ylim(0, 105)
for x, c in zip(edges[:-1] + 5, count):
    ax[0].text(x, 2, str(c), ha="center", fontsize=7, color="white")
ax[1].loglog(kappa[~zero], err[~zero], ".", ms=3, color="#3b6ea5", label="answered, error > 0")
ax[1].loglog(kappa[zero], np.full(zero.sum(), floor), "|", ms=6, color="#999999", label="answered, error 0 (plotted at 1e-17)")
k = np.logspace(0, 19, 200)
ax[1].loglog(k, 2e-29 * k + 1.2e-16, "-", color="#c0392b", label="estimate 2e-29 κ + 1.2e-16")
ax[1].axhline(1e-10, color="#c0392b", ls=":", lw=1)
ax[1].text(1.2, 1.5e-10, "tolerance 1e-10", fontsize=7, color="#c0392b", va="bottom")
ax[1].set_xlabel("cancellation index κ")
ax[1].set_ylabel("relative error against arb")
ax[1].set_title("Answered points of the five domains (%d)" % len(pts))
ax[1].set_ylim(5e-18, 1e-9)
ax[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(0.02, 0.42))
fig.tight_layout()
fig.savefig(OUT / "hurwitz_coverage.png", dpi=150)
shutil.copy(REPO / "docs" / "assets" / "lerch_transcendent" / "region_map.png", OUT / "region_map.png")
print("answered", len(pts), "above the estimate", int(np.sum(err > np.array([p[2] for p in pts]))), "largest kappa %.2e" % kappa.max(), "largest error %.2e" % err.max())
