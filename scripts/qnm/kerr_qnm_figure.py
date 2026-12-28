import os
import tempfile

import matplotlib

from kerr_qnm_check import build, run

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
STYLE = {2: ("#0072B2", "-"), 0: ("#009E73", "--"), -2: ("#D55E00", "-.")}


def main():
    spins = [0.98 * k / 196 for k in range(197)]
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        data = {m: [w for w, _, _ in run(exe, [(a, m, 600) for a in spins])] for m in STYLE}
    fig, (top, low) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    for m, (color, line) in STYLE.items():
        label = f"m = {m:+d}" if m else "m = 0"
        top.plot(spins, [w.real for w in data[m]], line, color=color, lw=2, label=label)
        low.plot(spins, [-w.imag for w in data[m]], line, color=color, lw=2, label=label)
    top.set_ylabel("Re(M\u03c9)   (frequency)")
    low.set_ylabel("\u2212Im(M\u03c9)   (damping)")
    low.set_xlabel("spin a/M")
    for ax in (top, low):
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    top.legend(frameon=False)
    top.set_xlim(0, 0.98)
    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "kerr_qnm", "spin.png"), dpi=160)


if __name__ == "__main__":
    main()
