import csv
import os
import random

import matplotlib
import numpy as np
from flint import fmpq

from bernoulli_crt import bernoulli_mod_p_voronoi

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "bernoulli_crt")
limit, columns = 200, 300


def primes(n):
    return [p for p in range(5, n) if all(p % q for q in range(2, int(p**0.5) + 1))]


def primitive_root(p):
    factors = [q for q in range(2, p) if (p - 1) % q == 0 and all(q % r for r in range(2, q))]
    return next(g for g in range(2, p) if all(pow(g, (p - 1) // q, p) != 1 for q in factors))


def one_period(p):
    b = primitive_root(p)
    k = np.arange(1, p, dtype=np.int64)
    carry = k * b // p
    power, square = k.copy(), k * k % p
    values = []
    for m in range(1, (p - 1) // 2):
        s = int(power @ carry % p)
        values.append(pow(b, 2 * m - 1, p) * s % p * pow((pow(b, 2 * m, p) - 1) % p, -1, p) % p)
        power = power * square % p
    return values


def exact(m, p):
    b = fmpq.bernoulli(2 * m) / (2 * m)
    return int(b.p) % p * pow(int(b.q) % p, -1, p) % p


def main():
    rows = primes(limit)
    grid = np.full((len(rows), columns), np.nan)
    irregular = []
    for i, p in enumerate(rows):
        values = one_period(p)
        half = (p - 1) // 2
        for m in range(1, columns + 1):
            if m % half:
                v = values[m % half - 1]
                grid[i, m - 1] = v / p
                if v == 0:
                    irregular.append((i, m - 1, p))
    g = random.Random(5)
    cells = g.sample([tuple(c) for c in np.argwhere(np.isfinite(grid))], 300)
    wrong = sum(exact(int(m) + 1, rows[i]) != round(float(grid[i, m]) * rows[i]) for i, m in cells)
    first = sum(
        bernoulli_mod_p_voronoi(2 * m, p) * pow(2 * m, -1, p) % p != exact(m, p)
        for p, m in ((1009, 7), (1009, 300), (101, 34), (37, 16))
    )
    pairs = sorted({(p, 2 * (m + 1)) for _, m, p in irregular if m + 1 <= (p - 3) // 2})
    print(f"{len(rows)} primes, 300 cells against exact fractions: {wrong} wrong; page function: {first} wrong")
    print(f"{len(pairs)} irregular pairs below {limit}, first {pairs[:4]}")
    with open(os.path.join(here, "residue_map.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["primes", "columns", "checked_cells", "wrong_cells", "irregular_pairs"])
        w.writerow([len(rows), columns, 300, wrong, len(pairs)])

    shade = np.nan_to_num(grid)[..., None]
    colours = np.array([0.04, 0.07, 0.17]) + shade * np.array([0.10, 0.30, 0.42])
    colours[np.isnan(grid)] = (1.0, 0.70, 0.15)
    for i, m, _ in irregular:
        colours[i, m] = (1.0, 0.25, 0.55)
    image = np.repeat(np.repeat(colours, 8, axis=0), 8, axis=1)
    image[::8] *= 0.55
    image[:, ::8] *= 0.55
    fig, ax = plt.subplots(figsize=(15, 9), facecolor="#05070f")
    ax.imshow(image, origin="lower", extent=(0.5, columns + 0.5, 0, len(rows)), aspect="auto", interpolation="antialiased")
    ticks = [i for i, p in enumerate(rows) if p in (5, 17, 37, 59, 83, 101, 131, 157, 179, 199)]
    ax.set_yticks([i + 0.5 for i in ticks], [str(rows[i]) for i in ticks])
    ax.set_xlabel("m", color="white")
    ax.set_ylabel("prime p (one row each)", color="white")
    ax.tick_params(colors="white")
    ax.set_title("$B_{2m}/2m$ modulo p   ·   gold: p-1 divides 2m   ·   pink: the residue is zero   ·   blue: the other residues", color="white", fontsize=14)
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "residues.png"), dpi=150, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
