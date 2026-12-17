"""Regenerates the exact points (and their arb ground truth) of benchmark_blind.py's four domains (moderate,
large_s, large_a, polylog; seeds 7301-7303, 400 points per seed), for a C++ driver instead of the Python
lerch_phi.py selector benchmark_blind.py itself calls. Reuses draw()/truth()/SEEDS/N_PER from benchmark_blind.py
unchanged, so the points are identical (same seed formula), not a new sample.

    python gen_blind_points_for_cpp.py > lerch_phi_native_blind_points.txt

Columns: domain z_re z_im s_re s_im a ref_re ref_im. Needs python-flint.
"""
import random
import sys

from benchmark_blind import DOMAINS, N_PER, SEEDS, draw, truth


def main():
    total = 0
    for domain in DOMAINS:
        n = 0
        for seed in SEEDS:
            rnd = random.Random(seed * 10 + len(domain.replace("_noinv", "")))
            for _ in range(N_PER):
                z, s, a = draw(rnd, domain)
                gt = truth(domain, z, s, a)
                if gt is None or gt == 0:
                    continue
                print(f"{domain} {z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a!r} {gt.real!r} {gt.imag!r}")
                n += 1
        total += n
        print(f"# {domain}: {n} points", file=sys.stderr)
    print(f"# total: {total} points", file=sys.stderr)


if __name__ == "__main__":
    main()
