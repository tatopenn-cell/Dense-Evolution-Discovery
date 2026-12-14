"""Writes points in the format of gen_cpp_blind.py without the arb reference (zeros), for the timing: the draws of benchmark_hurwitz.py,
seeds 5801 to 5803, 100 per domain and seed. Usage: python gen_points_noarb.py out.txt"""

import random
import sys

sys.path.insert(0, "../hurwitz_zeta")
import benchmark_hurwitz as B

with open(sys.argv[1], "w") as out:
    for domain in B.DOMAINS:
        for seed in (5801, 5802, 5803):
            rnd = random.Random(seed * 10 + len(domain))
            for _ in range(100):
                s, a, eps = B.draw(rnd, domain)
                e = eps if eps is not None else 0j
                out.write("%s %d %s %s %s %s %s %s 0x0p+0 0x0p+0\n" % (domain, 1 if eps is not None else 0, s.real.hex(), s.imag.hex(), e.real.hex(), e.imag.hex(), a.real.hex(), a.imag.hex()))
