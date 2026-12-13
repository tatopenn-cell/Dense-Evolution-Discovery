"""Writes the points of the blind test of the C++ header: s (or the offset eps), a and zeta of arb at 800 bits, as hexadecimal floats,
for the five domains of benchmark_hurwitz.py with the seeds 5801 to 5803 (200 points each). Usage: python gen_cpp_blind.py out.txt"""

import random
import sys

import benchmark_hurwitz as B

B.N_PER = 200
B.SEEDS = (5801, 5802, 5803)
out = open(sys.argv[1], "w")
for domain in B.DOMAINS:
    for seed in B.SEEDS:
        rnd = random.Random(seed * 10 + len(domain))
        for _ in range(B.N_PER):
            s, a, eps = B.draw(rnd, domain)
            g = B.truth(s, a, eps)
            if g is None or g == 0:
                continue
            e = eps if eps is not None else 0j
            out.write("%s %d %s %s %s %s %s %s %s %s\n" % (domain, 1 if eps is not None else 0, s.real.hex(), s.imag.hex(), e.real.hex(), e.imag.hex(), a.real.hex(), a.imag.hex(), g.real.hex(), g.imag.hex()))
out.close()
