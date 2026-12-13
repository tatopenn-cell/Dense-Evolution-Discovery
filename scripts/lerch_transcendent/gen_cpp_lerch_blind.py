"""Writes the points of the blind test of lerch_phi.hpp: domain, z, s, a (hexadecimal floats) and Phi or Li of arb at 800 bits,
for the four domains of benchmark_blind.py with the seeds 9301 to 9303 (150 points each, none of them used before).
Usage: python gen_cpp_lerch_blind.py out.txt"""

import random
import sys

import benchmark_blind as B

out = open(sys.argv[1], "w")
for domain in ("moderate", "large_s", "large_a", "polylog"):
    for seed in (9301, 9302, 9303):
        rnd = random.Random(seed * 10 + len(domain))
        for _ in range(150):
            z, s, a = B.draw(rnd, domain)
            g = B.truth(domain, z, s, a)
            if g is None or g == 0:
                continue
            out.write("%s %s %s %s %s %s %s %s %s\n" % (domain, z.real.hex(), z.imag.hex(), s.real.hex(), s.imag.hex(), float(a).hex(), g.real.hex(), g.imag.hex(), "0"))
out.close()
