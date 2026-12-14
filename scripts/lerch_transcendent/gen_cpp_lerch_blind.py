"""Writes the points of the blind test of lerch_phi.hpp: domain, z, s, a (hexadecimal floats) and Phi or Li of arb at 800 bits,
for the four domains of benchmark_blind.py with the seeds 9301 to 9303 (150 points each, none of them used before).
Usage: python gen_cpp_lerch_blind.py out.txt [seeds [domains]], for example out.txt 9401,9402,9403 polylog"""

import random
import sys

import benchmark_blind as B

out = open(sys.argv[1], "w")
DOMAINS = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("moderate", "large_s", "large_a", "polylog")
SEEDS = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (9301, 9302, 9303)
for domain in DOMAINS:
    for seed in SEEDS:
        rnd = random.Random(seed * 10 + len(domain))
        for _ in range(150):
            z, s, a = B.draw(rnd, domain)
            g = B.truth(domain, z, s, a)
            if g is None or g == 0:
                continue
            out.write("%s %s %s %s %s %s %s %s %s\n" % (domain, z.real.hex(), z.imag.hex(), s.real.hex(), s.imag.hex(), float(a).hex(), g.real.hex(), g.imag.hex(), "0"))
out.close()
