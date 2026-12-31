import subprocess
import sys

from sympy import bernoulli

ms = list(range(0, 61)) + [64, 100, 137, 250, 270, 333, 360, 420, 500, 504, 1000]
out = subprocess.run([sys.argv[1]] + [str(m) for m in ms], capture_output=True, text=True, check=True).stdout
bad = []
for line in out.splitlines():
    _, m, num, den = line.split()
    b = bernoulli(2 * int(m))
    if (int(num), int(den)) != (int(b.p), int(b.q)):
        bad.append(int(m))
print(len(out.splitlines()), "values checked, wrong:", bad)
