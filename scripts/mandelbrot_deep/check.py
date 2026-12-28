import sys

from gmpy2 import mpc, mpfr

from finder import log10, orbit, use

d = dict(line.split(" ", 1) for line in open(sys.argv[1]).read().splitlines())
p = int(d["period"])
use(int(d["digits"]) + 300)
c = mpc(mpfr(d["re"]), mpfr(d["im"]))
z, dz = orbit(c, p)
s = mpc(mpfr(d["size_re"]), mpfr(d["size_im"]))
print(f"period {p}, size 1e{log10(s):.1f}, distance from the nucleus 1e{log10(z / dz):.1f}, |im| digits {len(d['im'])}")
