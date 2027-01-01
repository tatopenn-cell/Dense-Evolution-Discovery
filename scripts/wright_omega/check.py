"""Compares wright_omega.hpp with Arb, and SciPy's wrightomega on the same double points.

Usage: python check.py <seed> [compiler command]
Writes check.csv (every point) and docs/assets/wright_omega/error.png.
"""
import math
import pathlib
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from flint import arb, ctx
from scipy.special import wrightomega

here = pathlib.Path(__file__).resolve().parent
seed = int(sys.argv[1])
compiler = sys.argv[2:] or ['g++']
ctx.prec = 1400

source = r"""#include "wright_omega.hpp"
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <iomanip>
#include <iostream>
#include <string>
template <class T> void out(const char* name, const T& x)
{
   std::cout << name << ' ' << std::setprecision(std::numeric_limits<T>::max_digits10) << x << ' ' << wright::wright_omega(x) << '\n';
}
void out_long(const long double& x)
{
   int e = 0;
   const long double m = std::frexp(wright::wright_omega(x), &e);
   const double hi = static_cast<double>(m);
   std::cout << "long_double " << std::setprecision(17) << static_cast<double>(x) << ' ' << hi << ':' << static_cast<double>(m - hi) << ':' << e << '\n';
}
int main()
{
   double x;
   while (std::cin >> x)
   {
      out("float", static_cast<float>(x));
      out("double", x);
      out_long(x);
      out("cpp_bin_float_50", boost::multiprecision::cpp_bin_float_50(x));
   }
}
"""

types = {'float': (24, -149), 'double': (53, -1074), 'long_double': (64, -16445), 'cpp_bin_float_50': (168, -262000)}

rng = np.random.default_rng(seed)
xs = np.concatenate([
    rng.uniform(-80, 1, 300),
    rng.uniform(-745, -80, 100),
    rng.uniform(1, 50, 300),
    rng.uniform(50, 800, 100),
    10.0 ** rng.uniform(3, 30, 200),
    [-1000.0, -2.5, -1.0, 0.0, 1.0, 1.0000000000000002, 2.0, 708.0, 709.0, 710.0, 1e100, 1e300],
])

with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    (tmp / 'cli.cpp').write_text(source, encoding='utf-8')
    exe = tmp / 'cli.exe'
    subprocess.run(compiler + ['-std=c++17', '-O2', '-I' + str(here), str(tmp / 'cli.cpp'), '-o', str(exe)], check=True)
    lines = subprocess.run([str(exe)], input=''.join('%r\n' % float(v) for v in xs), capture_output=True, text=True, check=True).stdout.split('\n')


def reference(x):
    if x > arb(10) ** 6:
        w = x - x.log()
        for _ in range(12):
            w = arb((w - (w + w.log() - x) / (1 + 1 / w)).mid())
        return w
    return x.exp().lambertw()


def ulps(value, true, bits, low):
    if true == 0:
        return 0.0
    e = int(math.floor(float((abs(true).log() / arb(2).log()).mid())))
    unit = arb(2) ** max(e - bits + 1, low)
    return float((abs(arb(value) - true) / unit).mid())


rows = []
lines = [line for line in lines if line]
assert len(lines) == len(types) * len(xs)
for i, line in enumerate(lines):
    name, _, w = line.split()
    bits, low = types[name]
    d = float(xs[i // len(types)])
    if name == 'float':
        if abs(d) > float(np.finfo(np.float32).max):
            assert w == 'inf'
            continue
        d = float(np.float32(d))
    if name == 'long_double' and w.count(':') == 2:
        hi, lo, e = w.split(':')
        value = (arb(float(hi)) + arb(float(lo))) * arb(2) ** int(e)
        w = value.str(21, radius=False)
        rows.append((name, repr(d), w, ulps(value, reference(arb(d)), bits, low)))
    else:
        rows.append((name, repr(d), w, ulps(w, reference(arb(d)), bits, low)))

for d in xs:
    d = float(d)
    v = float(wrightomega(d))
    rows.append(('scipy_double', repr(d), repr(v), ulps(v, reference(arb(d)), 53, -1074)))

with open(here / 'check.csv', 'w', encoding='utf-8', newline='\n') as f:
    f.write('type,x,omega,error_ulp\n')
    for r in rows:
        f.write('%s,%s,%s,%.3f\n' % r)

for name in list(types) + ['scipy_double']:
    v = [r for r in rows if r[0] == name]
    e = np.array([r[3] for r in v])
    worst = v[int(e.argmax())]
    print('%-17s points %4d  median %.3f ulp  largest %.2f ulp at x = %.6g  above 2 ulp: %d' % (name, e.size, np.median(e), e.max(), float(worst[1]), (e > 2).sum()))

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
for ax, name, title in zip(axes, ('double', 'scipy_double'), ('wright_omega.hpp, double', 'scipy.special.wrightomega')):
    v = [r for r in rows if r[0] == name]
    ax.scatter([float(r[1]) for r in v], [r[3] for r in v], s=6)
    ax.set_title(title)
    ax.set_ylabel('error in ulp')
    ax.set_xscale('symlog', linthresh=10)
    ax.set_xlim(-1e3, 1e31)
    ax.grid(alpha=0.3)
axes[1].set_xlabel('x')
png = here.parents[1] / 'docs' / 'assets' / 'wright_omega' / 'error.png'
png.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(png, dpi=130)
