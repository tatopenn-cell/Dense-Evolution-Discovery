"""Compares hyp2f1_ring.hpp with Arb and SciPy on random points of the ring 0.9 <= |z| <= 1.1, |1 - z| < 1.

a, b, c are uniform in [-top, top], 200 points for each top = 5, 30, 100.
Usage: python check.py <seed> [compiler command]
"""
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
from flint import acb, ctx
from scipy.special import hyp2f1

here = pathlib.Path(__file__).resolve().parent
seed = int(sys.argv[1])
compiler = sys.argv[2:] or ['g++']

source = r"""#include "hyp2f1_ring.hpp"
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <complex>
#include <cstdio>
int main()
{
   using wide = boost::multiprecision::number<boost::multiprecision::cpp_bin_float<50>, boost::multiprecision::et_off>;
   struct wide_complex
   {
      wide re, im;
      wide_complex(const wide& x, const wide& y) : re(x), im(y) {}
      wide real() const { return re; }
      wide imag() const { return im; }
   };
   double a, b, c, x, y;
   while (std::scanf("%lf %lf %lf %lf %lf", &a, &b, &c, &x, &y) == 5)
   {
      hyp2f1_ring::route used = hyp2f1_ring::route::none;
      try
      {
         const auto v = hyp2f1_ring::hyp2f1(a, b, c, std::complex<double>(x, y), boost::math::policies::policy<>(), &used);
         std::printf("%.17g %.17g %d 16\n", v.real(), v.imag(), static_cast<int>(used));
      }
      catch (const boost::math::evaluation_error&)
      {
         try
         {
            const auto v = hyp2f1_ring::hyp2f1(wide(a), wide(b), wide(c), wide_complex(wide(x), wide(y)), boost::math::policies::policy<>(), &used);
            std::printf("%.17g %.17g %d 50\n", static_cast<double>(v.re), static_cast<double>(v.im), static_cast<int>(used));
         }
         catch (const boost::math::evaluation_error&) { std::printf("0 0 4 0\n"); }
      }
   }
}
"""


def arb(a, b, c, z):
    for prec in (100, 300, 1000, 3000):
        ctx.prec = prec
        v = acb(z.real, z.imag).hypgeom_2f1(acb(a), acb(b), acb(c))
        if v.is_finite() and v.rel_accuracy_bits() > 60:
            return complex(float(v.real.mid()), float(v.imag.mid()))
    return None


rng = np.random.default_rng(seed)
points = []
for top in (5, 30, 100):
    n = 0
    while n < 200:
        a, b, c = (float(v) for v in rng.uniform(-top, top, 3))
        r, t = rng.uniform(0.9, 1.1), rng.uniform(-np.pi / 3, np.pi / 3)
        z = complex(r * np.cos(t), r * np.sin(t))
        if abs(1 - z) >= 1:
            continue
        n += 1
        points.append((top, a, b, c, z))

with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    (tmp / 'cli.cpp').write_text(source, encoding='utf-8')
    exe = tmp / 'cli.exe'
    subprocess.run(compiler + ['-std=c++17', '-O2', '-I' + str(here), str(tmp / 'cli.cpp'), '-o', str(exe)], check=True)
    start = time.time()
    out = subprocess.run([str(exe)], input=''.join('%r %r %r %r %r\n' % (a, b, c, z.real, z.imag) for _, a, b, c, z in points),
                         capture_output=True, text=True, check=True).stdout.split('\n')
    spent = time.time() - start

rows = []
for (top, a, b, c, z), line in zip(points, out):
    x, y, used, digits = line.split()
    true = arb(a, b, c, z)
    if true is None or true == 0 or not np.isfinite(true):
        continue
    s = abs(complex(hyp2f1(a, b, c, z)) - true) / abs(true)
    e = abs(complex(float(x), float(y)) - true) / abs(true) if int(digits) else float('nan')
    rows.append((top, a, b, c, z, s, e, int(used), int(digits)))

with open(here / ('check_%d.csv' % seed), 'w', encoding='utf-8', newline='\n') as f:
    f.write('top,a,b,c,re_z,im_z,scipy_error,error,route,digits\n')
    for r in rows:
        f.write('%d,%r,%r,%r,%r,%r,%.2e,%.2e,%d,%d\n' % (r[0], r[1], r[2], r[3], r[4].real, r[4].imag, r[5], r[6], r[7], r[8]))
for top in (5, 30, 100):
    v = [r for r in rows if r[0] == top]
    answered = [r for r in v if r[8]]
    print('top %3d  points %3d  scipy above 1e-10: %3d  answered %3d  above 1e-10: %d  largest %.1e  refused %d  in double: %d  with cpp_bin_float_50: %d' % (
        top, len(v), sum(not r[5] <= 1e-10 for r in v), len(answered), sum(not r[6] <= 1e-10 for r in answered),
        max(r[6] for r in answered), len(v) - len(answered), *(sum(r[8] == d for r in answered) for d in (16, 50))))
print('routes (series z, Euler, 1-z, 1/z):', [sum(r[7] == i and r[8] > 0 for r in rows) for i in range(4)])
print('C++ time for all points: %.1f s' % spent)
print('SciPy wrong points answered in double: %d of %d' % (sum(r[8] == 16 and not r[5] <= 1e-10 for r in rows), sum(not r[5] <= 1e-10 for r in rows)))
