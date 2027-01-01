"""Errors of mandelbrot_function_mittag_leffler_step::evaluate against ball arithmetic (FLINT), written to mittag_leffler_accuracy.csv.

The error of a value v with reference t is |v - t| / (1 + |t|). The points have |w| from 0.05 to 60, uniform in the logarithm,
any argument, |w|^(1/alpha) <= 300 and Re w^(1/alpha) <= 60, seed 1.

Usage: python mittag_leffler_check.py <directory that holds mandelbrot_function_mittag_leffler.h as mandelbrot/...> [compiler command]
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from flint import acb, arb, ctx

here = pathlib.Path(__file__).resolve().parent
include = pathlib.Path(sys.argv[1]).resolve()
compiler = sys.argv[2:] or ['g++']

source = r"""#include <mandelbrot/mandelbrot_function_mittag_leffler.h>
#include <cstdio>
#include <cstdlib>
int main(int, char** argv)
{
   const ckormanyos::mandelbrot::mandelbrot_function_mittag_leffler_step step(std::atof(argv[1]));
   double x, y;
   while (std::scanf("%lf %lf", &x, &y) == 2)
   {
      const auto v = step.evaluate({x, y});
      std::printf("%.17g %.17g\n", v.real(), v.imag());
   }
}
"""


def reference(a, w):
    ctx.prec = 300 + int(4 * abs(w) ** (1 / a))
    q = acb(w.real, w.imag)
    total, power, k = acb(0), acb(1), 0
    while True:
        term = power * acb(arb(a) * k + 1).rgamma()
        total += term
        if a * k > 3 * abs(w) ** (1 / a) + 60 and abs(term).mid() < arb('1e-30') * (1 + abs(total).mid()):
            return complex(float(total.real.mid()), float(total.imag.mid()))
        power *= q
        k += 1


with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    (tmp / 'cli.cpp').write_text(source, encoding='utf-8')
    exe = tmp / 'cli.exe'
    subprocess.run(compiler + ['-std=c++17', '-O2', '-I' + str(include), str(tmp / 'cli.cpp'), '-o', str(exe)], check=True)
    rows = []
    rng = np.random.default_rng(1)
    for a in (0.3, 0.5, 0.8, 0.95):
        points = []
        while len(points) < 400:
            r = float(np.exp(rng.uniform(np.log(0.05), np.log(60.0))))
            w = r * np.exp(1j * rng.uniform(-np.pi, np.pi))
            if abs(w) ** (1 / a) <= 300 and (w ** (1 / a)).real <= 60:
                points.append(complex(w))
        out = subprocess.run([str(exe), repr(a)], input=''.join('%r %r\n' % (w.real, w.imag) for w in points),
                             capture_output=True, text=True, check=True).stdout.split('\n')
        errors = []
        for w, line in zip(points, out):
            x, y = (float(s) for s in line.split())
            t = reference(a, w)
            errors.append(abs(complex(x, y) - t) / (1 + abs(t)))
        e = np.array(errors)
        assert np.isfinite(e).all()
        rows.append('%s,%d,%.1e,%.1e,%.1e,%d' % (a, e.size, np.median(e), np.quantile(e, 0.99), e.max(), (e > 1e-8).sum()))
        print(rows[-1], flush=True)
with open(here / 'mittag_leffler_accuracy.csv', 'w', encoding='utf-8', newline='\n') as f:
    f.write('alpha,points,median,quantile_99,largest,above_1e-8\n' + '\n'.join(rows) + '\n')
