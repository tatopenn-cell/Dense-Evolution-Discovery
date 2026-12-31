"""Table (modified_clenshaw.csv) and figure of docs/modified_clenshaw.md: errors of the values printed by measure.cpp against mpmath."""
import pathlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpmath import mp, mpf, mpc, legendre, chebyt, hermite, laguerre, besselj, jacobi, fsum, sqrt, exp, pi

mp.dps = 60
here = pathlib.Path(__file__).resolve().parent
val = {}
for line in open(sys.argv[1], encoding='utf-8'):
    p = line.split()
    if 'nan' in p[1] or 'inf' in p[1]:
        val[p[0]] = None
    else:
        val[p[0]] = mpc(mpf(p[1]), mpf(p[2])) if len(p) == 3 else mpf(p[1])


def series(f, n=60):
    return fsum(mpf(1.0 / (k + 1.0)) * f(k) for k in range(n + 1))


def err(v, r):
    return float(abs(v - r) / abs(r))


xm, xp, xj = mpf(-1.0 + 1e-14), mpf(1.0 - 1e-14), mpf(1.0 - 1e-13)
leg = series(lambda k: legendre(k, xm))
ref = {
    'legc': leg, 'legm': leg,
    'chp': series(lambda k: chebyt(k, xp)), 'chm': series(lambda k: chebyt(k, xm)),
    'her': series(lambda k: hermite(k, mpf('3.5'))), 'lag': series(lambda k: laguerre(k, 0, mpf(2.2))),
    'bes': series(lambda k: besselj(k, mpf('4.5'))), 'tur': series(lambda k: besselj(k, 12)),
    'bes30': series(lambda k: besselj(k, 30)), 'bes40': series(lambda k: besselj(k, 40)),
    'bes100': series(lambda k: besselj(k, 100)), 'bes0': series(lambda k: besselj(k, mpf(2.404825557695773))),
    'jac': series(lambda k: jacobi(k, mpf('1.5'), mpf('0.5'), xj)),
    'che': series(lambda k: chebyt(k, mpc(0.8, 0.4))),
    'tail': mpf(1e-300) * chebyt(100, 3) + mpf(1e100) * chebyt(40, 3),
}
with open(here / 'modified_clenshaw.csv', 'w', encoding='utf-8', newline='\n') as f:
    f.write('case,relative_error,abs_value\n')
    for name, r in ref.items():
        f.write('%s,%.2e,%s\n' % (name, err(val[name], r), mp.nstr(abs(r), 3)))
        print(name, '%.2e' % err(val[name], r), mp.nstr(abs(r), 3))



def hermite_functions(x, n):
    v = [exp(-x * x / 2) / sqrt(sqrt(pi))]
    v.append(sqrt(2) * x * v[0])
    for k in range(1, n):
        v.append(x * sqrt(mpf(2) / (k + 1)) * v[k] - sqrt(mpf(k) / (k + 1)) * v[k - 1])
    return v


with open(here / 'modified_clenshaw_hermite.csv', 'w', encoding='utf-8', newline='\n') as f:
    f.write('x,N,c_k,exact,classic_error,modified_error\n')
    for x in ('37.6', '38'):
        for n in (800, 2000):
            psi = hermite_functions(mpf(float(x)), n)
            for unit in (0, 1):
                r = fsum((mpf(1) if unit else mpf(1.0 / (k + 1.0))) * psi[k] for k in range(n + 1))
                e = []
                for kind in ('hfc', 'hfm'):
                    v = val['%s_%s_%d_%d' % (kind, x, n, unit)]
                    e.append('nan' if v is None else '%.1e' % err(v, r))
                row = '%s,%d,%s,%s,%s,%s' % (x, n, '1' if unit else '1/(k+1)', mp.nstr(r, 3), e[0], e[1])
                f.write(row + '\n')
                print(row)

with open(here / 'modified_clenshaw_log.csv', 'w', encoding='utf-8', newline='\n') as f:
    f.write('x,N,c_k,exact,log_error,plain_error\n')
    for x, n in ((38, 800), (40, 1200), (100, 6000), (100, 10000), (500, 130000)):
        psi = hermite_functions(mpf(x), n)
        for unit in (0, 1):
            r = fsum(psi) if unit else fsum(psi[k] * mpf(1.0 / (k + 1.0)) for k in range(n + 1))
            e = []
            for kind in ('lgl', 'lgp'):
                v = val['%s_%d_%d_%d' % (kind, x, n, unit)]
                e.append('nan' if v is None else '%.1e' % err(v, r))
            row = '%d,%d,%s,%s,%s,%s' % (x, n, '1' if unit else '1/(k+1)', mp.nstr(r, 3), e[0], e[1])
            f.write(row + '\n')
            print(row)

eps = [10.0 ** -e for e in range(1, 16)]
x, refc = 0.1, []
for i in range(1, 16):
    xx = mpf(1.0 - x)
    refc.append(series(lambda k: chebyt(k, xx), 80))
    x /= 10
ns = list(range(10, 111, 10))
refh = [series(lambda k: hermite(k, mpf('3.5')), n) for n in ns]
floor = 1e-17
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
for key, label, style in (('figc', 'classic Clenshaw', 'o--'), ('figm', 'modified', 's-')):
    a.loglog(eps, [max(err(val['%s%d' % (key, i + 1)], refc[i]), floor) for i in range(15)], style, label=label)
a.invert_xaxis()
a.set_title(r'Chebyshev series, $x = 1 - \varepsilon$, N = 80')
a.set_xlabel(r'$\varepsilon$')
for key, label, style in (('herc', 'classic Clenshaw', 'o--'), ('herm', 'modified', 's-')):
    b.semilogy(ns, [max(err(val['%s%d' % (key, n)], r), floor) for n, r in zip(ns, refh)], style, label=label)
b.set_title('Hermite series, x = 3.5')
b.set_xlabel('N')
for ax in (a, b):
    ax.set_ylabel('relative error (double against mpmath)')
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(here.parent.parent / 'docs' / 'assets' / 'modified_clenshaw_precision.png', dpi=150)
