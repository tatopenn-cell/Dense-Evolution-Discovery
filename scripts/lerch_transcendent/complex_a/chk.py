from flint import acb, arb, ctx
import time, collections, math
pts = {int(l.split()[0]): list(map(float, l.split()[1:])) for l in open('pts.txt')}
out = {(int(p[0]), int(p[1]), int(p[2])): p[3:] for p in (l.split() for l in open('out.txt'))}
tol = [0.25*(2.0**-23)**0.6, 0.25*(2.0**-52)**0.6, 0.25*(2.0**-63)**0.6]
lim = [(arb('1.18e-38'), arb('3.4e38')), (arb('2.23e-308'), arb('1.79e308')), (arb('1e-4900'), arb('1e4900'))]
t0 = time.time(); ref = {}
for real_a in (0, 1):
    for i, (zr, zi, sr, si, ar, ai) in pts.items():
        if time.time() - t0 > 450: break
        for prec in (300, 900, 2400):
            ctx.prec = prec
            v = acb(zr, zi).lerch_phi(acb(sr, si), acb(ar, 0 if real_a else ai))
            if v.is_finite() and float(v.rad().log()) < float(abs(v).mid().log()) - 46: ref[i, real_a] = v; break
print('references: complex a %d, real a %d of %d' % (sum(k[1] == 0 for k in ref), sum(k[1] == 1 for k in ref), len(pts)))
both = [i for i in pts if (i, 0) in ref and (i, 1) in ref]
for t, name in enumerate(['float', 'double', 'long double']):
    for real_a in (0, 1):
        n = ans = wrong = 0; worst = 0; br = collections.Counter(); miss = collections.Counter()
        for i in both:
            v = ref[i, real_a]; ctx.prec = 300; m = abs(v).mid()
            if not (m > lim[t][0] and m < lim[t][1]): continue
            n += 1
            if (t, i, real_a) not in out:
                r = abs(complex(*pts[i][:2])); miss['abs(z)<1' if r < 1 else 'abs(z)>1'] += 1; continue
            b, x, y = out[t, i, real_a]; ans += 1; br[b] += 1
            e = float((abs(acb(arb(x), arb(y)) - v)/abs(v)).mid())
            if e > tol[t]: wrong += 1; worst = max(worst, e)
        print('%-11s %-9s in range %4d | answered %4d (%.1f%%) | above tolerance %3d worst %.1e | refused %s' % (name, 'real a' if real_a else 'complex a', n, ans, 100.0*ans/max(n,1), wrong, worst, dict(miss)))
