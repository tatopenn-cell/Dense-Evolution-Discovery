import sys, collections, time
from flint import acb, arb, ctx
pts = {int(l.split()[0]): list(map(float, l.split()[1:])) for l in open(sys.argv[1])}
out = collections.defaultdict(dict)
for l in open(sys.argv[2]):
    p = l.split(); out[int(p[0])][int(p[1])] = p[3:]
tol = [0.25*(2.0**-23)**0.6, 0.25*(2.0**-52)**0.6, 0.25*(2.0**-63)**0.6]
lim = [(arb('1.18e-38'), arb('3.4e38')), (arb('2.23e-308'), arb('1.79e308')), (arb('1e-4900'), arb('1e4900'))]
c = [collections.Counter() for _ in range(3)]; worst = [0.0] * 3; t0 = time.time(); skipped = 0
for i, (zr, zi, sr, si, a) in pts.items():
    if time.time() - t0 > 1700: skipped += 1; continue
    for prec in (300, 900, 2400):
        ctx.prec = prec
        v = acb(zr, zi).lerch_phi(acb(sr, si), acb(a))
        if v.is_finite() and float(v.rad().log()) < float(abs(v).mid().log()) - 46: break
    else: skipped += 1; continue
    ctx.prec = 300; m = abs(v).mid()
    for t in range(3):
        if not (m > lim[t][0] and m < lim[t][1]): continue
        c[t]['range'] += 1
        if i in out[t]:
            x, y = out[t][i]; e = float((abs(acb(arb(x), arb(y)) - v) / abs(v)).mid()); c[t]['answered'] += 1; worst[t] = max(worst[t], e)
            if e > tol[t]: c[t]['wrong'] += 1
print('points %d, without a reference %d' % (len(pts), skipped))
for t, nm in enumerate(['float', 'double', 'long double']): print('%-11s in range %5d | answered %5d | above tolerance %d | worst %.1e' % (nm, c[t]['range'], c[t]['answered'], c[t]['wrong'], worst[t]))
