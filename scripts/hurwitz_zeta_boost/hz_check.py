import sys, collections, math
from flint import acb, arb, ctx
seed = sys.argv[1]
pts = {}
for l in open('points_%s.txt' % seed):
    p = l.split(); pts[int(p[0])] = (p[1], *map(float, p[2:]))
eps = {'f': 2.0**-23, 'd': 2.0**-52, 'l': 2.0**-63, 'q': 2.0**-112, 'm': 10.0**-49, 'h': 10.0**-99}
ref = {}
absval = {}
ctx.prec = 700
for i, (dom, sr, si, ar, ai) in pts.items():
    s = acb(sr, si); a = acb(ar, ai)
    h = arb(2) ** -100
    z = s.zeta(a); zs = ((s + h).zeta(a) - (s - h).zeta(a)) / (2 * h); za = -s * (s + 1).zeta(a)
    kappa = float(((abs(s) * abs(zs) + abs(a) * abs(za)) / abs(z)).mid())
    ref[i] = (z, kappa)
    absval[i] = float(abs(z).mid().log()) / math.log(10)
out = open('stats_%s.txt' % seed, 'w')
for t in 'fdlqmh':
    for l in open('o_%s_%s.txt' % (t, seed)):
        p = l.split(); i = int(p[1]); ok = p[2] == '1'
        dom = pts[i][0]; z, kappa = ref[i]
        if not ok: out.write('%s %s %s 0 0 0 %.4f\n' % (t, dom, i, absval[i])); continue
        e = float((abs(acb(arb(p[3]), arb(p[4])) - z) / abs(z)).mid()) if True else 0
        out.write('%s %s %d 1 %.6e %.6e %.4f\n' % (t, dom, i, e, kappa, absval[i]))
