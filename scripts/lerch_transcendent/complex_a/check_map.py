import math, collections, sys
from flint import acb, arb, ctx
tol = 0.25 * (2.0**-52)**0.6
S = [(0.5, 0), (20, 2), (-12, 4), (35, 10)]; A = [(2, 0)] * 4 + [(2, 1.5)] * 4
c = collections.Counter(); worst = collections.defaultdict(float); bad = []
names = {1: 'direct', 2: 'erdelyi', 3: 'mellin_barnes', 6: 'inversion_general', 7: 'euler_maclaurin', 8: 'truncated', 9: 'reflection', 5: 'inversion', 4: 'uniform'}
for l in open('map3.txt'):
    k, r, th, b, x, y = l.split(); k = int(k); b = int(b)
    if b == 0: continue
    z = complex(float(r) * math.cos(float(th)), float(r) * math.sin(float(th))); ctx.prec = 400
    v = acb(z.real, z.imag).lerch_phi(acb(*S[k % 4]), acb(*A[k]))
    e = float((abs(acb(arb(x), arb(y)) - v) / abs(v)).mid()); c[names[b]] += 1; worst[names[b]] = max(worst[names[b]], e)
    if e > tol: bad.append((k, float(r), float(th), names[b], e))
print('checked', sum(c.values()), 'points; above the tolerance', len(bad))
for n in c: print('  %-18s %4d points, worst %.1e' % (n, c[n], worst[n]))
for b in bad[:6]: print('  ABOVE', b)
