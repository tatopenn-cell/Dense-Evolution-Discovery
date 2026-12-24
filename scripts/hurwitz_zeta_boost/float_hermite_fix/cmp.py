import math, sys
from flint import acb, arb, ctx
ctx.prec = 400
t = sys.argv[1]; thr = float(sys.argv[2]); suffix = sys.argv[3]
for sd in ('5851', '5852', '5860'):
    pts = {}
    for l in open('points_%s.txt' % sd):
        p = l.split(); pts[int(p[0])] = tuple(map(float, p[2:]))
    for tag, name in (('before', 'o_%s_%s%s.txt' % (t, sd, '_up' if sd == '5860' and t == 'f' else '')), ('after', 'o_%s_%s_%s.txt' % (t, sd, suffix))):
        ans = wrong = 0
        for l in open(name):
            p = l.split(); i = int(p[1])
            z = acb.zeta(acb(pts[i][0], pts[i][1]), acb(pts[i][2], pts[i][3]))
            m = float(abs(z).mid().log()) / math.log(10)
            if not (-37.9 < m < 38.5) and t == 'f' or p[2] != '1': continue
            ans += 1
            if float((abs(acb(arb(p[3]), arb(p[4])) - z) / abs(z)).mid()) > thr: wrong += 1
        print(sd, tag, 'answered (in range)', ans, 'wrong', wrong)
