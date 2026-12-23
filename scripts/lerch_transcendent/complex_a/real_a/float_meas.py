import subprocess, pickle, sys, collections
from flint import acb, arb, ctx
ctx.prec = 600
P = pickle.load(open(sys.argv[1], 'rb'))
out = subprocess.run(['./m.exe'], input=''.join('%r %r %r %r %r\n' % (z.real, z.imag, s.real, s.imag, a) for _, z, s, a, _, _ in P), capture_output=True, text=True, check=True).stdout.split('\n')
tol = 0.25 * (2.0 ** -23) ** 0.6
c = collections.Counter(); worst = 0.0; bad = []
for i, (name, z, s, a, re_, im_) in enumerate(P):
    st, x, y = out[i].split(); ref = acb(arb(re_), arb(im_)); m = float(abs(ref).mid())
    where = 'below' if m < 1.17549e-38 else 'above_max' if m > 3.4028e38 else 'in'
    if st != 'ok': c[st + '/' + where] += 1; continue
    if where != 'in': c['ok/' + where] += 1; continue
    e = float((abs(acb(arb(x), arb(y)) - ref) / abs(ref)).mid()); c['ok/in'] += 1; worst = max(worst, e)
    if e > tol: c['WRONG'] += 1; bad.append((e, name, abs(z), abs(s), s.real, a, m))
print(dict(sorted(c.items())), 'worst %.1e' % worst)
for b in sorted(bad, reverse=True)[:8]: print('   err %.1e %s |z|=%.3f |s|=%.1f Re s=%.1f a=%.3g |Phi|=%.1e' % b)
