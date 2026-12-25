import math, random, struct, subprocess, sys
from flint import arb, acb, ctx

ctx.prec = 600
f32 = lambda x: struct.unpack('f', struct.pack('f', x))[0]
ulp = lambda x: math.ulp(abs(f32(x))) * 2.0 ** 29
rng = random.Random(1757)
pts = [(f32(rng.uniform(-30, -3)), f32(rng.uniform(0.5, 1.5))) for _ in range(1000)]
pts.append((f32(-26.4449997), f32(1.00750005)))
out = subprocess.run([sys.argv[1], 'ref', '1', '1'], input=''.join('%.17g %.17g\n' % p for p in pts), capture_output=True, text=True, check=True).stdout
rows = [l.split() for l in out.splitlines() if len(l.split()) == 2 and l.split()[1] in ('0', '1')]
assert len(rows) == len(pts), (len(rows), out[:500])
worst = {0: (0.0, None), 1: (0.0, None)}
count = {0: 0, 1: 0}
for (s, a), (v, fb) in zip(pts, rows):
    z = acb(arb(s)).zeta(acb(arb(a))).real
    assert float(z.rad()) < 1e-30 * max(1.0, abs(float(z.mid())))
    d = float((arb(float(v)) - z).abs_upper()) / ulp(float(z.mid()))
    count[int(fb)] += 1
    if d >= worst[int(fb)][0]:
        worst[int(fb)] = (d, (s, a))
for k, name in ((0, 'Padua interpolant'), (1, 'direct fallback')):
    print('%-18s %4d points, largest difference from Arb %.3g float ulp at %s' % (name, count[k], *worst[k]))
s, a = pts[-1]
print('the quoted point: Arb', acb(arb(s)).zeta(acb(arb(a))).real.str(12, radius=False), ' Padua reference', rows[-1][0])
