import cmath, math, random, struct, pickle
from flint import acb, arb, ctx
ctx.prec = 600
def f32(x): return struct.unpack('f', struct.pack('f', x))[0]
R = random.Random(int(__import__('sys').argv[1]))
lu = lambda lo, hi: math.exp(R.uniform(math.log(lo), math.log(hi)))
disk = lambda lo, hi: cmath.rect(lu(lo, hi), R.uniform(-math.pi, math.pi))
ss = lambda: complex(R.uniform(-4, 8), R.uniform(-8, 8))
D = [('inside', lambda: (disk(.05, .9), ss(), lu(.1, 20))), ('near_one', lambda: (1 + disk(.01, .4), complex(R.uniform(-4, 15), R.uniform(-8, 8)), lu(.2, 10))),
     ('circle', lambda: (disk(.95, 1.05), ss(), lu(.2, 10))), ('outside', lambda: (disk(1.2, 4), complex(R.uniform(-8, 12), R.uniform(-10, 10)), lu(.1, 40))),
     ('large_a', lambda: (disk(.3, 3), ss(), lu(20, 2000))), ('large_s', lambda: (disk(.3, 3), complex(R.uniform(2, 25), R.uniform(-15, 15)), lu(.5, 40)))]
P = []
for name, draw in D:
    n = 0
    while n < 500:
        z, s, a = draw()
        z = complex(f32(z.real), f32(z.imag)); s = complex(f32(s.real), f32(s.imag)); a = f32(a)
        v = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a))
        if not (v.is_finite() and float(abs(v).mid()) > 0 and float(v.rad()) < float(abs(v).mid()) * 1e-12 and float(v.rad()) <= 1e-20 * float(abs(v).mid())): continue
        P.append((name, z, s, a, v.real.str(30, radius=False), v.imag.str(30, radius=False))); n += 1
pickle.dump(P, open('pts_%s.pkl' % __import__('sys').argv[1], 'wb'))
