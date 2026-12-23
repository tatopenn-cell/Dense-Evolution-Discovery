"""Points of the Hurwitz zeta campaign: python gen.py SEED > points.txt. Columns: id domain Re s, Im s, Re a, Im a (exact floats).
Domains: moderate (Re s in [-5, 10], Im s in [-20, 20], Re a in [0.1, 20]), negative (Re s in [-30, 0), Im s in [-40, 40], Re a in [0.05, 50]),
large (Re s in [0, 100], Im s in [-100, 100], abs(s) <= 400, Re a in [0.1, 100]); each with a real and with a complex a (abs(Im a) in [0.05, 10])."""
import math, random, struct, sys
R = random.Random(int(sys.argv[1]))
f32 = lambda x: struct.unpack('f', struct.pack('f', x))[0]
lu = lambda lo, hi: math.exp(R.uniform(math.log(lo), math.log(hi)))
DOM = {'moderate': lambda: (R.uniform(-5, 10), R.uniform(-20, 20), lu(0.1, 20)), 'negative': lambda: (R.uniform(-30, 0), R.uniform(-40, 40), lu(0.05, 50)), 'large': lambda: (R.uniform(0, 100), R.uniform(-100, 100), lu(0.1, 100))}
i = 0
for name in DOM:
    for kind in ('real', 'complex'):
        for _ in range(250):
            sr, si, ar = DOM[name]()
            ai = 0.0 if kind == 'real' else R.choice((-1, 1)) * lu(0.05, 10)
            print(i, name + '_' + kind, repr(f32(sr)), repr(f32(si)), repr(f32(ar)), repr(f32(ai)))
            i += 1
