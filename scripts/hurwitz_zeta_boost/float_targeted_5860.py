import math, random, struct
R = random.Random(5860)
f32 = lambda x: struct.unpack('f', struct.pack('f', x))[0]
lu = lambda lo, hi: math.exp(R.uniform(math.log(lo), math.log(hi)))
with open('points_5860.txt', 'w') as f:
    for i in range(2000):
        f.write('%d float_negative %r %r %r %r\n' % (i, f32(R.uniform(-36, -20)), f32(R.uniform(-45, 45)), f32(lu(0.5, 8)), 0.0))
