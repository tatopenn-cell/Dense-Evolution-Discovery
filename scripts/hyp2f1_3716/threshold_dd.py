import sys
sys.path.insert(0, ".")
import numpy as np
import hyp2f1_3716 as H
from bench_3716 import exact, points, rel
for thr in (0.3, 0.5):
    for seed in (3716, 9999):
        f = 0; m = 0.0; n = 0
        for a, b, c, z in points(seed, 500):
            r = exact(a, b, c, z)
            v = H._connection(a, b, c, z) if abs(1 - z) <= thr else H._direct(a, b, c, z)
            e = rel(v, r); f += e > 1e-10; m = max(m, e); n += abs(1 - z) <= thr
        print(f"thr {thr} seed {seed}: pure double-double wrong {f}/500 (max {m:.1e}), points in connection branch {n}")
