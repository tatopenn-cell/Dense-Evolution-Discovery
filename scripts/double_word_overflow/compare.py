import math, sys
from collections import Counter
from fractions import Fraction as Q

info = {"f": (24, -126, 128), "d": (53, -1022, 1024)}
def val(s):
    return float.fromhex(s) if "0x" in s else float("nan" if "nan" in s else s)

kinds, worse, normal = Counter(), {}, 0
def kind_of(h, l):
    return "nan" if math.isnan(h) or math.isnan(l) else "inf" if math.isinf(h) else "zero" if h == 0 else "finite"
for a, b in zip(open(sys.argv[1]), open(sys.argv[2])):
    if a == b:
        continue
    old, new = a.split(), b.split()
    digits, emin, emax = info[old[0][0]]
    if not all(math.isfinite(val(old[i])) for i in range(1, 5)) or val(old[1]) == 0 or val(old[3]) == 0:
        continue
    x = Q(val(old[1])) + Q(val(old[2]))
    y = Q(val(old[3])) + Q(val(old[4]))
    e = x * y if old[0][1] == "*" else x / y
    ko, kn = kind_of(val(old[5]), val(old[6])), kind_of(val(new[5]), val(new[6]))
    big = abs(e) >= Q(2) ** (emax - 1)
    kinds[(old[0], "above max" if big else "within range", ko + " -> " + kn)] += 1
    if ko == kn == "finite":
        ulp = Q(2) ** (emin - digits + 1)
        do = abs(Q(val(old[5])) + Q(val(old[6])) - e) / ulp
        dn = abs(Q(val(new[5])) + Q(val(new[6])) - e) / ulp
        if dn > do:
            w = worse.setdefault(old[0], [Q(0), Q(0), Q(0)])
            w[0] = max(w[0], dn - do)
            w[1] = max(w[1], abs(e))
better, less = Counter(), Counter()
for a, b in zip(open(sys.argv[1]), open(sys.argv[2])):
    old, new = a.split(), b.split()
    if a == b or kind_of(val(old[5]), val(old[6])) != "finite":
        continue
    x = Q(val(old[1])) + Q(val(old[2]))
    y = Q(val(old[3])) + Q(val(old[4]))
    e = x * y if old[0][1] == "*" else x / y
    eo = abs(Q(val(old[5])) + Q(val(old[6])) - e)
    en = abs(Q(val(new[5])) + Q(val(new[6])) - e)
    better[old[0]] += en < eo
    less[old[0]] += en > eo
print("type and operation, range, change, count")
for k, n in sorted(kinds.items()):
    print("%s, %s, %s, %d" % (k[0], k[1], k[2], n))
for k in sorted(better):
    print("%s: more accurate in %d, less accurate in %d" % (k, better[k], less[k]))
for k, w in worse.items():
    print(k, "where worse: at most %.3g smallest subnormals more, largest |result| %.3g" % (float(w[0]), float(w[1])))
