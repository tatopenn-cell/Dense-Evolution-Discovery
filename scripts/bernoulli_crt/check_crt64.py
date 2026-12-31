import subprocess, sys
from sympy import bernoulli

exe = sys.argv[1] if len(sys.argv) > 1 else './bernoulli_crt_64'
ms = list(range(1, 41)) + [50, 77, 100, 137, 250, 270, 333, 360, 420, 500, 504]
out = subprocess.run([exe, '--print'] + [str(m) for m in ms], capture_output=True, text=True).stdout.split('\n')
bad = n = 0
for line in out:
    if not line.startswith('RESULT'):
        continue
    _, m, num, den = line.split()
    m = int(m)
    n += 1
    b = bernoulli(2 * m)
    sign_ok = (b > 0) == (m % 2 == 1)
    if not (abs(int(b.p)) == int(num) and int(b.q) == int(den) and sign_ok):
        bad += 1
        print('MISMATCH m =', m)
print('checked', n, 'values of m; mismatches:', bad)
