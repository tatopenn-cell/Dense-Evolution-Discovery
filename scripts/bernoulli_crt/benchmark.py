"""Time and peak memory of both methods (exact integers in Python), for the m given on the command line.    python benchmark.py 100 250 500
The memory is the peak of tracemalloc, the allocations of Python objects during the call; the time is of one run, on one machine."""
import sys
import time
import tracemalloc

from bernoulli_crt import bernoulli_crt_exact, bernoulli_tangent_exact

for m in (int(x) for x in sys.argv[1:]):
    tracemalloc.start()
    t0 = time.perf_counter()
    n1, d1, primes = bernoulli_crt_exact(m)
    t_crt = time.perf_counter() - t0
    peak_crt = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    tracemalloc.start()
    t0 = time.perf_counter()
    n2, d2 = bernoulli_tangent_exact(m)
    t_tan = time.perf_counter() - t0
    peak_tan = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"m={m} B_{2 * m} numerator digits={len(str(abs(n1)))} primes={primes} equal={n1 == n2 and d1 == d2} "
          f"crt_s={t_crt:.2f} crt_KB={peak_crt / 1024:.1f} tangent_s={t_tan:.2f} tangent_KB={peak_tan / 1024:.1f} "
          f"memory_tangent_over_crt={peak_tan / peak_crt:.1f} time_crt_over_tangent={t_crt / t_tan:.1f}")
