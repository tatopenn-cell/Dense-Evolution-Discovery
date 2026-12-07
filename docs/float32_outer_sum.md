# Exact and faster float32 sums over outer axes

Summing a large float32 array over its outer axes in NumPy can stop at 16,777,216. This page shows the problem, why it happens, and a small C loop that gives the exact answer in less time. It is a prototype: it is not part of NumPy.

## Step 1: see the problem

An accumulator that starts at 2^24 and receives 1000 ones should end at 16,778,216. The two arrays below hold the same values and differ only in memory order.

```python
import numpy as np

a = np.ones((1000, 15), dtype=np.float32)
s = np.float32(2**24)
print(np.add.reduce(a, axis=0, initial=s)[0])
print(np.add.reduce(np.asfortranarray(a), axis=0, initial=s)[0])
```

It prints `1.6777216e+07` and then `1.6778216e+07`, that is 16,777,216 and 16,778,216. A float32 has 24 bits of precision, so `16777216 + 1` is again `16777216`: adding one value at a time stops growing there.

## Step 2: why the memory order matters

NumPy walks an array in the order it lies in memory. When the reduced axis is the contiguous one, the inner loop runs along it and uses pairwise summation. When the reduced axis is an outer one, the inner loop runs along the kept axis and adds one row at a time into the output, in float32. This is the case reported in [numpy#8869](https://github.com/numpy/numpy/issues/8869).

## Step 3: the answer available today

Ask for a float64 accumulator.

```python
import numpy as np

a = np.ones((17_200_000, 2), dtype=np.float32)
print(a.sum(axis=0))
print(a.sum(axis=0, dtype=np.float64))
```

It is exact, and on the machine of the results below it is slower than the float32 sum.

## Step 4: a C loop that is exact and faster

The loop walks the outer rows once, keeps one `double` for every output value, and converts to float32 only at the end.

```c
#include <stdlib.h>
#include <string.h>
void npy_strided_outer_sum_f32(const char * restrict src_base, char * restrict dst_base,
        long n_outer, long n_inner, long outer_stride_bytes, long inner_src_stride_bytes,
        long inner_dst_stride_bytes, int add_to_existing)
{
    if (n_outer <= 0 || n_inner <= 0) { return; }
    double stack_acc[512];
    double *acc = (n_inner <= 512) ? stack_acc : (double *)malloc((size_t)n_inner * sizeof(double));
    if (acc == NULL) { return; }
    if (add_to_existing) {
        for (long j = 0; j < n_inner; ++j) {
            const float *d_ptr = (const float *)(dst_base + j * inner_dst_stride_bytes);
            acc[j] = (double)(*d_ptr);
        }
    }
    else { memset(acc, 0, (size_t)n_inner * sizeof(double)); }
    if (inner_src_stride_bytes == (long)sizeof(float)) {
        for (long i = 0; i < n_outer; ++i) {
            const float * restrict row = (const float *)(src_base + i * outer_stride_bytes);
            for (long j = 0; j < n_inner; ++j) { acc[j] += (double)row[j]; }
        }
    }
    else {
        for (long i = 0; i < n_outer; ++i) {
            const char *row = src_base + i * outer_stride_bytes;
            for (long j = 0; j < n_inner; ++j) {
                acc[j] += (double)(*(const float *)(row + j * inner_src_stride_bytes));
            }
        }
    }
    for (long j = 0; j < n_inner; ++j) {
        float *d_ptr = (float *)(dst_base + j * inner_dst_stride_bytes);
        *d_ptr = (float)acc[j];
    }
    if (acc != stack_acc) { free(acc); }
}
```

The function must receive the whole reduction in one call. Called once for each row, it converts to float32 after every row and stops at 16,777,216 like the current path.

## Results

Linux x86_64 (Kaggle), NumPy 2.1.3, gcc, float32 arrays of ones, median of 5 runs after one warm-up run.

| Variant | `(4300000, 4, 15)`, `axis=(0, 1)` | `(17200000, 2)`, `axis=0` | Result |
|---|---:|---:|---|
| NumPy float32 | 485 ms | 309 ms | 16,777,216 (wrong) |
| NumPy `dtype=np.float64` | 755 ms | 413 ms | 17,200,000 |
| C `-O3` | 209 ms | 61 ms | 17,200,000 |
| C `-O3 -march=native` | 193 ms | 69 ms | 17,200,000 |

With the same function called once for each row, starting from 2^24 and adding 1000 rows, the result is 16,777,216 instead of 16,778,216.

## Details

### What is not covered

- Only C-contiguous input, only addition, only float32.
- Only 2 and 15 kept values; large kept sizes are not measured.
- One machine and one NumPy version for the timings. The wrong result of Step 1 also appears with NumPy 2.4.6.
- The function takes one outer stride, so several reduced axes must be contiguous.
- If the allocation for more than 512 kept values fails, the function returns without writing the output.
- It uses `long`, which has 32 bits on Windows; inside NumPy the type is `npy_intp`.

### What a NumPy patch would need

A fast path that covers the whole reduction, next to `try_reduce_contiguous` in `ufunc_object.c`, and not inside the per-block inner loop. It must keep the behaviour of `where`, `initial`, `out`, `keepdims` and of unaligned or non-contiguous input, or leave those cases to the current path.

### A variant that was dropped

A reduction in blocks with a float32 sum inside each block and a float64 total was also measured. It was less accurate than `dtype=np.float64` and slower than NumPy with 15 kept values, so it was not kept.

### The benchmark script

It needs Linux and gcc.

```python
import ctypes, subprocess, time, statistics, json, platform
import numpy as np

c_code = r"""
#include <stdlib.h>
#include <string.h>
void npy_strided_outer_sum_f32(const char * restrict src_base, char * restrict dst_base,
        long n_outer, long n_inner, long outer_stride_bytes, long inner_src_stride_bytes,
        long inner_dst_stride_bytes, int add_to_existing)
{
    if (n_outer <= 0 || n_inner <= 0) { return; }
    double stack_acc[512];
    double *acc = (n_inner <= 512) ? stack_acc : (double *)malloc((size_t)n_inner * sizeof(double));
    if (acc == NULL) { return; }
    if (add_to_existing) {
        for (long j = 0; j < n_inner; ++j) {
            const float *d_ptr = (const float *)(dst_base + j * inner_dst_stride_bytes);
            acc[j] = (double)(*d_ptr);
        }
    }
    else { memset(acc, 0, (size_t)n_inner * sizeof(double)); }
    if (inner_src_stride_bytes == (long)sizeof(float)) {
        for (long i = 0; i < n_outer; ++i) {
            const float * restrict row = (const float *)(src_base + i * outer_stride_bytes);
            for (long j = 0; j < n_inner; ++j) { acc[j] += (double)row[j]; }
        }
    }
    else {
        for (long i = 0; i < n_outer; ++i) {
            const char *row = src_base + i * outer_stride_bytes;
            for (long j = 0; j < n_inner; ++j) {
                acc[j] += (double)(*(const float *)(row + j * inner_src_stride_bytes));
            }
        }
    }
    for (long j = 0; j < n_inner; ++j) {
        float *d_ptr = (float *)(dst_base + j * inner_dst_stride_bytes);
        *d_ptr = (float)acc[j];
    }
    if (acc != stack_acc) { free(acc); }
}
"""
open("/tmp/f.c", "w").write(c_code)
libs = {}
for name, flags in [("O3", ["-O3"]), ("O3 native", ["-O3", "-march=native"])]:
    so = "/tmp/f_%s.so" % name.replace(" ", "_")
    subprocess.check_call(["gcc", *flags, "-shared", "-fPIC", "/tmp/f.c", "-o", so])
    lib = ctypes.CDLL(so)
    lib.npy_strided_outer_sum_f32.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_long] * 5 + [ctypes.c_int]
    libs[name] = lib

def csum(lib, a):
    flat = a.reshape(-1, a.shape[-1])
    assert flat.ctypes.data == a.ctypes.data
    out = np.zeros(flat.shape[1], dtype=np.float32)
    lib.npy_strided_outer_sum_f32(flat.ctypes.data, out.ctypes.data, flat.shape[0], flat.shape[1],
                                  flat.strides[0], flat.strides[1], out.strides[0], 0)
    return out

res = {"numpy": np.__version__, "cpu": platform.processor(), "cases": {}}
for shape in [(4_300_000, 4, 15), (17_200_000, 2)]:
    a = np.ones(shape, dtype=np.float32)
    ax = tuple(range(a.ndim - 1))
    n = int(np.prod(shape[:-1]))
    variants = {"numpy float32": lambda: a.sum(axis=ax),
                "numpy dtype=float64": lambda: a.sum(axis=ax, dtype=np.float64)}
    for k, lib in libs.items():
        variants["C " + k] = lambda lib=lib: csum(lib, a)
    rows = {}
    for name, f in variants.items():
        f()
        ts = []
        for _ in range(5):
            t = time.perf_counter(); o = f(); ts.append((time.perf_counter() - t) * 1000)
        rows[name] = [float(o[0]), statistics.median(ts), min(ts), max(ts)]
        print(shape, name, "result", float(o[0]), "expected", n, "median ms %.1f" % statistics.median(ts))
    res["cases"][str(shape)] = rows
    del a

lib = libs["O3"]
row = np.ones(15, dtype=np.float32)
dst = np.full(15, 2**24, dtype=np.float32)
for _ in range(1000):
    lib.npy_strided_outer_sum_f32(row.ctypes.data, dst.ctypes.data, 1, 15, 60, 4, 4, 1)
res["one_row_per_call"] = [float(dst[0]), 2**24 + 1000]
print("one row per call:", float(dst[0]), "expected", 2**24 + 1000)
print(subprocess.run(["lscpu"], capture_output=True, text=True).stdout[:600])
json.dump(res, open("result.json", "w"), indent=1)
```
