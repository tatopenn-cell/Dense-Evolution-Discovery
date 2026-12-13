"""Parseval shearlets in 3D in the Fourier domain, with the 2D factorisation of the directional windows and a dynamic crop of every
window to a 5-smooth box (scipy.fft.next_fast_len), and the same transform without the crop on the whole cube.

    python shearlet3d.py --sizes 32,48,64 --repeat 2

The frame is the Parseval frame of Guo and Labate (the squares of the windows add up to 1), with the Meyer-type window of the
script it comes from. `blocks(n, j, crop)` yields, for every window, the slices of the box in the cube and the window on the box;
`analysis` gives the coefficients ifftn(v * psi) (orthonormal), `synthesis` adds psi * fftn(c) back.
"""

import argparse
import time
import tracemalloc

import numpy as np
import scipy.fft as sfft


def meyer_step(x):
    x = np.clip(x, 0.0, 1.0)
    nu = (x**4) * (35.0 - 84.0 * x + 70.0 * (x**2) - 20.0 * (x**3))
    return np.sin(0.5 * np.pi * nu)


def directional_windows_2d(s_2d, k_dirs, overlap=0.25, bound=1.25):
    if k_dirs == 1:
        return [np.ones_like(s_2d)]
    edges = np.linspace(-bound, bound, k_dirs + 1)
    w_half = overlap * (2.0 * bound / k_dirs)
    wins = []
    for k in range(k_dirs):
        left, right = edges[k], edges[k + 1]
        left_env = np.ones_like(s_2d) if k == 0 else meyer_step((s_2d - (left - w_half)) / (2.0 * w_half))
        right_env = np.ones_like(s_2d) if k == k_dirs - 1 else np.sqrt(np.maximum(0.0, 1.0 - meyer_step((s_2d - (right - w_half)) / (2.0 * w_half)) ** 2))
        wins.append(left_env * right_env)
    return wins


def fast_len_slice(c_min, c_max, n):
    length = int(c_max - c_min + 1)
    flen = sfft.next_fast_len(length)
    if flen >= n:
        return slice(0, n)
    start = max(0, min(n - flen, int(c_min) - (flen - length) // 2))
    return slice(start, start + flen)


def setup(n, j_max):
    f1d = np.fft.fftshift(np.fft.fftfreq(n) * 2.0)
    fa, fb = np.meshgrid(f1d, f1d, indexing="ij")
    aa, ab = np.abs(fa) + 1e-12, np.abs(fb) + 1e-12
    t_ab = meyer_step((ab / aa - 0.8) / 0.4)
    s_ab = fb / np.where(aa > 1e-8, fa, 1.0)
    cx = np.sqrt(np.maximum(0.0, (1.0 - t_ab[:, :, None] ** 2) * (1.0 - t_ab[:, None, :] ** 2)))
    rem = np.sqrt(np.maximum(0.0, 1.0 - cx**2))
    cy = rem * np.sqrt(np.maximum(0.0, 1.0 - t_ab[None, :, :] ** 2))
    cz = rem * t_ab[None, :, :]
    fx, fy, fz = np.meshgrid(f1d, f1d, f1d, indexing="ij")
    r_inf = np.maximum(np.maximum(np.abs(fx), np.abs(fy)), np.abs(fz))
    r_edges = np.geomspace(0.125, 1.0, j_max + 1)
    return s_ab, (cx, cy, cz), r_inf, r_edges


def blocks(n, j_max, crop):
    s_ab, cones3, r_inf, r_edges = setup(n, j_max)
    full = tuple(slice(0, n) for _ in range(3))
    w_low = np.sqrt(np.maximum(0.0, 1.0 - meyer_step((r_inf - 0.75 * r_edges[0]) / (0.5 * r_edges[0])) ** 2))
    if crop:
        nz = np.where(w_low > 0)
        sl = tuple(fast_len_slice(c.min(), c.max(), n) for c in nz)
        yield sl, w_low[sl]
    else:
        yield full, w_low
    prev = w_low**2
    cones = [(cones3[0], 0, 1, 2), (cones3[1], 1, 0, 2), (cones3[2], 2, 0, 1)]
    for j in range(j_max):
        if j < j_max - 1:
            r_hi = r_edges[j + 1]
            nxt = np.sqrt(np.maximum(0.0, 1.0 - meyer_step((r_inf - 0.75 * r_hi) / (0.5 * r_hi)) ** 2)) ** 2
        else:
            nxt = np.ones_like(r_inf)
        w_band = np.sqrt(np.maximum(0.0, nxt - prev))
        prev = nxt
        k_dirs = 2**j
        wins = directional_windows_2d(s_ab, k_dirs)
        for c_mask, ax_d, ax_1, ax_2 in cones:
            base = w_band * c_mask
            if crop:
                nz_b = np.where(base > 0)
                sl_b = tuple(slice(int(c.min()), int(c.max()) + 1) for c in nz_b)
            else:
                sl_b = full
            base_sub = base[sl_b]
            nb = base_sub.shape
            for k1 in range(k_dirs):
                w1 = wins[k1][(sl_b[ax_d], sl_b[ax_1])]
                w1_3d = {(0, 1): w1[:, :, None], (1, 0): w1.T[:, :, None], (2, 0): w1.T[:, None, :]}[(ax_d, ax_1)]
                b1 = base_sub * w1_3d
                for k2 in range(k_dirs):
                    w2 = wins[k2][(sl_b[ax_d], sl_b[ax_2])]
                    w2_3d = {(0, 2): w2[:, None, :], (1, 2): w2[None, :, :], (2, 1): w2.T[None, :, :]}[(ax_d, ax_2)]
                    psi = b1 * w2_3d
                    p0 = np.flatnonzero(psi.any(axis=(1, 2)))
                    if len(p0) == 0:
                        continue
                    if crop:
                        p1 = np.flatnonzero(psi.any(axis=(0, 2)))
                        p2 = np.flatnonzero(psi.any(axis=(0, 1)))
                        sl_p = (fast_len_slice(p0[0], p0[-1], nb[0]), fast_len_slice(p1[0], p1[-1], nb[1]), fast_len_slice(p2[0], p2[-1], nb[2]))
                        sl_full = tuple(slice(sl_b[i].start + sl_p[i].start, sl_b[i].start + sl_p[i].stop) for i in range(3))
                        yield sl_full, psi[sl_p]
                    else:
                        yield full, psi


def to_fourier(vol):
    return np.fft.fftshift(sfft.fftn(vol, norm="ortho"))


def from_fourier(v):
    return sfft.ifftn(np.fft.ifftshift(v), norm="ortho").real


def roundtrip(vol, j_max, crop):
    v = to_fourier(vol)
    rec = np.zeros_like(v)
    count = 0
    for sl, psi in blocks(vol.shape[0], j_max, crop):
        c = sfft.ifftn(v[sl] * psi, norm="ortho")
        rec[sl] += psi * sfft.fftn(c, norm="ortho")
        count += 1
    out = from_fourier(rec)
    return np.linalg.norm(out - vol) / np.linalg.norm(vol), count


def analysis(vol, j_max, crop):
    v = to_fourier(vol)
    return [(sl, psi, sfft.ifftn(v[sl] * psi, norm="ortho")) for sl, psi in blocks(vol.shape[0], j_max, crop)]


def synthesis(items, shape):
    rec = np.zeros(shape, dtype=complex)
    for sl, psi, c in items:
        rec[sl] += psi * sfft.fftn(c, norm="ortho")
    return from_fourier(rec)


def keep_largest(arrays, m):
    mags = np.concatenate([np.abs(a).ravel() for a in arrays])
    if m >= mags.size:
        return [a for a in arrays]
    thr = np.partition(mags, mags.size - m)[mags.size - m]
    return [np.where(np.abs(a) >= thr, a, 0) for a in arrays]


def threshold_test(vol, j_max, frac, crop=True):
    n3 = vol.size
    m = int(round(frac * n3))
    items = analysis(vol, j_max, crop)
    n_coef = sum(c.size for _, _, c in items)
    kept = keep_largest([c for _, _, c in items], m)
    rec = synthesis([(sl, psi, k) for (sl, psi, _), k in zip(items, kept)], vol.shape)
    e_shear = np.linalg.norm(rec - vol) / np.linalg.norm(vol)
    v = sfft.fftn(vol, norm="ortho")
    vk = keep_largest([v], m)[0]
    e_four = np.linalg.norm(sfft.ifftn(vk, norm="ortho").real - vol) / np.linalg.norm(vol)
    en = sum(float((np.abs(c) ** 2).sum()) for _, _, c in items)
    m_own = int(round(frac * n_coef))
    kept2 = keep_largest([c for _, _, c in items], m_own)
    rec2 = synthesis([(sl, psi, k) for (sl, psi, _), k in zip(items, kept2)], vol.shape)
    e_own = np.linalg.norm(rec2 - vol) / np.linalg.norm(vol)
    return e_shear, e_four, n_coef, m, en / float((np.abs(v) ** 2).sum()), e_own, m_own


def make_volume(n):
    g = np.linspace(-1, 1, n)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)
    return np.exp(-8.0 * (r - 0.55) ** 2) + 0.5 * (r < 0.45).astype(float)


def timed(fn, repeat):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best * 1000.0, out


def peak_mb(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 2**20


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="32,48,64")
    ap.add_argument("--j", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--frac", type=float, default=0.02)
    a = ap.parse_args()
    for n in (int(x) for x in a.sizes.split(",")):
        vol = make_volume(n)
        t_c, (e_c, nb) = timed(lambda: roundtrip(vol, a.j, True), a.repeat)
        t_d, (e_d, _) = timed(lambda: roundtrip(vol, a.j, False), a.repeat)
        m_c = peak_mb(lambda: roundtrip(vol, a.j, True))
        m_d = peak_mb(lambda: roundtrip(vol, a.j, False))
        print("ROUNDTRIP N=%d J=%d windows=%d | cropped: %.0f ms, %.1f MiB, error %.2e | dense: %.0f ms, %.1f MiB, error %.2e | speed-up %.2f, memory ratio %.2f" % (n, a.j, nb, t_c, m_c, e_c, t_d, m_d, e_d, t_d / t_c, m_d / m_c), flush=True)
        e_s, e_f, n_coef, m, en, e_own, m_own = threshold_test(vol, a.j, a.frac)
        print("THRESHOLD N=%d keep %d coefficients (%.1f %% of N^3, %.2f %% of the %d shearlet coefficients, redundancy %.2f) | shearlet error %.3e | Fourier error %.3e | energy of coefficients over energy of the volume %.6f | shearlet error keeping %.0f %% of its own coefficients (%d): %.3e" % (n, m, 100 * a.frac, 100 * m / n_coef, n_coef, n_coef / vol.size, e_s, e_f, en, 100 * a.frac, m_own, e_own), flush=True)
