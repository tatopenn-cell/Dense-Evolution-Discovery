"""Reads the wave tables of the Lich engine (lich_engine.wasm) in a headless browser and checks them against the series.

usage: python measure.py <folder of the Lerch-soundsystem site> <output folder of the figure>
Needs numpy, matplotlib and playwright with chromium.
"""
import functools, http.server, socketserver, sys, threading

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from playwright.sync_api import sync_playwright

site, figures = sys.argv[1], sys.argv[2]
N = 1024


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


Handler.extensions_map = dict(Handler.extensions_map, **{'.wasm': 'application/wasm', '.js': 'text/javascript'})
server = socketserver.TCPServer(('127.0.0.1', 8791), functools.partial(Handler, directory=site))
threading.Thread(target=server.serve_forever, daemon=True).start()


def predicted(r, s, a, n):
    """z^k (a + k)^(-s), k = 1..n: the harmonics of Phi(r e^(i theta), s, a) - a^(-s)."""
    k = np.arange(1, n + 1)
    return r ** k * np.exp(-s * np.log(a + k))


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto('http://127.0.0.1:8791/index.html')
    page.wait_for_function('window.Module && Module._compute_slot && Module.HEAPF32')

    def table(slot, mode, r, s, a):
        out = page.evaluate('''([slot, mode, r, sr, si, ar, ai]) => {
            Module._compute_slot(slot, mode, r, sr, si, ar, ai);
            const get = q => Array.from(new Float32Array(Module.HEAPF32.buffer, q, 1024));
            return [get(Module._get_slot_L_ptr(slot)), get(Module._get_slot_R_ptr(slot))];
        }''', [slot, mode, r, s.real, s.imag, a.real, a.imag])
        return np.array(out[0]), np.array(out[1])

    rng = np.random.default_rng(2026)
    worst_amp = worst_neg = 0.0
    for _ in range(200):
        r = rng.uniform(0.3, 0.98)
        s = complex(rng.uniform(0.5, 4.0), rng.uniform(-10.0, 10.0))
        a = complex(rng.uniform(0.3, 4.0), rng.uniform(-1.0, 1.0))
        left, right = table(0, 0, r, s, a)
        spectrum = np.fft.fft(left + 1j * right) / N
        # the table holds the periodised series: harmonic k and k + N share a bin
        full = predicted(r, s, a, 40 * N)
        want = np.zeros(N, complex)
        np.add.at(want, np.arange(1, 40 * N + 1) % N, full)
        want[0] = 0.0
        scale = np.vdot(want, spectrum).real / np.vdot(want, want).real
        worst_amp = max(worst_amp, np.abs(spectrum - scale * want)[1:].max() / np.abs(scale * want).max())
        worst_neg = max(worst_neg, np.abs(spectrum[N // 2 + 1:]).max() / np.abs(spectrum).max())
    print('200 random (r, s, a), seed 2026, slot 0:')
    print('  largest difference of a complex harmonic from r^k (a+k)^-s, relative to the largest harmonic: %.2e' % worst_amp)
    print('  largest bin in the negative half of the spectrum of L + iR, relative to the largest harmonic:   %.2e' % worst_neg)

    cases = [('r = 0.94, s = 1.35, a = 1.4', 0.94, 1.35 + 0j, 1.4 + 0j),
             ('s = 1.35 + 4.5i, a = 1.4 + 0.4i', 0.94, 1.35 + 4.5j, 1.4 + 0.4j),
             ('r = 0.6, s = 1.35, a = 1.4', 0.6, 1.35 + 0j, 1.4 + 0j)]
    fig, ax = plt.subplots(len(cases), 2, figsize=(11, 8))
    for row, (name, r, s, a) in enumerate(cases):
        left, right = table(0, 0, r, s, a)
        x = np.arange(N) / N
        ax[row, 0].plot(x, left, label='left = Re')
        ax[row, 0].plot(x, right, label='right = Im')
        ax[row, 0].set_title(name, fontsize=10)
        ax[row, 0].set_xlabel('phase of one period')
        spectrum = np.abs(np.fft.fft(left + 1j * right) / N)[1:65]
        k = np.arange(1, 65)
        want = np.abs(predicted(r, s, a, 64))
        want *= spectrum[0] / want[0]
        ax[row, 1].semilogy(k, spectrum, 'o', ms=3, label='table')
        ax[row, 1].semilogy(k, want, lw=1, label='r^k |(a+k)^-s|')
        ax[row, 1].set_xlabel('harmonic k')
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures + '/tables.png', dpi=150)
    browser.close()
server.shutdown()
