import csv
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = pathlib.Path(__file__).resolve().parent
rows = []
for seed in (1, 3):
    with open(here / ('check_%d.csv' % seed), encoding='utf-8') as f:
        rows += [r for r in csv.DictReader(f) if r['top'] == '100']
x = np.array([float(r['re_z']) for r in rows])
y = np.array([float(r['im_z']) for r in rows])
digits = np.array([int(r['digits']) for r in rows])

fig, axes = plt.subplots(1, 2, figsize=(10, 6.4), sharey=True)
for ax, key, title in zip(axes, ('scipy_error', 'error'), ('SciPy 1.18.1', 'hyp2f1_ring.hpp')):
    e = np.array([float(r[key]) for r in rows])
    ok = np.isfinite(e)
    v = np.log10(np.clip(np.nan_to_num(e, nan=1.0), 1e-17, 1e2))
    for mask, marker in ((ok & ((key == 'scipy_error') | (digits == 16)), 'o'), (ok & (key == 'error') & (digits == 50), '^')):
        s = ax.scatter(x[mask], y[mask], c=v[mask], marker=marker, s=18, cmap='turbo', vmin=-16, vmax=2)
    if key == 'error':
        ax.scatter(x[~ok], y[~ok], c='black', marker='x', s=40)
    t = np.linspace(-1.2, 1.2, 200)
    ax.plot(np.cos(t), np.sin(t), color='gray', lw=0.8)
    ax.set_title(title)
    ax.set_xlabel('Re z')
    ax.set_aspect('equal')
axes[0].set_ylabel('Im z')
fig.colorbar(s, ax=axes, shrink=0.8, label='log10 of the relative error (clipped at 2)')
out = here.parents[1] / 'docs' / 'assets' / 'hyp2f1_ring' / 'error_map.png'
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=130, bbox_inches='tight')
