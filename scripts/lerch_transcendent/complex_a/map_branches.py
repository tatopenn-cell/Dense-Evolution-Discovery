import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
names = {0: 'refused', 1: 'direct series', 2: 'expansion in ln z', 3: 'Mellin-Barnes', 4: 'uniform, large a', 5: 'inversion (a = 1)', 6: 'inversion, general a', 7: 'Euler-Maclaurin', 8: 'truncated series', 9: 'transformation formula'}
colors = ['#d9d9d9', '#1f77b4', '#2ca02c', '#e377c2', '#9467bd', '#d62728', '#8c564b', '#bcbd22', '#ff7f0e', '#17becf']
cmap = ListedColormap(colors); norm = BoundaryNorm(np.arange(-0.5, 10.5, 1), cmap.N)
titles = ['s = 0.5', 's = 20 + 2i', 's = -12 + 4i', 's = 35 + 10i']
NR, NT = 60, 240
data = {}
for l in open(sys.argv[1]):
    k, r, th, b = l.split(); data.setdefault(int(k), []).append(int(b))
fig, axes = plt.subplots(2, 4, subplot_kw={'projection': 'polar'}, figsize=(21, 11.5))
used = set(); rs = np.linspace(-1.3, 1.3, NR + 1); ts = np.linspace(0, 2 * np.pi, NT + 1)
for k in range(8):
    ax = axes[k // 4][k % 4]; grid = np.array(data[k]).reshape(NR, NT)
    ax.pcolormesh(ts, rs, grid, cmap=cmap, norm=norm, shading='flat'); used |= set(np.unique(grid).tolist())
    ax.set_rorigin(-1.6); ax.set_rlim(-1.3, 1.3); ax.set_yticks([-1, 0, 1]); ax.set_yticklabels(['0.1', '1', '10'], fontsize=8); ax.set_xticks(np.radians([0, 90, 180, 270])); ax.tick_params(labelsize=8)
    ax.set_title('%s, a = %s\n%d of %d points answered' % (titles[k % 4], '2' if k < 4 else '2 + 1.5i', int((grid > 0).sum()), grid.size), fontsize=11, pad=14)
fig.legend(handles=[Patch(color=colors[b], label=names[b]) for b in sorted(used)], loc='lower center', ncol=len(used), fontsize=10, frameon=False)
fig.suptitle('Branch that answers lerch_phi in double, over the z plane (radius |z| from 0.05 to 20, logarithmic; angle arg z). Top: real a. Bottom: complex a', fontsize=13)
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.08, wspace=0.22, hspace=0.32); fig.savefig(sys.argv[2], dpi=100)
