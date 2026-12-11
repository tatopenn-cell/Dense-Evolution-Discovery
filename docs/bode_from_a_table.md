# Bode diagrams from a table

A teaching note. A linear system is written as a table with one block per row, and the same table gives the exact diagrams, the straight-line approximation drawn by hand in a control course, and the resonance peaks. It does not compute anything that SciPy cannot: its use is to see each block and its asymptote.

Save the module at the end of this page as `bode_table.py`. Importing it adds `bode` to every pandas DataFrame.

## Step 1: describe the system and plot it

The system is 100 (1 + 0.5 s) / ( s (1 + 2 · 0.15 s/20 + (s/20)²) ).

```python
import numpy as np
import pandas as pd
import bode_table

df = pd.DataFrame(
    [["gain", "const", 100.0, np.nan], ["origin", "pole", 1, np.nan],
     ["real", "zero", 0.5, np.nan], ["complex2", "pole", 20.0, 0.15]],
    columns=["kind", "role", "value", "zeta"],
    index=["gain", "integrator", "zero", "resonant pole"])
df.bode.plot()
```

![Magnitude and phase of the system, exact curve and asymptotes, with dotted lines at 2 and 20 rad/s](assets/bode_from_table/bode.png)

Each row is a block: a gain, an integrator, a zero with time constant 0.5 s, and a pair of poles with natural frequency 20 rad/s and damping 0.15. The dotted lines mark the corner frequencies, where an asymptote changes slope.

## Step 2: the resonance peak

The straight lines cannot show the peak of an underdamped block.

```python
import numpy as np
import pandas as pd
import bode_table

df = pd.DataFrame(
    [["gain", "const", 100.0, np.nan], ["origin", "pole", 1, np.nan],
     ["real", "zero", 0.5, np.nan], ["complex2", "pole", 20.0, 0.15]],
    columns=["kind", "role", "value", "zeta"],
    index=["gain", "integrator", "zero", "resonant pole"])
print(df.bode.resonance_peaks().to_string(index=False))
```

It prints a resonance at 19.54 rad/s that rises 10.56 dB above the asymptote of the block. For the whole system the largest distance between the exact magnitude and the asymptotes is 10.60 dB, at 19.51 rad/s. The peak exists only when the damping is below 1/√2 in absolute value.

## Step 3: check against SciPy

The same table gives zeros, poles and gain.

```python
import numpy as np
import pandas as pd
import bode_table

df = pd.DataFrame(
    [["gain", "const", 100.0, np.nan], ["origin", "pole", 1, np.nan],
     ["real", "zero", 0.5, np.nan], ["complex2", "pole", 20.0, 0.15]],
    columns=["kind", "role", "value", "zeta"],
    index=["gain", "integrator", "zero", "resonant pole"])
from scipy import signal

r = df.bode.evaluate()
_, mag, phase = signal.bode(df.bode.to_zpk(), w=r["omega"].values)
print(np.abs(r["mag_db"] - mag).max(), np.abs(r["phase_deg"] - phase).max())
```

The two differences are of the order of 1e-14, in dB and in degrees.

## Step 4: why zeros and poles, and why decibels block by block

A system of order 30 is 15 resonant pairs. The table adds the decibels of each block, `scipy.signal.bode` with zeros, poles and gain (ZPK) multiplies the factors, and `scipy.signal.bode` with the expanded polynomials multiplies them out first. The largest error of the magnitude against a 200-digit reference (mpmath, with the exact binary64 inputs), in dB, on 500 frequencies from 1 rad/s (60 from 1 to 10000 rad/s for the last two rows), SciPy 1.15.3:

| Order | Damping | Largest magnitude (dB) | Gain of the ZPK form | The table, block by block | ZPK | Expanded polynomials |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0.05 | 714 | 1.7e+54 | 2.3e-13 | 1.1e-13 | 3.4e-08 |
| 60 | 0.05 | 837 | 8.9e+136 | 4.5e-13 | 1.1e-13 | 4.2e-01 |
| 30 | 1e-5 | 714 | 1.7e+54 | 9.1e-13 | 1.8e-12 | 8.3e-07 |
| 30 | 1e-12 | 714 | 1.7e+54 | 8.7e-13 | 1.1e-13 | 1.3e-06 |
| 120 | 0.01 | 3288 | inf | 1.8e-12 | nan | no result |
| 200 | 0.01 | 4258 | inf | 2.7e-12 | nan | no result |
| 2000 | 0.01 | 54614 | inf | 8.7e-11 | nan | not run |
| 10000 | 0.01 | 273022 | inf | 9.0e-10 | nan | not run |

Three things follow from the table.

- **Expanded polynomials lose digits.** At order 60 they are wrong by 0.42 dB, and at orders 120 and 200 they give no result. SciPy already offers the zeros-and-poles form, so this is not a reason to use the table.
- **The gain of the ZPK form overflows.** It is the product of the squares of all the natural frequencies, and it is larger than 1.8e+308 already at order 120 with these frequencies. SciPy then returns `nan` for the whole curve. The table never forms that product: each block is turned into decibels first, and the decibels are added. At order 10000 the largest magnitude is 273022 dB and the error is 9.0e-10 dB, about 3e-15 of the value (15 units in the last place of a double). It is small relative to the value, not microscopic in dB.
- **The rows of order 30 are ties.** The doubles near 714 dB are 1.1e-13 apart, so the differences of 1e-13 to 1e-12 between the table and ZPK are a few units in the last place. The table is closer in the row with damping 1e-5 and ZPK in the row with damping 1e-12; I did not look for the reason.

The program that prints the table is `bode_orders.py` in [scripts/bode_from_table](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/bode_from_table); it needs `numpy`, `scipy` and `mpmath`.

## Details

### The blocks

| kind | role | value | zeta |
|---|---|---|---|
| `gain` | `const` | the gain, not zero | |
| `origin` | `zero` or `pole` | multiplicity, a positive integer | |
| `real` | `zero` or `pole` | tau in 1 + s·tau, not zero; negative for a root in the right half plane | |
| `complex2` | `zero` or `pole` | natural frequency, positive | damping, may be negative |

A row that does not match the table raises `ValueError`.

### Limits

- The phase asymptote is the usual one: constant up to a tenth of the corner frequency, linear in the logarithm up to ten times it. It is far from the exact phase near a sharp resonance.
- With zero damping the magnitude is infinite at the natural frequency.
- A negative gain is drawn with a phase of -180 degrees; SciPy may report +180.

### The module

```python
"""Bode diagrams, exact and asymptotic, from a table of blocks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KINDS = {"gain": ("const",), "origin": ("zero", "pole"),
         "real": ("zero", "pole"), "complex2": ("zero", "pole")}


def _ramp(w, corner, top):
    """Asymptotic phase: 0 below corner/10, ``top`` above 10*corner, linear in log between."""
    return top * np.clip(np.log10(w / (0.1 * corner)) / 2.0, 0.0, 1.0)


@pd.api.extensions.register_dataframe_accessor("bode")
class BodeAccessor:
    """A linear time-invariant system as a table, one block per row.

    Columns ``kind``, ``role``, ``value``, ``zeta``:

    - ``gain`` / ``const``: the gain, not zero.
    - ``origin`` / ``zero`` or ``pole``: the multiplicity, a positive integer.
    - ``real`` / ``zero`` or ``pole``: the time constant tau of ``1 + s*tau``, not zero.
    - ``complex2`` / ``zero`` or ``pole``: the natural frequency, positive, with ``zeta``.
    """

    def __init__(self, df):
        self._df = df

    def _blocks(self):
        for name, row in self._df.iterrows():
            kind, role, val = row["kind"], row["role"], float(row["value"])
            zeta = float(row.get("zeta", np.nan))
            if kind not in KINDS:
                raise ValueError(f"{name}: unknown kind {kind!r}")
            if role not in KINDS[kind]:
                raise ValueError(f"{name}: role of {kind!r} must be one of {KINDS[kind]}, got {role!r}")
            if not np.isfinite(val) or val == 0:
                raise ValueError(f"{name}: value must be finite and not zero, got {val}")
            if kind == "origin" and (val < 0 or val != int(val)):
                raise ValueError(f"{name}: multiplicity must be a positive integer, got {val}")
            if kind == "complex2" and (val < 0 or not np.isfinite(zeta)):
                raise ValueError(f"{name}: complex2 needs a positive value and a finite zeta")
            sign = {"zero": 1.0, "pole": -1.0, "const": 0.0}[role]
            yield name, kind, sign, val, zeta

    def corner_frequencies(self):
        out = {}
        for name, kind, _, val, _ in self._blocks():
            if kind == "real":
                out[name] = 1.0 / abs(val)
            elif kind == "complex2":
                out[name] = val
        return pd.Series(out, name="omega_break", dtype=float)

    def resonance_peaks(self):
        """Peak of each second order block with ``0 < abs(zeta) < 1/sqrt(2)``."""
        rows = []
        for name, kind, sign, wn, zeta in self._blocks():
            z = abs(zeta)
            if kind != "complex2" or not 0.0 < z < 1.0 / np.sqrt(2.0):
                continue
            rows.append({"block": name, "omega_r": wn * np.sqrt(1.0 - 2.0 * z**2),
                         "peak_db": sign * 20.0 * np.log10(2.0 * z * np.sqrt(1.0 - z**2))})
        return pd.DataFrame(rows, columns=["block", "omega_r", "peak_db"])

    def to_zpk(self):
        """Zeros, poles and gain, as ``scipy.signal`` reads them."""
        zeros, poles, gain = [], [], 1.0
        for _, kind, sign, val, zeta in self._blocks():
            roots = zeros if sign > 0 else poles
            if kind == "gain":
                gain *= val
            elif kind == "origin":
                roots.extend([0j] * int(val))
            elif kind == "real":
                roots.append(-1.0 / val)
                gain *= val**sign
            else:
                d = np.lib.scimath.sqrt(zeta**2 - 1.0)
                roots.extend([val * (-zeta + d), val * (-zeta - d)])
                gain /= val ** (2 * sign)
        return np.array(zeros, dtype=complex), np.array(poles, dtype=complex), float(gain)

    def evaluate(self, omega=None):
        """Magnitude in dB and phase in degrees, exact and asymptotic, for ``omega > 0``."""
        w = np.logspace(-2, 3, 1200) if omega is None else np.asarray(omega, dtype=float)
        if np.any(w <= 0):
            raise ValueError("omega must be positive")
        mag, mag_a, ph, ph_a = (np.zeros_like(w) for _ in range(4))
        for _, kind, sign, val, zeta in self._blocks():
            if kind == "gain":
                m = 20.0 * np.log10(abs(val))
                p = 0.0 if val > 0 else -180.0
                mag, mag_a, ph, ph_a = mag + m, mag_a + m, ph + p, ph_a + p
            elif kind == "origin":
                m = sign * val * 20.0 * np.log10(w)
                p = sign * val * 90.0
                mag, mag_a, ph, ph_a = mag + m, mag_a + m, ph + p, ph_a + p
            else:
                if kind == "real":
                    corner, order, turn = 1.0 / abs(val), 1, np.sign(val)
                    term = 1.0 + 1j * w * val
                else:
                    corner, order, turn = val, 2, -1.0 if zeta < 0 else 1.0
                    term = 1.0 + 2j * zeta * w / val - (w / val) ** 2
                mag += sign * 20.0 * np.log10(np.abs(term))
                mag_a += sign * 20.0 * order * np.log10(np.maximum(w / corner, 1.0))
                ph += sign * np.degrees(np.unwrap(np.angle(term)))
                ph_a += sign * turn * _ramp(w, corner, 90.0 * order)
        return pd.DataFrame({"omega": w, "mag_db": mag, "mag_asymp_db": mag_a,
                             "phase_deg": ph, "phase_asymp_deg": ph_a})

    def plot(self, omega=None, title="Bode diagrams, exact and asymptotic"):
        r = self.evaluate(omega)
        ink, mute, surf = "#0b0b0b", "#52514e", "#fcfcfb"
        fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, dpi=160)
        fig.patch.set_facecolor(surf)
        panels = [("mag_db", "mag_asymp_db", "magnitude (dB)"), ("phase_deg", "phase_asymp_deg", "phase (deg)")]
        for ax, (exact, asymp, label) in zip(axes, panels):
            ax.set_facecolor(surf)
            ax.semilogx(r["omega"], r[exact], color="#2a78d6", lw=2, label="exact")
            ax.semilogx(r["omega"], r[asymp], color="#eb6834", lw=2, ls="--", label="asymptotic")
            for wb in self.corner_frequencies():
                ax.axvline(wb, color=mute, lw=1, ls=":")
            ax.set_ylabel(label, color=mute)
            ax.grid(which="major", color="#e4e3df", lw=0.8)
            ax.tick_params(colors=mute, length=0, which="both")
            for spine in ax.spines.values():
                spine.set_visible(False)
        bottom = axes[0].get_ylim()[0]
        for name, wb in self.corner_frequencies().items():
            axes[0].text(wb, bottom, f" {name} {wb:g} rad/s", rotation=90, va="bottom", ha="right",
                         fontsize=8, color=ink)
        axes[0].set_title(title, color=ink, loc="left", fontsize=11)
        axes[0].legend(frameon=False, fontsize=9, labelcolor=ink, loc="lower left")
        axes[1].set_xlabel("frequency (rad/s)", color=mute)
        fig.tight_layout()
        return fig, axes
```
