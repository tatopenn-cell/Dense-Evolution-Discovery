"""Figure 8 of docs/dynamic_vacuum_pressure_theory.md: the applications of sections 11.1, 11.2, 11.4 and 11.6 that survive, computed from scratch.

    python scripts/dvpt/generate_applications_summary.py [output.png]

Five panels, English labels, no fitted number:
  (a) 11.1  f(r) of Schwarzschild and of the arithmetic metric f = 1 - 2 G M r / (r^2 + l^2), l^2 = G / pi (alpha = 1), in Planck units, M = 3 m_P.
  (b) 11.1  the shadow angle of M87*: 3 sqrt(3) G M / (c^2 D) for Schwarzschild and for the arithmetic metric (critical impact parameter by mpmath at 300 digits),
            against the EHT band 21.0 +- 1.5 microarcseconds.
  (c) 11.6  the Regge-Wheeler potential for the Hayward-type metric with the cosh regulator l(r) = l0 / cosh((r/l0)^2), l0 = 0.1 r_s: its relative difference from
            Schwarzschild, and the shift of the fundamental frequency (first-order WKB at the peak of the potential), by mpmath. It is zero outside the core.
  (d) 11.2  the bounce a(t) = a0 / cosh((t/tau)^n)^(1/2).
  (e) 11.4  the Coulomb potential -q/r and -q/sqrt(r^2 + l0^2).
The neutron stars of 11.3 are in Figure 9.  The numbers printed on the standard output are the ones quoted in the text.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

mp.mp.dps = 300
OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/assets/dynamic_vacuum_pressure_theory/applications_summary.png"

G, C, MSUN, MPC = 6.67430e-11, 299792458.0, 1.98847e30, 3.0856775814913673e22
MPLANCK = 2.176434e-8  # kg
UAS = 180.0 / np.pi * 3600.0 * 1e6  # radians to microarcseconds

fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))

# (a) the metric function, Planck units G = c = hbar = 1
M = 3.0
l2 = 1.0 / np.pi
r = np.linspace(0.03, 25.0, 2000)
fS = 1 - 2 * M / r
fZ = 1 - 2 * M * r / (r * r + l2)
a = ax[0, 0]
a.plot(r, np.clip(fS, -6, 2), color="0.4", lw=2, label="Schwarzschild")
a.plot(r, fZ, color="teal", lw=2, label=r"arithmetic, $\ell_\zeta^2 = G/\pi$")
a.axhline(0, color="k", lw=0.5)
a.set_ylim(-6, 1.3)
a.set_xlabel(r"$r$ [$\ell_P$]")
a.set_ylabel(r"$f(r)$")
a.set_title(r"(a) Metric function, $M = 3\,m_P$ (11.1)")
a.legend(loc="center right", fontsize=9)
disc =M * M - l2
rp, rm = M + np.sqrt(disc), M - np.sqrt(disc)
Mext = np.sqrt(l2)
a.text(0.04, 0.05, "horizons: %.3f and %.3f $\\ell_P$\nextremal mass $M_*$ = $\\ell_\\zeta/\\sqrt{G}$ = %.3f $m_P$\nf(0) = 1 (regular core)" % (rm, rp, Mext), transform=a.transAxes, fontsize=8.5, va="bottom")
print("(a) horizons for M = 3 m_P: r- = %.4f, r+ = %.4f ell_P; extremal mass M_* = %.4f m_P" % (rm, rp, Mext))
Msol = MSUN / MPLANCK  # solar mass in Planck masses
r_plus_sol = 2 * Msol
print("(a) relative correction at the horizon of a solar-mass black hole, l^2 / r_+^2 = %.2e" % ((1 / np.pi) / r_plus_sol**2))

# (b) the shadow of M87*
Mbh, D = 6.5e9 * MSUN, 16.8 * MPC
theta_S = 3 * np.sqrt(3) * G * Mbh / (C**2 * D) * UAS
Mp = mp.mpf(Mbh / MPLANCK)  # mass in Planck masses
L2 = 1 / mp.pi


def f_zeta(rr):
    return 1 - 2 * Mp * rr / (rr * rr + L2)


# critical impact parameter b^2 = min over r of r^2 / f(r) outside the horizon (the photon sphere)
r0 = 3 * Mp
rph = mp.findroot(lambda rr: mp.diff(lambda x: x * x / f_zeta(x), rr), r0)
b_z = mp.sqrt(rph * rph / f_zeta(rph))
b_S = 3 * mp.sqrt(3) * Mp
rel = float(abs(b_z - b_S) / b_S) if b_z != b_S else 0.0
theta_Z = theta_S * (1 + float(mp.nstr((b_z - b_S) / b_S, 5)) if abs(rel) > 1e-300 else 1)
print("(b) M87*: M = 6.5e9 Msun, D = 16.8 Mpc: Schwarzschild %.3f microarcsec; arithmetic %.3f; relative difference of the critical impact parameter %s" % (theta_S, theta_Z, mp.nstr((b_z - b_S) / b_S, 3)))
tension = abs(21.0 - theta_Z) / 1.5
print("(b) EHT 21.0 +- 1.5: tension %.2f sigma" % tension)
a = ax[0, 1]
a.bar([0, 1], [theta_S, theta_Z], width=0.55, color=["0.5", "teal"])
a.axhspan(21.0 - 1.5, 21.0 + 1.5, color="tab:red", alpha=0.25, label=r"EHT $21.0 \pm 1.5\ \mu$as")
a.axhline(21.0, color="tab:red", lw=1)
a.set_xticks([0, 1])
a.set_xticklabels(["Schwarzschild", "arithmetic"])
a.set_ylim(0, 26)
a.set_ylabel(r"$\theta$ [$\mu$as]")
a.set_title(r"(b) M87* shadow angle (11.1)")
a.legend(loc="lower right", fontsize=9)
a.text(0.5, 0.93, "%.2f and %.2f $\\mu$as, %.2f$\\sigma$\nbelow the EHT band centre" % (theta_S, theta_Z, tension), transform=a.transAxes, ha="center", va="top", fontsize=9)

# (c) the Regge-Wheeler potential with the cosh regulator
Mg = mp.mpf(1)  # G = c = 1, M = 1, r_s = 2
rs = 2 * Mg
l0 = rs / 10
ell = 2


def cosh_len(x):
    return l0 / mp.cosh((x / l0) ** 2)


def mfun(x):
    return Mg * x**3 / (x**3 + 2 * Mg * cosh_len(x) ** 2)


def f_hay(x):
    return 1 - 2 * mfun(x) / x


def V_of(fx, mx, mpx, x):
    return fx * (ell * (ell + 1) / x**2 - 6 * mx / x**3 + 2 * mpx / x**2)


def V_hay(x):
    m = mfun(x)
    mprime = mp.diff(mfun, x)
    return V_of(f_hay(x), m, mprime, x)


def V_sch(x):
    return V_of(1 - 2 * Mg / x, Mg, 0, x)


xpk = mp.findroot(lambda x: mp.diff(V_sch, x), mp.mpf(3.3))
Vpk = V_sch(xpk)
xs = [0.5 * rs + 0.05 * rs * i for i in range(0, 56)]  # 0.5 r_s to 3.25 r_s
rel_diff = []
for x in xs:
    xv = mp.mpf(x)
    rel_diff.append(abs(V_hay(xv) - V_sch(xv)) / Vpk)  # normalised by the potential at its peak, because V_Schw has a zero at r = M


def wkb_f(Vf, x0):
    """First-order WKB: omega^2 = V0 - i (n + 1/2) sqrt(-2 V0'') with derivatives in the tortoise coordinate; returns omega."""
    def dr_dx(x, fx):
        return fx(x)

    fx = f_hay if Vf is V_hay else (lambda x: 1 - 2 * Mg / x)
    g = lambda x: Vf(x)
    xm = mp.findroot(lambda x: mp.diff(g, x), x0)
    # d/dr* = f d/dr ; at the peak dV/dr = 0, so d2V/dr*2 = f^2 d2V/dr2
    V0 = g(xm)
    V2 = fx(xm) ** 2 * mp.diff(g, xm, 2)
    om2 = V0 - 1j * 0.5 * mp.sqrt(-2 * V2)
    return mp.sqrt(om2)


w_S, w_H = wkb_f(V_sch, xpk), wkb_f(V_hay, xpk)
shift = abs(w_H.real - w_S.real) / abs(w_S.real)
Mtot = 62 * MSUN * G / C**3  # seconds
f_S_hz = float(w_S.real) / (2 * np.pi * Mtot)
print("(c) potential peak at r = %.4f r_s; relative difference of V at the peak %s" % (float(xpk / rs), mp.nstr(abs(V_hay(xpk) - V_sch(xpk)) / Vpk, 3)))
print("(c) first-order WKB, l = 2: M omega = %.5f (Schwarzschild), shift of the real part of the frequency, Hayward with cosh regulator: %s" % (float(w_S.real), mp.nstr(shift, 3)))
print("(c) for M = 62 Msun this is f = %.1f Hz (first-order WKB; the exact Leaver value is M omega = 0.37367, f = %.1f Hz); the shift is %s of it" % (f_S_hz, 0.37367 / (2 * np.pi * Mtot), mp.nstr(shift, 3)))
a = ax[0, 2]
ys = [float(mp.log10(d)) if d > mp.mpf(10) ** -280 else -280 for d in rel_diff]
a.plot([float(x / rs) for x in xs], ys, "o-", color="tab:purple", ms=3)
a.axvline(float(xpk / rs), color="k", ls="--", lw=1)
a.text(float(xpk / rs) + 0.04, -135, "peak of the potential\n$r \\approx %.2f\\,r_s$" % float(xpk / rs), fontsize=9)
a.set_ylim(-290, 5)
a.set_xlabel(r"$r / r_s$")
a.set_ylabel(r"$\log_{10}\ |V_{\rm cosh} - V_{\rm Schw}| / V_{\rm peak}$")
a.set_title("(c) Regge-Wheeler potential, $\\ell_0 = 0.1\\,r_s$ (11.6)")
a.text(0.97, 0.97, "frequency shift at the peak\n(first-order WKB): %s\nzero outside the core:\nno ringdown prediction\n(below 1e-280 drawn at -280)" % mp.nstr(shift, 2), transform=a.transAxes, fontsize=8, va="top", ha="right")

# (d) the bounce
t = np.linspace(-4, 4, 800)
a = ax[1, 0]
for n, col in ((1, "tab:blue"), (2, "tab:orange"), (3, "tab:green")):
    a.plot(t, 1 / np.sqrt(np.cosh(np.abs(t) ** n)), color=col, label="n = %d" % n)
a.set_xlabel(r"$t / \tau$")
a.set_ylabel(r"$a(t) / a_0$")
a.set_title(r"(d) Bounce, $a_0 / \cosh((t/\tau)^n)^{1/2}$ (11.2)")
a.legend(fontsize=9)
a.text(0.04, 0.05, "finite for all t, equal to $a_0$ at t = 0", transform=a.transAxes, fontsize=9)

# (e) the Coulomb potential
rr = np.logspace(-3, 2, 400)
a = ax[1, 1]
a.loglog(rr, 1 / rr, color="0.4", lw=2, label=r"$|{-q/r}|$")
a.loglog(rr, 1 / np.sqrt(rr**2 + 1.0), color="tab:green", lw=2, ls="--", label=r"$|{-q/\sqrt{r^2+\ell_0^2}}|$")
a.axhline(1.0, color="tab:red", ls=":", label=r"$|V(0)| = q/\ell_0$")
a.set_xlabel(r"$r / \ell_0$")
a.set_ylabel(r"$|V| \,/\, (q/\ell_0)$")
a.set_title("(e) Regularized Coulomb potential (11.4)")
a.legend(fontsize=9)

# (f) the note
a = ax[1, 2]
a.axis("off")
a.text(0.0, 0.95, "What this figure shows\n\n"
       "(a), (b): the arithmetic metric is Schwarzschild outside the\n core; the correction at a macroscopic horizon is ~1e-77.\n\n"
       "(c): the cosh regulator is gone before the potential peak,\n so there is no ringdown shift (section 11.6).\n\n"
       "(d), (e): the profiles of 11.2 and 11.4.\n\n"
       "Neutron stars (11.3): Figure 9.\n"
       "The retracted +2.27 % ringdown shift is not drawn.", va="top", fontsize=10)

fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("wrote", OUT)
