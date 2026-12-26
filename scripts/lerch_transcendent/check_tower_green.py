import mpmath as mp
from flint import acb, ctx
mp.mp.dps = 25
ctx.prec = 200

def phi(z, s, a):
    ctx.dps = 40
    v = acb(mp.nstr(z.real, 35), mp.nstr(z.imag, 35)).lerch_phi(acb(s), acb(mp.nstr(a, 35)))
    return mp.mpc(v.real.mid().str(35, radius=False), v.imag.mid().str(35, radius=False))

def term(k, tau, nu, a):
    m = a + k
    return tau ** (nu - 2) * m ** (2 - nu) * mp.besselj(nu - 2, m * tau) / (mp.pi * 2 ** (nu + 1) * mp.gamma(nu))

def direct(z, sig, nu, a, tau):
    return mp.fsum(z ** k * (a + k) ** (-sig) * term(k, tau, nu, a) for k in range(160))

def closed(z, sig, nu, a, tau):
    def f(u):
        e = mp.expj(tau * u)
        return (1 - u * u) ** (nu - mp.mpf(5) / 2) * mp.expj(a * tau * u) * phi(z * e, sig, a)
    c = tau ** (2 * nu - 4) / (mp.pi ** 1.5 * 2 ** (2 * nu - 1) * mp.gamma(nu) * mp.gamma(nu - mp.mpf(3) / 2))
    return c * mp.quad(f, mp.linspace(-1, 1, 5))

z = mp.mpf("0.6") * mp.expj(mp.mpf("1.1"))
a = mp.mpf("1.3")
print("kernel: direct sum of Bessel terms vs one integral with Arb lerch_phi")
for nu in (mp.mpf(3), mp.mpf("2.7")):
    for sig in (0, 2):
        for tau in ("0.4", "2.0", "6.0"):
            t = mp.mpf(tau)
            d = direct(z, sig, nu, a, t)
            c = closed(z, sig, nu, a, t)
            print("nu=%s sigma=%d tau=%s  G=%s  rel.err=%s" % (mp.nstr(nu, 2), sig, tau, mp.nstr(d, 6), mp.nstr(abs(c - d) / abs(d), 2)))

print("independent check: Fourier-Laplace transform at k=0, frequency i*eta")
for nu, sig, eta in ((3, 0, 2), (3, 2, 1)):
    nu, eta = mp.mpf(nu), mp.mpf(eta)
    want = mp.fsum(z ** k * (a + k) ** (-sig) * ((a + k) ** 2 + eta ** 2) ** (-nu) for k in range(160))
    got = 0
    for k in range(6):
        m = a + k
        one = 4 * mp.pi / eta * mp.quad(lambda t: t ** 2 * mp.besselk(1, eta * t) * term(k, t, nu, a), mp.linspace(0, 70 / eta, 60))
        ref = (m * m + eta * eta) ** (-nu)
        got = max(got, abs(one - ref) / ref)
    print("nu=%d eta=%d  worst rel.err of the single masses k=0..5: %s   sum=%s" % (nu, eta, mp.nstr(got, 2), mp.nstr(want, 6)))
