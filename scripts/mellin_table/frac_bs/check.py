import mpmath as mp

mp.mp.dps = 50
spot, rate, tau, sigma = mp.mpf(100), mp.mpf("0.03"), mp.mpf(1), mp.mpf("0.2")
rows = [l.strip().split(",") for l in open("prices.csv")][1:]

coefficients = {}

def wright(u, nu):
    if nu not in coefficients:
        with mp.workdps(80):
            coefficients[nu] = [(-1) ** n / mp.factorial(n) * mp.rgamma(1 - nu - nu * n) for n in range(900)]
    with mp.workdps(80):
        total, power, small = mp.mpf(0), mp.mpf(1), 0
        for c in coefficients[nu]:
            term = c * power
            total += term
            power *= u
            small = small + 1 if abs(term) < mp.mpf("1e-45") else 0
            if small > 12:
                return total
        raise ValueError("series not converged at u=%s nu=%s" % (u, nu))

def reference(k_strike, gamma):
    nu = gamma / 2
    lam = mp.sqrt(sigma ** 2 / 2 * tau ** gamma)
    mu = -mp.log(mp.nsum(lambda n: lam ** (2 * n) / mp.gamma(1 + gamma * n), [0, mp.inf]))
    forward = spot * mp.exp(rate * tau)
    k = mp.log(k_strike / forward) - mu
    z = k / lam
    top = 14 if gamma == 1 else (21 if gamma > 0.7 else 30)
    cut = [z] + ([mp.mpf(0)] if z < 0 else []) + [x for x in (4, 9, 15, 22) if z < x < top] + [top]
    with mp.workdps(30):
        value = mp.quad(lambda u: (forward * mp.exp(mu + lam * u) - k_strike) * wright(abs(u), nu) / 2, sorted(set(cut)), maxdegree=6)
    return mp.exp(-rate * tau) * value

def black_scholes(k):
    d1 = (mp.log(spot / k) + (rate + sigma ** 2 / 2) * tau) / (sigma * mp.sqrt(tau))
    return spot * mp.ncdf(d1) - k * mp.exp(-rate * tau) * mp.ncdf(d1 - sigma * mp.sqrt(tau))

out = ["gamma,strike,price,reference,error"]
for g in ("1", "0.8", "0.6"):
    pts = [(mp.mpf(r[1]), mp.mpf(r[2])) for r in rows if r[0] == g]
    worst = 0
    for k, p in pts[::10]:
        ref = reference(k, mp.mpf(g))
        worst = max(worst, abs(p - ref))
        out.append("%s,%s,%s,%s,%.1e" % (g, mp.nstr(k, 6), mp.nstr(p, 17), mp.nstr(ref, 17), float(abs(p - ref))))
    print("gamma %s: largest error at %d strikes %.1e, price at strike 101 %.6f" % (g, len(pts[::10]), float(worst), float(pts[34][1])))
    if g == "1":
        print("gamma 1: largest error against Black-Scholes at %d strikes %.1e" % (len(pts), float(max(abs(p - black_scholes(k)) for k, p in pts))))
open("errors.csv", "w", newline="\n").write("\n".join(out) + "\n")
