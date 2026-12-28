import cmath

NAN = complex(float("nan"), float("nan"))
SAFETY = 10.0
FLOOR = 1e-15


def confluent_series(q, al, ga, de, ep, z, tol=1e-17, kmax=4000):
    c0, c1 = 0j, 1 + 0j
    y, dy, zp, small = 1 + 0j, 0j, 1 + 0j, 0
    for k in range(kmax):
        c2 = ((k * (k - 1 + ga + de - ep) - q) * c1 + (ep * (k - 1) + al) * c0) / ((k + 1) * (k + ga))
        d = (k + 1) * c2 * zp
        zp *= z
        t = c2 * zp
        y += t
        dy += d
        done = abs(t) <= tol * abs(y) and abs(d) <= tol * max(abs(dy), abs(y))
        small = small + 1 if done else 0
        if small == 3:
            return y, dy
        c0, c1 = c1, c2
    return NAN, NAN


def taylor_step(q, al, ga, de, ep, z, y, dy, h, order):
    p0, p1 = z * (z - 1), 2 * z - 1
    q0 = ep * z * z + (ga + de - ep) * z - ga
    q1, q2 = 2 * ep * z + ga + de - ep, ep
    r0, r1 = al * z - q, al
    c = [y, dy]
    for m in range(order - 1):
        acc = (m * (m - 1) + m * q1 + r0) * c[m] + (m + 1) * (m * p1 + q0) * c[m + 1]
        if m >= 1:
            acc += ((m - 1) * q2 + r1) * c[m - 1]
        c.append(-acc / (p0 * (m + 2) * (m + 1)))
    u, du = c[order], order * c[order]
    for m in range(order - 1, -1, -1):
        u = u * h + c[m]
        if m >= 1:
            du = du * h + m * c[m]
    return u, du


def path(z):
    u = z / abs(z)
    rho = 0.3 * min(1.0, abs(z - 1))
    t = u.real
    gap = t * u - 1
    if 0 < t < abs(z) and 0 < abs(gap) < rho:
        return [1 - rho * u, 1 + rho * gap / abs(gap), 1 + rho * u, z]
    return [z]


def heun_confluent(q, alpha, gamma, delta, epsilon, z, order=48, max_steps=5000, pace=0.22, start=0.45, cap=4.0):
    q, al, ga, de, ep, z = map(complex, (q, alpha, gamma, delta, epsilon, z))
    if ga.imag == 0 and ga.real <= 0 and ga.real == int(ga.real):
        return NAN
    if start == 0.45 and abs(z) <= 0.55:
        return confluent_series(q, al, ga, de, ep, z)[0]
    if z == 0:
        return 1 + 0j
    u = z / abs(z)
    if abs(z - 1) <= 1e-9 or (0 < u.real < abs(z) and abs(u.real * u - 1) <= 1e-9):
        return NAN
    w = min(start, 0.8 * abs(z)) * u
    y, dy = confluent_series(q, al, ga, de, ep, w)
    longest = cap / max(1.0, abs(ep), abs(al) ** 0.5, abs(q) ** 0.5)
    steps = 0
    for end in path(z):
        while abs(end - w) > 1e-14 * abs(z):
            if steps == max_steps:
                return NAN
            steps += 1
            rest = end - w
            h = min(pace * min(abs(w), abs(w - 1)), longest)
            h = rest if abs(rest) <= h else rest * (h / abs(rest))
            y, dy = taylor_step(q, al, ga, de, ep, w, y, dy, h, order)
            w += h
    return y


def heun_confluent_checked(q, alpha, gamma, delta, epsilon, z):
    try:
        u = heun_confluent(q, alpha, gamma, delta, epsilon, z)
        v = heun_confluent(q, alpha, gamma, delta, epsilon, z, order=40, pace=0.17, start=0.35, cap=3.0)
        err = SAFETY * abs(u - v) / abs(u) + FLOOR
    except (OverflowError, ZeroDivisionError):
        return NAN, float("inf")
    return u, err if err == err else float("inf")


GOOD = 1e-13


def heun_confluent_auto(q, alpha, gamma, delta, epsilon, z):
    q, al, ga, de, ep, z = map(complex, (q, alpha, gamma, delta, epsilon, z))
    u, e1 = heun_confluent_checked(q, al, ga, de, ep, z)
    if e1 <= GOOD:
        return u, e1
    w, e2 = heun_confluent_checked(q - ep * ga, al - ep * (ga + de), ga, de, -ep, z)
    e2 += 2e-16 * abs(ep * z)
    if not e2 < e1:
        return u, e1
    x = -ep * z
    if x.real > 700:
        return u, e1
    return cmath.exp(x) * w, e2
