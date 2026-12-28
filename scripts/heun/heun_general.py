NAN = complex(float("nan"), float("nan"))
SAFETY = 10.0
FLOOR = 1e-15


def heun_series(a, q, al, be, ga, de, z, tol=1e-17, kmax=2000):
    eps = al + be - ga - de + 1
    c0, c1 = 0j, 1 + 0j
    y, dy, zp, small = 1 + 0j, 0j, 1 + 0j, 0
    for k in range(kmax):
        num = (k * ((a + 1) * (k - 1 + ga) + de * a + eps) + q) * c1 - (k - 1 + al) * (k - 1 + be) * c0
        c2 = num / (a * (k + 1) * (k + ga))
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


def taylor_step(a, q, al, be, ga, de, z, y, dy, h, order):
    eps = al + be - ga - de + 1
    p0 = z * (z - 1) * (z - a)
    p1 = 3 * z * z - 2 * (1 + a) * z + a
    p2 = 3 * z - (1 + a)
    s2, s1, s0 = al + be + 1, -(ga * (1 + a) + de * a + eps), ga * a
    q0, q1, q2 = s2 * z * z + s1 * z + s0, 2 * s2 * z + s1, s2
    r0, r1 = al * be * z - q, al * be
    c = [y, dy]
    for m in range(order - 1):
        acc = (r0 + m * q1 + m * (m - 1) * p2) * c[m] + (m + 1) * (q0 + m * p1) * c[m + 1]
        if m >= 1:
            acc += (r1 + (m - 1) * q2 + (m - 1) * (m - 2)) * c[m - 1]
        c.append(-acc / (p0 * (m + 2) * (m + 1)))
    u, du = c[order], order * c[order]
    for m in range(order - 1, -1, -1):
        u = u * h + c[m]
        if m >= 1:
            du = du * h + m * c[m]
    return u, du


def segment_distance(s, z):
    t = min(1.0, max(0.0, (s * z.conjugate()).real / abs(z) ** 2))
    return abs(s - t * z)


def path(a, z):
    u = z / abs(z)
    turns = []
    for s in {1 + 0j, a}:
        rho = 0.3 * min([abs(s - o) for o in (0j, 1 + 0j, a) if o != s] + [abs(z - s)])
        t = (s * u.conjugate()).real
        gap = t * u - s
        if 0 < t < abs(z) and 0 < abs(gap) < rho:
            turns.append((t, [s - rho * u, s + rho * gap / abs(gap), s + rho * u]))
    return [p for _, turn in sorted(turns, key=lambda x: x[0]) for p in turn] + [z]


def heun_general(a, q, alpha, beta, gamma, delta, z, order=48, max_steps=5000, pace=0.22, start=0.45):
    a, q, al, be, ga, de, z = map(complex, (a, q, alpha, beta, gamma, delta, z))
    if a == 0 or (ga.imag == 0 and ga.real <= 0 and ga.real == int(ga.real)):
        return NAN
    r = min(1.0, abs(a))
    if start == 0.45 and abs(z) <= 0.55 * r:
        return heun_series(a, q, al, be, ga, de, z)[0]
    if any(segment_distance(s, z) <= 1e-9 * max(1.0, abs(s)) for s in (1 + 0j, a)):
        return NAN
    if z == 0:
        return 1 + 0j
    w = min(start * r, 0.8 * abs(z)) * z / abs(z)
    y, dy = heun_series(a, q, al, be, ga, de, w)
    steps = 0
    for end in path(a, z):
        while abs(end - w) > 1e-14 * abs(z):
            if steps == max_steps:
                return NAN
            steps += 1
            rest = end - w
            h = pace * min(abs(w), abs(w - 1), abs(w - a))
            h = rest if abs(rest) <= h else rest * (h / abs(rest))
            y, dy = taylor_step(a, q, al, be, ga, de, w, y, dy, h, order)
            w += h
    return y


def heun_general_checked(a, q, alpha, beta, gamma, delta, z):
    u = heun_general(a, q, alpha, beta, gamma, delta, z)
    v = heun_general(a, q, alpha, beta, gamma, delta, z, order=40, pace=0.17, start=0.35)
    err = SAFETY * abs(u - v) / abs(u) + FLOOR if u != 0 else float("inf")
    return u, err if err == err else float("inf")
