"""Procedural human iris in polar coordinates: colour, relief and masks. Nothing is taken from photographs.

The iris is painted the way it is built: a dark back layer, several sheets of wavy fibres that run outward from the
collarette in bundles, holes (Fuchs crypts) that the fibres bend around, a finer pupil zone, and for brown eyes a velvety
front layer over everything. All sizes are millimetres at a pupil radius of RP; other pupil sizes only stretch the result, as
real fibres do. Images have one row per radius (row 0 = the root of the iris, last row = inside the pupil edge) and one
column per angle, u = 1 - angle / 360 degrees, so they can be used directly as a texture on a polar grid.
"""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

from . import colour

TAU = 2 * np.pi
F = np.float32
RP, RI = 2.0, 6.0  # pupil edge and iris root in the picture, mm
R0, R1 = 1.86, 6.42  # radii the picture covers


def smooth(a, b, x):
    if isinstance(x, np.ndarray) and x.size > 100000 and x.dtype == F and np.ndim(a) == 0 and np.ndim(b) == 0:
        x = np.ascontiguousarray(x)
        out = np.empty_like(x)
        _smooth(float(a), float(b), x.ravel(), out.ravel())
        return out
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@nb.njit(cache=True, fastmath=True, parallel=True)
def _smooth(a, b, x, out):
    n, k = len(x), 1 / (b - a)
    for c in nb.prange(64):
        for i in range(n * c // 64, n * (c + 1) // 64):
            t = min(max((x[i] - a) * k, 0.0), 1.0)
            out[i] = t * t * (3 - 2 * t)


# ---------------------------------------------------------------- noise
@nb.njit(cache=True, fastmath=True)
def _weights(f):
    return (1 - f) ** 3 / 6, (4 - 6 * f * f + 3 * f ** 3) / 6, (1 + 3 * f + 3 * f * f - 3 * f ** 3) / 6, f ** 3 / 6


@nb.njit(cache=True, fastmath=True, parallel=True)
def _spline(G, out):
    """Cubic B-spline of a random grid (cells_r + 3, cells_t), periodic along the angle."""
    H, W = out.shape
    cr, ct = G.shape[0] - 3, G.shape[1]
    ix = np.empty(W, np.int64)
    wx = np.empty((W, 4), np.float32)
    for i in range(W):
        u = (i + .5) / W * ct
        k = int(np.floor(u))
        ix[i] = k + ct - 1
        wx[i, 0], wx[i, 1], wx[i, 2], wx[i, 3] = _weights(u - k)
    for j in nb.prange(H):
        v = (j + .5) / H * cr
        k = min(int(v), cr - 1)
        a, b, c, d = _weights(v - k)
        row = np.empty(ct * 2 + 4, np.float32)
        for i in range(ct):
            row[i] = (a * G[k, i] + b * G[k + 1, i] + c * G[k + 2, i] + d * G[k + 3, i]) / .475
        for i in range(ct + 4):
            row[ct + i] = row[i % ct]
        for i in range(W):
            q = ix[i]
            out[j, i] = wx[i, 0] * row[q] + wx[i, 1] * row[q + 1] + wx[i, 2] * row[q + 2] + wx[i, 3] * row[q + 3]


def noise(rng, shape, cell_r, cell_t):
    """Smooth noise with unit deviation. Cell sizes in mm (angle measured at 4.2 mm radius)."""
    cr, ct = max(1, round((R1 - R0) / cell_r)), max(3, round(TAU * 4.2 / cell_t))
    out = np.empty(shape, F)
    _spline(rng.standard_normal((cr + 3, ct)).astype(F), out)
    return out


def ring_noise(rng, n, cells):
    out = np.empty((1, n), F)
    _spline(np.repeat(rng.standard_normal((1, cells)), 4, 0).astype(F), out)
    return out[0] * .72


def blur(a, mm, px):
    """Gaussian blur with a radius in mm, periodic along the angle. px = pixels per mm (radius, angle)."""
    sy, sx = max(mm * px[0], .3), max(mm * px[1], .3)
    p = min(int(3 * sx) + 2, a.shape[1])
    b = np.concatenate([a[:, -p:], a, a[:, :p]], 1)
    return cv2.GaussianBlur(b, (0, 0), sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)[:, p:-p]


# ---------------------------------------------------------------- holes
@nb.njit(cache=True, fastmath=True)
def _holes(slits, H, W, part, hole, rim):
    """slits: angle, radius, half length, half width, depth, bend, lopsidedness. part = sideways push in mm for a fibre arriving at a pixel,
    hole 0..1 (deeper in the middle), rim 0..1 along the edge."""
    dr = (R1 - R0) / H
    for k in range(slits.shape[0]):
        tc, rc, hl, hw, dep, bend, lop = slits[k]
        j0, j1 = max(int((rc - 1.25 * hl - R0) / dr), 0), min(int((rc + 1.25 * hl - R0) / dr) + 1, H)
        ic = int(tc / TAU * W)
        for j in range(j0, j1):
            r = R0 + (j + .5) * dr
            u = (r - rc) / hl
            skew = 1 + .45 * u  # egg shaped, wide end outward
            wr = hw * max(1 - u * u, 0.0) ** .62 * skew
            reach = 3.2 * hw + .02
            n = min(int(reach / r * W / TAU) + 1, W // 2 - 1)
            aa = .8 * r * TAU / W + .010 + .10 * hw
            for q in range(-n, n + 1):
                d = ((ic + q + .5) / W * TAU - tc) * r - bend * hw * (u * u - .4 + .5 * u)
                if d * lop > 0:
                    d *= 1 + abs(lop)
                a = abs(d)
                i = (ic + q) % W
                push = np.sqrt(a * a + wr * wr * np.exp(-(a / (1.9 * hw)) ** 2)) - a
                if push > abs(part[j, i]):
                    part[j, i] = push if d >= 0 else -push
                x = (wr - a) / aa + .5
                if x > 0 and wr > 0:
                    x = min(x, 1.0) * (.45 + .55 * min((wr - a) / (.55 * hw) + .15, 1.0)) * dep
                    if x > hole[j, i]:
                        hole[j, i] = x
                t = .018 + .16 * hw
                e = np.exp(-((a - wr - .4 * t) / t) ** 2) * min(max(1.3 - abs(u), 0.0) * 2, 1.0) * dep
                if e > rim[j, i]:
                    rim[j, i] = e


# ---------------------------------------------------------------- fibres
@nb.njit(cache=True, fastmath=True, inline="always")
def _look(G, t, v):
    """Bilinear, angle in turns (periodic), v 0..1."""
    H, W = G.shape
    x = t * W - .5
    y = v * H - .5
    i, j = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - i, y - j
    j0, j1 = min(max(j, 0), H - 1), min(max(j + 1, 0), H - 1)
    a, b = i % W, (i + 1) % W
    return (G[j0, a] * (1 - fx) + G[j0, b] * fx) * (1 - fy) + (G[j1, a] * (1 - fx) + G[j1, b] * fx) * fy


@nb.njit(cache=True, fastmath=True, parallel=True)
def _paths(A, C, big, phase, amp, part, H, W, cx, hw, tone):
    """Where every fibre is on every row. A columns: angle, r start, r end, width mm, fan mm, crimp, parting, brightness."""
    n, K = A.shape[0], C.shape[1] - 3
    dr = (R1 - R0) / H
    PH, PW = part.shape
    for i in nb.prange(n):
        t0, ra, rb, w, fan, crimp, kp, br = A[i, 0], A[i, 1], A[i, 2], A[i, 3], A[i, 4], A[i, 5], A[i, 6], A[i, 7]
        ph0, wl = A[i, 8], A[i, 9]
        for j in range(H):
            r = R0 + (j + .5) * dr
            if r <= ra or r >= rb:
                hw[i, j] = 0
                continue
            v = (j + .5) / H
            t = (r - ra) / (rb - ra)
            u = v * K
            k = min(int(u), K - 1)
            a, b, c, d = _weights(u - k)
            own = a * C[i, k] + b * C[i, k + 1] + c * C[i, k + 2] + d * C[i, k + 3]
            s = r - ra
            turn = t0 / TAU
            off = fan * (s / (s + 1.1)) * 1.6 + own * A[i, 10] + _look(big, turn, v) * min(max((r - 2.3) / 1.6, 0.0), 1.0)
            off += crimp * _look(amp, turn, v) * np.sin(TAU * r / wl + ph0 + 2.6 * _look(phase, turn, v))
            turn = t0 / TAU + off / (r * TAU)
            q = _look1(part, turn, v)
            x = (turn + kp * q / (r * TAU)) * W
            cx[i, j] = x - np.floor(x / W) * W
            env = min(t / A[i, 11], (1 - t) / A[i, 12], 1.0) ** .7
            hw[i, j] = .5 * w * env * (1 + .28 * own) * W / (TAU * r)
            tone[i, j] = br * (1 + .10 * own)


@nb.njit(cache=True, fastmath=True, inline="always")
def _look1(G, t, v):
    H, W = G.shape
    i = int(np.floor(t * W)) % W
    return G[min(max(int(v * H), 0), H - 1), i]


@nb.njit(cache=True, fastmath=True, parallel=True)
def _paint(cx, hw, tone, op, base, thick, halo, S, Z, bands):
    """Painter's algorithm: each fibre is a small rounded cord that darkens what lies right beside it."""
    n, H = cx.shape
    W = S.shape[1]
    step = W // bands
    for s in nb.prange(bands):
        x0, x1 = s * step, W if s == bands - 1 else (s + 1) * step
        for i in range(n):
            for j in range(H):
                h = hw[i, j]
                if h < .12:
                    continue
                e = max(h, .6)
                k = op[i] * min(h / .6, 1.0)
                reach = e + 1.5 + .9 * e
                c = cx[i, j]
                for sh in (-1, 0, 1):
                    cc = c + sh * W
                    a, b = max(int(np.ceil(cc - reach - .5)), x0), min(int(np.floor(cc + reach - .5)), x1 - 1)
                    for x in range(a, b + 1):
                        d = abs(x + .5 - cc)
                        q = d / e
                        if d >= e + .5:
                            f = 1 - (d - e) / (reach - e)
                            if f > 0:
                                S[j, x] *= 1 - halo[i] * f * f * k
                            continue
                        al = k * min(e + .5 - d, 1.0)
                        p = max(1 - q * q, 0.0)
                        S[j, x] += (tone[i, j] * (.72 + .28 * p) - S[j, x]) * al * (.35 + .65 * p)
                        Z[j, x] += (base[i] + thick[i] * p - Z[j, x]) * al


def _strands(rng, n, ra, rb, w, bright, fan=.0, wob=.05, crimp=1.0, part=1.0, angle=None, short=0.0, wl=(.30, .46), jitter=.42, tail=(.12, .30)):
    """Random parameters for n fibres. ra, rb: start and end radius (number or function of the angle)."""
    t = (np.arange(n) + rng.uniform(-.8, .8, n)) / n * TAU if angle is None else angle
    A = np.empty((n, 13), F)
    a = ra(t) if callable(ra) else np.full(n, float(ra))
    b = rb(t) if callable(rb) else np.full(n, float(rb))
    cut, side, L = rng.uniform(0, short, n) if short else np.zeros(n), rng.random(n) < .4, b - a
    A[:, 0] = t
    A[:, 1], A[:, 2] = np.where(side, a + cut * L, a), np.where(side, b, b - cut * L)
    A[:, 3] = np.exp(rng.uniform(np.log(w[0]), np.log(w[1]), n))
    A[:, 4] = rng.standard_normal(n) * fan
    A[:, 5] = crimp * rng.uniform(.6, 1.3, n)
    A[:, 6] = part
    A[:, 7] = rng.uniform(bright[0], bright[1], n)
    A[:, 8] = rng.standard_normal(n) * jitter
    A[:, 9] = rng.uniform(wl[0], wl[1]) * (1 + .035 * rng.standard_normal(n))
    A[:, 10] = wob
    A[:, 11], A[:, 12] = tail
    return A, rng.standard_normal((n, 8)).astype(F)


# ---------------------------------------------------------------- the picture
@nb.njit(cache=True, fastmath=True, parallel=True)
def _normal(Z, dr, strength, bowl, out):
    """Tangent space normal map: x along u (angle falls), y along v (radius grows). bowl tilts the outer part inward, which
    lights the side opposite the lamp the way a real cornea does by gathering light there."""
    H, W = Z.shape
    for j in nb.prange(H):
        r = R0 + (j + .5) * dr
        dx = r * TAU / W
        a, b = max(j - 1, 0), min(j + 1, H - 1)
        t = min(max((r - 2.0) / 3.6, 0.0), 1.0)
        tilt = bowl * (.10 + .50 * t) * min(max((r - 1.98) / .15, 0.0), 1.0)
        for i in range(W):
            gx = -(Z[j, (i + 1) % W] - Z[j, i - 1]) / (2 * dx) * strength
            gy = (Z[b, i] - Z[a, i]) / ((b - a) * dr) * strength + tilt
            k = 1 / np.sqrt(gx * gx + gy * gy + 1)
            o = out[H - 1 - j]
            o[W - 1 - i, 0], o[W - 1 - i, 1], o[W - 1 - i, 2] = 127.5 - 127.5 * gx * k + .5, 127.5 - 127.5 * gy * k + .5, 127.5 + 127.5 * k + .5


def structure(seed, size=4096, crypts=.5, furrows=.5, wavy=.5, detail=.5, cover=.1, nodules=0.0, collarette=.29, bundles=.5):
    """The part that does not depend on colour: tone S 0..1, relief Z in mm and the zone masks."""
    rng = np.random.default_rng(seed)
    W, H = int(size), int(size) // 4
    sh = (H, W)
    dr = (R1 - R0) / H
    px = (1 / dr, W / (TAU * 4.2))
    r = (R0 + (np.arange(H, dtype=F) + .5) * dr)[:, None]
    N = lambda a, b: noise(rng, sh, a, b)
    low = (max(H // 4, 8), max(W // 4, 32))
    n_low = lambda a, b: noise(rng, low, a, b)

    # ---- the collarette: a zigzag ring with a fibre trunk at every outward corner
    nt = int(rng.integers(34, 48))
    root = np.sort((np.arange(nt) + rng.uniform(-.42, .42, nt)) / nt * TAU)
    th = (np.arange(W, dtype=np.float64) + .5) / W * TAU
    k = np.searchsorted(root, th)
    a, b = root[(k - 1) % nt] - (k == 0) * TAU, root[k % nt] + (k == nt) * TAU
    cusp = np.abs(2 * (th - a) / (b - a) - 1)  # 1 at a trunk, 0 between two
    sag = rng.uniform(.25, 1.5, nt)[k % nt]
    lo = ring_noise(rng, W, 4) * .17 + ring_noise(rng, W, 9) * .10 + ring_noise(rng, W, 23) * .035
    rc = (RP + (collarette + rng.normal(0, .035)) * (RI - RP) + lo + (.03 + .17 * bundles) * (cusp ** 1.7 - .4) * sag).astype(F)
    rc = np.clip(rc, RP + .42, RI - 1.6)
    at = lambda t: rc[(np.asarray(t) / TAU * W).astype(np.int64) % W]

    # ---- holes
    gap = np.r_[root[1:], root[0] + TAU] - root
    mid = root + gap * rng.uniform(.38, .62, nt)
    p = rng.random(nt)
    big = p < .08 + .80 * crypts
    hl = np.exp(rng.uniform(np.log(.10), np.log(.22 + .40 * crypts), nt))
    hw = np.minimum(hl * np.exp(rng.uniform(np.log(.16), np.log(.60), nt)), .44 * gap * at(mid))
    A1 = np.stack([mid, at(mid) + hl * rng.uniform(.55, 1.2, nt), hl, hw, rng.uniform(.35, 1, nt)], 1)[big]
    n2 = int(40 + 90 * crypts)
    r2 = rng.uniform(3.7, 5.8, n2)
    h2 = np.exp(rng.uniform(np.log(.05), np.log(.10 + .20 * crypts), n2)) * np.where(r2 > 5.1, .8, 1.15)
    A2 = np.stack([rng.uniform(0, TAU, n2), r2, h2, h2 * np.exp(rng.uniform(np.log(.12), np.log(.42), n2)), rng.uniform(.2, .85, n2) * (1 - .75 * min(cover, 1))], 1)  # the velvet of brown eyes closes the small ones
    n3 = int(110 + 190 * cover)
    t3 = rng.uniform(0, TAU, n3)
    h3 = np.exp(rng.uniform(np.log(.07), np.log(.34), n3))
    A3 = np.stack([t3, RP + .12 + h3 + (at(t3) - RP + .05 - h3 * 1.2) * rng.random(n3), h3, h3 * rng.uniform(.04, .12, n3), rng.uniform(.3, 1, n3)], 1)
    A1[:, 4] *= 1 - .35 * min(cover, 1)
    A3[:, 4] *= 1 - .60 * min(cover, 1)
    A0 = np.concatenate([A1, A2, A3])
    A0 = np.concatenate([A0, rng.normal(0, .55, (len(A0), 1)), rng.uniform(-.9, .9, (len(A0), 1))], 1)
    part, hole, rim = np.zeros(sh, F), np.zeros(sh, F), np.zeros(sh, F)
    _holes(A0.astype(np.float64), H, W, part, hole, rim)
    hole = blur(hole, .020 + .030 * min(cover, 1), px)  # cloudy tissue: a hole with a sharp edge looks like a seed that lies on the iris

    # ---- how the fibres swing and crimp
    sway = .17 * n_low(2.2, 1.7) + .06 * n_low(1.0, .8)
    phase = .85 * n_low(1.8, 1.1) + .30 * n_low(.9, .5)
    rl = np.linspace(R0, R1, low[0], dtype=F)[:, None]
    amp = (.008 + .048 * wavy) * smooth(2.8, 4.4, rl) * (1 - .30 * smooth(5.2, 6.1, rl)) * np.clip(1 + .55 * n_low(1.1, 1.3), .1, 2.2)
    wl = (.82 - .36 * wavy, 1.25 - .55 * wavy)

    # ---- fibres, back to front. The back ones are out of focus, as they lie inside the cloudy tissue
    cnt = .75 + .5 * detail
    cloud, cloud2, tuft = N(1.0, 1.2), N(.36, .36), N(1.5, .30)
    D = r - rc[None]  # mm outside the collarette
    S = np.where(D > 0, F(.10), F(.17)) + .030 * cloud2 + .03 * tuft
    Z = np.full(sh, -.22, F)

    def draw(L):
        A = np.concatenate([a[0] for a in L])
        C = np.concatenate([a[1] for a in L])
        col = lambda k: np.concatenate([np.full(len(a[0]), a[k], F) for a in L])
        n = len(A)
        cx, hwp, tone = np.zeros((n, H), F), np.zeros((n, H), F), np.zeros((n, H), F)
        _paths(A, C, sway, phase, amp, part, H, W, cx, hwp, tone)
        _paint(cx, hwp, tone, col(2), col(3), col(4), col(5), S, Z, 20)

    one = lambda *a, op, z, th_, halo, **kw: (*_strands(rng, *a, **kw), op, z, th_, halo)
    draw([one(int(700 * cnt), lambda t: at(t) - .5, 6.45, (.035, .120), (.10, .42), op=.60, z=-.17, th_=.05, halo=.15, wob=.08, crimp=.8, part=.30, short=.5, wl=wl),
          one(420, RP - .15, lambda t: at(t) + .25, (.030, .085), (.16, .46), op=.6, z=-.12, th_=.04, halo=.15, wob=.03, crimp=.05, short=.35)])
    S, Z = blur(S, .022, px), blur(Z, .022, px)
    L = [one(int(1300 * cnt), lambda t: at(t) - .15, 6.45, (.018, .060), (.18, .62), op=.62, z=-.11, th_=.05, halo=.20, wob=.06, short=.65, wl=wl, tail=(.2, .4))]
    per = rng.integers(8, 30, nt)
    ang = np.repeat(root, per) + rng.normal(0, .055, per.sum()) / 3.2
    lift = np.repeat(rng.uniform(.52, 1.10, nt), per)
    fan = np.repeat(rng.uniform(.65, 1.4, nt), per)
    A, C = _strands(rng, per.sum(), lambda t: at(t) - .16, 6.40, (.016, .062), (.50, .98), fan=(.22 + .26 * bundles), wob=.05, short=.70, angle=ang, tail=(.05, .55), wl=wl)
    A[:, 7] *= lift
    A[:, 4] *= fan
    L.append((A, C, .80, -.05, .06, .30))
    L.append(one(int(420 * cnt), lambda t: at(t) + .1, 6.4, (.012, .030), (.45, 1.0), op=.65, z=-.01, th_=.035, halo=.18, wob=.10, short=.85, tail=(.35, .5), wl=wl))
    j = rng.integers(0, nt, 64)
    c = _strands(rng, 64, lambda t: at(t) - .12, lambda t: at(t) + rng.uniform(.4, 2.3, 64), (.040, .115), (.62, .98), fan=.24, wob=.09, angle=root[j] + rng.normal(0, .03, 64), tail=(.08, .7), wl=wl)
    c[0][:, 7] *= rng.uniform(.7, 1.1, nt)[j]
    L.append((*c, .58, .0, .07, .34))
    L.append(one(int(620 * cnt), RP - .15, lambda t: at(t) + .10 + .25 * rng.random(len(t)), (.012, .034), (.20, .66), op=.62, z=-.09, th_=.045, halo=.22, wob=.026, crimp=.10, short=.55, tail=(.06, .4)))
    L.append(one(150, RP - .1, lambda t: at(t) + .3, (.026, .070), (.42, .86), op=.50, z=-.05, th_=.045, halo=.28, wob=.035, crimp=.10, short=.7, tail=(.1, .4)))
    draw(L)

    # ---- the ring itself: thin cords that follow the zigzag here and there
    for i in range(3):
        o = rng.normal(0, .04) + .05 * ring_noise(rng, W, 21) + .03 * ring_noise(rng, W, 47)
        w = .018 + .026 * np.clip(.5 + .7 * ring_noise(rng, W, 29), .1, 2)
        a = np.clip(-.12 + .75 * ring_noise(rng, W, 15) + .35 * (cusp - .5), 0, 1) * (.75 if i == 0 else .55)
        e = np.exp(-((D - o[None]) / w[None]) ** 2) * a[None]
        S += (.86 - S) * e
        Z += (.05 - Z) * e
    S *= 1 + .16 * tuft * smooth(-.3, .5, D) + .10 * cloud
    glow = np.exp(-((D - .16) / .50) ** 2) * (.6 + .5 * np.clip(cloud, -1, 1))
    S *= 1 + .26 * glow
    S += (.78 - S) * np.clip(rim * smooth(-.10, .10, D), 0, 1) * .34
    S *= 1 - .40 * hole
    Z -= .045 * hole

    # ---- contraction folds: broken arcs in the outer half
    fur = np.zeros(sh, F)
    for i in range(int(round(16 * furrows))):
        tc, span = rng.uniform(0, TAU), rng.uniform(.25, .95)
        rad = rng.uniform(4.0, 5.6) + .16 * ring_noise(rng, W, 6) + .04 * ring_noise(rng, W, 30)
        on = smooth(span, span * .3, np.abs((th - tc + np.pi) % TAU - np.pi)) * rng.uniform(.4, 1)
        j0, j1 = max(int((rad.min() - .3 - R0) / dr), 0), min(int((rad.max() + .3 - R0) / dr), H)
        w = rng.uniform(.045, .10)
        e = np.exp(-((r[j0:j1] - rad[None]) / w) ** 2) * on[None]
        fur[j0:j1] = np.maximum(fur[j0:j1], e.astype(F))
    Z -= .045 * fur

    # ---- velvet: the front layer that makes brown eyes brown
    grain = .55 * N(.050, .036) + .50 * N(.024, .018) + .35 * N(.13, .07)
    folds = .6 * N(1.7, .42) + .4 * N(1.2, .20)
    veil = smooth(1.15 - 2.7 * cover, 2.1 - 2.7 * cover, .55 * cloud + .30 * cloud2 + .9 * (S - .4)) * (1 - .72 * np.clip(hole * 1.35, 0, 1))
    Zs = blur(Z, .030, px)
    Zv = np.maximum(Z, .02 + .45 * (Zs + .05) + .014 * grain + .020 * folds - .03 * fur)
    Z += (Zv - Z) * veil
    nod = np.zeros(sh, F)
    if nodules > 0:  # small pale dots near the rim
        for i in range(24):
            tn, rn = (i + rng.uniform(-.3, .3)) / 24 * TAU, rng.uniform(4.95, 5.45)
            d = ((((np.arange(W) + .5) / W * TAU - tn + np.pi) % TAU - np.pi)[None] * r).astype(F)
            nod = np.maximum(nod, np.exp(-((d / rng.uniform(.07, .14)) ** 2 + ((r - rn) / rng.uniform(.06, .11)) ** 2)) * rng.uniform(.5, 1))
        nod *= nodules
        Z += .03 * nod

    # ---- light that gets lost between the fibres
    c1, c2 = (blur(Z, .030, px) - Z) / .035, (blur(Z, .16, px) - Z) / .10
    cav = np.clip(.55 * c1 + .60 * c2, -1.3, 1.8)
    S *= 1 - .20 * np.clip(cav, 0, 2)
    S *= 1 - .16 * fur
    S = .45 * S + .55 * blur(S, .013, px)  # tissue is cloudy: no fibre has a hard edge
    S += .30 * (S - blur(S, .22, px))
    S = np.clip(S * (1 + .07 * cloud), 0, 1.3)
    for zone, tgt in ((D > .05) & (r < 5.3), .50), ((D < -.05) & (r > RP + .2), .47):  # same average tone for every seed
        x = S[zone & (hole < .3)][::11]
        g = np.clip(.195 / max(x.std(), 1e-3), .8, 1.8)
        w = smooth(-.40, .40, D) if tgt == .50 else 1 - smooth(-.40, .40, D)
        S += (np.clip(tgt + (S - x.mean()) * g, 0, 1.05) - S) * w
    velvet = np.clip(.50 + .055 * grain + .045 * cloud2 + .06 * cloud + .05 * folds - .20 * np.clip(cav, -1, 1.7) - .10 * fur + .16 * (S - .5), 0, 1)
    return dict(S=S, Z=Z, D=D, hole=hole, veil=veil, velvet=velvet, cloud=cloud, cloud2=cloud2, grain=grain, nod=nod, shape=sh, dr=dr, r=r, seed=seed, rc=rc)


@nb.njit(cache=True, fastmath=True, parallel=True)
def _colour(S, V, veil, D, pig, sect, frk, nod, limb, ruff, c2, L_cil, L_pup, L_abl, L_sec, pigc, limbc, frkc, ruffc, M2i, M1i, veil_k, depth, out):
    H, W = S.shape
    for j in nb.prange(H):
        for i in range(W):
            s = min(max(S[j, i], 0.0), 1.0)
            k = int(s * 255.99)
            t = min(max((D[j, i] + .20 * c2[j, i] + .62) / 1.30, 0.0), 1.0)
            t = t * t * (3 - 2 * t)
            L, a, b = L_pup[k, 0] + (L_cil[k, 0] - L_pup[k, 0]) * t, L_pup[k, 1] + (L_cil[k, 1] - L_pup[k, 1]) * t, L_pup[k, 2] + (L_cil[k, 2] - L_pup[k, 2]) * t
            p = pig[j, i]
            L, a, b = L + (pigc[0] * (.45 + s) - L) * p, a + (pigc[1] * (.7 + .5 * s) - a) * p, b + (pigc[2] * (.6 + .7 * s) - b) * p
            q = veil[j, i] * veil_k
            m = int(min(max(V[j, i], 0.0), 1.0) * 255.99)
            L, a, b = L + (L_abl[m, 0] - L) * q, a + (L_abl[m, 1] - a) * q, b + (L_abl[m, 2] - b) * q
            q = sect[j, i]
            if q > 0:
                m = int(min(max(.25 + .75 * s, 0.0), 1.0) * 255.99)
                L, a, b = L + (L_sec[m, 0] - L) * q, a + (L_sec[m, 1] - a) * q, b + (L_sec[m, 2] - b) * q
            q = nod[j, i] * .5
            L, b = L + (.84 - L) * q, b + (.02 - b) * q
            q = frk[j, i]
            L, a, b = L + (frkc[0] * (.7 + .6 * s) - L) * q, a + (frkc[1] - a) * q, b + (frkc[2] - b) * q
            q = limb[j, i]
            L, a, b = L + (limbc[0] - L) * q, a + (limbc[1] - a) * q, b + (limbc[2] - b) * q
            q = ruff[j, i]
            L, a, b = L + (ruffc[0] - L) * q, a + (ruffc[1] - a) * q, b + (ruffc[2] - b) * q
            L = max(L, 0.0)
            x = M2i[0, 0] * L + M2i[0, 1] * a + M2i[0, 2] * b
            y = M2i[1, 0] * L + M2i[1, 1] * a + M2i[1, 2] * b
            z = M2i[2, 0] * L + M2i[2, 1] * a + M2i[2, 2] * b
            x, y, z = x * x * x, y * y * y, z * z * z
            o = out[H - 1 - j, W - 1 - i]
            for c in range(3):
                o[c] = max(M1i[c, 0] * x + M1i[c, 1] * y + M1i[c, 2] * z, 0.0)


def paint(st, pal, central=0.0, sector=0.0, sector_angle=None, sector_colour=None, freckles=.2, limbal=1.0, seed=0):
    """Colours the structure. pal: see colour.py. Returns linear RGB float32 (H, W, 3) in texture layout."""
    rng = np.random.default_rng((seed, 77))
    H, W = st["shape"]
    r, D, c1, c2, S = st["r"], st["D"], st["cloud"], st["cloud2"], st["S"]
    th = ((np.arange(W, dtype=F) + .5) / W * TAU)
    tong = .5 * noise(rng, (H, W), 1.6, .28) + .55 * noise(rng, (H, W), 1.6, 1.1)
    k = np.clip(pal["pig_d"] + central, 0, 1.4)
    pig = np.zeros((H, W), F)
    if k > .01:
        reach = .12 + 1.7 * k
        pig = smooth(1., -.35, (D - .30 * tong) / reach) * smooth(-.2, .6, k * 2.2 - .45 + .45 * c2 + .2 * c1)
        pig = np.clip(pig * min(1.15, 1.7 * k), 0, 1) * .84
    sect = np.zeros((1, 1), F)
    if sector > 0:
        ts = rng.uniform(0, TAU) if sector_angle is None else np.radians(sector_angle)
        wd = .15 + 1.9 * sector
        d = np.abs((th - ts + np.pi) % TAU - np.pi)[None] + .05 * c2 + .05 * tong
        sect = (smooth(wd * .5 + .07, wd * .5 - .07, d) * .93).astype(F)
    if sect.shape != (H, W):
        sect = np.zeros((H, W), F)
    fr = np.zeros((H, W), F)
    g = st["grain"]
    for _ in range(rng.poisson(9 * freckles) if freckles > 0 else 0):
        tc, rad, s0 = rng.uniform(0, TAU), rng.uniform(2.7, 5.6), rng.uniform(.05, .10 + .15 * rng.random() ** 3)
        a = rng.uniform(.45, 1)
        j0, j1 = max(int((rad - 3 * s0 - R0) / st["dr"]), 0), min(int((rad + 3 * s0 - R0) / st["dr"]) + 1, H)
        i0, n = int((tc - 3 * s0 / rad) / TAU * W), int(6 * s0 / rad / TAU * W) + 2
        cols = np.arange(i0, i0 + n)
        d = np.hypot(((cols + .5) / W * TAU - tc)[None] * r[j0:j1], (r[j0:j1] - rad) * .8)
        cc = cols % W
        d = d + .30 * s0 * c2[j0:j1][:, cc] + .10 * s0 * g[j0:j1][:, cc]
        fr[j0:j1, cc] = np.maximum(fr[j0:j1, cc], smooth(s0 * 1.35, s0 * .45, d) * a)
    ld = np.clip(pal["limb_d"] * limbal, 0, 1.6)
    limb = np.clip(smooth(5.15 - .75 * min(ld, 1.2), 5.95, r + .10 * c2 + .05 * tong) * ld, 0, 1) * .92
    bead = .5 + .5 * np.cos(th * int(rng.integers(82, 104)) + 2.5 * ring_noise(rng, W, 25))
    rr = RP + .020 + .030 * bead * (.6 + .4 * ring_noise(rng, W, 60)) + .015 * ring_noise(rng, W, 9)
    ruff = smooth(.030, -.018, r - rr[None]).astype(F)
    S = S * (1 - .32 * np.exp(-np.maximum(r - rr[None], 0) / .20) * (1 - ruff))
    out = np.empty((H, W, 3), F)
    ok = lambda lab: colour.lin_to_oklab(colour.lab_to_lin(np.array(lab, float))).astype(np.float64)
    lut = lambda stops: colour.ramp(np.linspace(0, 1, 256), stops).astype(np.float64)
    sec = pal["cil"] if sector_colour is None else sector_colour
    _colour(S.astype(F), st["velvet"], st["veil"], D, pig.astype(F), sect, (fr * .9).astype(F), st["nod"], limb.astype(F), ruff, c2, lut(pal["cil"]), lut(pal["pup"]), lut(pal["abl"]), lut(sec),
            ok(pal["pig"]), ok(pal["limb"]), ok(pal.get("spot", (21., 11., 16.))), ok((7., 6., 6.)), colour.M2I, colour.M1I, .55 + .45 * min(pal["abl_d"], 1), 1.0, out)
    return out


def normal_map(st, strength=1.0, bowl=0.0):
    """Fine relief for shading. The mesh of tier 1 already carries the coarse shape, and velvet is softer than bare fibres."""
    H, W = st["shape"]
    out = np.empty((H, W, 3), np.uint8)
    Z = np.ascontiguousarray(st["Z"], F)
    if "veil" in st:
        Z = blur(Z, .010, (1 / st["dr"], W / (TAU * 4.2))) * (.52 - .16 * st["veil"])
    _normal(Z.astype(F), st["dr"], strength, bowl, out)
    return out


def relief(st):
    """Height in mm in texture layout (row 0 = root)."""
    return st["Z"][::-1, ::-1]
