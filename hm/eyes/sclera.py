"""The white of the eye: colour with two depths of branching vessels, and the soft edge of the cornea.

The picture looks at the eyeball from the front. A point's distance from the centre of the picture is its distance from the
corneal apex measured along the surface (`tex_radius`), so a whole eyeball fits and the visible part gets most pixels. It shows a
LEFT eye (nose on the left side of the picture); the right eye is the mirror image.
"""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

from . import colour

TAU = 2 * np.pi
F = np.float32
BALL = 14.5  # mm, nominal eyeball radius the lengths below refer to
LIMBUS = 6.018  # mm along the surface from the apex to the edge of the cornea (0.415 rad)
SEEN = 24.5  # mm: beyond this the surface is never visible


def tex_radius(s, share):
    """mm along the surface -> radius in the picture (0 centre, 1 edge). share = part of the radius given to the cornea."""
    s = np.asarray(s, np.float64)
    return np.where(s < LIMBUS, share * s / LIMBUS, np.where(s < SEEN, share + (.955 - share) * (s - LIMBUS) / (SEEN - LIMBUS), .955 + .04 * (s - SEEN) / (np.pi * BALL - SEEN)))


@nb.njit(cache=True, fastmath=True, inline="always")
def _inv(f, share):
    if f < share:
        return f * LIMBUS / share
    if f < .955:
        return LIMBUS + (f - share) / (.955 - share) * (SEEN - LIMBUS)
    return SEEN + (f - .955) / .04 * (np.pi * BALL - SEEN)


@nb.njit(cache=True, fastmath=True, inline="always")
def _fwd(s, share):
    if s < LIMBUS:
        return share * s / LIMBUS
    return share + (.955 - share) * (s - LIMBUS) / (SEEN - LIMBUS)


# ---------------------------------------------------------------- vessels
@nb.njit(cache=True)
def _grow(starts, seed, curl, branch, stop, cap):
    """Lets vessels grow from the edge toward the cornea. Returns segments x0 y0 x1 y1 width density."""
    np.random.seed(seed)
    out = np.empty((cap, 6), np.float32)
    n = 0
    stack = [(s[0], s[1], s[2], s[3], s[4], s[5]) for s in starts]
    step = .085
    while stack and n < cap - 2:
        x, y, h, w, al, life = stack.pop()
        k = 0.0
        amp = curl * (.5 + np.random.random())
        edge = stop + np.random.random() * 2.2
        while life > 0 and w > .007 and n < cap - 2:
            goal = np.arctan2(-y, -x)
            dh = (goal - h + np.pi) % TAU - np.pi
            r = np.hypot(x, y)
            pull = .16
            if r < edge + 1.2:  # near the cornea they turn aside and fade
                side = 1.0 if dh > 0 else -1.0
                dh = dh - side * 1.35
                pull = 1.1
                w *= .985
                al *= .972
            k += -k * step / .42 + amp * np.sqrt(step) * np.random.standard_normal() * 2.3
            h += (pull * dh + k) * step
            x1, y1 = x + np.cos(h) * step, y + np.sin(h) * step
            if r < edge:
                break
            out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4], out[n, 5] = x, y, x1, y1, w, al
            n += 1
            x, y = x1, y1
            w *= 1 - .010 * step / .085
            life -= step
            if np.random.random() < branch * step and w > .012:
                sd = 1.0 if np.random.random() < .5 else -1.0
                f = .45 + .4 * np.random.random()
                stack.append((x, y, h + sd * (.35 + .8 * np.random.random()), w * f, al * (.75 + .2 * np.random.random()), life * (.3 + .6 * np.random.random())))
                w *= .93
                h -= sd * .18
    return out[:n]


@nb.njit(cache=True, fastmath=True, parallel=True)
def _draw(seg, share, img, soft):
    """Vessels as optical density, thickest in the middle of a vessel. img (H, W) keeps the maximum."""
    H = img.shape[0]
    half = H / 2
    bands = 16
    step = (H + bands - 1) // bands
    for b in nb.prange(bands):
        y0, y1 = b * step, min(H, (b + 1) * step)
        for k in range(seg.shape[0]):
            ax, ay, bx, by = seg[k, 0], seg[k, 1], seg[k, 2], seg[k, 3]
            sa, sb = np.hypot(ax, ay), np.hypot(bx, by)
            if sa > SEEN - .1 or sb > SEEN - .1:
                continue
            fa, fb = _fwd(sa, share) / sa * half, _fwd(sb, share) / sb * half
            px, py, qx, qy = half + ax * fa, half - ay * fa, half + bx * fb, half - by * fb
            hw = .5 * seg[k, 4] * np.hypot(qx - px, qy - py) / max(np.hypot(bx - ax, by - ay), 1e-6)
            if soft > 0:
                hw += soft * fa
            d0 = seg[k, 5] * min(hw / .5, 1.0)
            hw = max(hw, .5)
            R = hw + 1
            ya, yb = max(int(min(py, qy) - R), y0), min(int(max(py, qy) + R) + 1, y1 - 1)
            xa, xb = max(int(min(px, qx) - R), 0), min(int(max(px, qx) + R) + 1, H - 1)
            ex, ey = qx - px, qy - py
            L = ex * ex + ey * ey + 1e-9
            for y in range(ya, yb + 1):
                for x in range(xa, xb + 1):
                    t = min(max(((x + .5 - px) * ex + (y + .5 - py) * ey) / L, 0.0), 1.0)
                    d = np.hypot(x + .5 - px - t * ex, y + .5 - py - t * ey)
                    if d < hw + .5:
                        q = min(d / (hw + .5), 1.0)
                        v = d0 * (1 - q * q) ** .75
                        if v > img[y, x]:
                            img[y, x] = v


def vessels(seed, amount=.3, redness=0.0):
    """Segments of the deep and the superficial net. amount: how many are visible at rest, redness: bloodshot."""
    rng = np.random.default_rng((seed, 5))
    out = []
    for deep in (True, False):
        k = (.30 + .55 * amount + .5 * redness) if deep else (.45 + 2.6 * amount + 2.6 * redness)
        st = []
        for phi, spread, n, s0 in ((180, 34, 11, 18.5), (0, 36, 13, 20.0), (90, 40, 5, 18.0), (-90, 44, 7, 17.0)) if deep else ((180, 26, 15, 14.5), (0, 27, 16, 15.0), (90, 40, 4, 16.0), (-90, 44, 6, 15.0)):
            for _ in range(rng.poisson(n * k * (.55 if deep else 1))):
                p = np.radians(phi + rng.normal(0, spread * .55))
                s = s0 + rng.uniform(-3.0, 2.0)
                w = np.exp(rng.uniform(np.log(.05), np.log(.13))) if deep else np.exp(rng.uniform(np.log(.012 + .006 * redness), np.log(.046 + .075 * redness)))
                al = rng.uniform(.25, .65) if deep else rng.uniform(.12, .75) ** 1.2 * (.80 + .85 * redness + .25 * amount)
                st.append((s * np.cos(p), s * np.sin(p), p + np.pi + rng.normal(0, .55 if deep else .40), w, al, rng.uniform(5, 13) if deep else 3.0 + 9.5 * rng.random() ** 1.3))
        st = np.array(st, np.float64) if st else np.zeros((1, 6))
        out.append(_grow(st, int(rng.integers(2 ** 31)), .42 if deep else .62, .16 if deep else .42 + .18 * redness, 8.6 if deep else 6.9 - .5 * redness, 60000))
    return out


# ---------------------------------------------------------------- the picture
@nb.njit(cache=True, fastmath=True, inline="always")
def _bs(G, u, v):
    """Smooth lookup in a random tile (periodic in both directions)."""
    n = G.shape[0]
    i, j = int(np.floor(u)), int(np.floor(v))
    fu, fv = u - i, v - j
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    i0, j0, i1, j1 = i % n, j % n, (i + 1) % n, (j + 1) % n
    return (G[j0, i0] * (1 - fu) + G[j0, i1] * fu) * (1 - fv) + (G[j1, i0] * (1 - fu) + G[j1, i1] * fu) * fv


@nb.njit(cache=True, fastmath=True, inline="always")
def _step(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


@nb.njit(cache=True, fastmath=True, parallel=True)
def _tint(sup, deep, G, share, base, flush, yellow, age, patchy, spots, spotc, rim, out):
    """sup, deep: vessel density. base: linear colour of clean sclera. Writes linear colour."""
    H = out.shape[0]
    half = H / 2
    for j in nb.prange(H):
        y0 = (half - j - .5) / half
        for i in range(H):
            x0 = (i + .5 - half) / half
            f = np.hypot(x0, y0)
            s = _inv(min(f, .999), share)
            k = s / max(f, 1e-6)
            x, y = x0 * k, y0 * k
            n1 = _bs(G, x / 5.5 + 11, y / 5.5 + 3) + .5 * _bs(G, x / 2.3 + 5, y / 2.3 + 40)
            n2 = _bs(G, x / .85 + 23, y / .85 + 9) + .6 * _bs(G, x / .33 + 70, y / .33 + 31)
            out_ = _step(8.5, 18.0, s * (1 + .10 * n1) + .9 * abs(x) / max(s, 1e-6) - .4)
            side = _step(.55, 1.0, abs(x) / max(s, 1e-6))
            r, g, b = base
            # blood in the tissue: pinker toward the corners
            q = .035 + .15 * out_ + .03 * n2 * out_ + flush * (.42 + 1.05 * out_ + .20 * n1 + .06 * n2)
            q = max(q, 0.0)
            r, g, b = r * np.exp(-.16 * q), g * np.exp(-1.05 * q), b * np.exp(-.95 * q)
            # fat and pigment: yellow, most beside the cornea in the lid gap
            m = np.exp(-((s - 9.4) / 1.7) ** 2) * np.exp(-(y / 2.4) ** 2) * side * max(.6 + .5 * n2 + .3 * n1, 0.0)
            q = .10 * yellow + .55 * yellow * (1 + .25 * n1) + age * (.12 + .24 * m) + .05 * max(n1, 0.0)
            r, g, b = r * np.exp(-.05 * q), g * np.exp(-.27 * q), b * np.exp(-1.0 * q)  # ochre, not lemon
            # brown patches, common on dark-skinned people
            if spots > 0:
                q = .5 + .22 * n1 + .09 * n2 + .50 * np.exp(-((s - 7.4) / 1.6) ** 2) - .35 * (1 - side)  # smudges, not islands with a coast
                q = _step(.62 - .45 * spots, 1.75 - .45 * spots, q) * spots * 1.25
                r, g, b = r * np.exp(-q * spotc[0]), g * np.exp(-q * spotc[1]), b * np.exp(-q * spotc[2])
            # thin white coat near the cornea lets the dark inside through: cooler and darker
            q = _step(9.2, 5.6, s) * rim
            r, g, b = r * (1 - .34 * q), g * (1 - .24 * q), b * (1 - .13 * q)
            m = 1 + patchy * .030 * n2 + .022 * n1
            q = deep[j, i]
            r, g, b = r * np.exp(-.20 * q) * m, g * np.exp(-.52 * q) * m, b * np.exp(-.38 * q) * m
            q = sup[j, i]
            out[j, i, 0], out[j, i, 1], out[j, i, 2] = r * np.exp(-(.10 + .40 * q) * q), g * np.exp(-1.9 * q), b * np.exp(-1.75 * q)


@nb.njit(cache=True, fastmath=True, parallel=True)
def _compose(tint, soft, sup, lut, out, code):
    """tint: linear colour, soft: (deep vessels, glow around the fine ones), both small. sup: fine vessels at full size."""
    H, h = sup.shape[0], tint.shape[0]
    k = h / H
    for jj in nb.prange(H):
        y = min(max((jj + .5) * k - .5, 0.0), h - 1.001)
        j = int(y)
        fy = y - j
        for i in range(H):
            x = min(max((i + .5) * k - .5, 0.0), h - 1.001)
            c = int(x)
            fx = x - c
            w0, w1, w2, w3 = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
            q = soft[j, c, 0] * w0 + soft[j, c + 1, 0] * w1 + soft[j + 1, c, 0] * w2 + soft[j + 1, c + 1, 0] * w3
            p = .82 * sup[jj, i] + .30 * (soft[j, c, 1] * w0 + soft[j, c + 1, 1] * w1 + soft[j + 1, c, 1] * w2 + soft[j + 1, c + 1, 1] * w3)
            for n in range(3):
                v = tint[j, c, n] * w0 + tint[j, c + 1, n] * w1 + tint[j + 1, c, n] * w2 + tint[j + 1, c + 1, n] * w3
                if q > 0 or p > 0:
                    v *= np.exp(-(.20, .52, .38)[n] * q - ((.10 + .40 * p) if n == 0 else 1.9 if n == 1 else 1.75) * p)
                if code.shape[0] == H:
                    code[jj, i, n] = lut[int(min(max(v, 0.0), 1.0) * 16384 + .5)]
                else:
                    out[jj, i, n] = v


def white(seed, size=4096, share=.25, tint=(1, 1, 1), veins=.3, redness=0.0, yellowing=0.0, age=0.0, spots=0.0, spot_colour=(.55, 1.0, 1.5), encode=False):
    """Linear RGB picture (size, size, 3), or sRGB bytes with encode=True (saves time and 200 MB for the largest size)."""
    rng = np.random.default_rng((seed, 9))
    sup = np.zeros((size, size), F)
    sd, ss = vessels(seed, veins, redness)
    small = min(max(size // 2, 256), 1024)
    d2, s2 = np.zeros((small, small), F), np.zeros((small, small), F)
    _draw(sd, share, d2, .05)
    d2 = cv2.GaussianBlur(d2, (0, 0), max(.055 * small / 2 * (.955 - share) / (SEEN - LIMBUS), .5))
    _draw(ss, share, sup, 0.0)
    halo = cv2.GaussianBlur(cv2.resize(sup, (small, small), interpolation=cv2.INTER_AREA), (0, 0), max(.045 * small / 2 * .7 / 18, .5))
    base = colour.lab_to_lin(np.array([71.0, 3.8, 6.0 + 3.0 * age])) * np.asarray(tint, float)
    low = np.empty((small, small, 3), F)
    none = np.zeros((small, small), F)
    _tint(none, none, rng.standard_normal((97, 97)).astype(F), share, base.astype(np.float64), float(redness * .62 + .04 * veins), float(yellowing * 1.9), float(age), 1.0, float(spots), np.array(spot_colour, np.float64), 1.0, low)
    out, code = np.empty((1, 1, 3) if encode else (size, size, 3), F), np.empty((size, size, 3) if encode else (1, 1, 3), np.uint8)
    _compose(low, np.stack([d2, halo], -1), sup, colour._encode_lut(), out, code)
    return code if encode else out


@nb.njit(cache=True, fastmath=True, parallel=True)
def _edge(G, share, rx, ry, wide, arcus, cloud, out, milk):
    """Opacity of the shell (1 white, 0 clear) and how much of that opacity is milky haze instead of sclera."""
    H = out.shape[0]
    half = H / 2
    for j in nb.prange(H):
        y0 = (half - j - .5) / half
        for i in range(H):
            x0 = (i + .5 - half) / half
            f = np.hypot(x0, y0)
            if f > share * 1.45:
                out[j, i], milk[j, i] = 1, 0
                continue
            s = _inv(f, share)
            k = s / max(f, 1e-6)
            x, y = x0 * k, y0 * k
            n = _bs(G, x / 1.6 + 7, y / 1.6 + 19) + .22 * _bs(G, x / .45 + 33, y / .45 + 2)
            e = np.hypot(x / rx, y / ry) * rx + .05 * n
            t = min(max((e - (rx - .70 * wide)) / (1.28 * wide), 0.0), 1.0)
            a = t * t * t * (t * (6 * t - 15) + 10)
            h = 0.0
            if arcus > 0:
                top = .55 + .45 * abs(y) / max(s, 1e-6)
                h = arcus * top * np.exp(-((e - rx + 1.05) / (.36 + .25 * arcus)) ** 2) * (.9 + .12 * n)
            if cloud > 0:
                h = max(h, cloud * (.62 + .30 * np.exp(-(s / 3.2) ** 2) + .10 * n + .06 * _bs(G, x / .12 + 3, y / .12 + 60)))
            h = min(max(h, 0.0), .97) * (1 - a)
            out[j, i], milk[j, i] = a + h, h / max(a + h, 1e-6)


def edge(seed, size, share, rx=5.95, ry=5.62, soft=1.0, arcus=0.0, cloud=0.0):
    """(opacity, milk) pictures. rx, ry: half width and height of the clear window in mm along the surface."""
    rng = np.random.default_rng((seed, 13))
    a, m = np.empty((size, size), F), np.empty((size, size), F)
    _edge(rng.standard_normal((97, 97)).astype(F), share, float(rx), float(ry), float(soft), float(arcus), float(cloud), a, m)
    return a, m


def patch(seed, size, share, amount):
    """A burst vessel: blood density 0..1 beside the cornea with ragged edges."""
    rng = np.random.default_rng((seed, 21))
    n = 512
    x = (np.arange(n) + .5) / n * 2 - 1
    X, Y = np.meshgrid(x, -x)
    f = np.hypot(X, Y)
    s = np.where(f < share, f * LIMBUS / share, LIMBUS + (f - share) / (.955 - share) * (SEEN - LIMBUS))
    X, Y = X * s / np.maximum(f, 1e-6), Y * s / np.maximum(f, 1e-6)
    g = cv2.resize(rng.standard_normal((40, 40)).astype(F), (n, n), interpolation=cv2.INTER_CUBIC) + .6 * cv2.resize(rng.standard_normal((110, 110)).astype(F), (n, n), interpolation=cv2.INTER_CUBIC)
    side = 1 if rng.random() < .6 else -1
    cx, cy, rx, ry = side * (9.6 + 1.5 * amount), rng.uniform(-3, .5), 1.6 + 5.2 * amount, 1.5 + 5.5 * amount
    e = np.hypot((X - cx) / rx, (Y - cy) / ry) + .16 * g
    q = np.clip((1.05 - e) / .30, 0, 1) * np.clip((s - 6.3) / .8, 0, 1) * (.75 + .25 * np.clip(g, -1, 1))
    return cv2.resize(q.astype(F), (size, size), interpolation=cv2.INTER_LINEAR)
