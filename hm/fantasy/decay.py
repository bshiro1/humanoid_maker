"""Dead flesh: drained, livid skin that peels, and a few deep wounds with a torn rim, a wall, and dried muscle at the bottom.

The way make-up artists build it: most of the skin stays skin. It loses its blood, turns purple where the last blood sank to, dries and flakes.
Wounds are few, sit where a face would really be hurt (cheek, brow, jaw, neck), and what ran out of them dried on the way down.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from ..skin.kernels import _bil
from .kernels import ENC, LUT, _cell, _st, perlin
from .sculpt import step

# places on the head (template centimetres, left side) and how large a wound there may be; the first ones come first
HEAD = [((5.5, 155.4, 10.0), 1.75), ((4.0, 168.0, 10.8), 1.35), ((5.4, 151.6, 8.2), 1.25), ((5.0, 143.2, 4.6), 1.7), ((6.7, 163.2, 6.8), 1.25), ((2.6, 149.4, 11.8), .85), ((2.8, 141.0, 7.2), 1.5), ((1.5, 157.0, 14.2), .55), ((4.2, 173.0, 7.6), 1.5), ((8.0, 158.0, 1.2), 1.0)]
TONE = {"livid": (.36, .52, .38), "olive": (.24, .10, .44), "halo": (.40, .60, .54)}  # share of red, green and blue light that is swallowed


def _sites(amount, rng):
    """[(place, radius, direction, stretch)] on the whole person, centimetres"""
    from .skin import place

    out = []
    n = int(np.clip(round(amount * 10), 1, len(HEAD)))
    side = 1.0 if rng.random() < .5 else -1.0
    for i in range(n):
        (x, y, z), r = HEAD[i]
        out.append((np.array([x * (side if i % 2 == 0 else -side), y, z]) + rng.normal(0, .35, 3), r * rng.uniform(.75, 1.2)))
    b = place("body", 256)
    P, N = b.P[b.A.mask], b.N[b.A.mask]
    ax, y = np.abs(P[:, 0]), P[:, 1]
    P = P[((ax > 17) & (y > 74) & (y < 137)) | ((y < 46) & (y > 9)) | ((y > 133) & (ax > 7)) | ((N[:, 2] < -.5) & (y > 112) & (y < 136))]  # arms, shins, shoulders, upper back
    for _ in range(int(np.clip(round(amount * 24), 1, 14))):
        out.append((P[int(rng.integers(len(P)))].astype(float), rng.uniform(1.1, 2.9)))
    res = []
    for c, r in out:
        d = rng.normal(0, 1, 3)
        res.append((c, r, d / np.linalg.norm(d), rng.uniform(1.3, 2.1)))
    return res


def fields(p, amount, rng):
    """(millimetres inside the edge of a wound, dried blood under it, livid, olive, peeling) on the coarse grid. The same for head and body, so they meet."""
    E, run = np.full(p.x.shape, -99.0, np.float32), np.zeros_like(p.x)
    seed = int(rng.integers(1, 9000))
    warp = np.stack([p.fbm(.55, seed + i) for i in range(3)], -1)
    streak = p.fbm(1.9, seed + 5) + .5 * p.fbm(4.5, seed + 6)
    lo, hi = p.P[p.A.mask].min(0) - 8, p.P[p.A.mask].max(0) + 8
    for c, r, d, stretch in _sites(amount, rng):
        if (c < lo).any() or (c > hi).any():
            continue
        q = p.P - c.astype(np.float32) + warp * (1.05 * r)
        a = q @ d.astype(np.float32)
        q = q - a[..., None] * d.astype(np.float32) * (1 - 1 / stretch)
        E = np.maximum(E, (r / stretch ** .4 - np.linalg.norm(q, axis=-1)) * 10)
        below = c[1] - p.y  # what ran down
        far = np.hypot(p.x - c[0] + .5 * warp[..., 0], (p.z - c[2]) * .6)
        run = np.maximum(run, step(0, .5 * r, below) * step(r * 1.0, r * .2, far + .9 * np.abs(streak) * r) * step(r * 1.2 + 4.5, r * .5, below + 3.0 * streak))
    n = p.fbm(.38, seed + 9) + .45 * p.fbm(1.2, seed + 10)
    low = .55 * step(.2, -.75, p.N[..., 1]) * (1 - np.exp(-((p.y - 145) / 5) ** 2))  # the undersides, where blood sinks to; the neck has one tone all around
    x, y, z, ax = p.x, p.y, p.z, p.ax
    neck = .75 * step(150.5, 146, y) * step(134, 143, y) * (ax < 14)
    livid, olive = low + neck, .45 * step(151, 145, y) * step(130, 142, y) * (ax < 14)
    if p.part == "head":
        eye = np.exp(-((ax - 3.2) / 2.0) ** 2 - ((y - 159.8) / 1.5) ** 2) * step(6, 9, z)
        livid = livid + .75 * step(7.2, 8.2, ax) * step(6, 2, z) * step(150, 153, y) + .60 * eye + .35 * step(156.5, 153.5, y) * step(3.5, 6.0, ax) * step(149, 151, y) + 1.0 * step(-.8, .8, p.A["lip_s"])
        olive = olive + .55 * step(162.5, 166, y) * step(3, 6, ax) + .5 * np.exp(-((ax - 4.6) / 1.6) ** 2 - ((y - 153.5) / 2.2) ** 2)
    else:
        livid = livid + .9 * p.arm * step(28, 44, p.t) + .9 * step(40, 14, y)
        olive = olive + .8 * np.exp(-((y - 100) / 9) ** 2) * (1 - p.arm)
    livid = np.clip(livid * 1.15 + 1.1 * n - .12, 0, 1)
    olive = np.clip(olive + 1.2 * p.fbm(.5, seed + 12) - .10, 0, 1)
    peel = step(.05, .45, p.fbm(.7, seed + 14) + .10 + .25 * step(-14, -2, E))
    if p.part == "head":
        peel = np.maximum(peel, .9 * step(-.6, .6, p.A["lip_s"]))
    f = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    return f(E), f(run), f(livid), f(olive), f(peel), seed


@nb.njit(cache=True, parallel=True)
def _paint(Px, Py, Pz, mask, on, E, run, livid, olive, peel, seed, relief, fine, tl, to, th, rgb, rough, h, keep):
    S = mask.shape[0]
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if not mask[y, x]:
                continue
            u = (x + .5) / S
            a = _bil(on, u, v)
            if a < .01:
                continue
            X, Y, Z = _bil(Px, u, v), _bil(Py, u, v), _bil(Pz, u, v)
            n1 = perlin(X * 1.1, Y * 1.1, Z * 1.1, seed)
            n2 = perlin(X * 2.9, Y * 2.9, Z * 2.9, seed + 1)
            n3 = perlin(X * 8.5, Y * 8.5, Z * 8.5, seed + 2)
            n4 = perlin(X * 24, Y * 24, Z * 24, seed + 3) if fine else 0.0
            c0, c1, c2 = LUT[rgb[y, x, 0]], LUT[rgb[y, x, 1]], LUT[rgb[y, x, 2]]
            ro = rough[y, x] / 255.0
            hh = 0.0
            # drained and livid
            lv, ol = _bil(livid, u, v), _bil(olive, u, v)
            lv = min(max(lv + .35 * n2 + .22 * n3, 0.0), 1.0) * a
            ol = min(max(ol + .25 * n2, 0.0), 1.0) * a * .62
            m = 1 + (.10 * n2 + .09 * n3 + .06 * n4) * a
            c0, c1, c2 = c0 * (1 - tl[0] * lv) * (1 - to[0] * ol) * m, c1 * (1 - tl[1] * lv) * (1 - to[1] * ol) * m, c2 * (1 - tl[2] * lv) * (1 - to[2] * ol) * m
            # the dry outer skin comes off in ragged patches with a pale, lifted edge
            pe = _bil(peel, u, v) * a
            if pe > .02:
                f = .60 * perlin(X * 1.9, Y * 1.9, Z * 1.9, seed + 7) + .42 * n2 + .30 * n3 + .16 * n4
                lim = .52 - .34 * pe
                bare = _st(lim, lim + .03, f)
                edge = _st(lim - .055, lim - .006, f) * (1 - bare) * pe
                q = .55 * edge
                c0, c1, c2 = c0 * (1 - q) + .47 * q, c1 * (1 - q) + .42 * q, c2 * (1 - q) + .34 * q
                q = bare * pe
                c0, c1, c2 = c0 * (1 - .14 * q), c1 * (1 - .30 * q), c2 * (1 - .28 * q)
                hh += 55 * edge - 45 * q + 14 * n4 * pe
                ro += .12 * edge - .08 * q
            e = _bil(E, u, v)
            if e > -14:
                e += 1.5 * n2 + .85 * n3 + .40 * n4
                inn = _st(.0, .30, e)
                q = _st(-10.5, -1.2, e + 2.2 * n1) * (1 - inn) * a
                c0, c1, c2 = c0 * (1 - th[0] * q), c1 * (1 - th[1] * q), c2 * (1 - th[2] * q)  # bruised for a centimetre around
                rim = _st(-2.6, -.35, e + .5 * n3) * (1 - inn) * a
                k = .80 * rim
                c0, c1, c2 = c0 * (1 - k) + .070 * (1 + .8 * n3) * k, c1 * (1 - k) + .036 * (1 + .8 * n3) * k, c2 * (1 - k) + .026 * (1 + .8 * n3) * k
                hh += 210 * rim * (1 + 1.2 * n3) + 60 * rim * n4
                ro += .12 * rim
                if inn > 0:
                    fib = perlin(X * 10 + 1.6 * n2, Y * 2.1, Z * 10, seed + 9) + .5 * perlin(X * 25, Y * 4.5, Z * 25, seed + 10)
                    t = min(max(.42 + .75 * fib + .40 * n2, 0.0), 1.0)
                    f0, f1, f2 = .022 + .088 * t, .0085 + .0165 * t, .0070 + .0115 * t  # dried muscle in strands
                    fat = _st(.12, .42, n3 + .30 * fib + .10) * _st(.3, .9, e) * (1 - _st(1.6, 3.8, e)) * .75
                    f0, f1, f2 = f0 * (1 - fat) + .270 * fat, f1 * (1 - fat) + .185 * fat, f2 * (1 - fat) + .085 * fat
                    crust = _st(-.02, .26, perlin(X * 2.1, Y * 2.1, Z * 2.1, seed + 11) + .45 * n3)
                    f0, f1, f2 = f0 * (1 - .8 * crust) + .013 * .8 * crust, f1 * (1 - .8 * crust) + .0065 * .8 * crust, f2 * (1 - .8 * crust) + .0052 * .8 * crust
                    wall = (1 - _st(.25, 1.3, e))
                    f0, f1, f2 = f0 * (1 - .45 * wall), f1 * (1 - .5 * wall), f2 * (1 - .5 * wall)
                    wet = _st(.10, .40, perlin(X * 1.7, Y * 1.7, Z * 1.7, seed + 12) + .2 * n3) * (1 - crust)
                    q = inn * a
                    c0, c1, c2 = c0 * (1 - q) + f0 * q, c1 * (1 - q) + f1 * q, c2 * (1 - q) + f2 * q
                    ro = ro * (1 - q) + (.62 + .16 * crust - .36 * wet + .10 * n3) * q
                    hh += q * (-780 * _st(.05, 1.25, e) - 420 * _st(1.2, 5.5, e) + (230 * fib + 170 * n3 + 60 * n4) * _st(.4, 1.6, e) + 160 * crust)
                keep[y, x] *= 1 - min(.96 * inn + .55 * rim, 1.0) * a
            # what ran out dried on the way down: thin where it slid, thick and cracked where it stopped
            b = _bil(run, u, v) * a
            if b > .02:
                b *= _st(-.30, .28, perlin(X * 4.4, Y * .8, Z * 4.4, seed + 13) + .55 * n3) * (.62 + .5 * n2)
                d1, d2, rid, _, _, _ = _cell(X * 7.5, Y * 7.5, Z * 7.5, seed + 15)
                b *= .55 + .45 * _st(.02, .10, d2 - d1)
                b = min(max(b * .85, 0.0), .9) * (1 - (_st(.0, .3, e) if e > -14 else 0.0))
                c0, c1, c2 = c0 * (1 - b) + .034 * b, c1 * (1 - b) + .0105 * b, c2 * (1 - b) + .0078 * b
                hh += 45 * b
                ro = ro * (1 - .5 * b) + .58 * .5 * b
            rgb[y, x, 0] = ENC[int(np.sqrt(min(max(c0, 0.0), 1.0)) * 4096 + .5)]
            rgb[y, x, 1] = ENC[int(np.sqrt(min(max(c1, 0.0), 1.0)) * 4096 + .5)]
            rgb[y, x, 2] = ENC[int(np.sqrt(min(max(c2, 0.0), 1.0)) * 4096 + .5)]
            rough[y, x] = int(min(max(ro, .12), .98) * 255 + .5)
            h[y, x] += hh * relief


def apply(p, mask, on, amount, seed, relief, rgb, rough, h, keep):
    """on: where the skin is dead (0..1, coarse grid). amount: 0..1, how many wounds and how large"""
    E, run, livid, olive, peel, s = fields(p, amount, np.random.default_rng(seed))
    T = [np.array(TONE[k], np.float64) for k in ("livid", "olive", "halo")]
    _paint(p.x, p.y, p.z, mask, np.ascontiguousarray(on, np.float32), E, run, livid, olive, peel, s, float(relief), mask.shape[0] >= 2048, *T, rgb, rough, h, keep)
