"""Compiled per-pixel loops of the surfaces beyond skin. P = template position in centimetres on a coarse grid, cov = how much of the surface shows.

Every kernel changes the finished pictures in place: rgb and rough (uint8), h (float32, micrometres to add), keep (float32 0..1: what is left of the pores)."""
from __future__ import annotations

import numba as nb
import numpy as np

from ..noise import perlin as _perlin
from ..skin.kernels import _bil

@nb.njit(cache=True)
def perlin(x, y, z, s):  # a real call: with the noise copied in sixty times these loops take minutes to compile
    return _perlin(x, y, z, s)


LUT = np.array([(c / 255 / 12.92 if c <= 10 else ((c / 255 + .055) / 1.055) ** 2.4) for c in range(256)], np.float32)


@nb.njit(cache=True)
def _enc(q):
    q = min(max(q, 0.0), 1.0)
    return q * 12.92 if q <= .0031308 else 1.055 * q ** (1 / 2.4) - .055


_q = (np.arange(4097) / 4096.0) ** 2
ENC = np.uint8(np.where(_q <= .0031308, _q * 12.92, 1.055 * _q ** (1 / 2.4) - .055) * 255 + .5)  # by the square root of the light: no power per pixel


@nb.njit(cache=True)
def _put(rgb, rough, y, x, a, r, g, b, ro):
    for c in range(3):
        t = r if c == 0 else g if c == 1 else b
        o = LUT[rgb[y, x, c]]
        rgb[y, x, c] = ENC[int(np.sqrt(min(max(o * (1 - a) + t * a, 0.0), 1.0)) * 4096 + .5)]
    if ro >= 0:
        rough[y, x] = int(rough[y, x] * (1 - a) + min(max(ro, .03), 1.0) * 255 * a + .5)


@nb.njit(cache=True)
def _st(a, c, x):
    t = min(max((x - a) / (c - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


@nb.njit(cache=True)
def _cell(x, y, z, seed):
    """Nearest and second nearest random point: (d1, d2, random of the cell, offset to it)"""
    ix, iy, iz = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    f1 = f2 = 1e9
    rid = ox = oy = oz = 0.0
    for i in range(ix - 1, ix + 2):
        for j in range(iy - 1, iy + 2):
            for k in range(iz - 1, iz + 2):
                h = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (seed * 2654435761)
                h = (h ^ (h >> 13)) * 1274126177 & 0x7fffffff
                a, b, c = (h & 1023) / 1023.0, ((h >> 10) & 1023) / 1023.0, ((h >> 20) & 1023) / 1023.0
                dx, dy, dz = i + a - x, j + b - y, k + c - z
                d = dx * dx + dy * dy + dz * dz
                if d < f1:
                    f2, f1, rid, ox, oy, oz = f1, d, a, dx, dy, dz
                elif d < f2:
                    f2 = d
    return np.sqrt(f1), np.sqrt(f2), rid, ox, oy, oz


@nb.njit(cache=True, parallel=True)
def plates(Px, Py, Pz, mask, near, cen, rad, nor, dire, cov, tint, light, ptint, plight, c1, c2, seed, relief, rgb, rough, h, keep):
    """Overlapping scales. tint: 0 colour one .. 1 colour two; light: paler underside.
    ptint, plight: the same once for every plate (-1 unknown), because a scale has one colour. Small ones are round grains, large ones overlap and carry a keel."""
    S, G, K = mask.shape[0], near.shape[0], near.shape[2]
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if not mask[y, x]:
                continue
            u = (x + .5) / S
            a = _bil(cov, u, v)
            if a < .01:
                continue
            X, Y, Z = _bil(Px, u, v), _bil(Py, u, v), _bil(Pz, u, v)
            gy, gx = min(int(v * G), G - 1), min(int(u * G), G - 1)
            best, bi, ba, bc, second = -1.0, -1, 0.0, 0.0, -1.0
            for q in range(K):
                i = near[gy, gx, q]
                r = rad[i]
                dx, dy, dz = X - cen[i, 0], Y - cen[i, 1], Z - cen[i, 2]
                dn = dx * nor[i, 0] + dy * nor[i, 1] + dz * nor[i, 2]
                if abs(dn) > 2.2 * r + .3:
                    continue
                if dx * dx + dy * dy + dz * dz > 3.2 * r * r:
                    continue
                al = (dx * dire[i, 0] + dy * dire[i, 1] + dz * dire[i, 2]) / r
                bx, by, bz = nor[i, 1] * dire[i, 2] - nor[i, 2] * dire[i, 1], nor[i, 2] * dire[i, 0] - nor[i, 0] * dire[i, 2], nor[i, 0] * dire[i, 1] - nor[i, 1] * dire[i, 0]
                ac = (dx * bx + dy * by + dz * bz) / r
                e = ac * ac / 1.62 + (al - .12) * (al - .12) / 2.0
                z = 1.0 + .42 * al - .20 * ac * ac
                if e >= 1:
                    continue
                if z > best:
                    second = best
                    best, bi, ba, bc = z, i, al, ac
                elif z > second:
                    second = z
            if bi < 0:  # skin between the plates
                d = .30
                _put(rgb, rough, y, x, a * .8, c1[0] * d, c1[1] * d, c1[2] * d, .5)
                h[y, x] += -relief * 120 * a
                keep[y, x] *= 1 - .6 * a
                continue
            r = rad[bi]
            rn, r2 = (bi * 2654435761 & 1023) / 1023.0, (bi * 1103515245 >> 5 & 1023) / 1023.0
            t, li = _bil(tint, u, v), _bil(light, u, v)
            if ptint[bi] >= 0:
                t, li = ptint[bi], plight[bi]
            edge = bc * bc / 1.62 + (ba - .12) * (ba - .12) / 2.0
            big = _st(.13, .34, r)
            keel = np.exp(-(bc / .15) ** 2) * _st(-.7, .3, ba) * big
            grain = perlin(X * 14, Y * 14, Z * 14, seed + 8)
            wear = perlin(X * 5, Y * 5, Z * 5, seed + 9)
            k = (.80 + .26 * _st(-.7, .8, ba) * big) * (.80 + .40 * rn) * (1 + .20 * grain + .16 * wear) * (1 + .12 * keel) * (1 - .55 * _st(.62, 1.0, edge))
            hh = relief * (r * 1e4 * (.24 * (best - 1) * (.3 + .7 * big) + .26 * np.sqrt(max(1 - edge, 0.0)) + .07 * keel - .10) + 16 * grain + 22 * wear)
            ro = .54 + .12 * grain + .10 * (r2 - .5) + .12 * wear + .18 * _st(.75, 1.0, edge)
            t = min(max(t + (r2 - .5) * .9 * (1 if 0.02 < t < .98 else 0), 0.0), 1.0)
            cr, cg, cb = (c1[0] * (1 - t) + c2[0] * t), (c1[1] * (1 - t) + c2[1] * t), (c1[2] * (1 - t) + c2[2] * t)
            if li > 0:
                cr, cg, cb = cr + (min(cr * 1.3 + .13, 1.0) - cr) * li, cg + (min(cg * 1.3 + .115, 1.0) - cg) * li, cb + (min(cb * 1.3 + .085, 1.0) - cb) * li
            _put(rgb, rough, y, x, a, cr * k, cg * k, cb * k, ro)
            h[y, x] += hh * a
            keep[y, x] *= 1 - .9 * a


@nb.njit(cache=True, parallel=True)
def coat(cov, col, mask, rgb, rough, keep):
    """The calm undercoat below hairs: col (c, c, 3) linear light"""
    S = mask.shape[0]
    c0, c1, c2 = col[..., 0].copy(), col[..., 1].copy(), col[..., 2].copy()
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if mask[y, x]:
                u = (x + .5) / S
                a = _bil(cov, u, v)
                if a > .004:
                    _put(rgb, rough, y, x, a, _bil(c0, u, v), _bil(c1, u, v), _bil(c2, u, v), .72)
                    keep[y, x] *= 1 - .8 * a


@nb.njit(cache=True, parallel=True)
def solid(Px, Py, Pz, mask, cov, mode, zoom, c1, c2, seed, relief, rgb, rough, metal, h, keep):
    """mode 0 stone, 1 bark, 2 crystal, 3 rotten, 4 metal, 5 fine pebbled scales"""
    S = mask.shape[0]
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if not mask[y, x]:
                continue
            u = (x + .5) / S
            a = _bil(cov, u, v)
            if a < .004:
                continue
            X, Y, Z = _bil(Px, u, v) / zoom, _bil(Py, u, v) / zoom, _bil(Pz, u, v) / zoom
            if mode == 0:
                n0 = perlin(X * .22, Y * .22, Z * .22, seed)
                n1 = perlin(X * .9, Y * .9, Z * .9, seed + 1)
                n2 = perlin(X * 3.1, Y * 3.1, Z * 3.1, seed + 2)
                n3 = perlin(X * 11, Y * 11, Z * 11, seed + 3)
                n4 = perlin(X * 31, Y * 31, Z * 31, seed + 4)
                wx, wy, wz = X + .55 * n1, Y + .55 * perlin(X * .9 + 7, Y * .9, Z * .9, seed + 5), Z + .4 * n2
                d1, d2, rid, _, _, _ = _cell(wx * .42, wy * .42, wz * .42, seed)
                crack = 1 - _st(.0, .075 + .05 * n1, d2 - d1)
                e1, e2, r3, _, _, _ = _cell(wx * 1.5, wy * 1.5, wz * 1.5, seed + 9)
                small = (1 - _st(0, .07, e2 - e1)) * _st(.05, .35, n1 + .2)
                pit = _st(.30, .55, n3 + .35 * n4)
                k = (.88 + .5 * n0 + .42 * n2 + .32 * n3 + .22 * n4) * (.80 + .35 * rid) * (1 - .72 * crack) * (1 - .5 * small) * (1 - .35 * pit)
                t = _st(.12, .42, n0 + .5 * n2 - .1)
                hh = 900 * n1 + 520 * n2 + 210 * n3 + 80 * n4 + 500 * (rid - .5) - 1300 * crack - 420 * small - 190 * pit
                ro = .80 + .15 * n3 - .18 * _st(.2, .5, n2)
                cr, cg, cb = (c1[0] * (1 - t) + c2[0] * t) * k, (c1[1] * (1 - t) + c2[1] * t) * k, (c1[2] * (1 - t) + c2[2] * t) * k
                w = a
            elif mode == 1:
                w1, w2 = perlin(X * .5, Y * .16, Z * .5, seed), perlin(X * 1.6, Y * .5, Z * 1.6, seed + 1)
                qx, qz, qy = X + 1.1 * w1 + .28 * w2, Z + 1.1 * perlin(X * .5 + 9, Y * .16, Z * .5, seed + 2), Y * .27 + .3 * w2
                d1, d2, rid, _, _, _ = _cell(qx * .95, qy * .95, qz * .95, seed)
                fur1 = 1 - _st(.03, .34, d2 - d1)
                fib = perlin(qx * 9, Y * .9, qz * 9, seed + 3) + .6 * perlin(qx * 22, Y * 2.0, qz * 22, seed + 4)
                cross = 1 - _st(.0, .05, abs(perlin(X * .8, Y * 1.7, Z * .8, seed + 6)))
                hi = 1 - fur1
                k = (.35 + .75 * hi) * (1 + .38 * fib) * (.82 + .36 * rid) * (1 - .35 * cross * hi)
                t = _st(.10, .35, perlin(X * .35, Y * .3, Z * .35, seed + 7) + .25 * fib) * hi
                hh = 1500 * hi ** .7 - 900 + 260 * fib + 300 * (rid - .5) - 300 * cross * hi
                ro = .84 + .1 * fib
                cr, cg, cb = (c1[0] * (1 - t) + c2[0] * t) * k, (c1[1] * (1 - t) + c2[1] * t) * k, (c1[2] * (1 - t) + c2[2] * t) * k
                w = a
            elif mode == 2:
                n1 = perlin(X * .5, Y * .5, Z * .5, seed)
                d1, d2, rid, ox, oy, oz = _cell(X * .62 + .5 * n1, Y * .40, Z * .62, seed)
                e1, e2, r3, px, py, pz = _cell(X * 1.9, Y * 1.2, Z * 1.9, seed + 3)
                th, ph = rid * 6.283, rid * 53.0
                tilt = ox * np.cos(th) + oy * np.sin(th) + oz * np.cos(ph)
                t2 = px * np.cos(r3 * 6.283) + py * np.sin(r3 * 6.283) + pz * np.cos(r3 * 41)
                edge = 1 - _st(.0, .05, d2 - d1)
                e_s = 1 - _st(.0, .05, e2 - e1)
                deep = perlin(X * 1.3 + 3 * tilt, Y * 1.3, Z * 1.3, seed + 5)
                frost = _st(.05, .4, perlin(X * 6, Y * 6, Z * 6, seed + 6))
                k = max(.62 + .75 * tilt + .22 * t2 + .55 * deep + .30 * rid, .34)
                t = min(max(.35 * edge + .22 * e_s + .30 * frost + .5 * max(tilt, 0.0), 0.0), 1.0)
                hh = 1900 * tilt + 420 * t2 + 260 * edge
                ro = .07 + .22 * frost
                cr, cg, cb = c1[0] * k * (1 - t) + c2[0] * t, c1[1] * k * (1 - t) + c2[1] * t, c1[2] * k * (1 - t) + c2[2] * t
                w = a
            elif mode == 3:
                n0 = perlin(X * .30, Y * .30, Z * .30, seed)
                n1 = perlin(X * .85, Y * .85, Z * .85, seed + 1)
                n2 = perlin(X * 2.9, Y * 2.9, Z * 2.9, seed + 2)
                n3 = perlin(X * 9, Y * 9, Z * 9, seed + 3)
                f = n0 * 1.5 + .60 * n1 + .22 * n2 + .10 * n3  # height of the field: wounds where it is high
                lim = .62 - .36 * a
                hole = _st(lim, lim + .045, f)
                rim = _st(lim - .16, lim, f) * (1 - hole)
                g1, g2, r3, _, _, _ = _cell(X * 1.1 + .5 * n1, Y * 1.1 + .5 * n2, Z * 1.1, seed + 11)
                vein = (1 - _st(.02, .075, g2 - g1)) * _st(-.1, .25, n1 + .1) * (1 - hole)
                stain = _st(.02, .42, perlin(X * .45 + 5, Y * .45, Z * .45, seed + 5) + .4 * n2)
                green = _st(.0, .4, perlin(X * .6, Y * .6 + 9, Z * .6, seed + 6))
                fib = perlin(X * 7 + 2 * n2, Y * 1.6, Z * 7, seed + 7)
                deep = _st(lim + .03, lim + .28, f)
                # outer skin: blotched, bruised, with dark veins
                o0, o1, o2 = LUT[rgb[y, x, 0]], LUT[rgb[y, x, 1]], LUT[rgb[y, x, 2]]
                kk = 1 + .35 * n2 + .22 * n3
                s0, s1, s2 = o0 * (1 - .42 * stain * a - .10 * green) * kk, o1 * (1 - .60 * stain * a + .05 * green) * kk, o2 * (1 - .42 * stain * a - .30 * green) * kk
                s0, s1, s2 = s0 * (1 - .40 * vein), s1 * (1 - .42 * vein), s2 * (1 - .22 * vein)
                q = min(rim * 1.15, 1.0)
                s0, s1, s2 = s0 * (1 - q) + .050 * q, s1 * (1 - q) + .018 * q, s2 * (1 - q) + .014 * q
                m0, m1, m2 = (.105 + .08 * fib) * (1 - .62 * deep), (.016 + .018 * fib) * (1 - .5 * deep), (.015 + .015 * fib) * (1 - .5 * deep)
                fat = _st(.25, .45, n3 + .3 * fib) * (1 - deep) * .45
                m0, m1, m2 = m0 + .30 * fat, m1 + .20 * fat, m2 + .07 * fat
                cr, cg, cb = s0 * (1 - hole) + m0 * hole, s1 * (1 - hole) + m1 * hole, s2 * (1 - hole) + m2 * hole
                hh = (-750 * hole - 700 * deep + 260 * fib * hole + 330 * rim + 70 * vein + 60 * n2 + 40 * n3)
                ro = (.55 + .12 * n3 - .1 * rim) * (1 - hole) + (.26 + .16 * n3 + .2 * fat) * hole
                w = min(a * 4, 1.0)
                k = 1.0
            elif mode == 4:
                n0, n2 = perlin(X * .5, Y * .5, Z * .5, seed), perlin(X * 5, Y * 5, Z * 5, seed + 1)
                br = perlin(X * 2.2, Y * 40, Z * 2.2, seed + 2)
                scr = 1 - _st(0, .012, abs(perlin(X * 1.4 + Y * .7, Y * 1.1 - X * .5, Z * 1.2, seed + 3)))
                scr *= _st(.12, .3, perlin(X * 1.1, Y * 1.1, Z * 1.1, seed + 4))
                k = 1 + .10 * n0 + .05 * n2 + .05 * br - .28 * scr
                hh = 3 * br - 14 * scr + 26 * n0
                ro = .27 + .14 * n0 + .08 * n2 + .05 * br + .18 * scr
                cr, cg, cb = c1[0] * k, c1[1] * k, c1[2] * k
                w = a
                metal[y, x] = max(metal[y, x], int(255 * min(a, 1.0)))
            else:
                d1, d2, rid, _, _, _ = _cell(X * 4.6, Y * 4.6, Z * 4.6, seed)
                b = _st(.0, .28, d2 - d1)
                t = _st(.1, .5, perlin(X * .5, Y * .5, Z * .5, seed + 1) + .15)
                k = (.50 + .62 * b) * (.82 + .36 * rid)
                hh = 190 * np.sqrt(b) - 110
                ro = .30 + .25 * (1 - b)
                cr, cg, cb = (c1[0] * (1 - t) + c2[0] * t) * k, (c1[1] * (1 - t) + c2[1] * t) * k, (c1[2] * (1 - t) + c2[2] * t) * k
                w = a
            _put(rgb, rough, y, x, w, max(cr, .001), max(cg, .001), max(cb, .001), ro)
            h[y, x] += hh * w * relief
            keep[y, x] *= 1 - (.92 if mode != 3 and mode != 4 else 1.0 if mode == 4 else .25) * w


@nb.njit(cache=True, parallel=True)
def marks(Px, Py, Pz, phase, cov, mask, mode, c, seed, rgb):
    """Coat patterns as colour only. 0 bands (phase in turns, cov = how wide), 1 rosettes, 2 dots, 3 plain patches"""
    S = mask.shape[0]
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if not mask[y, x]:
                continue
            u = (x + .5) / S
            a = _bil(cov, u, v)
            if a < .01:
                continue
            X, Y, Z = _bil(Px, u, v), _bil(Py, u, v), _bil(Pz, u, v)
            fine = perlin(X * 5, Y * 1.6, Z * 5, seed + 9) + .5 * perlin(X * 16, Y * 4, Z * 16, seed + 10)
            if mode == 0:
                p = _bil(phase, u, v) + .34 * perlin(X * .30, Y * .30, Z * .30, seed) + .10 * perlin(X * 1.1, Y * 1.1, Z * 1.1, seed + 1)
                br = perlin(X * .32 + 3, Y * .12, Z * .32, seed + 2)
                d = abs(p - np.floor(p) - .5) * 2  # 0 in the middle of a band
                w = a * (.62 + .9 * br)
                m = 1 - _st(w - .10, w + .06, d + .10 * fine)
            elif mode == 1:
                d1, d2, rid, ox, oy, oz = _cell(X * .36, Y * .36, Z * .36, seed)
                r = .30 + .12 * rid
                s = d1 + .10 * perlin(X * 1.3, Y * 1.3, Z * 1.3, seed + 1)
                gap = _st(-.10, .06, perlin(ox * 3.2 + rid * 50, oy * 3.2, oz * 3.2, seed + 3) + .16)
                m = _st(r - .15, r - .10, s + .03 * fine) * (1 - _st(r + .015, r + .075, s + .03 * fine)) * gap
                m = max(m, .30 * (1 - _st(r - .12, r - .04, s)))
                m *= min(a * 1.6, 1.0)
            elif mode == 2:
                d1, d2, rid, _, _, _ = _cell(X * .75, Y * .75, Z * .75, seed)
                r = .12 + .26 * rid
                m = (1 - _st(r, r + .06, d1 + .05 * fine)) * min(a * 1.6, 1.0)
            else:
                m = _st(.42, .58, a + .10 * fine)
            if m > .01:
                k = 1 + .18 * fine
                _put(rgb, rgb[..., 0], y, x, min(m * .93, 1.0), c[0] * k, c[1] * k, c[2] * k, -1)


@nb.njit(cache=True, parallel=True)
def lines(D, B, mask, wide, depth, hard, metal_c, rgb, rough, metal, h, keep):
    """Seams (D: centimetres to the next line) and joints of ribbed dark metal (B: 0..1 inside a joint, its place across the ribs in turns)"""
    S = mask.shape[0]
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if not mask[y, x]:
                continue
            u = (x + .5) / S
            b = _bil(B, u, v)
            if b > .02:
                q = (b - np.floor(b)) if b > 1 else 0.0
                rib = np.sin(b * 6.2832)
                k = .45 + .45 * rib
                a = min(b * 8, 1.0)
                _put(rgb, rough, y, x, a, metal_c[0] * k, metal_c[1] * k, metal_c[2] * k, .38 - .1 * rib)
                metal[y, x] = max(metal[y, x], int(230 * a))
                h[y, x] += a * (420 * rib - 700)
                keep[y, x] *= 1 - a
            d = _bil(D, u, v)
            if d > wide * 7:
                continue
            g = np.exp(-(d / wide) ** 2 * 1.4)
            lip = np.exp(-((d - wide * 2.1) / (wide * .9)) ** 2)
            f = 1 - .93 * min(g * 1.25, 1.0)
            for c in range(3):
                rgb[y, x, c] = int(_enc(LUT[rgb[y, x, c]] * f * (1 + hard * .5 * lip)) * 255 + .5)
            h[y, x] += -depth * g + depth * .22 * lip
            keep[y, x] *= 1 - g


@nb.njit(cache=True, parallel=True)
def glow(Px, Py, Pz, mask, cov, mode, zoom, seed, out):
    """Light under the skin on its own picture (uint8). 0 veins, 1 cracks, 2 dots of light"""
    S = out.shape[0]
    k = mask.shape[0] // S
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if not mask[min(y * k + k // 2, mask.shape[0] - 1), min(x * k + k // 2, mask.shape[0] - 1)]:
                continue
            u = (x + .5) / S
            a = _bil(cov, u, v)
            if a < .01:
                continue
            X, Y, Z = _bil(Px, u, v) / zoom, _bil(Py, u, v) / zoom, _bil(Pz, u, v) / zoom
            if mode == 0:
                n1, n2 = perlin(X * .55, Y * .55, Z * .55, seed), perlin(X * .55 + 11, Y * .55, Z * .55, seed)
                n3 = perlin(X * 1.9, Y * 1.9, Z * 1.9, seed + 1)
                qx, qy, qz = X + 1.3 * n1 + .25 * n3, Y * .62 + 1.0 * n2, Z + 1.0 * n1
                d1, d2, _, _, _, _ = _cell(qx * .40, qy * .40, qz * .40, seed)
                e1, e2, _, _, _, _ = _cell(qx * 1.15, qy * 1.15, qz * 1.15, seed + 5)
                on = _st(-.20, .28, perlin(X * .22, Y * .22, Z * .22, seed + 7) + a - .55)
                q1 = (d2 - d1) / (.012 + .030 * on * on)
                q2 = (e2 - e1) / .032
                g = np.exp(-q1 * q1) * on + .55 * np.exp(-q2 * q2) * _st(.35, .9, on) * _st(-.05, .2, n1) + .10 * np.exp(-q1 * .30) * on
            elif mode == 1:
                n1, n2 = perlin(X * .9, Y * .9, Z * .9, seed + 1), perlin(X * 3.1, Y * 3.1, Z * 3.1, seed + 2)
                d1, d2, _, _, _, _ = _cell((X + .55 * n1) * .42, (Y + .55 * perlin(X * .9 + 7, Y * .9, Z * .9, seed + 5)) * .42, (Z + .4 * n2) * .42, seed)  # the cracks of the stone
                on = _st(-.25, .2, perlin(X * .2, Y * .2, Z * .2, seed + 7) + a - .6)
                q = (d2 - d1) / (.045 + .03 * n1)
                g = (np.exp(-q * q) + .22 * np.exp(-q * .45)) * on
            else:
                d1, d2, rid, _, _, _ = _cell(X * .95, Y * .95, Z * .95, seed)
                r = .06 + .13 * rid
                g = (1 - _st(r * .6, r, d1) + .15 * np.exp(-d1 / r * .7)) * min(a, 1.0)
            out[y, x] = max(out[y, x], int(min(g, 1.0) * 255))


@nb.njit(cache=True, parallel=True)
def burn(light, colour, rgb, h, depth):
    """Skin under light sources takes on their colour; cracks and runes are cut in"""
    S, G = rgb.shape[0], light.shape[0]
    L = light
    for y in nb.prange(S):
        for x in range(S):
            q = L[y * G // S, x * G // S] / 255.0
            if q < .02:
                continue
            for c in range(3):
                o = LUT[rgb[y, x, c]]
                rgb[y, x, c] = int(_enc(o * (1 - .8 * q) + colour[c] * .55 * q) * 255 + .5)
            h[y, x] -= depth * q


@nb.njit(cache=True, parallel=True)
def stain(cov, c, rgb):
    """Change the colour and keep the light and dark of what is there"""
    S = rgb.shape[0]
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            a = _bil(cov, (x + .5) / S, v)
            if a < .01:
                continue
            o0, o1, o2 = LUT[rgb[y, x, 0]], LUT[rgb[y, x, 1]], LUT[rgb[y, x, 2]]
            l = min((o0 * .3 + o1 * .6 + o2 * .1) / .16, 1.8)
            for i in range(3):
                o = o0 if i == 0 else o1 if i == 1 else o2
                rgb[y, x, i] = int(_enc(o * (1 - a) + c[i] * l * a) * 255 + .5)
