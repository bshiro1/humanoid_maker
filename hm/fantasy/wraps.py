"""Bandages of a mummy: strips of old linen wound round head, trunk and limbs, painted into the skin pictures (fantasy.skin = bandages).

Every spot has a height along its limb (s) and an angle round it. A strip is a line of constant s + n * width * angle / full circle; with a whole n it meets itself again
behind the body. Three windings with different n lie on each other, so strips cross as they do when somebody winds them by hand. On the head one winding runs over the
crown and under the chin. What no strip covers is the skin of whoever is inside; eyes, nose and mouth stay free.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .sculpt import step

LINEN = (.36, .285, .185)  # linear light, two thousand years old
_ALL = 2.0
# region: three windings (axis 0 round the limb, 1 over crown and chin; n; width in cm; share of the strips that are there), from the inside out
TURNS = np.array([[(0, 1, 4.6, _ALL), (0, -5, 5.0, .65), (0, 7, 4.4, .45)],  # trunk
                  [(0, 1, 3.1, _ALL), (0, -2, 3.4, .60), (0, 3, 3.1, .40)],  # arm
                  [(0, 1, 3.9, _ALL), (0, -2, 4.3, .60), (0, 3, 3.8, .40)],  # leg
                  [(0, 1, 2.9, _ALL), (1, 1, 3.4, .55), (0, -3, 3.0, .50)]], np.float32)  # head


def _middle(p, on, along, at):
    """Centre line of a limb: the mean of `at` for every 2 cm of `along`, on the whole picture"""
    k = np.clip(along / 2, 0, 99).astype(int)
    n = np.bincount(k[on], minlength=100).astype(float)
    m = np.bincount(k[on], at[on], minlength=100) / np.maximum(n, 1)
    good = np.nonzero(n > 20)[0]
    return np.interp(along / 2 - .5, good, m[good]) if len(good) else np.zeros_like(along)


def frame(p):
    """Per spot of the picture: region, heights and angles for both axes, distance from the hole in front of eyes, nose and mouth (1 at its rim)"""
    x, y, z, m = p.x, p.y, p.z, p.A.mask
    region = np.zeros(x.shape, np.int8)
    hole = np.full(x.shape, 9.0)
    if p.part == "head":
        region[y > 146.5] = 3
        s, a = np.where(region == 3, y - .22 * z, y), np.arctan2(x, z - np.where(region == 3, 1.5, -1.0))
        s2, a2 = z + .15 * y, np.arctan2(x, y - 158.0)
        q = np.minimum(np.hypot(p.ax / 5.6, (y - 160.5) / 1.7), np.hypot(p.ax / 2.7, (y - 155.6) / 4.0))
        hole = np.where(z > 3, q, 9.0)
    else:
        region[(p.arm > .5)] = 1
        leg = (y < 83) & (p.arm <= .5)
        region[leg] = 2
        on = leg & m
        cx, cz = _middle(p, on, y, p.ax), _middle(p, on & (z < 6), y, z)
        s = np.where(region == 1, p.t, np.where(leg, y - .8 * np.maximum(z - 3, 0) * step(13, 7, y), y))
        a = np.where(region == 1, p.turn, np.where(leg, np.arctan2(p.ax - cx, z - cz), np.arctan2(x, z + 1.0)))
        s2, a2 = s, a
    return region, [np.float32(q) for q in (s, np.cos(a), np.sin(a), s2, np.cos(a2), np.sin(a2), hole)]


@nb.njit(fastmath=True, cache=True)
def _rnd(i, k):
    x = math.sin(i * 12.9898 + k * 78.233) * 43758.5453
    return x - math.floor(x)


@nb.njit(fastmath=True, cache=True)
def _soft(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _wind(region, Q, F, turns, linen, seed, thread, mask, rgb, rough, h, keep):
    """Q: heights, angles and the hole; F: slow noise (warp, second warp, fray, stain, crumple), all on the coarse picture"""
    S, C = rgb.shape[0], region.shape[0]
    k = C / S
    for r in nb.prange(S):
        q, f = np.empty(Q.shape[2], np.float32), np.empty(F.shape[2], np.float32)
        v = min(max((r + .5) * k - .5, 0.0), C - 1.001)
        r0 = int(v)
        fv = v - r0
        for c in range(S):
            if not mask[r, c]:
                continue
            u = min(max((c + .5) * k - .5, 0.0), C - 1.001)
            c0 = int(u)
            fu = u - c0
            w00, w01, w10, w11 = (1 - fv) * (1 - fu), (1 - fv) * fu, fv * (1 - fu), fv * fu
            for i in range(Q.shape[2]):
                q[i] = w00 * Q[r0, c0, i] + w01 * Q[r0, c0 + 1, i] + w10 * Q[r0 + 1, c0, i] + w11 * Q[r0 + 1, c0 + 1, i]
            for i in range(F.shape[2]):
                f[i] = w00 * F[r0, c0, i] + w01 * F[r0, c0 + 1, i] + w10 * F[r0 + 1, c0, i] + w11 * F[r0 + 1, c0 + 1, i]
            g = region[r0 + int(fv > .5), c0 + int(fu > .5)]
            high, cover, tone, shade, weave, pleat = 0.0, 0.0, 1.0, 1.0, 0.0, 0.0
            for j in range(3):
                axis, n, w, share = turns[g, j]
                s, co, si = (q[0], q[1], q[2]) if axis < .5 else (q[3], q[4], q[5])
                a = math.atan2(si, co) / (2 * math.pi)
                x = s / w + n * a + (f[0] if j != 1 else f[1]) * .9 / w
                i = math.floor(x)
                t = x - i
                key = j * 7.0 + g * 31.0 + seed
                here = _rnd(i, key) < share
                gap = .03 + .20 * _rnd(i, key + 3) * (j == 0) + .10 * _rnd(i, key + 5) * (j > 0)  # strips are not all as wide as each other
                d = min(t - gap * .5, 1 - gap * .5 - t) * w + f[2] * .07
                rim = (q[6] + .28 * (_rnd(i, key + 9) - .5) - 1) * 2.6  # every strip ends a little earlier or later in front of the face
                d = min(d, rim)
                if here and d > 0:
                    on = _soft(0.0, .035, d)
                    body = _soft(0.0, .13, d)
                    high += on * (260 + 520 * body)
                    e = (1 + .50 * (_rnd(i, key + 11) - .5)) * (1 - .52 * math.exp(-d / .26))
                    tone = tone * (1 - on) + e * on
                    shade = shade * (1 - on) + on
                    cover = max(cover, on)
                    along = 2 * math.pi * a * (4.2 if g == 1 else 6.0 if g == 2 else 8.5 if g == 3 else 14.0)  # cm round the limb
                    weave = math.sin(6.2832 * thread * (t * w + .04 * f[4])) * .5 + math.sin(6.2832 * thread * along) * .5
                    pleat = math.sin(6.2832 * (t * (2.3 + 1.6 * _rnd(i, key + 13)) + .9 * f[4] + _rnd(i, key + 15))) * body  # folds that run along the strip
                else:  # in the shadow of the strips beside it
                    away = 9.0
                    if here:
                        away = -d
                    else:
                        if _rnd(i - 1, key) < share:
                            away = min(away, t * w)
                        if _rnd(i + 1, key) < share:
                            away = min(away, (1 - t) * w)
                        if rim < 0:
                            away = 9.0
                    shade *= 1 - .85 * math.exp(-max(away, 0.0) / .17)
            stain = min(max(f[3], 0.0), 1.0)
            for i in range(3):
                b = rgb[r, c, i] / 255.0
                b = b / 12.92 if b <= .04045 else ((b + .055) / 1.055) ** 2.4
                l = linen[i] * tone * (1 + .10 * f[4] + .13 * weave + .07 * pleat) * (1 - stain * (.42, .52, .60)[i])
                o = (b * (.42 + .58 * shade) * (1 - cover) + l * (.35 + .65 * shade) * cover)
                o = min(max(o, 0.0), 1.0)
                rgb[r, c, i] = int(255 * (12.92 * o if o <= .0031308 else 1.055 * o ** (1 / 2.4) - .055) + .5)
            rough[r, c] = int(rough[r, c] * (1 - cover) + 226 * cover)
            h[r, c] += high + cover * (55 * f[4] + 60 * weave + 110 * pleat)
            keep[r, c] *= 1 - cover


def apply(p, S, mask, colour, where, seed, relief, rgb, rough, h, keep):
    """Wind the bandages over one skin picture. where: 1 where they may lie. Returns the share of the skin they cover"""
    region, Q = frame(p)
    Q[-1] = np.minimum(Q[-1], np.float32(2 * where))
    F = np.stack([p.fbm(.16, seed + 1), p.fbm(.21, seed + 2), p.fbm(2.6, seed + 3), np.float32(step(.02, .55, p.fbm(.10, seed + 4) + .35 * p.fbm(.6, seed + 5)) * .8 + .22 * step(.1, .5, p.fbm(1.7, seed + 6))), p.fbm(1.5, seed + 7)], -1).astype(np.float32)
    per_cm = S / (170 if p.part == "body" else 46)
    g = np.zeros((S, S), np.float32)
    _wind(region, np.stack(Q, -1), F, TURNS, np.array(colour, np.float32), float(seed % 97), min(8.0, per_cm / 4), mask, rgb, rough, g, keep)
    h += g * float(relief)
    return 1 - float(keep[mask].mean())
