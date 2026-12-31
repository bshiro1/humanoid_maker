"""Quick pictures on the processor: the whole dressed person with textures, hair cards, soft shadows and photographed light, in a second or two.

    from hm import quick
    rgb = quick.draw(ch.scene(2), {"view": "portrait", "azimuth": 25, "size": (900, 1100), "light": "studio"})      # uint8 (H, W, 3)

No Blender and no graphics card needed. The cameras and the lights are those of the path traced pictures (hm/blender/builder.py), so the two can be
compared side by side. For tiers 2 to 5: hair must be cards or meshes, the strands of tier 1 are not drawn.
"""
from __future__ import annotations

import functools
import math
import pathlib

import numba as nb
import numpy as np

from . import geom

ROOT = pathlib.Path(__file__).resolve().parents[1]
HDRI = ROOT / "data" / "hdri"
CACHE = ROOT / "data" / "cache"

VIEWS = {  # view: anchor, metres up, visible height, lens (as in hm/blender/builder.py)
    "full": ("body", 0, None, 70), "upper_body": ("eyes", -.30, .95, 80), "portrait": ("eyes", -.075, .52, 90), "head": ("eyes", -.022, .335, 90), "face": ("eyes", -.038, .215, 100),
    "closeup": ("eyes", -.030, .135, 110), "eyes": ("eyes", 0, .075, 120), "eye": ("eye_l", 0, .036, 150), "mouth": ("mouth", .002, .075, 120), "nose": ("nose", .004, .075, 120), "cheek": ("eye_l", -.033, .055, 135),
    "ear": ("ear_l", 0, .11, 110), "hair": ("eyes", .035, .36, 90), "hands": ("left_hand", -.06, .30, 90), "feet": ("left_foot", -.01, .42, 80), "legs": ("body_low", 0, 1.05, 70),
}
# lamps as (x to the character's left, y up, z to the front, size, watt, colour) around the focus; photo of the surroundings, its strength, turn, plain backdrop
RIGS = {
    "studio": ("brown_photostudio_02", .40, 60, (.15, .156, .168), [(-.95, .75, 1.35, .95, 38, (1, .972, .935)), (1.5, .15, .9, 1.5, 12.5, (.93, .965, 1)), (1.05, .95, -1.25, .55, 20, (1, .98, .95)), (-1.2, .4, -1.2, .5, 7, (.88, .94, 1))]),
    "beauty": ("studio_small_09", .36, 0, (.42, .42, .43), [(0, .85, 1.45, 1.0, 31, (1, .98, .96)), (0, -.75, 1.0, .9, 9, (1, .97, .95)), (1.2, .5, -.9, .5, 9, (1, 1, 1)), (-1.2, .5, -.9, .5, 9, (1, 1, 1))]),
    "dramatic": (None, .02, 0, (.012, .013, .016), [(-1.5, .5, .45, .45, 34, (1, .93, .84)), (1.1, .7, -1.2, .35, 24, (.72, .84, 1)), (1.0, .10, 1.35, 1.3, 4.2, (.80, .88, 1))]),
    "outdoor": ("spruit_sunrise", .80, 120, None, []), "overcast": ("overcast_soil", 1.25, 0, None, []), "forest": ("forest_slope", 1.45, 40, None, []),
    "night_city": ("shanghai_bund", .60, 200, None, [(-1.0, .7, 1.2, .6, 7, (1, .8, .62))]), "flat": (None, 1.3, 0, (.2, .2, .21), []),
}
FLAT = {"dramatic": (.5, .6, .8), "flat": (.78, .78, .78)}
BALANCE = {"outdoor": (.88, 1.0, 1.55), "forest": (1.12, 1.0, .82)}  # white balance of the photographs, as in hm/blender/builder.py
PLAIN, SKIN, EYE, HAIR, METAL, WET, FUR = range(7)
KIND = {"skin": SKIN, "flesh": WET, "eye": EYE, "hair": HAIR, "hair_cards": HAIR, "metal": METAL, "teeth": WET, "gums": WET, "tongue": WET, "mouth": WET}
CLEAR = ("tear", "cornea")  # films that only show as a glint: the eye below gets that glint
LEVELS = 13


# ---------------------------------------------------------------- drawing triangles
@nb.njit(cache=True, fastmath=True, parallel=True)
def _raster(P, T, UV, M, Z0, use, atex, achan, cut, tab, buf, W, H, persp, zbuf, tri, bary, bands, dither):
    """Nearest triangle per pixel. Where a material has a cut-out map, points below the limit are holes; the limit changes from sample to sample, which gives soft hair tips."""
    step = (H + bands - 1) // bands
    for b in nb.prange(bands):
        y0b, y1b = b * step, min(H, (b + 1) * step)
        for t in range(T.shape[0]):
            m = M[t]
            if not use[m]:
                continue
            i0, i1, i2 = T[t, 0], T[t, 1], T[t, 2]
            ay, by, cy = P[i0, 1], P[i1, 1], P[i2, 1]
            lo_y = max(int(np.ceil(min(ay, by, cy))), y0b)
            hi_y = min(int(np.floor(max(ay, by, cy))), y1b - 1)
            if lo_y > hi_y:
                continue
            az, bz, cz = P[i0, 2], P[i1, 2], P[i2, 2]
            if az <= 0 or bz <= 0 or cz <= 0:
                continue
            ax, bx, cx = P[i0, 0], P[i1, 0], P[i2, 0]
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(area) < 1e-9:
                continue
            lo_x = max(int(np.ceil(min(ax, bx, cx))), 0)
            hi_x = min(int(np.floor(max(ax, bx, cx))), W - 1)
            if lo_x > hi_x:
                continue
            inv = 1.0 / area
            a = atex[m]
            lv = 0
            fine = False
            if a >= 0:  # how small is the picture here?
                uv_a = abs((UV[t, 1, 0] - UV[t, 0, 0]) * (UV[t, 2, 1] - UV[t, 0, 1]) - (UV[t, 1, 1] - UV[t, 0, 1]) * (UV[t, 2, 0] - UV[t, 0, 0]))
                q = uv_a * tab[a, 0, 1] * tab[a, 0, 2] / abs(area)
                fine = cut[m] < 0
                while q > (1.0 if fine else 2.0) and lv < 5 and tab[a, lv + 1, 1] > 0:
                    q *= .25
                    lv += 1
            for y in range(lo_y, hi_y + 1):
                for x in range(lo_x, hi_x + 1):
                    w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * inv
                    w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * inv
                    w2 = 1.0 - w0 - w1
                    if w0 < 0 or w1 < 0 or w2 < 0:
                        continue
                    if persp:
                        iz = w0 / az + w1 / bz + w2 / cz
                        w0, w1 = w0 / az / iz, w1 / bz / iz
                    else:
                        iz = w0 * az + w1 * bz + w2 * cz
                    if iz <= zbuf[y, x] or iz <= Z0[y, x]:
                        continue
                    if a >= 0:
                        w2 = 1.0 - w0 - w1
                        u = w0 * UV[t, 0, 0] + w1 * UV[t, 1, 0] + w2 * UV[t, 2, 0]
                        v = w0 * UV[t, 0, 1] + w1 * UV[t, 1, 1] + w2 * UV[t, 2, 1]
                        w, h, c = tab[a, lv, 1], tab[a, lv, 2], tab[a, lv, 3]
                        px = min(int((u - np.floor(u)) * w), w - 1)
                        py = min(int((1 - (v - np.floor(v))) * h), h - 1)
                        if fine or lv == 0 and q < .6:  # closer than the picture is fine: smooth between its points, or hair ends in little squares
                            fx, fy, o, k = (u - np.floor(u)) * w - .5, (1 - (v - np.floor(v))) * h - .5, tab[a, lv, 0], min(achan[m], c - 1)
                            px, py = int(np.floor(fx)), int(np.floor(fy))
                            fx, fy = fx - px, fy - py
                            al = ((_texel(buf, o, w, h, c, px, py, k) * (1 - fx) + _texel(buf, o, w, h, c, px + 1, py, k) * fx) * (1 - fy) + (_texel(buf, o, w, h, c, px, py + 1, k) * (1 - fx) + _texel(buf, o, w, h, c, px + 1, py + 1, k) * fx) * fy) / 255.0
                        else:
                            al = buf[tab[a, lv, 0] + (py * w + px) * c + min(achan[m], c - 1)] / 255.0
                        lim = cut[m]
                        if lim < 0:  # the finest hairs: as many samples stay as the picture is opaque there
                            lim = .5 if not dither else ((x & 1) * 2 + ((x ^ y) & 1) + ((x >> 1) * 7919 + (y >> 1) * 10473 + (x >> 1) * (y >> 1) * 31) % 97 / 97.0) * .25
                        elif dither:
                            lim *= .4 + .4 * ((x & 1) * 2 + ((x ^ y) & 1))
                        if al < lim or al < .02:
                            continue
                    zbuf[y, x] = iz
                    tri[y, x] = t
                    bary[y, x, 0] = w0
                    bary[y, x, 1] = w1


@nb.njit(cache=True, fastmath=True, parallel=True)
def _veil(P, T, UV, M, use, atex, achan, tab, buf, W, H, zb, clear, tri, bary, zbuf, bands):
    """Lashes, brows, short beards and fur: cards full of hairs that are thinner than a sample. How much of a sample they cover is worked out from up to 3 x 3 points in it, and a card
    seen on its edge keeps a least width. Layers add up like veils (clear: what still shines through); the nearest one that covers enough gives the colour."""
    step = (H + bands - 1) // bands
    for b in nb.prange(bands):
        y0b, y1b = b * step, min(H, (b + 1) * step)
        for t in range(T.shape[0]):
            m = M[t]
            if not use[m]:
                continue
            i0, i1, i2 = T[t, 0], T[t, 1], T[t, 2]
            ax, ay, az, bx, by, bz, cx, cy, cz = P[i0, 0], P[i0, 1], P[i0, 2], P[i1, 0], P[i1, 1], P[i1, 2], P[i2, 0], P[i2, 1], P[i2, 2]
            if az <= 0 or bz <= 0 or cz <= 0:
                continue
            lo_y, hi_y = max(int(np.ceil(min(ay, by, cy) - .8)), y0b), min(int(np.floor(max(ay, by, cy) + .8)), y1b - 1)
            lo_x, hi_x = max(int(np.ceil(min(ax, bx, cx) - .8)), 0), min(int(np.floor(max(ax, bx, cx) + .8)), W - 1)
            if lo_y > hi_y or lo_x > hi_x:
                continue
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            size = abs(area)
            if size < 1e-7:
                continue
            inv = 1.0 / area
            la, lb, lc = np.sqrt((cx - bx) ** 2 + (cy - by) ** 2), np.sqrt((ax - cx) ** 2 + (ay - cy) ** 2), np.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
            thin = size / max(la, lb, lc, 1e-6)  # height over the longest side, in samples
            a = atex[m]
            lv, q = 0, 0.0
            if a >= 0:
                q = abs((UV[t, 1, 0] - UV[t, 0, 0]) * (UV[t, 2, 1] - UV[t, 0, 1]) - (UV[t, 1, 1] - UV[t, 0, 1]) * (UV[t, 2, 0] - UV[t, 0, 0])) * tab[a, 0, 1] * tab[a, 0, 2] / size
            n = 1 if q < .6 and thin > 4 else 2 if q < 2.5 and thin > 2 else 3
            q /= n * n
            while q > 1.0 and lv < 6 and tab[a, lv + 1, 1] > 0:
                q *= .25
                lv += 1
            pad, gain = 0.0, 1.0
            if thin * n < 1:
                pad, gain = .5 * (1.0 / n - thin), thin * n
            ea, eb, ec = -pad * la / size, -pad * lb / size, -pad * lc / size
            for y in range(lo_y, hi_y + 1):
                for x in range(lo_x, hi_x + 1):
                    s = s0 = s1 = 0.0
                    for j in range(n * n):
                        px, py = x - .5 + (j % n + .5) / n, y - .5 + (j // n + .5) / n
                        w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) * inv
                        w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) * inv
                        w2 = 1.0 - w0 - w1
                        if w0 < ea or w1 < eb or w2 < ec:
                            continue
                        w0, w1 = min(max(w0, 0.0), 1.0), min(max(w1, 0.0), 1.0)
                        w2 = max(1.0 - w0 - w1, 0.0)
                        iz = w0 / az + w1 / bz + w2 / cz
                        if iz <= zb[y, x]:
                            continue
                        w0, w1 = w0 / az / iz, w1 / bz / iz
                        al = 1.0
                        if a >= 0:
                            w2 = 1.0 - w0 - w1
                            u = w0 * UV[t, 0, 0] + w1 * UV[t, 1, 0] + w2 * UV[t, 2, 0]
                            v = w0 * UV[t, 0, 1] + w1 * UV[t, 1, 1] + w2 * UV[t, 2, 1]
                            w, h, c, o = tab[a, lv, 1], tab[a, lv, 2], tab[a, lv, 3], tab[a, lv, 0]
                            k = min(achan[m], c - 1)
                            fx, fy = (u - np.floor(u)) * w - .5, (1 - (v - np.floor(v))) * h - .5
                            qx, qy = int(np.floor(fx)), int(np.floor(fy))
                            fx, fy = fx - qx, fy - qy
                            al = ((_texel(buf, o, w, h, c, qx, qy, k) * (1 - fx) + _texel(buf, o, w, h, c, qx + 1, qy, k) * fx) * (1 - fy) + (_texel(buf, o, w, h, c, qx, qy + 1, k) * (1 - fx) + _texel(buf, o, w, h, c, qx + 1, qy + 1, k) * fx) * fy) / 255.0
                        s += al
                        s0 += al * w0
                        s1 += al * w1
                    if s <= 0:
                        continue
                    w0, w1 = s0 / s, s1 / s
                    s = min(s * gain / (n * n), 1.0)
                    if s < .004:
                        continue
                    clear[y, x] *= 1 - s
                    iz = w0 / az + w1 / bz + (1 - w0 - w1) / cz
                    old = tri[y, x]
                    if old < 0 or (iz > zbuf[y, x] and s > .35 * bary[y, x, 2]) or (iz <= zbuf[y, x] and .35 * s > bary[y, x, 2]):
                        zbuf[y, x] = iz
                        tri[y, x] = t
                        bary[y, x, 0], bary[y, x, 1], bary[y, x, 2] = w0, w1, s


@nb.njit(inline="always")
def _texel(buf, o, w, h, c, x, y, k):
    x = x % w
    y = min(max(y, 0), h - 1)
    return buf[o + (y * w + x) * c + k]


@nb.njit(cache=True, fastmath=True)
def _sample(tab, buf, a, lod, u, v, out, n):
    """Trilinear, out = 0..1 per channel"""
    lod = min(max(lod, 0.0), LEVELS - 1.001)
    l0 = int(lod)
    while l0 > 0 and tab[a, l0, 1] == 0:
        l0 -= 1
        lod = float(l0)
    f = lod - l0
    if tab[a, l0 + 1, 1] == 0:
        f = 0.0
    for k in range(n):
        out[k] = 0.0
    for i in range(2 if f > .02 else 1):
        o, w, h, c = tab[a, l0 + i, 0], tab[a, l0 + i, 1], tab[a, l0 + i, 2], tab[a, l0 + i, 3]
        x, y = (u - np.floor(u)) * w - .5, (1 - (v - np.floor(v))) * h - .5
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        s = (f if i else 1 - f) / 255.0
        for k in range(n):
            kk = min(k, c - 1)
            out[k] += s * ((_texel(buf, o, w, h, c, x0, y0, kk) * (1 - fx) + _texel(buf, o, w, h, c, x0 + 1, y0, kk) * fx) * (1 - fy) + (_texel(buf, o, w, h, c, x0, y0 + 1, kk) * (1 - fx) + _texel(buf, o, w, h, c, x0 + 1, y0 + 1, kk) * fx) * fy)


@nb.njit(cache=True, fastmath=True)
def _around(env, off, dims, lv, x, y, z, out):
    """The surroundings in a direction, from one of the blurred copies"""
    w, h, o = dims[lv, 0], dims[lv, 1], off[lv]
    u = (np.arctan2(x, z) / (2 * np.pi) + .5) * w - .5
    v = np.arccos(min(max(y, -1.0), 1.0)) / np.pi * h - .5
    x0, y0 = int(np.floor(u)), int(np.floor(v))
    fx, fy = u - x0, v - y0
    for k in range(3):
        a = env[o + (min(max(y0, 0), h - 1) * w + x0 % w) * 3 + k] * (1 - fx) + env[o + (min(max(y0, 0), h - 1) * w + (x0 + 1) % w) * 3 + k] * fx
        b = env[o + (min(max(y0 + 1, 0), h - 1) * w + x0 % w) * 3 + k] * (1 - fx) + env[o + (min(max(y0 + 1, 0), h - 1) * w + (x0 + 1) % w) * 3 + k] * fx
        out[k] = a * (1 - fy) + b * fy


@nb.njit(cache=True, fastmath=True)
def _irradiance(sh, k, x, y, z):
    return (sh[0, k] + sh[1, k] * y + sh[2, k] * z + sh[3, k] * x + sh[4, k] * x * y + sh[5, k] * y * z + sh[6, k] * (3 * z * z - 1) + sh[7, k] * x * z + sh[8, k] * (x * x - y * y))


@nb.njit(cache=True, fastmath=True)
def _lit(S, sbox, l, X, Y, Z, px, py, soft):
    """0..1: how much of lamp l reaches a point (percentage closer filtering on a spiral that turns from pixel to pixel)"""
    n = S.shape[1]
    b = sbox[l]
    x = ((X * b[0] + Y * b[1] + Z * b[2]) - b[9]) * b[11] + n / 2
    y = n / 2 - ((X * b[3] + Y * b[4] + Z * b[5]) - b[10]) * b[11]
    d = X * b[6] + Y * b[7] + Z * b[8] + 20.0
    if x < 2 or y < 2 or x > n - 3 or y > n - 3:
        return 1.0
    r = soft * b[11]
    a0 = .06711056 * px + .00583715 * py  # a noise without a pattern the eye could follow
    a0 = 52.9829189 * (a0 - np.floor(a0))
    a0 = 6.2831853 * (a0 - np.floor(a0))
    s = 0.0
    for i in range(20):
        q = r * np.sqrt((i + .5) / 20)
        a = a0 + 2.399963 * i
        xi, yi = int(x + q * np.cos(a) + .5), int(y + q * np.sin(a) + .5)
        xi, yi = min(max(xi, 0), n - 1), min(max(yi, 0), n - 1)
        if S[l, yi, xi] <= d + .0022 + q / b[11] * .9:
            s += 1.0
    return s / 20


@nb.njit(cache=True, fastmath=True, parallel=True)
def _shade(tri, bary, zbuf, V, T, NC, UV, TA, TB, HT, HB, M, LOD, tab, buf, mats, num, eye, near, L, E, spread, S, sbox, sh, env, off, dims, ao, ss, col, alpha):
    """Colour of every sample. Samples of one pixel that lie on the same surface share one calculation, hair does so only within a card."""
    nl = L.shape[0]
    h, w = ao.shape
    for yy in nb.prange(h):
        c4 = np.zeros(4)
        e3 = np.zeros(3)
        base = np.zeros(3)
        dif = np.zeros(3)
        spe = np.zeros(3)
        glow = np.zeros(3)
        old = np.zeros((ss * ss, 2), np.int64)
        for xx in range(w):
            n_old = 0
            for sub in range(ss * ss):
                y, x = yy * ss + sub // ss, xx * ss + sub % ss
                t = tri[y, x]
                if t < 0:
                    continue
                m = M[t]
                kind = mats[m, 5]
                twin = -1
                for o in range(n_old):
                    y1, x1 = old[o, 0], old[o, 1]
                    t1 = tri[y1, x1]
                    if t1 == t or (kind != HAIR and M[t1] == m and abs(zbuf[y1, x1] - zbuf[y, x]) < near * zbuf[y, x]):
                        twin = o
                        break
                if twin >= 0:
                    y1, x1 = old[twin, 0], old[twin, 1]
                    col[y, x, 0], col[y, x, 1], col[y, x, 2] = col[y1, x1, 0], col[y1, x1, 1], col[y1, x1, 2]
                    alpha[y, x] = alpha[y1, x1]
                    continue
                old[n_old, 0], old[n_old, 1] = y, x
                n_old += 1
                w0, w1 = bary[y, x, 0], bary[y, x, 1]
                w2 = 1.0 - w0 - w1
                i0, i1, i2 = T[t, 0], T[t, 1], T[t, 2]
                X = w0 * V[i0, 0] + w1 * V[i1, 0] + w2 * V[i2, 0]
                Y = w0 * V[i0, 1] + w1 * V[i1, 1] + w2 * V[i2, 1]
                Z = w0 * V[i0, 2] + w1 * V[i1, 2] + w2 * V[i2, 2]
                nx = w0 * NC[t, 0, 0] + w1 * NC[t, 1, 0] + w2 * NC[t, 2, 0]
                ny = w0 * NC[t, 0, 1] + w1 * NC[t, 1, 1] + w2 * NC[t, 2, 1]
                nz = w0 * NC[t, 0, 2] + w1 * NC[t, 1, 2] + w2 * NC[t, 2, 2]
                q = 1 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-20)
                nx, ny, nz = nx * q, ny * q, nz * q
                vx, vy, vz = eye[0] - X, eye[1] - Y, eye[2] - Z
                q = 1 / np.sqrt(vx * vx + vy * vy + vz * vz)
                vx, vy, vz = vx * q, vy * q, vz * q
                if kind != HAIR and kind != FUR:
                    ax, ay, az = V[i1, 0] - V[i0, 0], V[i1, 1] - V[i0, 1], V[i1, 2] - V[i0, 2]
                    bx, by, bz = V[i2, 0] - V[i0, 0], V[i2, 1] - V[i0, 1], V[i2, 2] - V[i0, 2]
                    gx, gy, gz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
                    side = gx * (NC[t, 0, 0] + NC[t, 1, 0] + NC[t, 2, 0]) + gy * (NC[t, 0, 1] + NC[t, 1, 1] + NC[t, 2, 1]) + gz * (NC[t, 0, 2] + NC[t, 1, 2] + NC[t, 2, 2])
                    if side * (gx * vx + gy * vy + gz * vz) < 0:  # one looks at the inside of cloth
                        nx, ny, nz = -nx, -ny, -nz
                    q = .02 - (nx * vx + ny * vy + nz * vz)
                    if q > 0:  # at the outline of few triangles the smooth normal already points away: turned round it would draw a black line there
                        nx, ny, nz = nx + vx * q, ny + vy * q, nz + vz * q
                        q = 1 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-20)
                        nx, ny, nz = nx * q, ny * q, nz * q
                u = w0 * UV[t, 0, 0] + w1 * UV[t, 1, 0] + w2 * UV[t, 2, 0]
                v = w0 * UV[t, 0, 1] + w1 * UV[t, 1, 1] + w2 * UV[t, 2, 1]
                lod = LOD[t]
                base[0], base[1], base[2] = num[m, 0], num[m, 1], num[m, 2]
                al = num[m, 5]
                a = mats[m, 0]
                if a >= 0:
                    _sample(tab, buf, a, lod + np.log2(tab[a, 0, 1]), u, v, c4, 4)
                    for k in range(3):
                        base[k] = c4[k] * c4[k] * (c4[k] * .305306 + .682171) + c4[k] * .012523  # sRGB -> linear
                if mats[m, 3] >= 0:
                    a = mats[m, 3]
                    _sample(tab, buf, a, lod + np.log2(tab[a, 0, 1]), u, v, c4, 4)
                    al *= c4[min(int(num[m, 9]), 3)]
                alpha[y, x] = al
                if kind == HAIR:  # hairs shade each other, and light that wanders from hair to hair takes more and more of their colour. Fitted to path traced pictures of thirteen colours
                    top = max(base[0], base[1], base[2], 1e-5)
                    rich = .39 * min(max((top - .05) / .25, 0.0), 1.0) * min(max((base[1] - base[2]) / top * 8, 0.0), 1.0)  # blond, copper; not pink and blue
                    for k in range(3):
                        base[k] = .25 * base[k] ** .80 * (base[k] / top) ** rich
                elif kind == FUR:  # a coat lies on skin that is painted in the same colour: it must not be darker than that
                    for k in range(3):
                        base[k] = .92 * base[k]
                elif kind == EYE and num[m, 11] > 0:  # the iris lies behind the cornea and in the shade of the lids
                    q = ((u - .5) * (u - .5) + (v - .5) * (v - .5)) * num[m, 11] * num[m, 11]
                    if q < 1.44:
                        q = .58 + .42 * min(max((q - .95) / .45, 0.0), 1.0)
                        for k in range(3):
                            base[k] *= q
                rough = num[m, 3]
                occ = 1.0
                lock = .5
                if mats[m, 2] >= 0:
                    a = mats[m, 2]
                    _sample(tab, buf, a, lod + np.log2(tab[a, 0, 1]), u, v, c4, 3)
                    rough = c4[min(int(num[m, 8]), 2)] * num[m, 10]
                    if num[m, 8] == 1:
                        occ = c4[0]
                if mats[m, 4] >= 0:
                    a = mats[m, 4]
                    _sample(tab, buf, a, lod + np.log2(tab[a, 0, 1]), u, v, c4, 3)
                    if kind == HAIR:
                        lock = c4[2]  # a number for every hair
                    else:
                        occ = c4[0]
                for k in range(3):
                    glow[k] = num[m, 12 + k]
                if mats[m, 6] >= 0:
                    a = mats[m, 6]
                    _sample(tab, buf, a, lod + np.log2(tab[a, 0, 1]), u, v, c4, 3)
                    for k in range(3):
                        glow[k] *= c4[k] * c4[k]
                gx, gy, gz = nx, ny, nz  # the normal without the fine relief
                tx = ty = tz = 0.0
                if kind == HAIR and HT[t] >= 0:  # along the strands, smooth over the card
                    r = HT[t]
                    tx = w0 * HB[r, 0, 0] + w1 * HB[r, 1, 0] + w2 * HB[r, 2, 0]
                    ty = w0 * HB[r, 0, 1] + w1 * HB[r, 1, 1] + w2 * HB[r, 2, 1]
                    tz = w0 * HB[r, 0, 2] + w1 * HB[r, 1, 2] + w2 * HB[r, 2, 2]
                    q = 1 / np.sqrt(tx * tx + ty * ty + tz * tz + 1e-20)
                    tx, ty, tz = tx * q, ty * q, tz * q
                if mats[m, 1] >= 0:
                    a = mats[m, 1]
                    _sample(tab, buf, a, lod + np.log2(tab[a, 0, 1]), u, v, c4, 3)
                    bx, by = (c4[0] * 2 - 1) * num[m, 7], (c4[1] * 2 - 1) * num[m, 7]
                    bz = max(c4[2] * 2 - 1, .2)
                    if kind == HAIR:  # only sideways, across the strands
                        ax, ay, az = ty * nz - tz * ny, tz * nx - tx * nz, tx * ny - ty * nx
                        nx, ny, nz = nx * bz + ax * bx * .8, ny * bz + ay * bx * .8, nz * bz + az * bx * .8
                    else:
                        nx, ny, nz = nx * bz + TA[t, 0] * bx + TB[t, 0] * by, ny * bz + TA[t, 1] * bx + TB[t, 1] * by, nz * bz + TA[t, 2] * bx + TB[t, 2] * by
                    q = 1 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-20)
                    nx, ny, nz = nx * q, ny * q, nz * q
                if kind == EYE:
                    rough = .06
                elif kind == WET:
                    rough = min(rough, .32)
                rough = min(max(rough, .05), 1.0)
                mx, my, mz = nx, ny, nz  # the surface that shines
                if kind == EYE:  # the wet cornea is smooth: the relief of the iris lies below it. Where the iris is a flat disc, the cornea is thought above it
                    mx, my, mz = gx, gy, gz
                    pu, pv = (u - .5) * num[m, 11], (v - .5) * num[m, 11]
                    if pu * pu + pv * pv < 1.3:
                        mx, my, mz = mx + TA[t, 0] * pu + TB[t, 0] * pv, my + TA[t, 1] * pu + TB[t, 1] * pv, mz + TA[t, 2] * pu + TB[t, 2] * pv
                        q = 1 / np.sqrt(mx * mx + my * my + mz * mz + 1e-20)
                        mx, my, mz = mx * q, my * q, mz * q
                nv = min(max(mx * vx + my * vy + mz * vz, .001), 1.0)
                metal = num[m, 4]
                hide = ao[yy, xx] * occ
                creep = min(.0045 * zbuf[y, x] / near, 1.0)  # light creeps a few millimetres under the skin: where a pixel is larger than that, a red line around fingers would be left of it
                for k in range(3):
                    dif[k] = 0.0
                    spe[k] = 0.0
                # ---- lamps
                for l in range(nl):
                    lx, ly, lz = L[l, 0], L[l, 1], L[l, 2]
                    ng = gx * lx + gy * ly + gz * lz
                    nd = nx * lx + ny * ly + nz * lz
                    if kind == HAIR:
                        ng, nd = .35 + .65 * ng if ng > 0 else .35 * (1 + ng), .10 + .90 * nd if nd > 0 else .10 * (1 + nd)
                    elif kind == FUR:
                        ng, nd = .35 + .65 * ng if ng > 0 else .35 * (1 + ng), .30 + .70 * nd if nd > 0 else .30 * (1 + nd)
                    if ng < -.35:
                        continue
                    s = _lit(S, sbox, l, X + gx * .0025, Y + gy * .0025, Z + gz * .0025, x, y, spread[l] * (.045 if kind == HAIR or kind == FUR else .030))
                    if kind == SKIN:  # light creeps around under the skin, red furthest: some 7 mm into the shade. The wide soft shadow of a hat stays as it is
                        sr = _lit(S, sbox, l, X + gx * .0025, Y + gy * .0025, Z + gz * .0025, x, y, np.sqrt((spread[l] * .030) ** 2 + (.009 * creep) ** 2)) if 0 < s < 1 or creep > .5 else s
                        away = max(ng - nd - .30, 0.0)  # what a normal map turns further than that is a fold: dark in all colours, or the upper lid at tier 3 was an orange band
                        green = max((ng * .35 + (nd + away) * .65 - away + .05 + .04 * creep) / (1.05 + .04 * creep), 0.0)
                        for k in range(3):
                            wr = .05 + (.16 if k == 0 else .04 if k == 1 else 0.0) * creep
                            mix = .72 if k == 0 else .35 if k == 1 else .2
                            c = (ng * mix + (nd + away) * (1 - mix) - away + wr) / (1 + wr)
                            if k == 0:
                                c = min(c, green + .02 + .18 * min(max(1 - 2.5 * away, 0.0), 1.0))
                            if c > 0:
                                dif[k] += c * E[l, k] * (.1 * s + .9 * sr if k == 0 else .75 * s + .25 * sr if k == 1 else s)
                    else:
                        q = .30 + .70 * s if kind == HAIR or kind == FUR else s  # some light finds its way through hair
                        for k in range(3):
                            dif[k] += max(nd, 0.0) * E[l, k] * q
                    if s <= 0:
                        continue
                    hx, hy, hz = lx + vx, ly + vy, lz + vz
                    q = 1 / np.sqrt(hx * hx + hy * hy + hz * hz + 1e-20)
                    hx, hy, hz = hx * q, hy * q, hz * q
                    if kind == HAIR:  # two bands along the strands: white, and in the colour of the hair; every hair has them at a slightly other place
                        th = tx * hx + ty * hy + tz * hz + (lock - .5) * .22 + .05
                        s1 = max(1 - th * th, 0.0) ** num[m, 11]
                        th2 = min(max(th - .24, -1.0), 1.0)
                        s2 = max(1 - th2 * th2, 0.0) ** (num[m, 11] * .28)
                        for k in range(3):
                            spe[k] += E[l, k] * s * max(ng, 0.0) * (.014 * s1 + .34 * s2 * base[k])
                        continue
                    nd = mx * lx + my * ly + mz * lz
                    if nd <= 0:
                        continue
                    a2 = min(rough * rough + (.22 if kind != EYE else .08) * spread[l], 1.0)
                    a2 *= a2
                    nh = max(mx * hx + my * hy + mz * hz, 0.0)
                    vh = max(vx * hx + vy * hy + vz * hz, 0.0)
                    dd = nh * nh * (a2 - 1) + 1
                    D = a2 / (np.pi * dd * dd)
                    g = .5 / (nd * np.sqrt(nv * nv * (1 - a2) + a2) + nv * np.sqrt(nd * nd * (1 - a2) + a2) + 1e-6)
                    fr = (1 - vh) ** 5
                    for k in range(3):
                        f0 = (.028 if kind == SKIN else .04) * (1 - metal) + base[k] * metal
                        spe[k] += D * g * (f0 + (1 - f0) * fr) * nd * E[l, k] * s
                # ---- surroundings
                for k in range(3):
                    dif[k] += max(_irradiance(sh, k, gx * .5 + nx * .5, gy * .5 + ny * .5, gz * .5 + nz * .5), 0.0) * (hide if k or kind != SKIN else hide ** .7)
                if kind != HAIR:
                    d = 2 * (mx * vx + my * vy + mz * vz)
                    rx, ry, rz = mx * d - vx, my * d - vy, mz * d - vz
                    lv = 0 if rough < .22 else 1 if rough < .5 else 2
                    _around(env, off, dims, lv, rx, ry, rz, e3)
                    fa = max(1 - rough, .04)
                    fc = (1 - nv) ** 5
                    shut = hide * min(1.0, max(0.0, 1 + (rx * gx + ry * gy + rz * gz) * 3))
                    for k in range(3):
                        f0 = (.028 if kind == SKIN else .04) * (1 - metal) + base[k] * metal
                        spe[k] += e3[k] * (f0 + (max(fa, f0) - f0) * fc) * shut * (1 - (.5 if kind == SKIN else .8 * (1 - metal)) * rough) * (.75 if kind == SKIN else 1.0)
                for k in range(3):
                    col[y, x, k] = base[k] * (1 - metal) * dif[k] / np.pi + spe[k] + glow[k]


@nb.njit(cache=True, fastmath=True, parallel=True)
def _hollow(zbuf, k, ss, radius, out):
    """Shade in hollows from the depth picture: 1 = open. Pairs of points on opposite sides, so that slopes stay bright."""
    h, w = out.shape
    H, W = zbuf.shape
    for y in nb.prange(h):
        for x in range(w):
            X, Y = x * ss, y * ss
            iz = zbuf[Y, X]
            if iz <= 0:
                out[y, x] = 1.0
                continue
            z = 1 / iz
            r = min(max(radius * k * iz, 3.0), 180.0)
            a0 = .3927 * ((x % 4) * 4 + (y % 4)) / 2
            s = 0.0
            for i in range(9):
                q = r * (i + .6) / 9
                a = a0 + 2.399963 * i
                dx, dy = int(q * np.cos(a)), int(q * np.sin(a))
                x1, y1, x2, y2 = X + dx, Y + dy, X - dx, Y - dy
                if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0 or x1 >= W or x2 >= W or y1 >= H or y2 >= H:
                    continue
                d1 = z - 1 / zbuf[y1, x1] if zbuf[y1, x1] > 0 else -radius
                d2 = z - 1 / zbuf[y2, x2] if zbuf[y2, x2] > 0 else -radius
                lim = 1.6 * radius
                if d1 > lim:
                    d1 = 0.25 * radius
                if d2 > lim:
                    d2 = 0.25 * radius
                c = (max(d1, -lim) + max(d2, -lim)) / (q / r * radius + 1e-6)
                s += min(max(c * 1.1 - .05, 0.0), 1.0)
            out[y, x] = max(1 - .95 * s / 9, .12)


# ---------------------------------------------------------------- light
_rigs = {}


def _photo(name, turn):
    """A photographed surrounding on our own directions: rows from up to down, columns around; and its lamp (the sun), taken out."""
    import cv2

    f = next((p for p in sorted(HDRI.glob("*.hdr")) if p.name.startswith(name)), None) if name else None
    if f is None:
        return None, None
    c = CACHE / f"light_{f.stem}.npy"
    try:
        a = np.load(c)
    except (OSError, ValueError):
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED)
        a = cv2.resize(im[..., ::-1].astype(np.float32), (256, 128), interpolation=cv2.INTER_AREA)
        try:
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(c, a)
        except OSError:
            pass
    h, w = 128, 256
    v, u = np.meshgrid((np.arange(h) + .5) / h * np.pi, ((np.arange(w) + .5) / w - .5) * 2 * np.pi, indexing="ij")
    d = np.stack([np.sin(v) * np.sin(u), np.cos(v), np.sin(v) * np.cos(u)], -1)
    bx, by, bz = d[..., 0], -d[..., 2], d[..., 1]  # Blender: z up, y to the back
    t = math.radians(turn)
    rx, ry = bx * math.cos(t) - by * math.sin(t), bx * math.sin(t) + by * math.cos(t)
    pu = (.5 - np.arctan2(ry, rx) / (2 * np.pi)) % 1
    pv = np.arccos(np.clip(bz, -1, 1)) / np.pi
    out = a[np.clip((pv * h).astype(int), 0, h - 1), np.clip((pu * w).astype(int), 0, w - 1)].astype(np.float64)
    lum = out.mean(-1)
    dw = np.sin(v) * (np.pi / h) * (2 * np.pi / w)
    i = np.unravel_index(lum.argmax(), lum.shape)
    near = (d @ d[i]) > math.cos(math.radians(9))
    hot = near & (lum > 10 * np.average(lum, weights=dw))
    sun = None
    if hot.any():
        ring = np.median(out[near & ~hot], 0) if (near & ~hot).any() else out.mean((0, 1))
        e = ((out[hot] - ring) * dw[hot][:, None]).sum(0)
        if e.mean() > .12 * (lum * dw).sum() / 4:
            q = (d[hot] * (lum[hot] * dw[hot])[:, None]).sum(0)
            sun = (q / np.linalg.norm(q), e)
        out[hot] = ring
    return out, sun


def _surroundings(light):
    """(irradiance as 9 numbers per colour, blurred copies in one array, their places and sizes, the sun, the sharp copy)"""
    if light in _rigs:
        return _rigs[light]
    import cv2

    name, strength, turn, _, _ = RIGS[light]
    E, sun = _photo(name, turn)
    if E is None:
        E = np.empty((128, 256, 3))
        E[:] = FLAT.get(light, (.5, .52, .55))
    strength = strength * np.array(BALANCE.get(light, (1.0, 1.0, 1.0)))
    E = E * strength
    if sun:
        sun = (sun[0], sun[1] * strength)
    h, w = E.shape[:2]
    v, u = np.meshgrid((np.arange(h) + .5) / h * np.pi, ((np.arange(w) + .5) / w - .5) * 2 * np.pi, indexing="ij")
    x, y, z = np.sin(v) * np.sin(u), np.cos(v), np.sin(v) * np.cos(u)
    dw = (np.sin(v) * (np.pi / h) * (2 * np.pi / w))[..., None]
    c = [(E * dw * b[..., None]).sum((0, 1)) for b in (.282095 * np.ones_like(x), .488603 * y, .488603 * z, .488603 * x, 1.092548 * x * y, 1.092548 * y * z, .315392 * (3 * z * z - 1), 1.092548 * x * z, .546274 * (x * x - y * y))]
    A = (np.pi, 2.094395, 2.094395, 2.094395, .785398, .785398, .785398, .785398, .785398)
    B = (.282095, .488603, .488603, .488603, 1.092548, 1.092548, .315392, 1.092548, .546274)
    sh = np.array([a * b * q for a, b, q in zip(A, B, c)])
    wide = np.concatenate([E, E, E], 1).astype(np.float32)
    maps = []
    for size, blur in (((192, 96), 1.2), ((96, 48), 9), ((48, 24), 24)):
        g = cv2.GaussianBlur(wide, (0, 0), blur)[:, w:2 * w]
        maps.append(cv2.resize(g, size, interpolation=cv2.INTER_AREA))
    off = np.cumsum([0] + [m.size for m in maps[:-1]])
    out = sh, np.concatenate([m.ravel() for m in maps]).astype(np.float64), off.astype(np.int64), np.array([[m.shape[1], m.shape[0]] for m in maps], np.int64), sun
    _rigs[light] = out
    return out


# ---------------------------------------------------------------- the scene as plain arrays
class Prepared:
    pass


def _u8(d):
    d = np.asarray(d)
    if d.ndim == 2:
        d = d[..., None]
    if d.dtype == np.uint8:
        return d
    if d.dtype == np.uint16:
        return (d >> 8).astype(np.uint8)
    return (np.clip(d, 0, 1) * 255 + .5).astype(np.uint8)


def _turned(N, W, pose):
    """Normals of the rest pose in the pose of the scene"""
    if N is None or pose is None or W is None:
        return None if N is None else np.asarray(N, np.float64)
    A = (W @ pose.reshape(len(pose), 16)).reshape(-1, 4, 4)[:, :3, :3]
    return geom.normalize(np.einsum("nij,nj->ni", A, np.asarray(N, np.float64)))


def _materials(q, sc, limit):
    """Numbers and pictures of all materials"""
    import cv2

    names, mats, num = {}, [], []
    tex, order = {}, []

    def put(name):
        if name not in tex:
            if name not in sc.textures:
                return -1
            tex[name] = len(order)
            order.append(name)
        return tex[name]

    q.kinds = []
    for n, m in sc.materials.items():
        mp, P = m.maps, m.params
        base = put(mp["base_color"]) if "base_color" in mp else -1
        al, ach = -1, 0
        if "alpha" in mp:
            al = put(mp["alpha"])
        elif base >= 0 and np.ndim(sc.textures[mp["base_color"]].data) == 3 and sc.textures[mp["base_color"]].data.shape[2] == 4:
            al, ach = base, 3
        ro, rch, k = -1, 0, 1.0
        if "roughness" in mp:
            ro = put(mp["roughness"])
        elif "orm" in mp:
            ro, rch = put(mp["orm"]), 1
        occ = put(mp["occlusion"]) if "occlusion" in mp else put(mp["hair_data"]) if "hair_data" in mp else -1
        e = float(P.get("emission_strength", 0) or 0)
        glow = [float(x) * e for x in P.get("emission_color", (1, 1, 1))[:3]]
        names[n] = len(mats)
        blend = str(P.get("alpha_mode", "")).upper() == "BLEND" or m.kind not in ("hair_cards", "hair") and (m.alpha < .99 or (al >= 0 and not P.get("alpha_cutoff") and m.kind != "cloth") or m.kind == "glass")
        fur = m.kind in ("hair_cards", "feather") and m.name.startswith("fantasy")
        fine = blend and m.kind == "hair_cards" and "cap" not in m.name or fur and al >= 0  # brows, lashes, coats: many thin layers, see _veil
        blend = blend and not fine
        mats.append((base, put(mp["normal"]) if "normal" in mp else -1, ro, al, occ, FUR if fur else KIND.get(m.kind, METAL if m.metallic > .5 else PLAIN), put(mp["emission"]) if e and "emission" in mp else -1))
        num.append((*m.base_color[:3], m.roughness, m.metallic, m.alpha if m.kind != "glass" else min(m.alpha, .35), (-1.0 if fine else float(P.get("alpha_cutoff", .38 if m.kind == "hair_cards" else .5))), float(P.get("normal_strength", 1.0)), rch, ach, k, (4.4 if getattr(sc, "tier", 2) == 2 else 0.0) if m.kind == "eye" else 8 + 60 * (1 - min(m.roughness, 1)) ** 1.2, *glow))
        q.kinds.append("clear" if m.kind in CLEAR else "fine" if fine else "blend" if blend else "solid")
    q.mats, q.num = np.array(mats, np.int64).reshape(-1, 7), np.array(num, np.float64).reshape(-1, 15)
    # ---- pictures with smaller copies, all in one array
    tab = np.zeros((max(len(order), 1), LEVELS + 1, 4), np.int64)
    chunks, at = [], 0
    for i, n in enumerate(order):
        d = _u8(sc.textures[n].data)
        while max(d.shape[:2]) > limit:
            d = cv2.resize(d, (max(d.shape[1] // 2, 1), max(d.shape[0] // 2, 1)), interpolation=cv2.INTER_AREA)
            d = d[..., None] if d.ndim == 2 else d
        for lv in range(LEVELS):
            tab[i, lv] = at, d.shape[1], d.shape[0], d.shape[2]
            chunks.append(np.ascontiguousarray(d).reshape(-1))
            at += d.size
            if min(d.shape[:2]) <= 4:
                break
            d = cv2.resize(d, (d.shape[1] // 2, d.shape[0] // 2), interpolation=cv2.INTER_AREA)
            d = d[..., None] if d.ndim == 2 else d
    q.tab, q.buf = tab, np.concatenate(chunks) if chunks else np.zeros(1, np.uint8)
    q.names = names


def prepare(sc, limit=2048, like=None):
    """Everything draw() needs, made once per scene. like: what this gave for the same scene in another pose; its pictures and materials are used again."""
    q = getattr(sc, "_quick", None)
    if like is None and q is not None and q.limit >= limit:
        return q
    q = Prepared()
    q.limit = limit
    p = sc.posed()
    if like is None:
        _materials(q, sc, limit)
    else:
        q.names, q.kinds, q.mats, q.num, q.tab, q.buf, q.limit = like.names, like.kinds, like.mats, like.num, like.tab, like.buf, like.limit
    names = q.names
    # ---- triangles
    V, T, UV, NC, M, n0 = [], [], [], [], [], 0
    for src, me in zip(sc.meshes, p.meshes):
        F, uF = geom.as_quads(me.F), geom.as_quads(me.uvF) if me.uvF is not None and len(me.uvF) else None
        t, ft = geom.triangulate(F)
        if not len(t):
            continue
        X = np.asarray(me.V, np.float64)
        if me.meta.get("flat"):
            a = X[t]
            nc = np.repeat(geom.normalize(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]))[:, None], 3, 1)
        elif me.N is not None and len(me.N) == len(X):  # robot plates
            nc = np.asarray(me.N, np.float64)[t]
        else:
            nc = geom.vertex_normals(X, F)[t]
            g = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
            k = np.einsum("nd,nkd->n", g, nc) < 0  # a face deep in a pleat that looks against the mean of its corners was taken for the inside of the cloth: a black slit
            nc[k] = geom.normalize(g[k])[:, None]
        ids = np.array([names[x] for x in me.materials])
        if q.mats[ids[0], 5] == HAIR and me.role == "hair_cards":  # the hair shades like one body, not like many cards
            given = _turned(src.N, src.W, sc.pose) if src.N is not None and len(src.N) == len(X) else None
            o = given if given is not None else geom.vertex_normals(X, F)
            if "eyes" in sc.anchors:
                c = np.asarray(sc.anchors["eyes"], float) + [0, .015, -.085]
                r = geom.normalize(X - np.stack([np.full(len(X), c[0]), np.clip(X[:, 1], c[1] - .30, c[1]), np.full(len(X), c[2])], 1))
                o = geom.normalize(r + (.55 if given is not None else .25) * o * np.where((o * r).sum(-1, keepdims=True) < 0, -1, 1))
            nc = o[t]
        elif q.mats[ids[0], 5] == FUR and src.N is not None and len(src.N) == len(X):  # hairs of a coat take the light like the skin they lie on
            nc = _turned(src.N, src.W, sc.pose)[t]
        V.append(X)
        T.append(t + n0)
        NC.append(nc)
        ut = geom.triangulate(uF)[0] if uF is not None else None
        UV.append(np.asarray(me.uv, np.float64)[ut] if ut is not None and len(ut) == len(t) else np.zeros((len(t), 3, 2)))
        M.append(ids[np.asarray(me.fmat)[ft]] if me.fmat is not None else np.full(len(t), ids[0]))
        n0 += len(X)
    q.V, q.T, q.UV, q.NC, q.M = np.concatenate(V), np.concatenate(T).astype(np.int64), np.concatenate(UV), np.concatenate(NC), np.concatenate(M).astype(np.int64)
    a = q.V[q.T]
    e1, e2 = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
    d1, d2 = q.UV[:, 1] - q.UV[:, 0], q.UV[:, 2] - q.UV[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(det) > 1e-14, np.sign(det), 1.0)[:, None]
    q.TA = geom.normalize((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r)
    q.TB = geom.normalize((e2 * d1[:, :1] - e1 * d2[:, :1]) * r)
    h = np.nonzero(q.mats[q.M, 5] == HAIR)[0]
    q.HT = np.full(len(q.T), -1, np.int64)
    q.HB = np.zeros((max(len(h), 1), 3, 3))
    if len(h):  # the direction of the strands runs smoothly along a card
        s = np.zeros_like(q.V)
        for j in range(3):
            for c in range(3):
                s[:, c] += np.bincount(q.T[h, j], q.TB[h, c], len(s))
        q.HT[h] = np.arange(len(h))
        q.HB = geom.normalize(s)[q.T[h]]
    q.uv_area = np.abs(det)
    q.anchors = {k: np.asarray(v, float) for k, v in sc.anchors.items()}
    q.floor = float(q.V[:, 1].min())
    try:
        sc._quick = q
    except AttributeError:
        pass
    return q


# ---------------------------------------------------------------- the picture
def camera(A, shot):
    """(eye, target, vertical field of view in degrees, visible height) as in Blender"""
    view = shot.get("view", "portrait")
    anchor, up, height, lens = VIEWS[view]
    if anchor in ("eyes", "eye_l", "mouth", "nose", "ear_l") and "height_m" not in shot:  # tier 5 has a large head: the picture grows with it
        big = (A["head_top"][1] - A["eyes"][1]) / .118
        if big > 1.25:
            tall = height * (big if view != "upper_body" else 1 + .4 * (big - 1))
            up, height = (up * big if view != "upper_body" else up + .5 * (height - tall) + .118 * (big - 1)), tall  # the same air above the head
    top = A["head_top"][1] + .02
    if anchor == "body":
        mid = .5 * (A["left_foot"] + A["right_foot"])
        t = np.array([A["hips"][0] * .5 + mid[0] * .5, top / 2, A["hips"][2]])
        height = (top + .02) * 1.06
    elif anchor == "body_low":
        t = np.array([A["hips"][0], .48, A["hips"][2]])
    else:
        t = A.get("ear_r" if view == "ear" and shot.get("azimuth", 90) < 0 else anchor, A["eyes"]) + [0, up, 0]
        if view in ("portrait", "head", "face", "hair"):
            t = t + [0, 0, -.045]
    if "target" in shot:
        t = np.asarray(shot["target"], float)
    t = t + np.asarray(shot.get("shift", (0, 0, 0)), float)
    height = shot.get("height_m", height) / shot.get("zoom", 1.0)
    lens = shot.get("lens", lens)
    W, H = shot.get("size", (900, 1100))
    az, el = math.radians(shot.get("azimuth", 90 if view == "ear" else 0)), math.radians(shot.get("elevation", 0))
    d = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    dist = height * lens / 24
    if view == "full" and W / H < .66:
        dist *= max(1.0, (.62 * height / 1.8) / (height * W / H))
    if view == "full" and "low" in A and not {"target", "height_m"} & shot.keys():  # somebody sits or lies: all of them, whatever side the camera is on
        r, c, s = np.array([math.cos(az), 0, -math.sin(az)]), .5 * (A["high"] + A["low"]), .5 * (A["high"] - A["low"])
        J = np.array([v for k, v in A.items() if k.endswith(("_hand", "_foot", "_knee", "_elbow", "head_top", "hips"))])
        ends = [(max((J @ a).min() - .19, c @ a - np.abs(a) @ s), min((J @ a).max() + .19, c @ a + np.abs(a) @ s)) for a in (r, np.cross(d, r), d)]
        t = sum(.5 * (p + q) * a for (p, q), a in zip(ends, (r, np.cross(d, r), d))) + np.asarray(shot.get("shift", (0, 0, 0)), float)
        w, h, deep = (q - p for p, q in ends)
        height = max(h, w * H / W) * 1.06 / shot.get("zoom", 1.0)
        dist = height * lens / 24 + .5 * deep
    return t + d * dist, t, 2 * math.degrees(math.atan(12 / lens)), height


def _basis(d):
    up = np.array([0.0, 1, 0]) if abs(d[1]) < .95 else np.array([0.0, 0, 1])
    r = geom.normalize(np.cross(up, d))
    return r, np.cross(d, r)


@functools.lru_cache(1)
def film():
    """The film look of the finished pictures (AgX, medium high contrast) as a table of 40 x 40 x 40 colours, so that quick pictures show the same skin."""
    with np.load(ROOT / "data" / "film" / "agx.npz") as f:
        return (f["table"] / 257.0).astype(np.float32)


@nb.njit(cache=True, fastmath=True, parallel=True)
def _finish(col, ss, out, T):
    """Samples -> pixels through the film table, and a grain too fine to see that keeps soft walls free of bands"""
    h, w = out.shape[:2]
    N = T.shape[0]
    per = (N - 2) / 16.0  # entry 0 is black, the others lie evenly from 2^-11 to 2^5
    for y in nb.prange(h):
        i0, f0 = np.zeros(3, np.int64), np.zeros(3)
        s = np.zeros(3)
        for x in range(w):
            s[:] = 0.0
            for j in range(ss):
                for i in range(ss):
                    for k in range(3):
                        v = float(col[y * ss + j, x * ss + i, k])
                        q = 0.0 if not v > 0 else v * 2048.0 if v < 1 / 2048.0 else min(1 + (np.log2(v) + 11) * per, N - 1.001)
                        i0[k] = int(q)
                        f0[k] = q - i0[k]
                    a, b, c = i0[0], i0[1], i0[2]
                    u, v, t = f0[0], f0[1], f0[2]
                    for k in range(3):
                        s[k] += (((T[a, b, c, k] * (1 - t) + T[a, b, c + 1, k] * t) * (1 - v) + (T[a, b + 1, c, k] * (1 - t) + T[a, b + 1, c + 1, k] * t) * v) * (1 - u)
                                 + ((T[a + 1, b, c, k] * (1 - t) + T[a + 1, b, c + 1, k] * t) * (1 - v) + (T[a + 1, b + 1, c, k] * (1 - t) + T[a + 1, b + 1, c + 1, k] * t) * v) * u)
            n = ((x * 1103515245 + y * 12345 + x * y * 7919) >> 7 & 255) / 255.0 - .5
            for k in range(3):
                out[y, x, k] = int(min(max(s[k] / (ss * ss) + .5 + n * .9, 0.0), 255.0))


def _cut_out(col, cov, ss, table):
    """(H, W, 4): the colours of the person alone and how much of every pixel the person covers. The colours go on beyond the edge, so that no dark seam shows when an engine makes the picture smaller."""
    import cv2

    H, W = cov.shape
    c = np.empty((H, W, 3), np.uint8)
    _finish((col / np.maximum(cov, 1e-4)[..., None]).astype(np.float32), 1, c, table)
    A = cov.reshape(H // ss, ss, W // ss, ss).mean((1, 3))
    C = (c * cov[..., None]).reshape(H // ss, ss, W // ss, ss, 3).mean((1, 3)) / np.maximum(A, 1e-4)[..., None]
    solid = A >= .35
    if solid.any():
        _, near = cv2.distanceTransformWithLabels(np.uint8(~solid), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        at = np.zeros(near.max() + 1, np.int64)
        at[near[solid]] = np.flatnonzero(solid)
        C = np.where(A[..., None] > .02, C, C.reshape(-1, 3)[at[near]])
    return np.dstack([np.uint8(np.clip(C + .5, 0, 255)), np.uint8(A * 255 + .5)])


def draw(sc, shot, ss=None, shadow=1536, texture_limit=2048):
    """One picture, uint8 (H, W, 3), or (H, W, 4) when the shot says "transparent". `ss`: samples per pixel and direction, 2, for heads 3 (hair is finer than a pixel)."""
    q = prepare(sc, texture_limit)
    if ss is None:
        ss = 3 if shot.get("view", "portrait") in ("portrait", "head", "face", "closeup", "hair", "ear") and np.prod(shot.get("size", (900, 1100)), dtype=float) < 1.7e6 else 2
    light = shot.get("light", "studio")
    if light not in RIGS:
        raise ValueError(f"unknown light '{light}'. Lights: {', '.join(RIGS)}")
    w, h = (int(x) for x in shot.get("size", (900, 1100)))
    W, H = w * ss, h * ss
    eye, target, fov, height = camera(q.anchors, shot)
    f = geom.normalize(target - eye)
    r = geom.normalize(np.cross(f, [0, 1, 0]))
    R = np.stack([r, np.cross(r, f), f])
    k = H / 2 / math.tan(math.radians(fov) / 2)

    def project(V):
        c = (V - eye) @ R.T
        z = np.maximum(c[:, 2], 1e-4)
        return np.stack([W / 2 + c[:, 0] / z * k, H / 2 - c[:, 1] / z * k, np.where(c[:, 2] > .01, c[:, 2], -1)], 1)

    P = project(q.V)
    a = P[q.T]
    px = np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
    LOD = np.clip(.5 * np.log2(np.maximum(q.uv_area, 1e-14) / np.maximum(px, 1e-3)) + .8 * math.log2(ss), -14, 13)
    solid, blend, fine = (np.array([x == y for x in q.kinds]) for y in ("solid", "blend", "fine"))
    atex, achan, cut = q.mats[:, 3], q.num[:, 9].astype(np.int64), q.num[:, 6]
    zb, tri, ba = np.zeros((H, W)), np.full((H, W), -1, np.int32), np.zeros((H, W, 2), np.float32)
    none = np.zeros((H, W))
    args = (q.T, q.UV, q.M)
    _raster(P, *args, none, solid, atex, achan, cut, q.tab, q.buf, W, H, True, zb, tri, ba, 48, True)
    veil = fine.any() and np.isin(q.M, np.nonzero(fine)[0]).any()
    if veil:
        clear, t3, b3, z3 = np.ones((H, W), np.float32), np.full((H, W), -1, np.int32), np.zeros((H, W, 3), np.float32), np.zeros((H, W))
        _veil(P, *args, fine, atex, achan, q.tab, q.buf, W, H, zb, clear, t3, b3, z3, 48)
    if "kinds" in shot:  # for checks: which kind of surface every pixel shows, -1 for none
        near = np.where(clear < .5, t3, tri) if veil else tri
        shot["kinds"] = np.where(near >= 0, q.mats[q.M[np.maximum(near, 0)], 5], -1)[::ss, ::ss]
    # ---- lamps: directions, strength at the subject, shadows
    sh, env, off, dims, sun = _surroundings(light)
    lamps = [(geom.normalize(np.array(l[:3])), np.array(l[5]) * l[4] / (math.pi * float(np.dot(l[:3], l[:3]))), l[3] / math.sqrt(float(np.dot(l[:3], l[:3])))) for l in RIGS[light][4]]
    if sun:
        lamps.insert(0, (sun[0], sun[1], .06))
    n = len(lamps)
    L, E, spread = (np.array([l[i] for l in lamps], np.float64).reshape((n, 3) if i < 2 else (n,)) for i in (0, 1, 2))
    S, box = np.zeros((max(n, 1), shadow, shadow)), np.zeros((max(n, 1), 12))
    half = max(.36, min(1.15, .75 * height))
    c = target if height < 1.3 else np.array([target[0], (q.floor + q.anchors["head_top"][1]) / 2, target[2]])
    for i in range(n):
        x, y = _basis(L[i])
        box[i] = *x, *y, *L[i], c @ x, c @ y, shadow / 2 / half
        Q = np.stack([(q.V @ x - c @ x) * box[i, 11] + shadow / 2, shadow / 2 - (q.V @ y - c @ y) * box[i, 11], q.V @ L[i] + 20], 1)
        _raster(Q, *args, np.zeros((shadow, shadow)), solid | fine, atex, achan, cut, q.tab, q.buf, shadow, shadow, False, S[i], np.empty((shadow, shadow), np.int32), np.empty((shadow, shadow, 2), np.float32), 32, False)
    # ---- hollows
    import cv2

    ao = np.ones((h, w))
    _hollow(zb, k, ss, min(.05, .055 * height + .004), ao)
    ao = cv2.blur(ao, (4, 4))
    col, al = np.zeros((H, W, 3), np.float32), np.ones((H, W), np.float32)
    rest = (q.V, q.T, q.NC, q.UV, q.TA, q.TB, q.HT, q.HB, q.M, LOD, q.tab, q.buf, q.mats, q.num, eye, 5 * ss / k, L, E, spread, S, box, sh, env, off, dims, ao, ss)
    _shade(tri, ba, zb, *rest, col, al)
    # ---- behind the person
    back = RIGS[light][3]
    ground = height > .4 and n and shot.get("view") in ("full", "legs", "feet")
    cut_out = bool(shot.get("transparent"))
    cov = (tri >= 0).astype(np.float32)[..., None] if cut_out else None
    if not cut_out:
        _behind(tri, col, ss, eye, R, k, np.zeros(3) if back is None else np.asarray(back, float), back is None, env, off, dims, q.floor if ground else -1e9, c, S, box, spread, L, E)
    if veil:
        c3, a3 = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
        _shade(t3, b3[..., :2].copy(), z3, *rest, c3, a3)
        clear = np.where(t3 >= 0, clear, 1)[..., None]
    # ---- see-through things in front: shadow around the eyes, glasses
    if blend.any() and np.isin(q.M, np.nonzero(blend)[0]).any():
        z2, t2, b2 = np.zeros((H, W)), np.full((H, W), -1, np.int32), np.zeros((H, W, 2), np.float32)
        lim = np.where(q.mats[:, 3] >= 0, .02, 0)
        _raster(P, *args, zb, blend, atex, achan, lim, q.tab, q.buf, W, H, True, z2, t2, b2, 48, False)
        c2, a2 = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
        _shade(t2, b2, z2, *rest, c2, a2)
        g = np.where(t2 >= 0, np.clip(a2, 0, 1), 0)[..., None]
        if veil:  # the shadow on the eye lies behind the lashes, glasses before them
            v = np.where((z2 > z3)[..., None], 1, clear)
            col = (col * (clear + 1 - v) + c3 * (v - clear)) * (1 - g) + c2 * g
            cov = (cov * (clear + 1 - v) + (v - clear)) * (1 - g) + g if cut_out else None
            clear = v
        else:
            col = col * (1 - g) + c2 * g
            cov = cov * (1 - g) + g if cut_out else None
    if veil:
        col = col * clear + c3 * (1 - clear)
        cov = cov * clear + (1 - clear) if cut_out else None
    if cut_out:
        return _cut_out(col, np.asarray(cov, np.float32)[..., 0], ss, film())
    out = np.empty((h, w, 3), np.uint8)
    _finish(col, ss, out, film())
    return out


@nb.njit(cache=True, fastmath=True, parallel=True)
def _behind(tri, col, ss, eye, R, k, back, photo, env, off, dims, floor, c, S, box, spread, L, E):
    """What is seen past the person: the surroundings out of focus or a plain backdrop, with the shadow on the floor."""
    h, w = tri.shape[0] // ss, tri.shape[1] // ss
    for y in nb.prange(h):
        out = np.zeros(3)
        for x in range(w):
            empty = False
            for i in range(ss * ss):
                if tri[y * ss + i // ss, x * ss + i % ss] < 0:
                    empty = True
            if not empty:
                continue
            a, b = (x + .5 - w / 2) * ss / k, (h / 2 - y - .5) * ss / k
            dx, dy, dz = a * R[0, 0] + b * R[1, 0] + R[2, 0], a * R[0, 1] + b * R[1, 1] + R[2, 1], a * R[0, 2] + b * R[1, 2] + R[2, 2]
            q = 1 / np.sqrt(dx * dx + dy * dy + dz * dz)
            dx, dy, dz = dx * q, dy * q, dz * q
            if photo:
                _around(env, off, dims, 0, dx, dy, dz, out)
            else:
                f = 1.06 - .10 * (y + .5) / h
                out[0], out[1], out[2] = back[0] * f, back[1] * f, back[2] * f
            if dy < -1e-3 and floor > -1e8:
                t = (floor - eye[1]) / dy
                X, Z = eye[0] + dx * t, eye[2] + dz * t
                r = np.sqrt((X - c[0]) ** 2 + (Z - c[2]) ** 2)
                if t < 30 and r < 1.1:
                    s = tot = 0.0
                    for l in range(len(L)):
                        if L[l, 1] > 0:
                            e = (E[l, 0] + E[l, 1] + E[l, 2]) * L[l, 1]
                            tot += e
                            s += e * _lit(S, box, l, X, floor + .004, Z, x, y, spread[l] * .09)
                    if tot > 0:
                        f = min(max((1.1 - r) / .4, 0.0), 1.0)
                        s = 1 - f * .62 * (1 - s / tot)
                        out[0], out[1], out[2] = out[0] * s, out[1] * s, out[2] * s
            for i in range(ss * ss):
                if tri[y * ss + i // ss, x * ss + i % ss] < 0:
                    for j in range(3):
                        col[y * ss + i // ss, x * ss + i % ss, j] = out[j]


def save(path, img):
    from PIL import Image

    Image.fromarray(img).save(path, quality=93)
