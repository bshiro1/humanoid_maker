"""Fast loops of the cloth painter. In a file of their own, because numba compiles a whole file again after every edit.

Functions marked nogil may run in several Python threads at once; the ones with parallel=True use numba's own threads and are called from one thread only."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

SAFE = dict(cache=True, fastmath=True, nogil=True)
FAST = dict(cache=True, fastmath=True, parallel=True)


# ---------------------------------------------------------------- noise in the plane of the cloth
@njit(cache=True, fastmath=True, inline="always")
def _hash(ix, iy, s):
    h = (ix * 374761393 + iy * 668265263 + s * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 2246822519) & 0xFFFFFFFF
    return h ^ (h >> 13)


@njit(cache=True, fastmath=True, inline="always")
def _grad(h, x, y):
    a = (h & 0xFFFF) * 9.587379924285257e-05
    return math.cos(a) * x + math.sin(a) * y


@njit(cache=True, fastmath=True, inline="always")
def _perlin(x, y, s):
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    ix, iy = int(ix), int(iy)
    u, v = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = _grad(_hash(ix, iy, s), fx, fy) * (1 - u) + _grad(_hash(ix + 1, iy, s), fx - 1, fy) * u
    b = _grad(_hash(ix, iy + 1, s), fx, fy - 1) * (1 - u) + _grad(_hash(ix + 1, iy + 1, s), fx - 1, fy - 1) * u
    return (a * (1 - v) + b * v) * 1.6


@njit(**SAFE)
def noise2(x, y, freq, octaves, seed, out):
    """Soft fractal noise, about -1..1. x, y, out: flat float32 arrays."""
    for i in range(x.shape[0]):
        f, a, t, w = freq, 1.0, 0.0, 0.0
        for o in range(octaves):
            t += a * _perlin(x[i] * f, y[i] * f, seed + o * 17)
            w += a
            f *= 2.03
            a *= .5
        out[i] = t / w * 1.5


@njit(**SAFE)
def cells2(x, y, freq, jitter, seed, F1, F2, ID):
    """Cell noise: distance to the nearest and second nearest point (in units of 1 / freq) and a random number 0..1 of the nearest cell."""
    for i in range(x.shape[0]):
        px, py = x[i] * freq, y[i] * freq
        ix, iy = int(math.floor(px)), int(math.floor(py))
        a, b, h0 = 9.0, 9.0, 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                h = _hash(ix + dx, iy + dy, seed)
                qx = ix + dx + .5 + jitter * ((h & 0xFFFF) / 65535.0 - .5) - px
                qy = iy + dy + .5 + jitter * (((h >> 16) & 0xFFFF) / 65535.0 - .5) - py
                d = qx * qx + qy * qy
                if d < a:
                    a, b, h0 = d, a, h
                elif d < b:
                    b = d
        F1[i], F2[i], ID[i] = math.sqrt(a), math.sqrt(b), ((h0 * 2654435761) & 0xFFFFFFFF) / 4294967295.0


@njit(**SAFE)
def look_up(img, x, y, out):
    """Bilinear samples of a repeating picture (h, w, c) uint8 at x, y in tiles (y upwards). out (n, c) float32 0..1."""
    h, w, c = img.shape
    for i in range(x.shape[0]):
        a, b = (x[i] - math.floor(x[i])) * w - .5, (1 - (y[i] - math.floor(y[i]))) * h - .5
        ia, ib = int(math.floor(a)), int(math.floor(b))
        fa, fb = a - ia, b - ib
        x0, x1, y0, y1 = ia % w, (ia + 1) % w, ib % h, (ib + 1) % h
        for k in range(c):
            out[i, k] = ((img[y0, x0, k] * (1 - fa) + img[y0, x1, k] * fa) * (1 - fb) + (img[y1, x0, k] * (1 - fa) + img[y1, x1, k] * fa) * fb) * .00392156862745098


# ---------------------------------------------------------------- whole pictures
@njit(**SAFE)
def put(flat, idx, val):
    """flat (n, 3)[idx] = val"""
    for i in range(idx.shape[0]):
        j = idx[i]
        flat[j, 0], flat[j, 1], flat[j, 2] = val[i, 0], val[i, 1], val[i, 2]


@njit(**FAST)
def recolor(own, areas, lut, c0, c1, on, pat, use_pat, out):
    """Dye a painted picture. own (h, w, 3) uint8, areas (h, w, a) uint8 colour areas, c0/c1 (a, 3) old and new colours, on (a,) 0 stays, 1 dyed, 2 dyed and wears the pattern too, pat (h, w, 3) replaces the first new colour."""
    h, w = own.shape[:2]
    na = areas.shape[2]
    l0 = .2126 * c0[:, 0] + .7152 * c0[:, 1] + .0722 * c0[:, 2]
    for y in prange(h):
        for x in range(w):
            r, g, b = lut[own[y, x, 0]], lut[own[y, x, 1]], lut[own[y, x, 2]]
            L = .2126 * r + .7152 * g + .0722 * b
            o0 = o1 = o2 = 0.0
            tot = 0.0
            for a in range(na):
                p = areas[y, x, a] * .00392156862745098
                if p <= 0:
                    continue
                tot += p
                if on[a]:
                    k = min(max(L / max(l0[a], .012), 0.0), 4.0)
                    if l0[a] < .03:  # black cloth hides its shading: use less of it
                        k = 1 + (k - 1) * .25
                    k = k ** .85
                    if use_pat and (a == 0 or on[a] == 2):
                        q0, q1, q2 = pat[y, x, 0], pat[y, x, 1], pat[y, x, 2]
                    else:
                        q0, q1, q2 = c1[a, 0], c1[a, 1], c1[a, 2]
                    o0 += p * min(q0 * k, .92)
                    o1 += p * min(q1 * k, .92)
                    o2 += p * min(q2 * k, .92)
                else:
                    o0 += p * r
                    o1 += p * g
                    o2 += p * b
            rest = max(1 - tot, 0.0)
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = o0 + rest * r, o1 + rest * g, o2 + rest * b


@njit(**FAST)
def linear(own, lut, out):
    for y in prange(own.shape[0]):
        for x in range(own.shape[1]):
            for k in range(3):
                out[y, x, k] = lut[own[y, x, k]]


@njit(**FAST)
def fill_region(region, r, c, out):
    for y in prange(region.shape[0]):
        for x in range(region.shape[1]):
            if region[y, x] == r:
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = c[0], c[1], c[2]


@njit(**FAST)
def set_region(region, r, v, out):
    for y in prange(region.shape[0]):
        for x in range(region.shape[1]):
            if region[y, x] == r:
                out[y, x] = v


@njit(**FAST)
def weave(region, r, tile, rx, ry, amount, gloss, has_metal, has_alpha, solid_metal, col, slope, rough, metal, alpha):
    """Sample the packed scan (h, w, 8: colour ratio 3, slope 2, roughness, metal, coverage) over one region. rx, ry: tiles across the whole picture."""
    H, W = region.shape
    h, w = tile.shape[:2]
    for y in prange(H):
        v = (y + .5) / H * ry
        b = (v - math.floor(v)) * h - .5
        ib = int(math.floor(b))
        fb = b - ib
        y0, y1 = ib % h, (ib + 1) % h
        for x in range(W):
            if region[y, x] != r:
                continue
            u = (x + .5) / W * rx
            a = (u - math.floor(u)) * w - .5
            ia = int(math.floor(a))
            fa = a - ia
            x0, x1 = ia % w, (ia + 1) % w
            w00, w01, w10, w11 = (1 - fa) * (1 - fb), fa * (1 - fb), (1 - fa) * fb, fa * fb
            for k in range(3):
                q = tile[y0, x0, k] * w00 + tile[y0, x1, k] * w01 + tile[y1, x0, k] * w10 + tile[y1, x1, k] * w11
                col[y, x, k] = min(col[y, x, k] * (1 + (q - 1) * amount), .95)
            for k in range(2):
                slope[y, x, k] += tile[y0, x0, 3 + k] * w00 + tile[y0, x1, 3 + k] * w01 + tile[y1, x0, 3 + k] * w10 + tile[y1, x1, 3 + k] * w11
            rough[y, x] = min((tile[y0, x0, 5] * w00 + tile[y0, x1, 5] * w01 + tile[y1, x0, 5] * w10 + tile[y1, x1, 5] * w11) * gloss, 1.0)
            if has_metal:
                metal[y, x] = tile[y0, x0, 6] * w00 + tile[y0, x1, 6] * w01 + tile[y1, x0, 6] * w10 + tile[y1, x1, 6] * w11
            elif solid_metal:
                metal[y, x] = 1.0
            if has_alpha:
                alpha[y, x] *= tile[y0, x0, 7] * w00 + tile[y0, x1, 7] * w01 + tile[y1, x0, 7] * w10 + tile[y1, x1, 7] * w11


@njit(**FAST)
def add_normal(slope, n, k):
    """Add the slopes of a normal map (h, w, 3) uint8."""
    for y in prange(n.shape[0]):
        for x in range(n.shape[1]):
            z = max(n[y, x, 2] / 127.5 - 1, .15)
            slope[y, x, 0] -= k * (n[y, x, 0] / 127.5 - 1) / z
            slope[y, x, 1] -= k * (n[y, x, 1] / 127.5 - 1) / z


@njit(**FAST)
def crease(slope, tone, mask, tile, htile, amp, size_x, size_y, metres, stretch, turn, seed):
    """Small creases: two layers of a repeating crumpled sheet (h, w, 2 slopes in units of 1), longer across the garment than along it. amp (h2, w2): how strong, at low size."""
    H, W = mask.shape
    h, w = tile.shape[:2]
    ah, aw = amp.shape
    px = metres / W
    for y in prange(H):
        ay = min(int(y * ah / H), ah - 1)
        for x in range(W):
            if not mask[y, x]:
                continue
            k = amp[ay, min(int(x * aw / W), aw - 1)]
            if k <= 0:
                continue
            u, v = x * px, y * px
            s0 = s1 = hh = 0.0
            for q in range(2):
                an = turn * (1 if q == 0 else -1.4)
                ca, sa = math.cos(an), math.sin(an)
                zx, zy = size_x * (1 if q == 0 else 2.3), size_y * (1 if q == 0 else 2.3)
                a, b = (u * ca + v * sa) / (zx * stretch) + .37 * q + seed * .173, (-u * sa + v * ca) / zy + .61 * q + seed * .311
                a, b = (a - math.floor(a)) * w - .5, (b - math.floor(b)) * h - .5
                ia, ib = int(math.floor(a)), int(math.floor(b))
                fa, fb = a - ia, b - ib
                x0, x1, y0, y1 = ia % w, (ia + 1) % w, ib % h, (ib + 1) % h
                w00, w01, w10, w11 = (1 - fa) * (1 - fb), fa * (1 - fb), (1 - fa) * fb, fa * fb
                g0 = (tile[y0, x0, 0] * w00 + tile[y0, x1, 0] * w01 + tile[y1, x0, 0] * w10 + tile[y1, x1, 0] * w11) / stretch
                g1 = tile[y0, x0, 1] * w00 + tile[y0, x1, 1] * w01 + tile[y1, x0, 1] * w10 + tile[y1, x1, 1] * w11
                e = 1.0 if q == 0 else .8
                s0 += e * (g0 * ca + g1 * sa)
                s1 += e * (g0 * -sa + g1 * ca)
                hh += e * (htile[y0, x0] * w00 + htile[y0, x1] * w01 + htile[y1, x0] * w10 + htile[y1, x1] * w11)
            slope[y, x, 0] += k * s0
            slope[y, x, 1] += k * s1
            tone[y, x] *= min(max(1 + .16 * k * hh, .6), 1.12)


@njit(**FAST)
def lay(col, rough, metal, slope, cover, m, hgt, c, tint, opacity, hard, rough_to, hide, texel, use_h, var):
    """A layer over the cloth: mud, snow, stains, blood ... m, hgt, var: (h2, w2) mask 0..1, height in metres and brightness, at a lower size.
    tint: multiply (a stain that sank in) instead of covering. hard: sharpen the edge of the mask. hide: how much of the weave disappears under it."""
    H, W = rough.shape
    h, w = m.shape
    f = h / H
    for y in prange(H):
        b = (y + .5) * f - .5
        ib = int(math.floor(b))
        fb = b - ib
        y0, y1 = min(max(ib, 0), h - 1), min(max(ib + 1, 0), h - 1)
        for x in range(W):
            a = (x + .5) * f - .5
            ia = int(math.floor(a))
            fa = a - ia
            x0, x1 = min(max(ia, 0), w - 1), min(max(ia + 1, 0), w - 1)
            q = (m[y0, x0] * (1 - fa) + m[y0, x1] * fa) * (1 - fb) + (m[y1, x0] * (1 - fa) + m[y1, x1] * fa) * fb
            if hard > 1:
                q = min(max((q - .5) * hard + .5, 0.0), 1.0)
            if q <= 0:
                continue
            o = q * opacity
            br = (var[y0, x0] * (1 - fa) + var[y0, x1] * fa) * (1 - fb) + (var[y1, x0] * (1 - fa) + var[y1, x1] * fa) * fb
            for k in range(3):
                if tint:
                    col[y, x, k] *= 1 + (min(c[k] * br, 1.6) - 1) * o
                else:
                    col[y, x, k] += (min(c[k] * br, .95) - col[y, x, k]) * o
            rough[y, x] += (rough_to - rough[y, x]) * (q if not tint else o)
            if not tint:
                metal[y, x] *= 1 - o
            z = q * hide
            if cover[y, x] < z:
                cover[y, x] = z
            slope[y, x, 0] *= 1 - .6 * z
            slope[y, x, 1] *= 1 - .6 * z
            if use_h:
                xa, xb, ya, yb = min(max(ia, 0), w - 2), min(max(ia, 0), w - 2) + 1, min(max(ib, 0), h - 2), min(max(ib, 0), h - 2) + 1
                slope[y, x, 0] += ((hgt[ya, xb] - hgt[ya, xa]) * (1 - fb) + (hgt[yb, xb] - hgt[yb, xa]) * fb) / texel
                slope[y, x, 1] -= ((hgt[yb, xa] - hgt[ya, xa]) * (1 - fa) + (hgt[yb, xb] - hgt[ya, xb]) * fa) / texel


@njit(**FAST)
def shade_and_encode(col, ao, lut, shade, out):
    """Linear colour with a little shade from the folds, to sRGB uint8. lut: 4096 entries, uint8."""
    for y in prange(col.shape[0]):
        for x in range(col.shape[1]):
            k = (1 - shade + shade * ao[y, x]) * 4095.0
            for q in range(3):
                out[y, x, q] = lut[int(min(max(col[y, x, q] * k, 0.0), 4095.0))]


@njit(**FAST)
def encode_slope(slope, out):
    for y in prange(slope.shape[0]):
        for x in range(slope.shape[1]):
            a, b = slope[y, x, 0], slope[y, x, 1]
            z = 127.5 / math.sqrt(1 + a * a + b * b)
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = int(128.0 - a * z), int(128.0 - b * z), int(min(127.5 + z + .5, 255.0))


@njit(**FAST)
def pack(ao, rough, metal, out):
    for y in prange(ao.shape[0]):
        for x in range(ao.shape[1]):
            out[y, x, 0] = int(min(max(ao[y, x], 0.0), 1.0) * 255 + .5)
            out[y, x, 1] = int(min(max(rough[y, x], 0.0), 1.0) * 255 + .5)
            out[y, x, 2] = int(min(max(metal[y, x], 0.0), 1.0) * 255 + .5)


@njit(**FAST)
def bleed(img, dst, src):
    """Copy the colour of covered pixels src to the empty pixels dst next to them. img (n, c) uint8."""
    for i in prange(dst.shape[0]):
        for k in range(img.shape[1]):
            img[dst[i], k] = img[src[i], k]


@njit(**SAFE)
def stamp(pic, extra, ok, x0, y0, A, bx, by, half_w, half_h, col, rough, metal, slope, cover, ink_rough, ink_metal, hide, hs):
    """Put a print on the cloth. pic (h, w, 4) uint8 sRGB-free linear colour * 255 plus coverage, extra (h, w) float32 height in metres. ok (bh, bw): pixels of the panel in the
    window that starts at pixel (x0, y0). A (2, 2), bx, by: window pixel -> print metres (y up)."""
    h, w = pic.shape[:2]
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    s = 1 if det < 0 else -1  # picture rows run down, print metres up
    gx, gy = w / (2 * half_w), h / (2 * half_h)
    for y in range(ok.shape[0]):
        for x in range(ok.shape[1]):
            if not ok[y, x]:
                continue
            X, Y = A[0, 0] * (x + .5) + A[0, 1] * (y + .5) + bx, A[1, 0] * (x + .5) + A[1, 1] * (y + .5) + by
            a, b = (X + half_w) * gx - .5, (half_h - Y) * gy - .5
            ia, ib = int(math.floor(a)), int(math.floor(b))
            if ia < 0 or ib < 0 or ia >= w - 1 or ib >= h - 1:
                continue
            fa, fb = a - ia, b - ib
            w00, w01, w10, w11 = (1 - fa) * (1 - fb), fa * (1 - fb), (1 - fa) * fb, fa * fb
            al = (pic[ib, ia, 3] * w00 + pic[ib, ia + 1, 3] * w01 + pic[ib + 1, ia, 3] * w10 + pic[ib + 1, ia + 1, 3] * w11) * .00392156862745098
            dhx = ((extra[ib, ia + 1] - extra[ib, ia]) * (1 - fb) + (extra[ib + 1, ia + 1] - extra[ib + 1, ia]) * fb) * gx  # slope to the print's right
            dhy = -((extra[ib + 1, ia] - extra[ib, ia]) * (1 - fa) + (extra[ib + 1, ia + 1] - extra[ib, ia + 1]) * fa) * gy  # slope upwards
            i, j = y0 + y, x0 + x
            if al > 0:
                for k in range(3):
                    q = (pic[ib, ia, k] * w00 + pic[ib, ia + 1, k] * w01 + pic[ib + 1, ia, k] * w10 + pic[ib + 1, ia + 1, k] * w11) * .00392156862745098
                    col[i, j, k] += (q * q - col[i, j, k]) * al  # colours are stored as square roots to keep dark tones clean
                rough[i, j] += (ink_rough - rough[i, j]) * al
                metal[i, j] += (ink_metal - metal[i, j]) * al
                cover[i, j] = max(cover[i, j], al * hide)
                slope[i, j, 0] *= 1 - al * hide
                slope[i, j, 1] *= 1 - al * hide
            # print metres -> picture axes (x right, y up)
            n = math.hypot(A[0, 0], A[1, 0])
            ux, uy, vx, vy = A[0, 0] / n, A[1, 0] / n, -A[0, 1] / n, -A[1, 1] / n
            slope[i, j, 0] += hs * (dhx * ux + dhy * uy)
            slope[i, j, 1] += hs * (dhx * vx + dhy * vy)


@njit(**FAST)
def bleach(col, rough, m, keep):
    """Rubbed and sun-faded cloth: lighter and greyer. m (h2, w2) 0..1 at a lower size, keep: how much of the hue stays."""
    H, W = rough.shape
    h, w = m.shape
    f = h / H
    for y in prange(H):
        b = min(max((y + .5) * f - .5, 0.0), h - 1.001)
        ib = int(b)
        fb = b - ib
        for x in range(W):
            a = min(max((x + .5) * f - .5, 0.0), w - 1.001)
            ia = int(a)
            fa = a - ia
            q = (m[ib, ia] * (1 - fa) + m[ib, ia + 1] * fa) * (1 - fb) + (m[ib + 1, ia] * (1 - fa) + m[ib + 1, ia + 1] * fa) * fb
            if q <= 0:
                continue
            g = .2126 * col[y, x, 0] + .7152 * col[y, x, 1] + .0722 * col[y, x, 2]
            for k in range(3):
                l = min((col[y, x, k] * keep + g * (1 - keep)) * 1.55 + .055, max(.8, col[y, x, k]))
                col[y, x, k] += (l - col[y, x, k]) * q
            rough[y, x] = min(rough[y, x] + .08 * q, 1.0)
