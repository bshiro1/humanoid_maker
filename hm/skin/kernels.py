"""Compiled per-pixel loops of the skin painter. Kept apart from the rest, so edits elsewhere do not recompile them."""
from __future__ import annotations

import numba as nb
import numpy as np

from ..noise import perlin


@nb.njit(cache=True)
def _bil(A, u, v):
    """Bilinear lookup in a (c, c) map at image position 0..1"""
    c = A.shape[0]
    x, y = min(max(u * c - .5, 0.0), c - 1.001), min(max(v * c - .5, 0.0), c - 1.001)
    i, j = int(x), int(y)
    f, g = x - i, y - j
    return (1 - g) * ((1 - f) * A[j, i] + f * A[j, i + 1]) + g * ((1 - f) * A[j + 1, i] + f * A[j + 1, i + 1])


@nb.njit(cache=True, parallel=True)
def _pigments(lm, lb, mot, Px, Py, Pz, mk, mask, poreness, seed, M, B):
    """Full-size melanin and blood maps: region maps + fine mottling + what pores and furrows do to the colour."""
    S = mask.shape[0]
    for y in nb.prange(S):
        for x in range(S):
            if not mask[y, x]:
                continue
            u, v = (x + .5) / S, (y + .5) / S
            X, Y, Z = _bil(Px, u, v) * 1000, _bil(Py, u, v) * 1000, _bil(Pz, u, v) * 1000  # template millimetres
            k = _bil(mot, u, v)
            pore, fur, pl = mk[y, x, 0] / 255.0, mk[y, x, 1] / 255.0, mk[y, x, 2] / 255.0
            n1 = perlin(X / 1.9, Y / 1.9, Z / 1.9, seed) + .6 * perlin(X / .85, Y / .85, Z / .85, seed + 5)
            n2 = perlin(X / 1.35, Y / 1.35, Z / 1.35, seed + 9) + .7 * perlin(X / .55, Y / .55, Z / .55, seed + 13)
            pk = _bil(poreness, u, v)
            M[y, x] = np.exp(_bil(lm, u, v) + k * .16 * n1 + .05 * (pl - .5) + .05 * fur + pk * .055 * pore)
            B[y, x] = np.exp(_bil(lb, u, v) + k * .34 * n2 + .10 * (pl - .5) + .05 * fur + pk * .07 * pore)


@nb.njit(cache=True, parallel=True)
def _finish(rgb, mk, mask, lines, cav_pore, cav_fur, out):
    """Light trapped in pores and lines, then 8-bit sRGB with a little noise against banding."""
    S = mask.shape[0]
    deep = lines.shape[0] == S
    for y in nb.prange(S):
        s = np.uint32(y * 2654435761 + 12345)
        for x in range(S):
            k = (1 - cav_pore * mk[y, x, 0] / 255.0) * (1 - cav_fur * mk[y, x, 1] / 255.0)
            if deep:
                k *= 1 - .09 * (1 - np.exp(-lines[y, x] / 220.0))
            for c in range(3):
                q = min(max(rgb[y, x, c] * k, 0.0), 1.0)
                q = q * 12.92 if q <= .0031308 else 1.055 * q ** (1 / 2.4) - .055
                s ^= np.uint32(s << np.uint32(13))
                s ^= np.uint32(s >> np.uint32(17))
                s ^= np.uint32(s << np.uint32(5))
                out[y, x, c] = int(min(max(q * 255 + (s & np.uint32(1023)) / 1023.0, 0), 255))


@nb.njit(cache=True, parallel=True)
def _normals(h, J, mask, out):
    """Tangent-space normal map (OpenGL) of a height map in micrometres, using the true size of every pixel."""
    S = mask.shape[0]
    c = J.shape[0]
    for y in nb.prange(S):
        ya, yb = max(y - 1, 0), min(y + 1, S - 1)
        for x in range(S):
            xa, xb = max(x - 1, 0), min(x + 1, S - 1)
            nx = ny = 0.0
            if mask[y, x]:
                hx = hy = 0.0
                if mask[y, xa] and mask[y, xb]:
                    hx = (h[y, xb] - h[y, xa]) / (xb - xa) * S / 1000  # mm per image width
                if mask[ya, x] and mask[yb, x]:
                    hy = (h[yb, x] - h[ya, x]) / (yb - ya) * S / 1000
                j = J[min(y * c // S, c - 1), min(x * c // S, c - 1)]
                a, b, d, e = j[0], j[1], j[2], j[3]
                det = a * e - b * d
                if abs(det) > 1e-3:
                    g1, g2 = (e * hx - d * hy) / det, (-b * hx + a * hy) / det  # slope along the flow and across it
                    l = np.sqrt(a * a + d * d)
                    t1, t2 = a / l, d / l
                    sg = 1.0 if det > 0 else -1.0
                    nx = -(g1 * t1 + g2 * t2)
                    ny = -(g1 * -t2 + g2 * t1) * sg * -1.0  # image y runs down, the bitangent up
            q = 1 / np.sqrt(nx * nx + ny * ny + 1)
            out[y, x, 0] = int(min(max((nx * q * .5 + .5) * 255 + .5, 0), 255))
            out[y, x, 1] = int(min(max((ny * q * .5 + .5) * 255 + .5, 0), 255))
            out[y, x, 2] = int(min(max((q * .5 + .5) * 255 + .5, 0), 255))


@nb.njit(cache=True, parallel=True)
def lay(rgb, cover, colour, geo):
    """Lay a colour (linear RGB) over the skin; geo mixes between opaque paint (0) and a transparent stain (1)."""
    S = rgb.shape[0]
    l0, l1, l2 = np.log(max(colour[0], 1e-4)), np.log(max(colour[1], 1e-4)), np.log(max(colour[2], 1e-4))
    for y in nb.prange(S):
        for x in range(S):
            a = cover[y, x]
            if a <= 0.002:
                continue
            a = min(a, 1.0)
            for c in range(3):
                p = rgb[y, x, c]
                l = l0 if c == 0 else l1 if c == 1 else l2
                rgb[y, x, c] = (1 - geo) * (p * (1 - a) + colour[c] * a) + geo * np.exp((1 - a) * np.log(max(p, 1e-4)) + a * l)
