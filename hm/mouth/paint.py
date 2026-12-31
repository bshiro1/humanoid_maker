"""Pictures of teeth, gums, tongue and mouth lining, painted from the coordinates in atlas.py. No photographs.

Every painter returns colour (sRGB uint8), relief (millimetres, float32) and roughness (uint8). `normals` turns relief into a
normal map that fits the uv layout."""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

from .. import geom, model
from ..noise import perlin as _perlin
from . import atlas

F = np.float32
J = dict(cache=True, fastmath=True)


@nb.njit(**J)
def perlin(x, y, z, s):  # a real call: noise.perlin copies itself into every caller, which takes minutes to compile here
    return _perlin(x, y, z, s)


@nb.njit(**J)
def _ss(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


@nb.njit(**J)
def _finv(t):
    return t * t * t if t > .206897 else (t - .137931) * .128419


@nb.njit(**J)
def _enc(x):
    x = min(max(x, 0.0), 1.0)
    return x * 12.92 if x <= .0031308 else 1.055 * x ** .4166667 - .055


@nb.njit(**J)
def _lab(L, a, b):
    """CIE Lab (D65) to linear sRGB"""
    fy = (L + 16) / 116
    X, Y, Z = .95047 * _finv(fy + a / 500), _finv(fy), 1.08883 * _finv(fy - b / 200)
    return 3.2406 * X - 1.5372 * Y - .4986 * Z, -.9689 * X + 1.8758 * Y + .0415 * Z, .0557 * X - .2040 * Y + 1.0570 * Z


@nb.njit(parallel=True, **J)
def _teeth(tri, bary, C, own, kind, size, tone, hurt, seed, g, col, rel, rough):
    """C: tooth coordinates per triangle corner. tone: (32, 3) Lab of every tooth. hurt: (32, 4) decay, plaque, stain, wear.
    g: translucency, cracks, ridges, spots."""
    H, W = tri.shape
    trans, cracks, ridges, spots = g[0], g[1], g[2], g[3]
    for j in nb.prange(H):
        for i in range(W):
            k = tri[j, i]
            if k < 0:
                continue
            u, v = bary[j, i, 0], bary[j, i, 1]
            w = 1 - u - v
            x = C[k, 0, 0] * w + C[k, 1, 0] * u + C[k, 2, 0] * v
            y = C[k, 0, 1] * w + C[k, 1, 1] * u + C[k, 2, 1] * v
            h = C[k, 0, 2] * w + C[k, 1, 2] * u + C[k, 2, 2] * v
            n = own[k]
            kd = kind[n]
            hw, hd, ln = size[n, 0], size[n, 1], size[n, 2]
            s = seed + n * 101
            t, sx, sy = h / ln, x / hw, y / hd
            L, a, b = tone[n, 0], tone[n, 1], tone[n, 2]
            n1 = perlin(x * .42, y * .42, h * .30, s)
            n2 = perlin(x * 1.5, y * 1.5, h * .8, s + 1)
            n3 = perlin(x * 4.2, y * 4.2, h * 3.2, s + 2)
            fine = perlin(x * 9.0, y * 9.0, h * 1.1, s + 3)
            # warmer and darker toward the gum, where the enamel thins out over dentine
            q = 1 - _ss(.02, .52 + .08 * n1, t)
            L -= 3.2 * q
            a += 1.2 * q
            b += 4.6 * q
            q = 1 - _ss(.06, .20, t)
            L -= 3.0 * q
            a += 1.2 * q
            b += 2.2 * q
            L += 2.2 * n1 + 1.1 * n2 + .7 * n3 + .8 * fine
            b += 1.6 * perlin(x * .5 + 9, y * .5, h * .35, s + 4) + .5 * n2
            front = kd <= 2
            z = 0.0
            if front:
                # the edge is only enamel: it lets light through and looks blue-grey; dentine ends in three soft lobes
                lobe = .040 * np.cos(sx * 7.4 + .6 * n1 * 2) + .035 * n2
                end = .80 - .05 * (kd == 2) + lobe
                e = _ss(end - .16, end + .13, t)
                side = _ss(.55, 1.15, abs(sx) + .05 * n2) * _ss(.12, .6, t)
                e = min(e + .42 * side, 1.0) * trans * (.55 if kd == 2 else 1.0)
                L -= 9.0 * e
                a -= 1.9 * e
                b -= 8.0 * e
                rim = _ss(.955, .985, t) * trans
                L += 9 * rim
                b += 2.5 * rim
                # shallow upright grooves between the lobes, and the bulge near the gum
                face = _ss(-.1, .5, sy)
                z += -.055 * ridges * face * _ss(.25, .7, t) * (np.exp(-((sx - .33 - .05 * n1) / .13) ** 2) + np.exp(-((sx + .33 + .05 * n2) / .13) ** 2))
            else:
                # chewing surface: grooves shaped like a cross with side branches
                top = _ss(.60, .80, t - .10 * (abs(sx) ** 3 + abs(sy) ** 3))
                wx = sx + .13 * perlin(x * .7, y * .7, 3.1, s + 5)
                wy = sy + .13 * perlin(x * .7, y * .7, 7.7, s + 6)
                d = abs(wy) * (1.0 if kd > 4 else .9)
                if kd > 4:
                    d = min(d, abs(wx - .18 * np.sign(wy)) * 1.1 + .25 * max(abs(wy) - .75, 0.0))
                    d = min(d, abs(abs(wx) - .62 - .3 * abs(wy)) * 1.6 + .02)
                else:
                    d = min(d, abs(abs(wx) - .55 - .4 * abs(wy)) * 1.7 + .02)
                d += .02 * n3
                pit = np.exp(-(d / .045) ** 2)
                bowl = np.exp(-(d / .20) ** 2)
                z -= top * (.16 * pit + .20 * bowl)
                q = top * pit * (.35 + .65 * _ss(-.3, .5, n1))
                L -= 17 * q
                a += 3.4 * q
                b += 5 * q
                L += 2.0 * top * (1 - bowl)
            # fine horizontal growth lines, closer together near the gum, and satin-like upright streaks
            per = .095 + .06 * t
            z += ridges * .0021 * np.sin(6.2832 * (h + .10 * n2 + .03 * n3) / per) * (.35 + .65 * (1 - t)) * _ss(-.35, .4, n1 + .2)
            z += .008 * n2 + .0045 * n3 + .0018 * fine + ridges * .0035 * perlin(x * 3.1, y * 3.1, h * .22, s + 7)
            r = .20 + .035 * n2 + .03 * n3
            # hairline cracks in the enamel
            if cracks > 0:
                for m in range(4):
                    r0 = _rnd(m, n, seed + 77)
                    x0 = (m - 1.5) * .42 + r0 * .5
                    if _rnd(n, m, seed + 78) + .5 > .30 + .65 * cracks or abs(sx - x0) > .16:
                        continue
                    dx = abs(sx - x0 - .055 * perlin(h * .55, m * 5.1, .5, s + 8) - .012 * perlin(h * 3.0, m * 5.1, .5, s + 9)) * hw
                    on = _ss(.15 + .4 * abs(r0), .35 + .4 * abs(r0), t) * _ss(-.25, .15, perlin(h * .3, m * 2.3, 4.5, s + 10) + .25)
                    c = np.exp(-(dx / .016) ** 2) * on * cracks
                    L -= 6 * c
                    b += 3 * c
                    a += 1.0 * c
                    z -= .004 * c
            # whitish flecks
            if spots > 0:
                q = _ss(.30, .62, perlin(x * .8, y * .8, h * 1.7, s + 11) + .25 * n3) * spots * _ss(.2, .4, t)
                L += 7 * q
                b -= 6 * q
            decay, plaque, stain, wear = hurt[n, 0], hurt[n, 1], hurt[n, 2], hurt[n, 3]
            gap = _ss(.55, 1.0, abs(sx))
            if stain > 0:
                q = stain * min(.30 + .55 * gap * _ss(.95, .3, t) + .75 * (1 - _ss(.08, .42, t + .10 * n2)) + .35 * _ss(-.1, -.7, sy) + .30 * n1 + .16 * n3, 1.25)
                q = max(q, 0.0)
                L -= 19 * q
                a += 6.0 * q
                b += 10 * q
            if plaque > 0:
                line = .12 + .33 * plaque * (.55 + .8 * gap) + .10 * n2 + .05 * n3
                q = _ss(line + .05, line - .06, t) * min(1.4 * plaque, 1.0) * (.75 + .25 * n3)
                L += (74 - L) * .55 * q
                a += (3.0 - a) * .7 * q
                b += (31 - b) * .7 * q
                z += .05 * q * (1 + .5 * n3)
                r += .30 * q
            if decay > 0:
                bx, bh = .75 * np.sign(perlin(n * 1.7, .5, .5, seed + 5)), .30 + .22 * perlin(n * 2.3, 1.5, .5, seed + 6)
                q = np.sqrt((sx - bx) ** 2 * 1.3 + ((t - bh) * 1.7) ** 2) + .16 * n2 + .07 * n3
                q = max(_ss(.62 * decay + .06, .40 * decay - .02, q), _ss(.45, .1, d if not front else 9.0) * _ss(.60, .80, t) * decay)
                halo = _ss(.95 * decay + .1, .35 * decay, np.sqrt((sx - bx) ** 2 + ((t - bh) * 1.6) ** 2) + .16 * n2) * decay
                L -= 14 * halo
                a += 3 * halo
                b += 7 * halo
                L += (21 - L) * q
                a += (6 - a) * q
                b += (10 - b) * q
                z -= .55 * q * (.8 + .4 * n3)
                r += .35 * q
            if wear > 0:  # dentine shows where the edge is ground flat
                q = _ss(.955, .985, t) * _ss(.35, 1.0, wear) * _ss(.75, .5, abs(sy) * .8)
                L += (66 - L) * .6 * q
                a += (4 - a) * .6 * q
                b += (27 - b) * .6 * q
            R, G, B = _lab(L, a, b)
            col[j, i, 0], col[j, i, 1], col[j, i, 2] = np.uint8(_enc(R) * 255 + .5), np.uint8(_enc(G) * 255 + .5), np.uint8(_enc(B) * 255 + .5)
            rel[j, i] = z
            rough[j, i] = np.uint8(min(max(r, .04), 1.0) * 255)


@nb.njit(**J)
def _at(tri, bary, C, j, i):
    t = tri[j, i]
    u, v = bary[j, i, 0], bary[j, i, 1]
    w = 1 - u - v
    return C[t, 0, 0] * w + C[t, 1, 0] * u + C[t, 2, 0] * v, C[t, 0, 1] * w + C[t, 1, 1] * u + C[t, 2, 1] * v, C[t, 0, 2] * w + C[t, 1, 2] * u + C[t, 2, 2] * v


@nb.njit(parallel=True, **J)
def _normals(tri, bary, C, rel, k, out):
    """Tangent-space normals (OpenGL) of relief in millimetres; C: position in millimetres per triangle corner."""
    H, W = tri.shape
    for jj in nb.prange(H):
        j = np.int64(jj)
        for i in range(W):
            if tri[j, i] < 0:
                out[j, i, 0], out[j, i, 1], out[j, i, 2] = 128, 128, 255
                continue
            i0 = i - 1 if i > 0 and tri[j, i - 1] >= 0 else i
            i1 = i + 1 if i < W - 1 and tri[j, i + 1] >= 0 else i
            j0 = j - 1 if j > 0 and tri[j - 1, i] >= 0 else j
            j1 = j + 1 if j < H - 1 and tri[j + 1, i] >= 0 else j
            a, b, c = _at(tri, bary, C, j, i0)
            d, e, f = _at(tri, bary, C, j, i1)
            sx = (rel[j, i1] - rel[j, i0]) / max(np.sqrt((d - a) ** 2 + (e - b) ** 2 + (f - c) ** 2), 1e-4)
            a, b, c = _at(tri, bary, C, j1, i)
            d, e, f = _at(tri, bary, C, j0, i)
            sy = (rel[j0, i] - rel[j1, i]) / max(np.sqrt((d - a) ** 2 + (e - b) ** 2 + (f - c) ** 2), 1e-4)
            sx, sy = min(max(-k * sx, -3.0), 3.0), min(max(-k * sy, -3.0), 3.0)
            n = 1 / np.sqrt(1 + sx * sx + sy * sy)
            out[j, i, 0], out[j, i, 1], out[j, i, 2] = np.uint8(127.5 + 127.5 * sx * n + .5), np.uint8(127.5 + 127.5 * sy * n + .5), np.uint8(127.5 + 127.5 * n + .5)


@nb.njit(parallel=True, **J)
def _spread(tri, bary, reach, T, B):
    """Empty pixels near an island copy the nearest covered one, so that mip-maps never pull in the background."""
    H, W = tri.shape
    for jj in nb.prange(H):
        j = np.int64(jj)
        for i in range(W):
            T[j, i], B[j, i, 0], B[j, i, 1] = tri[j, i], bary[j, i, 0], bary[j, i, 1]
            if tri[j, i] >= 0:
                continue
            for q in range(1, reach + 1):
                hit = False
                for s in range(-q, q + 1):
                    for a, b in ((j - q, i + s), (j + q, i + s), (j + s, i - q), (j + s, i + q)):
                        if 0 <= a < H and 0 <= b < W and tri[a, b] >= 0:
                            T[j, i], B[j, i, 0], B[j, i, 1] = tri[a, b], bary[a, b, 0], bary[a, b, 1]
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break


def _raster(uv, uvF, width, height=None):
    R = geom.UVRaster(uv, uvF, width, height)
    T, B = np.empty_like(R.tri), np.empty_like(R.bary)
    _spread(R.tri, R.bary, 4, T, B)
    R.tri, R.bary = T, B
    return R


@nb.njit(**J)
def _rnd(i, j, s):
    """Random number -0.5..0.5 for a grid cell."""
    n = (np.int64(i) * 374761393 + np.int64(j) * 668265263 + np.int64(s) * 974634) & 0x7fffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0x7fffffff
    return ((n ^ (n >> 16)) & 0xffff) / 65535.0 - .5


def _corners(X, Fq):
    T, _ = geom.triangulate(geom.as_quads(Fq))
    return np.ascontiguousarray(np.asarray(X, F)[T]), T


def _finish(R, C, col, rel, rough, k):
    nrm = np.empty((*rel.shape, 3), np.uint8)
    _normals(R.tri, R.bary, C, rel, k, nrm)
    return col, nrm, rough[..., None]


def teeth(width, tone, hurt, seed, translucency=.5, cracks=.2, ridges=.5, spots=.15, relief=1.0, level=2, lod=0):
    """(colour, normal, roughness) of all 32 teeth, `width` x `width` / 2 pixels."""
    b, T = model.base(), atlas.teeth()
    G = atlas.template("teeth", level, lod)  # the same triangles as the mesh that will wear the picture
    X = G["bind"] @ b.V.astype(np.float64) * 1000
    Q = atlas.local(X, G["tooth"])
    R = _raster(G["uv"], G["uvF"], width, width // 2)
    C, tv = _corners(Q, G["F"])
    size = np.stack([T["width"], T["depth"], T["length"]], 1)
    col, rel, rough = np.zeros((width // 2, width, 3), np.uint8), np.zeros((width // 2, width), F), np.zeros((width // 2, width), np.uint8)
    _teeth(R.tri, R.bary, C, G["tooth"][tv[:, 0]].astype(np.int64), np.tile(np.arange(8), 4), size, np.asarray(tone, float), np.asarray(hurt, float), int(seed) % 100000, np.array([translucency, cracks, ridges, spots], float), col, rel, rough)
    return _finish(R, C, col, rel, rough, relief)


# ---------------------------------------------------------------- gums
@nb.njit(parallel=True, **J)
def _gums(tri, bary, C, A, seed, base, pale, deep, pig, g, col, rel, rough):
    """A per corner: distance to the gum line, sideways place on the tooth, outward (1) or tongue side (-1), height, upper jaw.
    base, pale, deep, pig: Lab colours. g: pigment, redness, stipple."""
    H, W = tri.shape
    for j in nb.prange(H):
        for i in range(W):
            k = tri[j, i]
            if k < 0:
                continue
            u, v = bary[j, i, 0], bary[j, i, 1]
            w = 1 - u - v
            x, y, z = C[k, 0, 0] * w + C[k, 1, 0] * u + C[k, 2, 0] * v, C[k, 0, 1] * w + C[k, 1, 1] * u + C[k, 2, 1] * v, C[k, 0, 2] * w + C[k, 1, 2] * u + C[k, 2, 2] * v
            d, sx, out = A[k, 0, 0] * w + A[k, 1, 0] * u + A[k, 2, 0] * v, A[k, 0, 1] * w + A[k, 1, 1] * u + A[k, 2, 1] * v, A[k, 0, 2] * w + A[k, 1, 2] * u + A[k, 2, 2] * v
            up = A[k, 0, 3]
            n1, n2 = perlin(x * .28, y * .28, z * .28, seed), perlin(x * .9, y * .9, z * .9, seed + 1)
            n3, n4 = perlin(x * 2.6, y * 2.6, z * 2.6, seed + 2), perlin(x * 6.5, y * 6.5, z * 6.5, seed + 3)
            face = _ss(-.35, .25, out)
            far = _ss(5.2, 8.0, d + 1.2 * n1) * face  # loose dark red skin beyond the firm gum
            firm = _ss(1.0, 2.2, d + .3 * n2) * (1 - far)
            rim = 1 - _ss(.15, 1.0, d + .15 * n2)
            c0, c1, c2 = base[0], base[1], base[2]
            q = .55 * firm * (.8 + .5 * n1)
            c0, c1, c2 = c0 + (pale[0] - c0) * q, c1 + (pale[1] - c1) * q, c2 + (pale[2] - c2) * q
            c0, c1, c2 = c0 + (deep[0] - c0) * far, c1 + (deep[1] - c1) * far, c2 + (deep[2] - c2) * far
            roof = (1 - face) * _ss(2.0, 5.0, d) * up
            q = .7 * roof
            c0, c1, c2 = c0 + (pale[0] - c0) * q, c1 + (pale[1] - 2 - c1) * q, c2 + (pale[2] + 1 - c2) * q
            c0 += 2.6 * n1 + 1.8 * n2 + 1.4 * n3 - 1.5 * rim
            c1 += 1.8 * n2 + 1.2 * n3 + (3.5 + 15 * g[1]) * rim * (.7 + .5 * n1) + 5 * g[1]
            c0 -= 7 * g[1] * rim
            # fine vessels, clearest in the loose part
            ve = 1 - abs(perlin(x * .75 + .8 * n2, y * .35, z * .75, seed + 4)) * 9
            ve = max(max(ve, 0.0), .7 * max(1 - abs(perlin(x * 1.6 + n3, y * .9, z * 1.6, seed + 5)) * 10, 0.0)) * (.75 * far + .10 * firm + .10)
            c0 -= 9 * ve
            c1 += 6 * ve
            p = g[0]
            if p > 0:  # brown pigment lies in the firm gum, in patches
                q = _ss(.40 - .95 * p, 1.10 - 1.05 * p, .5 + .62 * n1 + .28 * n2 + .10 * n3) * (firm * .95 + .22 * rim + .30 * far) * min(.30 + .9 * p, 1.0)
                c0, c1, c2 = c0 + (pig[0] - c0) * q, c1 + (pig[1] - c1) * q, c2 + (pig[2] - c2) * q
            h = .05 * n1 + .035 * n2 + .012 * n3 + .004 * n4
            # orange-peel dimples
            s = _ss(.10, .42, perlin(x * 1.9, y * 1.9, z * 1.9, seed + 6) + .15 * n3) * firm * face * g[2]
            h -= .045 * s
            c0 += 1.2 * s
            h += .05 * _ss(.9, .35, d) - .06 * np.exp(-((d - 1.15) / .28) ** 2) * face  # rolled edge and the groove behind it
            if up > .5:
                h += .28 * roof * _ss(100.0, 112.0, z) * np.sin(z * 1.55 + abs(x) * .32 + 1.4 * n1)  # folds of the palate
            R, G, B = _lab(c0, c1, c2)
            col[j, i, 0], col[j, i, 1], col[j, i, 2] = np.uint8(_enc(R) * 255 + .5), np.uint8(_enc(G) * 255 + .5), np.uint8(_enc(B) * 255 + .5)
            rel[j, i] = h
            rough[j, i] = np.uint8(min(max(.33 + .05 * n2 + .04 * n3 - .06 * far, .05), 1.0) * 255)


def gums(size, seed, base, pale, deep, pig, pigment=0.0, redness=0.0, stipple=1.0, relief=1.0, level=2, lod=0):
    G = atlas.gum_fields(level, lod)
    R = _raster(G["uv"], G["uvF"], size)
    C, T = _corners(G["X"], G["F"])
    A = np.stack([G["d"], G["side"], G["out"], (G["tooth"] < 16).astype(float)], 1).astype(F)[T]
    col, rel, rough = np.zeros((size, size, 3), np.uint8), np.zeros((size, size), F), np.zeros((size, size), np.uint8)
    lab = [np.asarray(q, float) for q in (base, pale, deep, pig)]
    _gums(R.tri, R.bary, C, np.ascontiguousarray(A), int(seed) % 100000, *lab, np.array([pigment, redness, stipple], float), col, rel, rough)
    return _finish(R, C, col, rel, rough, relief)


# ---------------------------------------------------------------- tongue
@nb.njit(parallel=True, **J)
def _tongue(tri, bary, C, N, seed, base, tip, coat, g, col, rel, rough):
    """g: coating, papillae, cracks, tip z, root z"""
    H, W = tri.shape
    for j in nb.prange(H):
        for i in range(W):
            k = tri[j, i]
            if k < 0:
                continue
            u, v = bary[j, i, 0], bary[j, i, 1]
            w = 1 - u - v
            x, y, z = C[k, 0, 0] * w + C[k, 1, 0] * u + C[k, 2, 0] * v, C[k, 0, 1] * w + C[k, 1, 1] * u + C[k, 2, 1] * v, C[k, 0, 2] * w + C[k, 1, 2] * u + C[k, 2, 2] * v
            ny = N[k, 0, 1] * w + N[k, 1, 1] * u + N[k, 2, 1] * v
            nx = N[k, 0, 0] * w + N[k, 1, 0] * u + N[k, 2, 0] * v
            top = _ss(-.05, .55, ny)  # the rough upper side
            s = (z - g[4]) / (g[3] - g[4])
            n1, n2, n3 = perlin(x * .2, y * .2, z * .2, seed), perlin(x * .7, y * .7, z * .7, seed + 1), perlin(x * 2.2, y * 2.2, z * 2.2, seed + 2)
            edge = max(_ss(.35, .9, abs(nx)), _ss(.86, 1.0, s))
            c0, c1, c2 = base[0] + 3 * n1 + 1.8 * n2, base[1] + 1.5 * n2, base[2] + n2
            c0, c1, c2 = c0 + (tip[0] - c0) * edge, c1 + (tip[1] - c1) * edge, c2 + (tip[2] - c2) * edge
            h = .10 * n1 + .06 * n2 + .015 * n3
            mid = np.exp(-((x - .5 * n1) / (.55 + .5 * s)) ** 2) * top * _ss(1.0, .86, s) * _ss(.05, .25, s)
            h -= .34 * mid + .20 * np.exp(-((x - .5 * n1) / 2.6) ** 2) * top * _ss(1.02, .8, s)
            c0 -= 3.5 * mid
            c1 += 2.0 * mid
            # thread papillae: a dense velvet of pale points in rows
            best, sec, bh = 9.0, 9.0, 0.0
            fx, fz = x * 2.35 + .5 * n3, z * 2.0 + .25 * abs(x) + .5 * n2
            ix, iz = np.floor(fx), np.floor(fz)
            for a in range(-1, 2):
                for b in range(-1, 2):
                    cx, cz = ix + a, iz + b
                    r1, r2 = _rnd(cx, cz, seed + 3) * .7, _rnd(cx, cz, seed + 4) * .7
                    d = (fx - cx - .5 - r1) ** 2 + (fz - cz - .5 - r2) ** 2
                    if d < best:
                        sec, best, bh = best, d, r1 + r2
                    elif d < sec:
                        sec = d
            p = _ss(.42, .02, best) * (.8 + .5 * bh)
            fur = top * g[1] * (.35 + .65 * _ss(1.02, .80, s))
            h += .16 * p * fur
            q = fur * (.16 + .75 * p) * min(max(.30 + .55 * g[0] + (.55 * g[0] + .16) * _ss(.75, .15, s) - .25 * mid + .30 * n1 + .18 * n2, 0.0), 1.0)
            c0, c1, c2 = c0 + (coat[0] - c0) * q, c1 + (coat[1] - c1) * q, c2 + (coat[2] - c2) * q
            c0 -= 3.2 * fur * (1 - p) * .8
            # mushroom papillae: scattered smooth red dots, more of them at the tip and the sides
            fx, fz = x * .52 + .2 * n2, z * .52 + .2 * n3
            ix, iz = np.floor(fx), np.floor(fz)
            for a in range(-1, 2):
                for b in range(-1, 2):
                    cx, cz = ix + a, iz + b
                    r1, r2 = _rnd(cx, cz, seed + 5), _rnd(cx, cz, seed + 6)
                    if r1 + r2 * .7 > -.18 + .50 * edge:
                        continue
                    d = np.sqrt((fx - cx - .5 - r1 * .8) ** 2 + (fz - cz - .5 - r2 * .8) ** 2) / .52
                    m = _ss(.42, .26, d) * top * (.45 + .55 * edge) * g[1]
                    h += .10 * m
                    c0, c1, c2 = c0 + (tip[0] - 2 - c0) * .75 * m, c1 + (tip[1] + 5 - c1) * .75 * m, c2 + (tip[2] + 2 - c2) * .75 * m
            if g[2] > 0:
                cr = max(1 - abs(perlin(x * .30 + .6 * n2, .5, z * .16, seed + 8)) * 11, 0.0) * _ss(.98, .80, s) * top
                h -= .42 * cr * g[2]
                c0 -= 7 * cr * g[2]
                c1 += 4 * cr * g[2]
            # smooth underside with bluish veins
            low = 1 - _ss(-.35, .0, ny)
            ve = max(1 - abs(abs(x) - 5.2 - 1.2 * n1) * .9, 0.0) * low
            c0 += (-7 * ve) + 1.5 * low
            c1 -= 9 * ve
            c2 -= 13 * ve
            R, G, B = _lab(c0, c1, c2)
            col[j, i, 0], col[j, i, 1], col[j, i, 2] = np.uint8(_enc(R) * 255 + .5), np.uint8(_enc(G) * 255 + .5), np.uint8(_enc(B) * 255 + .5)
            rel[j, i] = h
            rough[j, i] = np.uint8(min(max(.36 + .10 * fur * (1 - .5 * p) - .10 * (1 - top) + .05 * n2, .05), 1.0) * 255)


def tongue(size, seed, base, tip, coat, coating=.35, papillae=1.0, cracks=.15, relief=1.0, level=2, lod=0):
    G = atlas.tongue_fields(level, lod)
    R = _raster(G["uv"], G["uvF"], size)
    C, T = _corners(G["X"], G["F"])
    N = np.ascontiguousarray(G["N"].astype(F)[T])
    col, rel, rough = np.zeros((size, size, 3), np.uint8), np.zeros((size, size), F), np.zeros((size, size), np.uint8)
    z = G["X"][:, 2]
    _tongue(R.tri, R.bary, C, N, int(seed) % 100000, *[np.asarray(q, float) for q in (base, tip, coat)], np.array([coating, papillae, cracks, z.max(), z.min()], float), col, rel, rough)
    return _finish(R, C, col, rel, rough, relief)


# ---------------------------------------------------------------- lining
@nb.njit(parallel=True, **J)
def _lining(tri, bary, C, seed, base, deep, col, rel, rough):
    H, W = tri.shape
    for j in nb.prange(H):
        for i in range(W):
            k = tri[j, i]
            if k < 0:
                continue
            u, v = bary[j, i, 0], bary[j, i, 1]
            w = 1 - u - v
            x, y, z = C[k, 0, 0] * w + C[k, 1, 0] * u + C[k, 2, 0] * v, C[k, 0, 1] * w + C[k, 1, 1] * u + C[k, 2, 1] * v, C[k, 0, 2] * w + C[k, 1, 2] * u + C[k, 2, 2] * v
            n1, n2, n3 = perlin(x * .2, y * .2, z * .2, seed), perlin(x * .8, y * .8, z * .8, seed + 1), perlin(x * 2.4, y * 2.4, z * 2.4, seed + 2)
            q = _ss(136.0, 100.0, z + 3 * n1 + .10 * abs(x))
            c0, c1, c2 = base[0] + (deep[0] - base[0]) * q, base[1] + (deep[1] - base[1]) * q, base[2] + (deep[2] - base[2]) * q
            ve = max(1 - abs(perlin(x * .35 + .8 * n2, y * .35, z * .35, seed + 3)) * 9, 0.0) * (1 - .6 * q)
            c0 += 2.5 * n1 + 1.8 * n2 + n3 - 6 * ve
            c1 += 1.5 * n2 + 4 * ve
            R, G, B = _lab(c0, c1, c2)
            col[j, i, 0], col[j, i, 1], col[j, i, 2] = np.uint8(_enc(R) * 255 + .5), np.uint8(_enc(G) * 255 + .5), np.uint8(_enc(B) * 255 + .5)
            rel[j, i] = .30 * n1 + .14 * n2 + .03 * n3
            rough[j, i] = np.uint8(min(max(.34 + .06 * n2 + .04 * n3, .05), 1.0) * 255)


def lining(size, seed, base, deep, relief=1.0):
    """The inside of cheeks and lips. It keeps the uv layout of the body mesh."""
    b = model.base()
    L = b.level(1)
    s = L["part"] == b.part_names.index("mouth")
    X = L["S"] @ b.V.astype(np.float64) * 1000
    R = _raster(L["uv"], L["uv_faces"][s], size)
    C, _ = _corners(X, L["faces"][s])
    col, rel, rough = np.zeros((size, size, 3), np.uint8), np.zeros((size, size), F), np.zeros((size, size), np.uint8)
    _lining(R.tri, R.bary, C, int(seed) % 100000, np.asarray(base, float), np.asarray(deep, float), col, rel, rough)
    return _finish(R, C, col, rel, rough, relief)
