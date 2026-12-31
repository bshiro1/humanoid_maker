"""Flesh of creatures: folds of heavy skin over the brow, beside the nose and round tusks. Broad masses move the mesh, sharp creases go into the
height picture of the skin, so they survive a close-up.

    forms()                     more fields for sculpt.FORMS: glower, broad_nose, jowls
    relief(p, amounts)          height in micrometres for every spot of a skin picture (skin.Place)
    tusk_lips(a) / tusk_path()  lips that part around tusks, and the way a tusk takes between them

Template centimetres, +X = left side of the character, repeated on the right.
"""
from __future__ import annotations

import functools

import numba as nb
import numpy as np

from .. import model
from . import sculpt as S
from . import undead

# name: (points, radius of the crease in cm, depth mm, height of the roll of skin beside it mm, direction from the crease to the roll)
FOLDS = {
    "glower": [
        ([(.52, 163.6, 13.9), (.42, 162.5, 14.1), (.55, 161.5, 14.0), (.95, 160.8, 13.7)], .13, 2.3, 1.5, (1, .1, 0)),  # the furrow of an angry brow
        ([(1.35, 164.3, 13.8), (1.15, 163.3, 13.9), (1.25, 162.5, 13.8)], .12, 1.4, .9, (1, 0, 0)),
        ([(0, 160.25, 14.0), (.55, 160.45, 13.9), (1.05, 160.95, 13.6)], .11, 1.6, 1.3, (0, 1, 0)),  # across the root of the nose
        ([(.35, 164.6, 13.9), (1.6, 165.0, 13.7), (3.2, 164.9, 13.0), (4.7, 164.1, 11.7), (5.7, 163.0, 10.4)], .15, 1.7, 1.2, (0, -1, 0)),
        ([(.2, 166.1, 13.3), (1.8, 166.5, 13.0), (3.6, 166.2, 12.0), (5.0, 165.3, 10.7)], .16, 1.5, 1.0, (0, -1, 0)),
        ([(0, 167.7, 12.4), (1.5, 168.0, 12.2), (3.2, 167.6, 11.3)], .17, 1.1, .8, (0, -1, 0)),
        ([(4.9, 161.7, 12.0), (5.6, 160.9, 11.2), (6.0, 159.9, 10.6)], .12, 1.3, 1.0, (0, 1, .3)),  # heavy skin at the outer corner of the eye
    ],
    "folds": [
        ([(1.75, 157.1, 13.9), (2.45, 155.9, 13.6), (2.95, 154.5, 13.1), (3.15, 153.1, 12.7), (3.05, 151.9, 12.5)], .17, 2.9, 2.2, (1, .15, 0)),  # beside nose and mouth
        ([(3.7, 153.9, 12.4), (3.95, 152.5, 12.0), (3.75, 151.0, 11.9)], .15, 1.5, 1.2, (1, 0, 0)),
        ([(.45, 158.6, 14.7), (1.05, 158.9, 14.1), (1.65, 159.4, 13.2)], .085, 1.0, .7, (0, 1, 0)),  # a wrinkled bridge
        ([(.40, 157.9, 15.2), (1.10, 158.1, 14.3), (1.85, 158.6, 13.2)], .085, 1.0, .7, (0, 1, 0)),
        ([(.55, 159.4, 14.3), (1.05, 159.7, 13.8), (1.5, 160.2, 13.2)], .08, .8, .6, (0, 1, 0)),
        ([(1.55, 159.0, 12.9), (2.4, 158.2, 13.0), (3.5, 158.1, 12.5), (4.6, 158.7, 11.6), (5.4, 159.5, 10.7)], .13, 1.6, 1.3, (0, 1, 0)),  # bags below the eyes
        ([(1.9, 157.9, 13.2), (3.0, 157.0, 12.9), (4.3, 157.3, 12.0), (5.3, 158.1, 10.9)], .15, 1.1, .9, (0, 1, 0)),
        ([(0, 151.35, 13.9), (.9, 151.4, 13.8), (1.7, 151.2, 13.3)], .15, 1.6, 1.1, (0, -1, 0)),  # between lip and chin
    ],
}


FOLDS["beast_nose"] = []  # its height is made by _pebbles
FOLDS["ghoul_face"] = undead.CREASES


@nb.njit(cache=True, parallel=True)
def _relief(P, on, A, D, info, roll, out):
    """info: radius, depth, roll height, share along the fold at the start and at the end of each piece"""
    n = len(A)
    for y in nb.prange(P.shape[0]):
        for x in range(P.shape[1]):
            if not on[y, x]:
                continue
            total, px, py, pz = 0.0, P[y, x, 0], P[y, x, 1], P[y, x, 2]
            i = 0
            while i < n:  # pieces of the same fold follow each other: only the nearest one counts
                best, bt, bk = 1e9, 0.0, i
                j = i
                while j < n and info[j, 5] == info[i, 5]:
                    qx, qy, qz = px - A[j, 0], py - A[j, 1], pz - A[j, 2]
                    dd = D[j, 0] ** 2 + D[j, 1] ** 2 + D[j, 2] ** 2
                    t = min(max((qx * D[j, 0] + qy * D[j, 1] + qz * D[j, 2]) / dd, 0.0), 1.0)
                    ex, ey, ez = qx - t * D[j, 0], qy - t * D[j, 1], qz - t * D[j, 2]
                    d = ex * ex + ey * ey + ez * ez
                    if d < best:
                        best, bt, bk = d, t, j
                    j += 1
                d = np.sqrt(best)
                r = info[bk, 0]
                if d < 7 * r:
                    s = info[bk, 3] + bt * (info[bk, 4] - info[bk, 3])
                    taper = min(s / .22, (1 - s) / .30, 1.0)
                    if info[bk, 6] > 0 and s < .5:  # starts in the middle of the face and runs on to the other side
                        taper = 1.0
                    taper = max(taper, 0.0) ** .7
                    ex = px - A[bk, 0] - bt * D[bk, 0]
                    ey = py - A[bk, 1] - bt * D[bk, 1]
                    ez = pz - A[bk, 2] - bt * D[bk, 2]
                    side = ex * roll[bk, 0] + ey * roll[bk, 1] + ez * roll[bk, 2]
                    v = -info[bk, 1] * np.exp(-(d / r) ** 1.5)
                    k = 1.0 if side > 0 else .28
                    v += k * info[bk, 2] * np.exp(-((d - 2.3 * r) / (1.5 * r)) ** 2)
                    total += taper * v
                i = j
            out[y, x] += total


def _pieces(names, amounts):
    A, D, I, R = [], [], [], []
    f = 0
    for n in names:
        k = amounts[n]
        if k <= 0:
            continue
        for pts, r, depth, roll, side in FOLDS[n]:
            P = np.array(pts, float)
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            L /= L[-1]
            side = np.array(side, float) / np.linalg.norm(side)
            for i in range(len(P) - 1):
                A.append(P[i]), D.append(P[i + 1] - P[i]), R.append(side)
                I.append([r, depth * k * 1000, roll * k * 1000, L[i], L[i + 1], f, float(P[0, 0] < .3)])
            f += 1
    return (np.array(q, np.float64) for q in (A, D, I, R)) if A else None


def smooth_curve(pts, n=4):
    """A softer line through the points"""
    from scipy.interpolate import CubicSpline

    P = np.array(pts, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return [tuple(q) for q in CubicSpline(t, P)(np.linspace(0, t[-1], (len(P) - 1) * n + 1))]


def _curved():
    for k, fs in FOLDS.items():
        FOLDS[k] = [(smooth_curve(p, 3), *more) for p, *more in fs]


_curved()


def relief(p, amounts, wobble=.10, seed=5):
    """Creases of the face as height (micrometres, float32) on the grid of a skin.Place; amounts {name: 0..1}"""
    out = np.zeros(p.x.shape, np.float32)
    if p.part != "head":
        return out
    if amounts.get("beast_nose", 0) > 0:
        out += _pebbles(p.P.astype(np.float64), min(float(amounts["beast_nose"]), 1.0))
    q = _pieces([n for n in FOLDS if amounts.get(n, 0) > 0], amounts)
    if q is None:
        return out
    A, D, I, R = q
    P = np.stack([p.ax, p.y, p.z], -1).astype(np.float64)
    side = np.where(p.x > 0, 1.0, -1.0)
    from .. import noise

    for i, f in enumerate((.55, .55, .55)):  # never the same on both sides, never a clean line
        P[..., i] += wobble * noise.fbm(p.P, f, 3, seed=seed + i) * 2.2 + .35 * wobble * noise.fbm(p.P, 2.6, 2, seed=seed + 7 + i)
    on = (p.y > 148) & (p.y < 171) & (p.z > 6)
    _relief(P, on, A, D, I, R, out)
    k = np.where(side > 0, 1.0, .86) * (1 + .25 * noise.fbm(p.P, .30, 2, seed=seed + 11))
    return np.float32(out * k)


# ---------------------------------------------------------------- bare leather
SOFT = ("horse", "goat", "sheep", "pig", "rhino", "ape", "bird")  # their noses are skin and velvet, no pad of leather


def padded(v):
    """How much of a leather pad the nose has"""
    return 0.0 if v["animal_ears.style"] in SOFT and v["fantasy.bull_face"] < .3 or max(float(v.get(f"fantasy.{n}_face", 0) or 0) for n in SOFT) > .3 and v["fantasy.bull_face"] < .3 else float(v["fantasy.beast_nose"])


def pad(P):
    """How far a template point (cm) is from the middle of a beast's nose pad: 1 at its edge"""
    return np.linalg.norm((np.asarray(P) - [0, 156.65, 15.4]) / [1.85, 1.25, 1.9], axis=-1)


def cleft(P):
    """The line from the nose down to the lip: 1 at its edge"""
    P = np.asarray(P)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    d = np.hypot(x / .075, np.maximum(np.abs(y - 155.15) - .70, 0) / .15)
    return np.where(z > 13.0, d, 9.0)


@functools.lru_cache(maxsize=1)
def _mouth_line():
    from scipy.spatial import cKDTree

    b = model.base()
    L = b.landmarks(b.V).astype(float) * 100
    P = np.array([L[48], L[60], .5 * (L[61] + L[67]), .5 * (L[62] + L[66]), .5 * (L[63] + L[65]), L[64], L[54]])
    P = np.array(smooth_curve(P, 24))
    X = b.V * 100
    red = b.group("upper_lip") | b.group("lower_lip")
    return P, cKDTree(P), cKDTree(X), red


def seam(P):
    """Centimetres from the line where the lips meet; 0 on the wet inner side of the lips"""
    line, tree, near, red = _mouth_line()
    P = np.asarray(P, float)
    X = P.reshape(-1, 3)
    d = np.full(len(X), 9.0)
    i = np.nonzero((np.abs(X[:, 0]) < 4) & (np.abs(X[:, 1] - 153.3) < 2.5) & (X[:, 2] > 8))[0]
    if len(i):
        d[i], k = tree.query(X[i], workers=2)
        inner = red[near.query(X[i], workers=2)[1]] & (X[i, 2] < line[k, 2] - .10)
        d[i[inner]] = 0
    return d.reshape(P.shape[:-1])


@nb.njit(cache=True, parallel=True)
def _cells(P, on, f, out):
    """Distance to the next border of a pattern of pebbles (in cells) and a number for each pebble"""
    for i in nb.prange(P.shape[0]):
        if not on[i]:
            continue
        x, y, z = P[i, 0] * f, P[i, 1] * f, P[i, 2] * f
        ix, iy, iz = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
        a, b, best = 9.0, 9.0, 0.0
        for u in range(-1, 2):
            for v in range(-1, 2):
                for w in range(-1, 2):
                    n = (ix + u) * 374761393 + (iy + v) * 668265263 + (iz + w) * 1440662683
                    h = np.empty(3)
                    for k in range(3):
                        n = (n ^ (n >> 13)) * 1274126177
                        h[k] = ((n ^ (n >> 16)) & 65535) / 65535
                    d = (ix + u + .5 + .8 * (h[0] - .5) - x) ** 2 + (iy + v + .5 + .8 * (h[1] - .5) - y) ** 2 + (iz + w + .5 + .8 * (h[2] - .5) - z) ** 2
                    if d < a:
                        a, b, best = d, a, h[0]
                    elif d < b:
                        b = d
        out[i, 0], out[i, 1] = np.sqrt(b) - np.sqrt(a), best


def _pebbles(P, k):
    """Micrometres: the leather of a nose is a field of small flat pebbles; a groove runs round it and down to the lip"""
    from .. import noise

    q, X = pad(P), P.reshape(-1, 3)
    on = (q < 1.1).ravel()
    c = np.zeros((len(X), 2))
    _cells(X, on, 7.0, c)
    c = c.reshape(*q.shape, 2)
    m = 1 - S.step(.88, 1.0, q)
    h = m * (190 * S.step(.0, .34, c[..., 0]) + 70 * c[..., 1] - 130)
    h = h - 150 * np.exp(-((q - 1.03) / .055) ** 2) - 420 * np.exp(-np.minimum(cleft(P) / 1.1, 9) ** 2)
    return np.float32(k * h * (1 + .3 * noise.fbm(P.astype(np.float32), .8, 2, seed=3)))


def nostril(P):
    """The rim of the nostrils on the template: 1 at the edge of the opening"""
    P = np.asarray(P)
    return np.linalg.norm((np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1) - [.78, 156.22, 14.78]) / [.62, .50, .84], axis=-1)


def leather(ch, p):
    """Bare skin of a beast's face on the grid of a skin.Place: [(share, linear colour, roughness)] for nose, lips and the rims of the lids"""
    from .. import noise
    from . import fur

    v, kn = ch.values, fur.kind(ch) if ch.values["fantasy.skin_area"] not in ("legs", "limbs") else None
    k = float(np.clip(padded(v) * 1.5, 0, 1))
    if not kn and v["fantasy.skin"] in ("scales", "fine_scales") and v["fantasy.skin_area"] in ("all", "face"):
        kn = "scales"
    soft = float(np.clip(1.5 * max(float(v.get(f"fantasy.{n}_face", 0) or 0) for n in SOFT), 0, 1)) if not k else 0.0
    if p.part != "head" or not (k or kn or soft):
        return []
    dark = np.array([.017, .0135, .0125])
    pale_nose = k and (kn or v["animal_ears.style"]) in ("cat", "rabbit", "mouse") and fur.shades(ch)[1].mean() > .05
    out, f = [], noise.fbm(p.P, 1.6, 3, seed=3)
    lip = 1 - (S.step(.13, .25, seam(p.P) + .05 * f) if kn in fur.KINDS else S.step(.07, .19, seam(p.P) + .03 * f))
    if v["fantasy.snout"] > .3:  # a ring of smooth skin round the nostrils of a lizard
        out.append((np.float32((1 - S.step(1.0, 1.5, nostril(p.P) + .12 * f)) * .95), dark * 2.0, .46))
    from .skin import colours

    plain = np.array(fur.shades(ch)[1] if kn or v["fantasy.skin"] != "none" else colours(ch, "none")[0], float)
    if soft and not kn and v["fantasy.skin"] == "none":  # a pig or a rhino without a coat: thin dark lips instead of red ones, and nothing is left of a human ear
        own = plain
        out.append((np.float32((1 - S.step(.9, 1.9, seam(p.P) + .25 * f)) * .80 * soft), own * [.86, .74, .70], .55))
        out.append((np.float32((1 - S.step(.05, .16, seam(p.P))) * .9 * soft), own * .22 + dark, .45))
        if v["fantasy.no_ears"] > .5:
            e = np.linalg.norm((np.stack([np.abs(p.P[..., 0]), p.P[..., 1], p.P[..., 2]], -1) - [7.6, 158.0, .3]) / [2.8, 4.3, 3.4], axis=-1)
            out.append((np.float32((1 - S.step(.75, 1.25, e + .12 * f)) * .50), own * [.93, .86, .84], .60))
    if soft:  # velvet round the nostrils and the lips: darker than the coat and nearly bare
        own = plain
        tone = own * [.86, .62, .58] if v["fantasy.pig_face"] > .3 else own * .48 + dark * 1.0
        hole, disc = nostril(p.P), pad(p.P)
        out.append((np.float32((1 - S.step(.7, 2.1, disc + .22 * f)) * .72 * soft), tone, .62))
        out.append((np.float32((1 - S.step(.75, 1.25, hole + .10 * f)) * .92 * soft), dark * 1.2, .50))
        if v["fantasy.pig_face"] > .3:  # two round holes in the disc
            q = np.hypot((np.abs(p.P[..., 0]) - .80) / .42, (p.P[..., 1] - 156.55) / .52) + .10 * f
            out.append((np.float32((1 - S.step(.75, 1.15, q)) * S.step(14.4, 15.0, p.P[..., 2]) * .95 * soft), dark, .45))
        out.append((np.float32((1 - S.step(.2, 1.1, seam(p.P) + .2 * f)) * .70 * soft), tone, .55))
    if kn:
        out.append((np.float32(lip * .97), dark * 1.5, .40))
        out.append((np.float32(1 - S.step(.7, 2.2, p.A["eye_s"] + .5 * f)) * .97, dark, .42))
    if k:
        out.append((np.float32((1 - S.step(1.25, 1.65, pad(p.P) + .1 * f)) * S.step(156.8, 156.2, p.y) * k * (1 - lip)), np.array([.075, .055, .045]) if pale_nose else dark * 1.6, .55))  # no red human skin round the nostrils
        out.append((np.float32((1 - S.step(.94, 1.05, pad(p.P) + .05 * f)) * k * (1 - lip)), np.array([.215, .092, .078]) if pale_nose else dark * 1.15, .50))
        out.append((np.float32((1 - S.step(.8, 1.3, cleft(p.P))) * k * (1 - lip)), np.array([.055, .030, .026]) if pale_nose else dark, .55))
    return out


# ---------------------------------------------------------------- masses
def glower():
    """Heavy flesh over the eyes: two rolls that meet over the nose, the outer ends hang over the eyes"""
    m = S._move
    return m((1.35, 161.9, 13.7), (1.7, 1.5, 2.2), (-.4, -1.6, 4.2), .1) + m((3.2, 162.5, 13.0), (3.0, 1.5, 2.4), (0, -1.6, 4.6), .15) + m((4.9, 161.7, 11.8), (2.2, 1.7, 2.4), (.8, -2.8, 3.2), .1) \
        + m((0, 160.6, 14.0), (1.0, 1.1, 1.4), (0, 0, -1.6), .1) + m((0, 163.2, 14.0), (.8, 1.6, 1.4), (0, 0, -1.0), .1) + m((3.2, 158.4, 12.4), (2.6, 1.0, 1.6), (0, -.6, 1.8), .1)


def broad_nose():
    """A low, wide bridge, a heavy round tip and open wings"""
    m, w = S._move, S._widen
    return w((0, 156.1, 14.4), (3.3, 1.9, 3.0), (.36, 0, 0), .25) + w((0, 159.2, 14.0), (2.5, 2.8, 2.6), (.34, 0, 0), .15) + m((0, 157.4, 16.0), (2.4, 2.0, 2.8), (0, .9, -4.2), .15) + m((0, 159.8, 14.5), (1.8, 2.2, 2.4), (0, 0, -3.4), .1) \
        + m((1.5, 156.1, 14.4), (1.1, 1.0, 1.4), (1.4, 1.5, 1.0), .15) + m((0, 156.6, 15.6), (1.3, 1.2, 1.6), (0, .6, 1.4), .1)


def jowls():
    """Flesh of the cheeks that hangs over a strong jaw, and a lower lip pushed out"""
    m = S._move
    return m((4.2, 152.4, 11.6), (2.4, 2.6, 3.0), (2.6, -2.2, 1.4), .1) + m((3.3, 156.4, 12.9), (1.9, 1.8, 2.2), (1.0, -.8, 3.4), .1) + m((0, 152.2, 14.4), (2.9, 1.2, 2.2), (0, -.8, 3.6), .2) + m((0, 150.0, 13.7), (2.8, 1.5, 2.4), (0, -.8, 2.6), .15)


# Places on the human face (template cm, left side and middle) and where the same skin lies on a beast. A third place holds for the nose pad alone.
_NOSE = {  # the human nose, turned into a blunt pad with nostrils that look forward and to the side
    "top": ((0, 157.75, 15.75), (0, 158.05, 16.10)), "tip": ((0, 157.0, 16.01), (0, 157.5, 16.36)), "low": ((0, 156.25, 15.85), (0, 156.85, 16.34)), "base": ((0, 155.6, 14.95), (0, 156.15, 16.08)),
    "edge_top": ((.80, 157.6, 15.3), (1.15, 158.0, 15.88)), "edge": ((1.05, 156.85, 15.45), (1.42, 157.45, 16.0)), "wing": ((1.66, 156.5, 14.54), (1.62, 156.85, 15.15)), "wing_top": ((1.5, 157.1, 14.2), (1.66, 157.55, 14.75)),
    "wing_low": ((1.40, 156.0, 14.5), (1.30, 156.2, 15.40)), "crease": ((1.95, 156.4, 13.5), (2.0, 156.55, 13.95)), "hole_front": ((.62, 156.2, 15.55), (.78, 157.15, 16.30)), "hole_back": ((.85, 155.95, 14.5), (.86, 156.35, 15.98)),
    "hole_out": ((1.22, 156.15, 14.7), (1.30, 156.65, 15.70)), "hole_in": ((.62, 157.0, 14.75), (.70, 156.95, 14.7)), "septum": ((.18, 155.9, 15.0), (.24, 156.4, 16.16)), "side": ((1.1, 158.0, 14.4), (1.45, 158.35, 14.95))}
_FORWARD = (0, .30, 2.30)  # the way the nose travels when a long muzzle grows

_LONG = [  # wolves, foxes, hyenas: a straight bridge, a nose at the very front, a small chin that stays behind
    ((0, 168.5, 11.3), (0, 166.7, 9.7)), ((0, 165.5, 13.0), (0, 164.4, 12.05)), ((3.2, 166.0, 11.9), (3.1, 164.8, 10.9)), ((3.4, 169.6, 8.6), (3.3, 168.2, 7.6)), ((0, 171.8, 7.0), (0, 170.3, 6.0)), ((0, 162.3, 13.87), (0, 162.1, 13.7)), ((1.5, 162.4, 13.84), (1.5, 162.45, 13.95)),
    ((0, 161.0, 13.74), (0, 161.1, 14.25)), ((0, 159.6, 14.4), (0, 160.1, 15.7)), ((1.1, 159.4, 13.6), (1.35, 159.85, 15.1)), ((0, 158.6, 15.1), (0, 159.3, 16.95)), ((1.3, 158.6, 14.0), (1.65, 159.05, 16.1)),
    ((2.2, 158.6, 13.0), (2.45, 158.75, 14.5)),
    ((0, 154.8, 14.7), (0, 155.05, 18.05)), ((0, 154.05, 14.84), (0, 154.2, 17.98)), ((0, 153.4, 14.5), (0, 153.8, 17.6)), ((0, 152.75, 14.76), (0, 153.35, 17.35)),
    ((1.0, 155.1, 14.35), (1.3, 155.3, 17.75)), ((1.1, 154.1, 14.6), (1.35, 153.95, 17.5)), ((1.05, 153.4, 14.35), (1.2, 153.55, 17.05)), ((1.1, 152.8, 14.45), (1.05, 153.1, 16.75)),
    ((1.75, 155.4, 13.85), (2.35, 155.5, 16.85)), ((2.0, 154.1, 14.15), (2.4, 153.75, 16.35)), ((1.9, 153.35, 13.9), (2.2, 153.4, 15.85)), ((1.9, 152.7, 13.95), (2.0, 152.95, 15.6)),
    ((2.6, 155.0, 13.5), (3.15, 155.05, 15.45)), ((2.45, 153.35, 13.2), (2.95, 153.75, 14.5)), ((2.6, 152.5, 13.35), (2.75, 152.7, 14.35)), ((3.3, 156.3, 13.35), (3.6, 156.5, 14.45)), ((3.4, 154.2, 13.25), (3.75, 154.3, 14.0)),
    ((3.5, 152.5, 12.85), (3.65, 152.6, 13.1)), ((4.6, 157.3, 12.6), (4.8, 157.4, 12.8)), ((4.4, 159.0, 12.35), (4.4, 159.0, 12.4)),
    ((0, 151.4, 14.16), (0, 151.75, 16.5)), ((0, 150.2, 14.24), (0, 150.75, 16.0)), ((0, 149.1, 13.5), (0, 149.8, 14.7)), ((1.6, 151.4, 13.87), (1.55, 151.65, 15.6)), ((1.7, 149.7, 13.6), (1.6, 150.3, 14.7)), ((0, 148.2, 11.4), (0, 148.7, 12.0)),
    ((3.0, 150.2, 12.5), (2.95, 150.6, 12.9)), ((3.4, 148.9, 9.6), (3.3, 149.1, 9.8)), ((4.6, 151.2, 11.0), (4.6, 151.3, 11.0)),
]
_SHORT_FORWARD = (0, .05, -.05)
_SHORT = [  # cats: hardly longer than a human face, full pads for the whiskers, a mouth close under the nose
    ((0, 171.5, 7.5), (0, 170.9, 6.9)), ((4.5, 169.5, 7.0), (4.5, 169.0, 6.7)), ((0, 168.5, 11.3), (0, 167.8, 10.5)), ((0, 165.5, 13.0), (0, 165.3, 12.7)), ((0, 162.3, 13.87), (0, 162.2, 13.75)), ((0, 161.0, 13.74), (0, 161.0, 14.25)), ((0, 159.6, 14.4), (0, 159.75, 15.1)), ((1.1, 159.4, 13.6), (1.45, 159.6, 14.55)),
    ((0, 158.6, 15.1), (0, 158.9, 15.6)), ((1.3, 158.6, 14.0), (1.75, 158.8, 15.0)), ((2.3, 158.5, 13.0), (2.6, 158.5, 13.8)),
    ((0, 154.8, 14.7), (0, 155.05, 15.85)), ((0, 154.05, 14.84), (0, 154.45, 15.85)), ((0, 153.4, 14.5), (0, 154.0, 15.5)), ((0, 152.75, 14.76), (0, 153.4, 15.68)),
    ((1.1, 155.0, 14.35), (1.4, 155.2, 16.25)), ((1.1, 154.1, 14.6), (1.35, 154.15, 16.05)), ((1.05, 153.4, 14.35), (1.25, 153.55, 15.4)), ((1.1, 152.8, 14.45), (1.1, 152.9, 15.05)),
    ((1.9, 155.2, 13.8), (2.45, 155.4, 15.6)), ((2.0, 154.1, 14.15), (2.4, 153.95, 15.35)), ((1.9, 153.35, 13.9), (2.2, 153.5, 14.85)), ((2.45, 153.35, 13.2), (2.95, 153.9, 13.9)), ((2.7, 154.8, 13.45), (3.3, 154.9, 14.5)), ((3.4, 156.3, 13.3), (3.7, 156.4, 13.9)),
    ((3.5, 152.8, 12.9), (3.8, 153.0, 13.1)), ((4.6, 157.3, 12.6), (4.8, 157.4, 12.75)),
    ((0, 151.4, 14.16), (0, 151.9, 14.95)), ((0, 150.2, 14.24), (0, 151.0, 14.6)), ((0, 149.1, 13.5), (0, 150.1, 13.5)), ((1.7, 151.0, 13.8), (1.65, 151.5, 14.2)), ((1.7, 149.7, 13.6), (1.6, 150.6, 13.5)), ((3.0, 150.2, 12.5), (3.0, 150.7, 12.5)), ((0, 148.2, 11.4), (0, 148.8, 11.5)), ((4.6, 151.2, 11.0), (4.7, 151.4, 11.0)),
]
_REPTILE = [  # nose and jaws run together into a broad wedge with a flat top, the mouth reaches back below the eye and has no lips
    ((0, 168.5, 11.3), (0, 168.3, 10.9)), ((0, 165.5, 13.0), (0, 165.2, 12.4)), ((3.2, 166.0, 11.9), (3.2, 165.8, 11.4)), ((0, 162.3, 13.87), (0, 162.5, 13.35)), ((1.5, 162.4, 13.84), (1.9, 162.9, 13.85)),
    ((0, 161.0, 13.74), (0, 161.45, 14.4)), ((0, 159.6, 14.4), (0, 160.55, 15.9)), ((1.1, 159.4, 13.6), (1.75, 160.5, 15.4)), ((0, 158.6, 15.1), (0, 159.75, 17.6)), ((1.3, 158.6, 14.0), (1.85, 159.65, 16.9)), ((2.2, 158.6, 13.0), (2.75, 158.6, 15.0)),
    ((0, 157.75, 15.75), (0, 158.85, 19.3)), ((0, 157.0, 16.01), (0, 158.05, 20.45)), ((0, 156.25, 15.85), (0, 157.15, 21.05)), ((0, 155.6, 14.95), (0, 156.3, 21.1)),
    ((.80, 157.6, 15.3), (1.15, 158.6, 19.2)), ((1.05, 156.85, 15.45), (1.35, 157.6, 19.85)), ((1.66, 156.5, 14.54), (2.15, 157.1, 18.7)), ((1.5, 157.1, 14.2), (2.05, 158.2, 18.0)), ((1.95, 156.4, 13.5), (2.6, 156.9, 17.4)),
    ((0, 154.8, 14.7), (0, 155.6, 20.8)), ((0, 154.05, 14.84), (0, 155.1, 20.4)), ((0, 153.4, 14.5), (0, 154.8, 19.9)), ((0, 152.75, 14.76), (0, 154.4, 20.0)),
    ((1.0, 155.1, 14.35), (1.45, 155.7, 20.25)), ((1.1, 154.1, 14.6), (1.55, 155.0, 19.8)), ((1.05, 153.4, 14.35), (1.55, 154.7, 19.35)), ((1.1, 152.8, 14.45), (1.5, 154.3, 19.35)),
    ((1.75, 155.4, 13.85), (2.45, 155.7, 18.6)), ((2.0, 154.1, 14.15), (2.75, 154.85, 18.2)), ((1.9, 153.35, 13.9), (2.65, 154.55, 17.85)), ((1.9, 152.7, 13.95), (2.55, 154.15, 17.7)),
    ((2.6, 155.0, 13.5), (3.35, 155.5, 16.4)), ((2.45, 153.35, 13.2), (4.45, 154.6, 13.6)), ((2.6, 152.5, 13.35), (3.5, 153.7, 15.3)), ((3.3, 156.3, 13.35), (3.75, 156.7, 15.0)), ((3.4, 154.2, 13.25), (4.6, 155.1, 13.6)),
    ((3.5, 152.5, 12.85), (4.55, 153.3, 13.3)), ((4.6, 157.3, 12.6), (4.95, 157.3, 12.95)), ((0, 151.4, 14.16), (0, 153.3, 19.55)), ((0, 150.2, 14.24), (0, 152.3, 18.4)), ((0, 149.1, 13.5), (0, 151.4, 16.4)),
    ((1.6, 151.4, 13.87), (2.0, 153.1, 17.7)), ((1.7, 149.7, 13.6), (2.2, 151.7, 15.8)), ((0, 148.2, 11.4), (0, 149.9, 13.2)), ((3.0, 150.2, 12.5), (3.5, 151.6, 13.7)), ((4.6, 151.2, 11.0), (5.2, 152.0, 11.8)),
    ((5.8, 154.6, 10.3), (6.2, 154.9, 10.6)),
]
_GOBLIN = [  # a long hooked nose with a hump, a wide mouth, a chin that comes to meet the nose, hollow cheeks under big cheekbones
    ((0, 168.5, 11.3), (0, 168.3, 10.9)), ((0, 165.5, 13.0), (0, 165.2, 12.6)), ((3.2, 166.0, 11.9), (3.3, 165.8, 11.6)), ((0, 162.3, 13.87), (0, 162.2, 13.75)), ((1.5, 162.4, 13.84), (1.6, 162.3, 14.1)),
    ((0, 161.0, 13.74), (0, 160.9, 14.0)), ((0, 159.6, 14.4), (0, 159.7, 15.9)), ((.9, 159.4, 13.8), (.95, 159.5, 15.0)), ((0, 158.6, 15.1), (0, 158.6, 17.2)), ((1.3, 158.6, 14.0), (1.2, 158.4, 15.4)), ((2.2, 158.6, 13.0), (2.3, 158.5, 13.3)),
    ((0, 157.75, 15.75), (0, 157.3, 18.25)), ((0, 157.0, 16.01), (0, 155.95, 18.85)), ((0, 156.25, 15.85), (0, 155.0, 18.35)), ((0, 155.6, 14.95), (0, 155.15, 15.6)), ((.18, 155.9, 15.0), (.20, 155.35, 16.3)),
    ((.80, 157.6, 15.3), (.95, 157.0, 17.35)), ((1.05, 156.85, 15.45), (1.2, 156.15, 17.2)), ((1.66, 156.5, 14.54), (2.0, 156.2, 15.35)), ((1.5, 157.1, 14.2), (1.85, 157.1, 14.95)), ((1.40, 156.0, 14.5), (1.65, 155.55, 15.4)), ((1.95, 156.4, 13.5), (2.25, 156.2, 13.7)),
    ((.62, 156.2, 15.55), (.75, 155.3, 17.0)), ((.85, 155.95, 14.5), (.95, 155.45, 15.2)),
    ((0, 154.8, 14.7), (0, 154.5, 14.95)), ((0, 154.05, 14.84), (0, 153.85, 14.95)), ((0, 153.4, 14.5), (0, 153.4, 14.4)), ((0, 152.75, 14.76), (0, 152.95, 14.6)), ((1.1, 154.1, 14.6), (1.4, 153.85, 14.6)), ((1.1, 152.8, 14.45), (1.4, 152.9, 14.2)),
    ((2.0, 154.1, 14.15), (2.85, 154.0, 13.75)), ((1.9, 152.7, 13.95), (2.75, 153.0, 13.4)), ((2.45, 153.35, 13.2), (3.65, 153.75, 12.5)), ((2.6, 155.0, 13.5), (3.0, 155.1, 13.55)), ((3.3, 156.3, 13.35), (3.4, 156.4, 13.7)),
    ((4.6, 157.3, 12.6), (5.0, 157.6, 13.05)), ((5.6, 157.6, 11.4), (6.1, 157.8, 11.7)), ((4.3, 154.4, 12.2), (4.6, 154.7, 11.5)), ((3.4, 151.9, 12.7), (3.5, 152.0, 12.2)),
    ((0, 151.4, 14.16), (0, 151.45, 14.6)), ((0, 150.2, 14.24), (0, 149.75, 16.1)), ((0, 149.1, 13.5), (0, 148.3, 15.2)), ((1.6, 151.4, 13.87), (1.5, 151.3, 13.9)), ((1.7, 149.7, 13.6), (1.35, 149.2, 14.3)), ((0, 148.2, 11.4), (0, 147.9, 12.0)), ((3.0, 150.2, 12.5), (2.7, 150.0, 12.2)), ((4.6, 151.2, 11.0), (4.4, 151.3, 10.5)),
]
_TROLL = [  # a huge drooping nose, a long upper lip, a lower jaw like a shovel
    ((0, 168.5, 11.3), (0, 168.2, 10.8)), ((0, 165.5, 13.0), (0, 165.0, 12.7)), ((3.2, 166.0, 11.9), (3.5, 165.5, 11.8)), ((0, 162.3, 13.87), (0, 161.9, 14.3)), ((1.5, 162.4, 13.84), (1.7, 161.95, 14.75)), ((3.3, 162.7, 13.3), (3.6, 162.2, 14.2)), ((5.0, 162.0, 11.9), (5.4, 161.6, 12.7)),
    ((0, 161.0, 13.74), (0, 160.7, 14.1)), ((0, 159.6, 14.4), (0, 159.4, 15.7)), ((1.1, 159.4, 13.6), (1.5, 159.2, 14.9)), ((0, 158.6, 15.1), (0, 158.0, 17.0)), ((1.3, 158.6, 14.0), (1.95, 158.0, 15.7)), ((2.2, 158.6, 13.0), (2.8, 158.2, 13.7)),
    ((0, 157.75, 15.75), (0, 156.7, 18.0)), ((0, 157.0, 16.01), (0, 155.3, 18.4)), ((0, 156.25, 15.85), (0, 154.3, 17.8)), ((0, 155.6, 14.95), (0, 154.7, 15.6)), ((.18, 155.9, 15.0), (.25, 154.8, 16.1)),
    ((.80, 157.6, 15.3), (1.35, 156.6, 17.3)), ((1.05, 156.85, 15.45), (1.7, 155.6, 17.0)), ((1.66, 156.5, 14.54), (2.75, 155.6, 15.6)), ((1.5, 157.1, 14.2), (2.5, 156.8, 15.0)), ((1.40, 156.0, 14.5), (2.3, 154.85, 15.5)), ((1.95, 156.4, 13.5), (3.0, 155.8, 13.8)),
    ((.62, 156.2, 15.55), (1.05, 154.7, 16.9)), ((.85, 155.95, 14.5), (1.35, 154.8, 15.2)),
    ((0, 154.8, 14.7), (0, 153.7, 15.1)), ((0, 154.05, 14.84), (0, 152.9, 15.2)), ((0, 153.4, 14.5), (0, 152.3, 14.9)), ((0, 152.75, 14.76), (0, 151.75, 15.6)), ((1.1, 154.1, 14.6), (1.5, 152.85, 15.0)), ((1.1, 152.8, 14.45), (1.5, 151.7, 15.3)),
    ((2.0, 154.1, 14.15), (2.8, 152.75, 14.4)), ((1.9, 152.7, 13.95), (2.7, 151.6, 14.6)), ((2.45, 153.35, 13.2), (3.5, 152.0, 13.3)), ((2.6, 155.0, 13.5), (3.4, 153.9, 14.0)), ((3.3, 156.3, 13.35), (3.8, 155.8, 14.0)),
    ((4.6, 157.3, 12.6), (5.0, 157.0, 13.4)), ((5.6, 157.6, 11.4), (6.2, 157.5, 12.1)), ((4.3, 154.4, 12.2), (4.8, 153.6, 12.7)), ((3.4, 151.9, 12.7), (4.1, 150.7, 13.2)),
    ((0, 151.4, 14.16), (0, 150.2, 15.6)), ((0, 150.2, 14.24), (0, 148.8, 16.2)), ((0, 149.1, 13.5), (0, 147.4, 15.2)), ((1.6, 151.4, 13.87), (2.0, 150.1, 15.0)), ((1.7, 149.7, 13.6), (2.3, 148.1, 14.9)), ((0, 148.2, 11.4), (0, 146.9, 12.0)), ((3.0, 150.2, 12.5), (3.8, 148.9, 13.0)), ((4.6, 151.2, 11.0), (5.4, 150.3, 11.6)),
]
_DEMON = [  # a brow like a V that runs up into the horns, a broad flat nose with open nostrils, sharp cheekbones, a square chin
    ((0, 168.5, 11.3), (0, 168.5, 11.2)), ((0, 165.5, 13.0), (0, 165.4, 12.8)), ((1.8, 165.5, 12.7), (1.9, 165.8, 13.2)), ((3.2, 166.0, 11.9), (3.6, 166.6, 12.7)), ((5.0, 165.5, 9.8), (5.4, 166.1, 10.8)),
    ((0, 162.3, 13.87), (0, 161.6, 14.2)), ((1.5, 162.4, 13.84), (1.55, 161.8, 14.95)), ((3.3, 162.7, 13.3), (3.45, 162.75, 14.4)), ((5.0, 162.0, 11.9), (5.4, 162.6, 12.75)),
    ((0, 161.0, 13.74), (0, 160.6, 14.2)), ((0, 159.6, 14.4), (0, 159.4, 14.9)), ((1.1, 159.4, 13.6), (1.35, 159.2, 14.3)), ((0, 158.6, 15.1), (0, 158.4, 15.5)), ((1.3, 158.6, 14.0), (1.7, 158.3, 14.8)), ((2.2, 158.6, 13.0), (2.5, 158.4, 13.4)),
    ((0, 157.75, 15.75), (0, 157.7, 16.0)), ((0, 157.0, 16.01), (0, 157.15, 16.35)), ((0, 156.25, 15.85), (0, 156.5, 16.25)), ((0, 155.6, 14.95), (0, 155.9, 15.35)), ((.18, 155.9, 15.0), (.25, 156.1, 15.5)),
    ((.80, 157.6, 15.3), (1.05, 157.65, 15.6)), ((1.05, 156.85, 15.45), (1.35, 157.0, 15.75)), ((1.66, 156.5, 14.54), (2.25, 156.95, 14.95)), ((1.5, 157.1, 14.2), (2.1, 157.65, 14.5)), ((1.40, 156.0, 14.5), (1.9, 156.3, 14.95)), ((1.95, 156.4, 13.5), (2.55, 156.6, 13.7)),
    ((.62, 156.2, 15.55), (.90, 156.45, 15.9)), ((.85, 155.95, 14.5), (1.15, 156.2, 14.9)),
    ((0, 154.8, 14.7), (0, 154.7, 15.1)), ((0, 154.05, 14.84), (0, 153.95, 15.05)), ((0, 153.4, 14.5), (0, 153.35, 14.6)), ((0, 152.75, 14.76), (0, 152.85, 14.85)), ((1.1, 154.1, 14.6), (1.3, 154.0, 14.85)), ((1.1, 152.8, 14.45), (1.3, 152.8, 14.5)),
    ((2.0, 154.1, 14.15), (2.5, 153.75, 14.2)), ((1.9, 152.7, 13.95), (2.4, 152.6, 13.9)), ((2.45, 153.35, 13.2), (3.15, 152.95, 12.95)), ((2.6, 155.0, 13.5), (2.9, 155.0, 13.9)), ((3.3, 156.3, 13.35), (3.5, 156.4, 13.6)),
    ((4.6, 157.3, 12.6), (4.9, 157.8, 12.95)), ((5.6, 157.6, 11.4), (6.1, 158.1, 11.85)), ((4.3, 154.4, 12.2), (4.5, 154.6, 11.65)), ((3.4, 151.9, 12.7), (3.7, 151.7, 12.6)),
    ((0, 151.4, 14.16), (0, 151.3, 14.3)), ((0, 150.2, 14.24), (0, 149.7, 15.2)), ((0, 149.1, 13.5), (0, 148.3, 14.5)), ((1.6, 151.4, 13.87), (1.7, 151.2, 14.0)), ((1.7, 149.7, 13.6), (2.1, 149.0, 14.4)), ((0, 148.2, 11.4), (0, 147.8, 11.8)), ((3.0, 150.2, 12.5), (3.4, 149.7, 12.8)),
    ((4.6, 151.2, 11.0), (5.0, 150.8, 11.3)),
]
_STILL = [(3.1, 160.4, 12.9), (1.72, 160.25, 12.7), (4.7, 160.5, 12.1), (3.1, 159.0, 12.75), (3.1, 161.7, 13.35), (3.1, 160.4, 9.0), (5.6, 162.6, 11.2), (6.6, 160.5, 9.8), (6.3, 157.0, 10.6), (6.2, 153.5, 9.6), (5.6, 151.0, 7.0), (4.5, 148.6, 5.5), (2.4, 147.3, 8.0),
          (0, 146.6, 8.6), (7.3, 164.0, 4.0), (0, 175.0, 1.0), (5.5, 171.5, 0.0), (0, 153.0, 5.5), (0, 157.5, 6.5), (2.2, 153.0, 6.0), (0, 150.0, 7.0), (0, 161.0, 8.0), (0, 143.0, 6.0), (6.0, 143.0, 0.0), (7.5, 155.0, 0.0), (0, 160.0, -8.0)]


def _bend(pairs, smooth=0.0, eyes=True, whole=False):
    """(nv, 3) centimetres: the smoothest movement that takes the first place of every pair to the second one"""
    from scipy.interpolate import RBFInterpolator

    X, ears, _, head = S._points()
    A = np.array([p[0] for p in pairs], float)
    B = np.array([p[1] for p in pairs], float)
    side = np.abs(A[:, 0]) > 1e-6
    M = np.array([-1, 1, 1])
    A, B = np.vstack([A, A[side] * M]), np.vstack([B, B[side] * M])
    near = np.nonzero((X[:, 1] > 141) & (X[:, 1] < (230 if whole else 176)))[0]
    out = np.zeros_like(X)
    # the kernel r^2 log r bends like a thin sheet: soft everywhere, no overshoot to speak of
    out[near] = RBFInterpolator(A, B - A, kernel="thin_plate_spline", smoothing=smooth, degree=1)(X[near])
    # nothing moves outside the face: the skull, the neck, the ears and the eyes keep their places
    keep = S.step(3.0, 8.0, X[:, 2]) * S.step(145.0, 148.6, X[:, 1]) * (1 - S.step(171.0, 176.0, X[:, 1])) * ~ears
    if whole:  # the skull too, down to the nape
        keep = S.step(149.0, 157.0, X[:, 1] + .35 * np.maximum(X[:, 2], 0)) * ~ears
    if eyes:
        keep = keep * S._eyes(X, 1.6, 2.7)
    return out * keep[:, None]


@functools.lru_cache(maxsize=1)
def _nose_part():
    """The nose alone becomes a pad; the face round it stays"""
    ring = [(2.5, 158.0, 13.1), (2.6, 156.3, 13.4), (2.2, 154.9, 13.8), (1.1, 154.75, 14.5), (0, 154.6, 14.78), (0, 153.4, 14.5), (2.4, 153.4, 13.2), (1.2, 159.9, 13.2), (0, 160.3, 13.9), (0, 159.0, 14.8), (3.4, 157.5, 13.1), (0, 151, 14.2), (2.3, 151, 13.5), (0, 156.5, 11.5), (0, 153.5, 11.0), (1.8, 156.5, 11.0)]
    return _bend(list(_NOSE.values()) + [(q, q) for q in ring + _STILL])


@functools.lru_cache(maxsize=8)
def _jaws(kind):
    nose = [(a, tuple(np.add(a, _FORWARD if kind == "long" else _SHORT_FORWARD))) for a, _ in _NOSE.values()] if kind in ("long", "short") else []
    free = {"troll": lambda q: q[1] <= 149 and q[2] >= 7, "demon": lambda q: q == (5.6, 162.6, 11.2)}.get(kind, lambda q: False)  # places that do move on this one
    return _bend(nose + {"long": _LONG, "short": _SHORT, "reptile": _REPTILE, "goblin": _GOBLIN, "troll": _TROLL, "demon": _DEMON}[kind] + [(q, q) for q in _STILL if not free(q)])


def muzzle():
    """The face of a wolf or fox: both jaws grow forward, the nose sits at the front end of a straight bridge, the skull is low and flat"""
    from . import beasts

    return beasts.bend("wolf").copy()


def fox_face():
    """A slim pointed muzzle with a small nose"""
    from . import beasts

    return beasts.bend("fox").copy()


@functools.lru_cache(maxsize=1)
def _nostrils():
    """Vertices of the inside of the left nostril with its rim, and of all skin of the nose"""
    from .. import geom

    b, (X, _, _, head) = model.base(), S._points()
    N = model.vertex_normals(b.V, b)
    q = (X - [.80, 156.32, 14.78]) / [.52, .42, .66]
    inside = head & ((q ** 2).sum(1) < 1) & (N[:, 1] > -.75) | head & ((q ** 2).sum(1) < .45)
    A = geom.adjacency(b.nv, b.F).tocsr()
    rim = ((A @ inside.astype(float)) > 0) & head
    return inside | rim, head


def _iron(Y, free, hold, firm=.004):
    """The surface Y (cm) with its small shapes taken out where `free` is 1: a thin sheet that keeps its large form. `hold`: vertices that stay."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    from .. import geom

    b, (_, _, inside, head) = model.base(), S._points()
    A = geom.adjacency(b.nv, b.F).tocsr()
    core = (free > .02) & head & ~hold & ~inside
    ring = core.copy()
    for _ in range(2):
        ring = ring | ((A @ ring.astype(float)) > 0) & head
    k = np.nonzero(ring)[0]
    a = A[k][:, k].astype(float)
    a.data[:] = 1
    n = np.asarray(a.sum(1)).ravel()
    L = sp.diags(1 / np.maximum(n, 1)) @ a - sp.identity(len(k))
    w = firm + 30.0 * (1 - free[k]) ** 4 + 1e4 * ~core[k]
    out = Y.copy()
    out[k] = splu((L.T @ L + sp.diags(w)).tocsc()).solve(w[:, None] * Y[k])
    return out


@functools.lru_cache(maxsize=2)
def _snout(long=1.0, flat=1.0, up=0.0):
    """No bridge, no wings of the nose, no lip line: the human nose is ironed out, two small nostrils stay and look to the side and up.
    The eyes sit further out and back and their lids look to the side, under a ridge of bone."""
    from scipy.spatial.transform import Rotation

    X, ears, inside, head = S._points()
    b, M = model.base(), np.array([-1, 1, 1])
    turn, shift = Rotation.from_euler("y", 15 + 7 * up, degrees=True).as_matrix(), np.array([.42 - .30 * up, .30 + up, -.55 - .5 * up])

    def out_(p):  # longer and flatter jaws than those of a lizard, broader again at the tip
        x, y, z = p
        k = float(np.clip((z - 13.2) / 7.5, 0, 1))
        return (x * (1 + .16 * (long - 1) * (2 * k - .6 * np.sin(np.pi * k))), 154.95 + (y - 154.95) * (1 - (1 - flat) * min(1, 1.6 * k)) - .5 * (long - 1) * k, 13.2 + (z - 13.2) * long if z > 13.2 else z)

    table = [(a, out_(q)) for a, q in _REPTILE]
    lids = [tuple(q) for q in S.EYE + np.array([(np.cos(a) * 1.55, np.sin(a) * 1.45, 1.35 - .12 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]])]
    D = _bend(table + [(q, tuple((np.array(q) - S.EYE) @ turn.T + S.EYE + shift)) for q in lids + [(3.1, 160.4, 12.9)]] + [(q, q) for q in _STILL[5:]], eyes=False)
    balls = b.group("left_eye") | b.group("right_eye")
    for s in (1, -1):
        q = X * [s, 1, 1] - S.EYE
        w = (1 - S.step(1.55, 2.9, np.linalg.norm(q, axis=1)))[:, None]
        piece = np.where(balls[:, None], q, q @ turn.T) + S.EYE + shift
        D = np.where((X[:, 0] * s > 0)[:, None], (1 - w) * D + w * (piece * [s, 1, 1] - X), D)
    Y = X + D
    hole, _ = _nostrils()
    # the opening looked down; now it looks to the front and outside, and what was the side of the tip lies above it, so the skin around is not twisted
    R = Rotation.align_vectors([[.62, .30, .72], [-.10, .92, -.38]], [[0, -1, 0], [0, 0, 1]])[0].as_matrix()
    at, to = np.array([.80, 156.05, 14.78]), np.array(out_((1.22, 157.30, 20.02)))
    left = hole & (X[:, 0] > 0)
    Y[left] = ((X[left] - at) * [.95, .70, .66]) @ R.T + to
    Y[b.mirror[left]] = Y[left] * M
    free = S._ball(X, np.array([0, 156.6, 14.4]), np.array([3.2, 4.4, 3.4]), .55)
    free = np.maximum(free, .985 * S._ball(X, np.array([0, 153.6, 14.0]), np.array([4.0, 3.2, 3.2]), .5)) * S.step(.05, .40, seam(X))
    Y = _iron(Y, free, hole | (hole[b.mirror]))
    return Y - X + S._line([(1.75, 161.75, 13.7), (2.9, 162.55, 13.4), (4.3, 162.5, 12.5), (5.6, 161.6, 11.0)], .42, 3.4, .5)


def snout():
    """The face of a lizard or dragon: a wedge with a flat top, jaws forward, no wings of the nose and no lips"""
    return _snout().copy()


def croc_face():
    """What a crocodile has beyond the snout of a lizard: long flat jaws and eyes on top of the head"""
    low = [((0, 171.6, 2.0), (0, 166.5, 1.2)), ((0, 170.5, 7.0), (0, 165.3, 6.2)), ((0, 169.5, -4.0), (0, 165.4, -3.2)), ((4.6, 170.0, 2.0), (4.4, 165.7, 1.6)), ((4.6, 168.6, 7.0), (4.6, 164.9, 6.4)), ((0, 168.5, 11.3), (0, 164.5, 10.6)),
           ((0, 165.5, 13.0), (0, 162.9, 13.2)), ((3.2, 166.0, 11.9), (3.4, 165.0, 11.6)), ((7.3, 166.0, 3.0), (7.4, 163.9, 2.6)), ((0, 178.0, 0.0), (0, 169.6, .2)), ((5.5, 171.5, 0.0), (5.0, 166.4, 0.0)), ((0, 173.0, -4.5), (0, 167.0, -4.8)), ((0, 166.0, -8.3), (0, 162.4, -8.5)), ((5.0, 166.0, -5.0), (4.6, 163.0, -5.0)), ((0, 163.0, 13.6), (0, 161.2, 13.8))]
    still = [q for q in _STILL if q[1] < 163] + [(1.4, 161.4, 13.4), (3.1, 162.6, 13.0), (5.0, 162.2, 11.8), (3.1, 163.7, 12.7), (1.7, 163.2, 13.3), (4.8, 163.3, 11.7), (7.8, 161.0, 3.0), (0, 158.5, 14.5)]
    return _snout(1.62, .74, .70) - _snout() + _bend(low + [(q, q) for q in still + [(0, 160.0, -8.0), (6.9, 160.0, -2.0), (5.0, 158.0, -6.0), (0, 152.0, -6.0), (0, 146.0, 6.0), (6.0, 146.0, 0.0)]], 1.0, eyes=False, whole=True) + S._line([(1.9, 162.7, 13.1), (3.2, 163.5, 12.6), (4.8, 162.9, 11.8)], 1.55, 2.3, .5)


def goblin_face():
    """A long hooked nose, a wide mouth and a pointed chin that comes to meet it"""
    return _jaws("goblin").copy()


def troll_face():
    """A huge drooping nose, a long upper lip and a lower jaw like a shovel"""
    return _jaws("troll").copy()


def demon_face():
    """A brow of bone that runs up into the horns, a broad nose with open nostrils, sharp cheekbones and a square chin"""
    return _jaws("demon") + S._line([(1.3, 162.5, 13.9), (3.0, 163.8, 13.6), (4.3, 165.6, 12.0), (4.6, 167.8, 10.3)], .50, 2.0, .5) + S._line([(3.4, 157.6, 13.2), (4.9, 158.0, 12.5), (6.2, 158.8, 10.6), (7.0, 159.9, 8.0)], .50, 1.0, .5)


def demon_face_f():
    """The same bones in a woman's head: the ridge runs along the brow instead of hanging over the eyes, the nose stays fine, sharp cheekbones over a narrow chin"""
    def to(a, b):
        a, d = np.array(a, float), np.subtract(b, a)
        x, y, z = a
        if y >= 161.8:  # brow and forehead: the V and the way up to the horns, without the shelf
            d = d * [1, 1, .40] + [0, .22 if y < 163 else 0, 0]
        elif y >= 155.3 and x <= 2.3:  # nose: open nostrils, hardly broader
            d = d * [.30, .8, .45]
        elif y >= 152:  # mouth: the corners do not hang, the lips stay full
            d = d * [.35, .3, .6]
        else:  # jaw and chin run in
            d = np.array([-.30 if x > 3.5 else -.18 if x else 0, d[1] * .45, d[2] * .40])
        return tuple(a), tuple(a + d)

    free = [(q, q) for q in _STILL if q != (5.6, 162.6, 11.2)]
    return _bend([to(a, b) for a, b in _DEMON] + free) + S._line([(1.3, 162.7, 13.9), (3.0, 164.0, 13.6), (4.3, 165.8, 12.0), (4.6, 167.8, 10.3)], .50, 1.5, .5) + S._line([(3.4, 157.6, 13.2), (4.9, 158.0, 12.5), (6.2, 158.8, 10.6), (7.0, 159.9, 8.0)], .50, 1.2, .5)


def low_skull():
    """The skull of an ape or a lizard: the forehead runs back at once, the crown is low"""
    X, ears, inside, _ = S._points()
    t = np.maximum(X[:, 1] - 161.6, 0)
    t = t * t / (t + 1.2)
    d = np.zeros_like(X)
    d[:, 1] = -.36 * t
    d[:, 2] = -.24 * t * S.step(-10, 7, X[:, 2])
    return d


def cat_face():
    """The short face of a cat: a straight broad bridge, full whisker pads, a mouth close under the nose"""
    from . import beasts

    return beasts.bend("cat").copy()


def bull_face():
    """A long deep face with a square muzzle, nostrils at its corners"""
    from . import beasts

    return beasts.bend("bull").copy()


def beast_nose():
    """The nose pad of dogs, foxes and cats: nostrils that look forward, a flat front, no round tip"""
    return _nose_part().copy()


def calm(ch, amounts):
    """What makes this person's nose and lips their own, taken back where a beast's nose and jaws grow: (nv, 3) metres or None"""
    nose = max(float(amounts.get(n, 0) or 0) for n in ("beast_nose", "snout"))
    jaws = max(float(amounts.get(n, 0) or 0) for n in S.JAWS)
    if max(nose, jaws) <= 0:
        return None
    b = model.base()
    X = S._points()[0]
    H = (ch.head_coefficients()[0] @ b.id_head).reshape(-1, 3)
    w = np.maximum(min(nose, 1) * S._ball(X, np.array([0, 157.2, 14.8]), np.array([3.0, 3.2, 3.6]), .55), .85 * min(jaws, 1) * S._ball(X, np.array([0, 153.6, 13.8]), np.array([4.4, 3.6, 5.0]), .45)) * ~S._points()[1]
    m = w > min(.3, .5 * w.max())  # a weak muzzle reaches less than .3 everywhere
    return -(w[:, None] * (H - H[m].mean(0))).astype(np.float32)


def _not_ears():
    return ~S._points()[1]


def forms():
    return {"glower": glower, "broad_nose": broad_nose, "jowls": jowls, "muzzle": muzzle, "cat_face": cat_face, "bull_face": bull_face, "snout": snout, "beast_nose": beast_nose, "goblin_face": goblin_face, "troll_face": troll_face, "demon_face": demon_face, "low_skull": low_skull}


# ---------------------------------------------------------------- tusks between the lips
TUSK_X = 1.52  # centimetres from the middle: the place of the lower canine


@functools.lru_cache(maxsize=1)
def tusk_lips():
    """(nv, 3) metres at full size: the upper lip is lifted, the lower one pressed down and out where the tusks pass"""
    b = model.base()
    X = b.V.astype(np.float64) * 100
    up, low = b.group("upper_lip"), b.group("lower_lip")
    d = np.zeros_like(X)
    for s in (1, -1):
        w = np.exp(-((X[:, 0] * s - TUSK_X) / .62) ** 2 * 1.1) * (X[:, 2] > 11.5)
        line = np.interp(X[:, 0] * s, [0, 1.25, 2.4], [153.42, 153.4, 153.15])
        above, below = X[:, 1] - line, line - X[:, 1]
        u = np.where(up, 1.0, np.where((above > 0) & ~low, 1 - S.step(.2, 1.9, above), 0))
        l_ = np.where(low, 1.0, np.where((below > 0) & ~up, 1 - S.step(.2, 1.7, below), 0))
        skin = np.zeros(b.nv, bool)
        skin[np.unique(b.F[b.faces_of("head")])] = True
        u, l_ = u * skin, l_ * skin
        d += (w * u)[:, None] * [0, .47, .10] + (w * l_)[:, None] * [0, -.22, .20]
    A = S._smoother()
    inner = ~(up | low)
    for _ in range(2):
        d = np.where(inner[:, None], A @ d, d)
    M = np.array([-1, 1, 1])
    d = .5 * (d + d[b.mirror] * M)
    return (d * .01).astype(np.float32)


def tusk_path(ch, side, a, n, rng, scale=1.0, snapped=False):
    """(n, 3) metres and the radius along it, and the vertex of the lower lip it rides on"""
    b, V = model.base(), ch.shape.V.astype(float)
    X = b.V * 100
    pick = lambda g, y: (lambda i: i[np.argmin(np.linalg.norm(X[i] - [side * TUSK_X, y, 14.3], axis=1))])(np.nonzero(b.group(g))[0])
    i, j = pick("lower_lip", 153.25), pick("upper_lip", 153.95)
    lo, hi = V[i], V[j]
    k = .01 * scale
    front = hi[2] - lo[2]
    big = (.62 + .58 * a) * (1 + .10 * rng.normal())
    lean = .28 + .10 * rng.normal()
    stout = float(ch.values.get("fantasy.tusk_thickness", 0) or 0)  # short and thick, like those of a boar
    big, lean = big * (1 - .30 * stout), lean * (1 - .5 * stout)
    f = max(front / k, 0)
    pts = np.array([[side * -.10, -1.30, -1.10], [0, -.50, -1.02], [side * .05, .16, -.52], [side * (.10 + lean * .5), .22 + .95 * big, .34 + f], [side * (.10 + lean * 1.45), .22 + 2.0 * big, .50 + f]])
    P = np.array(smooth_curve(pts * k + lo, 12))
    t = np.linspace(0, 1, len(P))
    q = np.linspace(0, 1, n) ** .92
    P = np.stack([np.interp(q, t, P[:, c]) for c in range(3)], 1)
    broken = rng.random() < .30
    end = .80 if broken else 1.0
    r = (.335 + .11 * a) * k * np.where(q < .35, 1, ((1 - (q - .35) / .65 * end)) ** .72)
    r = np.maximum(r * (1 + .50 * stout), .035 * k)
    r[-1] *= .55 if broken else .30
    if snapped:  # a stump with a slanting end where the rest has broken off
        s, cut = np.linspace(0, 1, n - 2), .60
        Q = np.stack([np.interp(s * cut, np.linspace(0, 1, n), P[:, c]) for c in range(3)], 1)
        R = np.interp(s * cut, np.linspace(0, 1, n), r)
        d = Q[-1] - Q[-2]
        d /= np.linalg.norm(d)
        w = np.array([side * .75, .25, .6]) - d * float(np.dot([side * .75, .25, .6], d))
        w /= np.linalg.norm(w)
        P = np.r_[Q, [Q[-1] + d * .05 * k + w * .55 * R[-1]], [Q[-1] + d * .02 * k + w * .75 * R[-1]]]
        r = np.r_[R, R[-1] * .50, R[-1] * .10]
    return P, r, i
