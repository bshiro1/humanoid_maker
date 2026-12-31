"""Things that grow out of a body or are built onto it: horns, beast ears, tails, crests, antennas, halos, the housing of a machine eye.

Everything shares one set of pictures (paint.py) and one or two materials. Horns, ears and antennas are fixed to the skull, crests follow the skin,
tails hang from the hips and carry a chain of joints for engines. The skin swells and darkens around every root (swelling, roots).
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from .. import geom, model
from ..scene import Material, Mesh
from .sculpt import EYE, step

SIDES = {1: 28, 2: 12, 3: 8, 4: 5}  # points around a horn
ALONG = {1: 90, 2: 26, 3: 12, 4: 7}
CELLS = {n: i for i, n in enumerate(("horn", "skin", "ear_out", "ear_in", "fin", "metal", "crystal", "spike"))}  # places in the shared picture, 4 x 2

# base on the skull (template cm, left side), direction at the root, length and radius in cm, bends: (axis, degrees over the whole length, power), taper
HORNS = {
    "short": dict(at=(3.6, 170.0, 9.2), dir=(.35, .75, .55), L=5.5, r=1.25, bend=[((1, 0, 0), -45, 1.0)], taper=.9, rings=5),
    "swept": dict(at=(4.4, 170.2, 8.2), dir=(.38, .62, .55), L=26, r=1.75, bend=[((1, 0, 0), -118, .8), ((0, 0, 1), 26, 2.0)], taper=.78, rings=22),
    "brow": dict(at=(3.5, 167.7, 11.0), dir=(.30, .62, .72), L=23, r=1.28, bend=[((1, 0, 0), -122, .85), ((0, 0, 1), 14, 1.6)], taper=.74, rings=20),  # out of the bare forehead, back over the hair
    "temple": dict(at=(6.3, 166.6, 8.2), dir=(.86, .36, .36), L=21, r=1.32, bend=[((0, 0, 1), 72, .9), ((1, 0, 0), -52, 1.3)], taper=.74, rings=17),
    "dragon": dict(at=(4.4, 168.4, 8.9), dir=(.34, .74, .40), L=23, r=1.45, bend=[((1, 0, 0), -112, .38), ((0, 1, 0), 34, .5), ((1, 0, 0), 46, 2.4)], taper=.80, rings=16, more=[((7.0, 163.9, 6.0), (.93, .22, .12), .48)]),
    "goat": dict(at=(2.9, 171.0, 8.8), dir=(.22, .95, .30), L=25, r=1.45, bend=[((1, 0, 0), -92, 1.3), ((0, 0, 1), -24, 1.0)], taper=.7, rings=30),
    "bull": dict(at=(6.0, 169.2, 5.5), dir=(1.0, .10, .10), L=27, r=2.15, bend=[((0, 0, 1), 88, 1.1), ((1, 0, 0), 26, 1.6)], taper=.72, rings=9),
    "ram": dict(at=(5.4, 169.8, 6.0), dir=(.62, .72, -.25), L=50, r=2.5, bend=[((1, 0, -.22), -400, .92)], out=.34, taper=.62, rings=44, flat=.80),
    "curl": dict(at=(3.8, 170.8, 7.2), dir=(.30, .95, -.05), L=30, r=1.55, bend=[((1, 0, 0), -35, 1.0)], twist=(2.1, 1.7), taper=.75, rings=16),
    "down": dict(at=(6.6, 166.5, 6.6), dir=(.95, .25, .05), L=24, r=1.6, bend=[((0, 0, 1), -118, .75), ((1, 0, 0), -40, 1.5)], taper=.75, rings=18),
    "crown": dict(at=(1.7, 170.2, 9.9), dir=(.12, .92, .42), L=9, r=.85, bend=[((1, 0, 0), -38, 1.0)], taper=.85, rings=7, more=[((4.3, 169.8, 8.0), (.45, .85, .25), .9), ((6.2, 169.2, 5.0), (.75, .70, -.10), .78), ((6.6, 168.6, 1.6), (.85, .55, -.35), .62)]),
    "single": dict(at=(0, 168.2, 11.0), dir=(0, .62, .80), L=21, r=1.35, bend=[((1, 0, 0), -10, 1.0)], taper=.95, rings=0, spiral=5.5),
    "nose": dict(at=(0, 158.5, 15.1), dir=(0, .70, .72), L=14, r=2.9, bend=[((1, 0, 0), -46, 1.0)], taper=.86, rings=0, lift=.10, tone=(.74, .70, .67), more=[((0, 160.9, 13.8), (0, .84, .54), .40)]),  # of a rhino
    "branches": dict(at=(4.4, 170.6, 6.8), dir=(.45, .90, -.05), L=26, r=1.35, bend=[((1, 0, 0), -20, 1.0), ((0, 0, 1), 34, 1.4)], taper=.55, rings=0, bark=True, wild=.16,
                     twigs=[(.28, (.75, .35, .55), .50), (.45, (-.5, .85, .1), .42), (.60, (.8, .45, -.45), .42), (.75, (-.1, .75, .65), .28)]),
}
EARS = {  # at, up, L, half width, cup (degrees), tip sharpness, facing (turn about up, degrees)
    "cat": dict(at=(5.7, 170.9, 3.0), up=(.54, 1, .02), L=7.6, w=3.7, cup=70, tip=1.25, face=24, straight=1.25),
    "wolf": dict(at=(5.9, 170.2, 2.4), up=(.58, 1, -.06), L=8.6, w=3.9, cup=74, tip=1.05, face=36, straight=1.35),
    "fox": dict(at=(5.7, 170.4, 2.8), up=(.56, 1, -.02), L=10.4, w=4.1, cup=72, tip=1.2, face=34, straight=1.3),
    "rabbit": dict(at=(3.6, 173.6, 1.2), up=(.20, 1, -.10), L=22.0, w=2.7, cup=100, tip=.62, face=34),
    "bat": dict(at=(6.2, 170.6, 2.6), up=(.75, 1, .0), L=12.0, w=4.4, cup=58, tip=1.1, face=16),
    "bear": dict(at=(6.5, 168.6, 1.6), up=(.72, 1, -.04), L=5.2, w=3.0, cup=82, tip=.84, face=20, straight=2.5),
    "mouse": dict(at=(6.0, 169.4, .8), up=(.70, 1, -.08), L=7.8, w=4.3, cup=62, tip=.84, face=26, straight=2.6, leaf=.25),
    "horse": dict(at=(3.9, 171.2, .2), up=(.22, 1, .02), L=9.6, w=2.25, cup=104, tip=1.0, face=30, straight=2.0, leaf=.35),
    "deer": dict(at=(6.0, 168.6, .6), up=(1.0, .62, -.16), L=12.0, w=3.1, cup=88, tip=1.05, face=14, straight=1.9, leaf=.50),
    "goat": dict(at=(6.6, 167.0, .8), up=(1.0, .02, -.06), L=10.5, w=2.5, cup=92, tip=.95, face=10, straight=2.0, leaf=.45, fold=34),
    "pig": dict(at=(5.4, 169.4, 3.4), up=(.62, 1, .30), L=9.6, w=4.2, cup=46, tip=1.1, face=26, straight=1.3, fold=112),
    "rhino": dict(at=(5.0, 170.0, -1.4), up=(.40, 1, -.08), L=7.2, w=2.2, cup=112, tip=.62, face=26, straight=2.3, leaf=.35),
}
TAILS = {  # length, radius at the root, taper power, path: pitch in degrees from straight back (minus = down) at places along it
    "cat": dict(L=88, r=1.75, end=.62, path=[(0, -35), (.25, -66), (.55, -58), (.80, 5), (1, 62)], fur=1.1),
    "wolf": dict(L=62, r=1.9, end=.4, path=[(0, -38), (.3, -64), (.7, -70), (1, -52)], fur=5.2),
    "fox": dict(L=84, r=2.0, end=.35, path=[(0, -30), (.3, -58), (.7, -44), (1, -8)], fur=7.6),
    "lizard": dict(L=118, r=6.4, end=.05, path=[(0, -40), (.2, -62), (.5, -48), (.8, -14), (1, 6)], fur=0, ridge=.8),
    "dragon": dict(L=140, r=7.6, end=.10, path=[(0, -36), (.2, -58), (.5, -42), (.8, -6), (1, 22)], fur=0, ridge=1.7),
    "devil": dict(L=104, r=1.55, end=.42, path=[(0, -30), (.25, -66), (.5, -50), (.75, 14), (1, 74)], fur=0, spade=True),
}


# ---------------------------------------------------------------- where things grow
@functools.lru_cache(maxsize=1)
def _skin():
    b = model.base()
    f = b.F[b.faces_of("head", "body")]
    return geom.Surface(b.V, f), f


def ground(points):
    """Closest skin points on the template: sparse (points x base vertices)"""
    b = model.base()
    S, _ = _skin()
    tri, bary, _, _ = S.closest(np.atleast_2d(np.asarray(points, float)) * .01)
    return geom.transfer_matrix(tri, bary, S.T, b.nv).tocsr()


def horn_plan(v):
    """The chosen horns as a list of single horns: at, dir, L, r ... (left side or middle), after length, thickness, spread and curl"""
    s = v["horns.style"]
    if s == "none":
        return []
    d = HORNS[s]
    x = lambda n: float(v["horns." + n])
    L, r, out = d["L"] * 2.0 ** (x("length") * 1.15), d["r"] * 1.55 ** x("thickness"), []
    for at, dr, k in [(d["at"], d["dir"], 1.0)] + list(d.get("more", ())):
        at, dr = np.array(at, float), np.array(dr, float)
        if at[0]:
            at[0] = max(at[0] * (1 + .30 * x("spread")), r * k * 1.02)
            dr[0] += .55 * x("spread")
        dr /= np.linalg.norm(dr)
        out.append(d | dict(at=at, dir=dr, L=L * k, r=r * k, curl=1 + .8 * x("curl")))
    return out


def roots(ch):
    """Places where the skin meets something hard: used for swelling and for darker skin"""
    v, out = ch.values, []
    for h in horn_plan(v):
        out.append(dict(at=h["at"], dir=h["dir"], radius=h["r"] * 1.12, both=bool(h["at"][0]), part="head", lift=h.get("lift", .40) * h["r"], **({"tone": h["tone"]} if "tone" in h else {})))
    if v["tail.style"] in ("devil",):
        out.append(dict(at=(0, 97.5, -9.5), radius=2.0, both=False, part="body", lift=.35, tone=(.8, .72, .7)))
    if v["cyber.eye"] != "none" and v["face_plate.style"] in ("none", "jaw", "temple", "brow"):
        s = 1 if v["cyber.eye"] == "left" else -1
        out.append(dict(at=np.array([3.1 * s, 160.4, 12.4]), radius=2.35, both=False, part="head", lift=0, tone=(.62, .38, .36), early=True))
    return out


def swelling(ch):
    """(nv, 3) metres: skin that rises around horns; the scalp under a horn stays round"""
    R = [r for r in roots(ch) if r["lift"] > 0]
    if not R:
        return None
    b = model.base()
    X, N = b.V.astype(np.float64) * 100, model.vertex_normals(b.V, b)
    h = np.zeros(b.nv)
    for r in R:
        for s in (1, -1) if r["both"] else (1,):
            d = X - np.asarray(r["at"], float) * [s, 1, 1]
            far = np.linalg.norm(d, axis=1) / r["radius"]
            q = far
            if "dir" in r:  # a collar follows the horn: where it leaves the skull at a slant the rim is an oval
                a = np.asarray(r["dir"], float) * [s, 1, 1]
                q = np.where(far < 3.2, np.linalg.norm(d - (d @ a)[:, None] * a, axis=1) / r["radius"], far)
            h = np.maximum(h, r["lift"] * np.exp(-np.maximum(q - 1.0, 0) ** 2 * 2.4) * step(3.2, 2.2, far))
    return (N * (h * .01)[:, None]).astype(np.float32)


# ---------------------------------------------------------------- building blocks: every piece is (V in metres, F, uv, cell name)
def _frames(P):
    """Tangents and two steady side vectors along a line"""
    T = geom.normalize(np.gradient(P, axis=0))
    a = np.array([0, 0, 1.0]) if abs(T[0, 2]) < .8 else np.array([1.0, 0, 0])
    A = np.empty_like(T)
    A[0] = geom.normalize(np.cross(np.cross(T[0], a), T[0]))
    for i in range(1, len(T)):
        q = A[i - 1] - T[i] * (A[i - 1] @ T[i])
        A[i] = q / np.linalg.norm(q)
    return T, A, np.cross(T, A)


def tube(P, R, sides, cell, wide=1.0, flat=1.0, bumps=None, v0=0.0, v1=1.0, close=True):
    """A round body along the line P (n, 3) with radii R. bumps(u, v) -> factor on the radius."""
    n = len(P)
    T, A, B = _frames(P)
    u = np.linspace(0, 1, sides + 1)
    a = u * 2 * np.pi
    s = np.linspace(0, 1, n)
    k = np.ones((n, sides + 1)) if bumps is None else bumps(u[None], s[:, None])
    V = P[:, None] + (R[:, None] * k)[..., None] * (np.cos(a)[None, :, None] * A[:, None] * wide + np.sin(a)[None, :, None] * B[:, None] * flat)
    V = V[:, :-1].reshape(-1, 3)
    uv = np.stack(np.broadcast_arrays(u[None], (v0 + (v1 - v0) * s)[:, None]), -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    i, j = i.ravel(), j.ravel()
    j2 = (j + 1) % sides
    F = np.stack([i * sides + j, i * sides + j2, (i + 1) * sides + j2, (i + 1) * sides + j], 1)
    w = sides + 1
    G = np.stack([i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j], 1)
    if close:  # a point at the end
        V = np.concatenate([V, [P[-1] + T[-1] * R[-1] * .9]])
        uv = np.concatenate([uv, [[.5, v1]]])
        j = np.arange(sides)
        e, g = (n - 1) * sides, (n - 1) * w
        F = np.concatenate([F, np.stack([e + j, e + (j + 1) % sides, np.full(sides, len(V) - 1), np.full(sides, len(V) - 1)], 1)])
        G = np.concatenate([G, np.stack([g + j, g + j + 1, np.full(sides, len(uv) - 1), np.full(sides, len(uv) - 1)], 1)])
    return V, F, uv, G, cell


def _rot(axis, deg):
    a = np.asarray(axis, float)
    return model.axis_angle(np.array([a / np.linalg.norm(a) * np.radians(deg)]))[0]


def horn_path(h, n, side, rng):
    """The middle line of a horn in centimetres from its root"""
    s = np.linspace(0, 1, n)
    m = 240
    q = np.linspace(0, 1, m)
    D = np.empty((m, 3))
    for i, t in enumerate(q):
        d = h["dir"]
        for axis, deg, p in h["bend"]:
            d = _rot(axis, deg * h["curl"] * t ** p) @ d
        D[i] = d
    D[:, 0] += h.get("out", 0) * (.35 + q)
    P = np.cumsum(D / np.linalg.norm(D, axis=1)[:, None], 0) * h["L"] / m
    if "twist" in h:
        turns, wide = h["twist"]
        T, A, B = _frames(P)
        a = q[:, None] * turns * 2 * np.pi * h["curl"]
        w = wide * h["r"] / 1.55 * np.sin(np.pi * np.clip(q * 1.15, 0, 1)) ** .8
        P = P + (A * np.cos(a) + B * np.sin(a)) * w[:, None]
    if h.get("wild"):
        z = rng.normal(size=(7, 3)) * h["L"] * h["wild"] * .3
        z[0] = 0
        from scipy.interpolate import PchipInterpolator

        P = P + PchipInterpolator(np.linspace(0, 1, 7), z)(q)
    P = np.stack([np.interp(s ** .92, q, P[:, i]) for i in range(3)], 1)
    P[:, 0] *= side
    return P


def horns(ch, tier):
    out, v = [], ch.values
    n, sides = ALONG[tier], SIDES[tier]
    zoom = _scale(ch)
    for h in horn_plan(v):
        for side in (1, -1) if h["at"][0] else (1,):
            rng = ch.rng("horn", h["at"][0] * side)
            m = max(int(n * min(h["L"] / 24, 1.5) ** .6), 4)
            G = ground(h["at"] * [side, 1, 1])
            base = np.asarray(G @ ch.shape.V.astype(float))[0]
            P = horn_path(h, m, side, rng) * .01 * zoom
            d0 = geom.normalize(P[1] - P[0])
            s = np.linspace(0, 1, m) ** .92
            R = h["r"] * .01 * zoom * (np.maximum(1 - s, 0) ** h["taper"] * .97 + .03) * (1 + .16 * np.exp(-s * h["L"] / 1.1))
            P = np.concatenate([[P[0] - d0 * 2.1 * h["r"] * .01], P]) + base  # the root starts deep under the skin
            R = np.concatenate([[R[0] * 1.02], R])
            rings, sp_ = h["rings"] * (h["L"] / HORNS[v["horns.style"]]["L"]) ** .5, h.get("spiral", 0)

            def bumps(u, t, rings=rings, sp_=sp_, bark=h.get("bark"), z=rng.random()):
                k = 1.0 + 0 * u * t
                if tier <= 2 and rings:
                    w = t * rings + .10 * np.sin(2 * np.pi * u + z * 6)
                    k = k + (.055 * (1 - t) ** .7) * (1 - np.abs(2 * (w % 1.0) - 1)) ** .7 if tier == 1 else k
                    k = k + .035 * np.cos(4 * np.pi * u + z)
                if sp_:
                    k = k + .13 * np.cos(2 * np.pi * (2 * u + sp_ * t))
                if bark:
                    k = k + .10 * np.sin(2 * np.pi * (3 * u + 1.3 * t + z)) + .07 * np.sin(2 * np.pi * (5 * u - 7 * t))
                return k

            cell, snapped = "horn", v.get("horns.broken", "none")
            whole = snapped == "none"
            cut = 1.0
            if not whole and (snapped == "both" or not h["at"][0] or snapped == ("left" if side > 0 else "right")) and h["L"] > 3:
                cut = float(rng.uniform(.34, .48))
                at = np.linspace(0, cut, len(P))
                line = np.linspace(0, 1, len(P))
                Pc, Rc = np.stack([np.interp(at, line, P[:, i]) for i in range(3)], 1), np.interp(at, line, R)
                out.append((*_stump(Pc, Rc, sides, lambda u, t: bumps(u, t * cut), tier, side, rng, h.get("flat", 1.0), .90 * cut), "head", None))
            else:
                out.append((*tube(P, R, sides, cell, 1.0, h.get("flat", 1.0), bumps, v1=1.0 if whole else .90), "head", None))
            for t, d, k in h.get("twigs", ()):
                if t > cut * .85:
                    continue
                i = int(t * (len(P) - 2)) + 1
                d = geom.normalize(np.array(d) * [side, 1, 1] + rng.normal(size=3) * .15)
                q = np.linspace(0, 1, max(m // 2, 4))[:, None]
                bend = geom.normalize(np.array([0, 1.0, 0]) + rng.normal(size=3) * .5)
                Q = P[i] + (d * q + bend * q ** 2 * .45) * h["L"] * k * .01 * zoom
                r = R[i] * .72 * (1 - q[:, 0]) ** .6 + .0006
                out.append((*tube(Q, r, max(sides * 2 // 3, 4), cell, bumps=lambda u, t: 1 + .1 * np.sin(2 * np.pi * (3 * u + 2 * t)), v1=1.0 if whole else .90), "head", None))
    return out


def _scale(ch):
    """Size of this head compared with the template"""
    b = model.base()
    e = ch.shape.eye
    big = np.linalg.norm(np.ptp(ch.shape.V[b.group("head")], axis=0)) / np.linalg.norm(np.ptp(b.V[b.group("head")], axis=0))
    return float(np.clip(big, .75, 1.4)) if e else 1.0


def ears(ch, tier):
    v = ch.values
    s = v["animal_ears.style"]
    if s == "none":
        return []
    k = 1.6 ** float(v["animal_ears.size"]) * _scale(ch)
    out = []
    if s == "fin":
        from . import water

        for side in (1, -1):
            out += water.fin_ear(ch, tier, side, k)
        return out
    e = EARS[s]
    nu, nv_ = {1: (28, 34), 2: (12, 14), 3: (7, 7), 4: (4, 4)}[tier]
    for side in (1, -1):
        base = np.asarray(ground(np.array(e["at"]) * [side, 1, 1]) @ ch.shape.V.astype(float))[0]
        up = geom.normalize(np.array(e["up"], float) + [0, 0, .25 * v["animal_ears.tilt"]])
        front = geom.normalize(np.array([np.sin(np.radians(e["face"])), 0, np.cos(np.radians(e["face"]))]))
        front = geom.normalize(front - up * (front @ up))
        right = np.cross(up, front)
        q = np.linspace(0, 1, nv_ + 1)
        u = np.linspace(-1, 1, nu + 1)
        # outline: wide foot, slightly full sides, pointed tip
        small = float(np.clip(-v["animal_ears.size"], 0, 1)) if s == "cat" else 0.0  # the small ears of lions and panthers are round
        w = e["w"] * (1 + .45 * small) * ((1 - q ** (e.get("straight", 1.55) + 1.5 * small)) ** (.60 * e["tip"] * (1 - .28 * small))) * (1 - .20 * np.exp(-(q / .10) ** 2)) * (1 - e.get("leaf", 0) * (1 - q) ** 2.2) + .06
        L, th = e["L"], np.radians(e["cup"]) * (1 - .45 * q)
        U, Q = np.meshgrid(u, q)
        W, TH = w[:, None], th[:, None]
        rad = W / np.sin(np.minimum(TH, 1.45))
        X = rad * np.sin(U * TH)
        Z = rad * (np.cos(TH * .8) - np.cos(U * TH)) + .7 * Q ** 2 - .4
        Y = L * Q - .75 * (1 - Q) - .10 * L * Q * (U * .5) * e["tip"] * .4
        if "fold" in e:  # the upper half hangs forward (pigs) or down (goats)
            a = np.radians(e["fold"]) * step(.30, .95, q)
            c = np.concatenate([[0], np.cumsum(.5 * (np.cos(a[1:]) + np.cos(a[:-1])))]) * L / nv_, np.concatenate([[0], np.cumsum(.5 * (np.sin(a[1:]) + np.sin(a[:-1])))]) * L / nv_
            Y, Z = c[0][:, None] - .75 * (1 - Q) - Z * np.sin(a)[:, None], c[1][:, None] + Z * np.cos(a)[:, None]
        thick = .30 * (1 - .75 * Q) * (1 - .85 * np.abs(U) ** 4) + .04
        for sign, cell in ((-1, "ear_out"), (1, "ear_in")):
            C = np.stack([X * (1 + .0), Y, Z + sign * thick * .5], -1) * .01 * k
            V = base + C[..., :1] * right + C[..., 1:2] * up + C[..., 2:] * front
            V = V.reshape(-1, 3)
            if side < 0:  # mirrored, not turned
                C2 = np.stack([-X, Y, Z + sign * thick * .5], -1) * .01 * k
                m = np.array([-1, 1, 1])
                V = (base + C2[..., :1] * right * -1 * m * -1 + C2[..., 1:2] * (up * m) + C2[..., 2:] * (front * m)).reshape(-1, 3)
            F, G = _grid(nv_, nu)
            uv = np.stack([(U + 1) / 2, Q * .97 + .01], -1).reshape(-1, 2)
            flip = (sign > 0) == (side > 0)
            if flip:
                F, G = F[:, ::-1], G[:, ::-1]
            out.append((V, F, uv, G, cell, "head", None))
    return out


def _grid(n, m):
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    i, j = i.ravel(), j.ravel()
    w = m + 1
    F = np.stack([i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j], 1)
    return F, F.copy()


def fan(ch, tier, side, k, at=(7.4, 157.6, 3.4), L=9.0, spread=(-62, 78), back=.75, rays=6):
    """A fin: a thin skin between bony rays, both sides"""
    base = np.asarray(ground(np.array(at) * [side, 1, 1]) @ ch.shape.V.astype(float))[0]
    m = rays * {1: 8, 2: 4, 3: 2, 4: 1}[tier]
    n = {1: 18, 2: 8, 3: 4, 4: 2}[tier]
    t, q = np.meshgrid(np.linspace(0, 1, m + 1), np.linspace(0, 1, n + 1))
    a = np.radians(spread[0] + (spread[1] - spread[0]) * t)
    ray = np.abs(np.sin(np.pi * t * rays)) ** .8  # 0 on a ray
    r = L * (.62 + .38 * np.sin(np.pi * np.clip(t * .75 + .28, 0, 1))) * (q * (1 - .22 * ray * q ** 2)) + .35
    out_ = .62 + .30 * q
    X = r * .55 * out_ + .12 * (1 - ray) * (1 - q)
    Y = r * np.sin(a) + .9 * (t - .5) * 2.2
    Z = -r * np.cos(a) * back - .22 * np.sin(np.pi * t * rays * 2) * q
    P = np.stack([X * side, Y, Z], -1) * .01 * k + base
    F, G = _grid(n, m)
    uv = np.stack([t, q], -1).reshape(-1, 2)
    V = P.reshape(-1, 3)
    N = geom.vertex_normals(V, F)
    th = (.0011 * (1 - q) + .00025 + .0007 * (1 - ray) * (1 - q)).reshape(-1, 1)
    if side < 0:
        F, G, N = F[:, ::-1], G[:, ::-1], -N
    return [(V + N * th, F, uv, G, "fin", "head", None), (V - N * th, F[:, ::-1], uv, G[:, ::-1], "fin", "head", None)]


def tail(ch, tier):
    """Pieces, tufts of fur (or None) and the chain of joints"""
    v = ch.values
    s = v["tail.style"]
    if s == "none":
        return [], None, []
    d = TAILS[s]
    k = float(np.clip(ch.height_cm / 170, .75, 1.3))
    L, rr = d["L"] * 1.5 ** float(v["tail.length"]) * k, d["r"] * 1.45 ** float(v["tail.thickness"]) * k
    base = np.asarray(ground((0, 97.5, -9.5)) @ ch.shape.V.astype(float))[0]
    n = {1: 110, 2: 36, 3: 16, 4: 9}[tier]
    q = np.linspace(0, 1, 300)
    pitch = np.radians(np.interp(q, *zip(*d["path"])) + 35 * float(v["tail.lift"]) * q)
    sway = np.radians(ch.rng("tail").choice((-1, 1)) * 38 * np.sin(q * 3.6) * q)
    D = np.stack([np.cos(pitch) * np.sin(sway), np.sin(pitch), -np.cos(pitch) * np.cos(sway)], 1)
    P = np.concatenate([[[0, 0, 0]], np.cumsum(D[:-1], 0)]) * L / 300
    low = base[1] * 100 + P[:, 1]
    P[:, 1] += np.maximum(rr * .8 + 2 - low, 0) * step(0, .2, q)  # never through the floor
    s_ = np.linspace(0, 1, n)
    P = np.stack([np.interp(s_, q, P[:, i]) for i in range(3)], 1)
    R = rr * ((1 - s_) * (1 - d["end"]) + d["end"]) * np.where(s_ > .97, .75, 1)
    if s in ("lizard", "dragon"):
        R = rr * ((1 - s_) ** 1.25 * (1 - d["end"]) + d["end"])
    P, R = P * .01 + base, R * .01
    sink = geom.normalize(P[1] - P[0]) * (.012 + R[0] * .9)
    P[0] -= sink
    if n > 6 and s in ("lizard", "dragon"):
        R[0] *= 1.15
    out = [(*tube(P, R, SIDES[tier] if rr < 4 else SIDES[tier] + 4, "skin", v1=1.0), "tail", None)]
    if d.get("spade"):
        out.append((*_spade(P, tier, rr), "tail", None))
    if d.get("ridge"):
        m = {1: 30, 2: 22, 3: 12, 4: 7}[tier]
        T, A, B = _frames(P)
        for t in np.linspace(.04, .93, m):
            i = min(int(t * (n - 1)), n - 2)
            up = geom.normalize(np.cross(np.cross(T[i], [0, 1.0, 0]) if abs(T[i, 1]) < .95 else np.cross(T[i], [0, 0, -1.0]), T[i]))
            up = up if up[1] - up[2] > 0 else -up
            c = P[i] + (P[i + 1] - P[i]) * (t * (n - 1) - i)
            out.append((*_thorn(c + up * R[i] * .85, up * .75 + T[i] * .65, d["ridge"] * (1.15 - .8 * t) * .024 * k, tier), "tail", None))
    J = np.linspace(0, n - 1, 9 if L > 70 else 7)
    pts = np.stack([np.interp(J, np.arange(n), P[:, i]) for i in range(3)], 1)
    chain = dict(name="tail", family="fantasy_tail", points=pts, parent="hips", stiffness=.45, drag=.4, gravity=.12 if d["fur"] < 3 else .2, radius=float(R.mean()))
    fur = None if d["fur"] <= 0 else (P, R, d["fur"] * .01 * k * 1.45 ** float(v["tail.thickness"]), s)
    return out, fur, [chain]


def _spade(P, tier, r):
    """The arrow head at the end of a devil's tail"""
    T, A, B = _frames(P)
    n, m = {1: (22, 16), 2: (9, 8), 3: (5, 6), 4: (3, 4)}[tier]
    q = np.linspace(0, 1, n + 1)
    d = T[-1]
    side = geom.normalize(np.cross(d, [1.0, 0, .2]))
    nor = np.cross(d, side)
    line = P[-1] + d * ((q - .06) * .105)[:, None]
    w = np.interp(q, [0, .10, .22, .34, 1], [.004, .010, .036, .033, .0004])
    line = line - d * (np.exp(-((q - .22) / .10) ** 2) * .010)[:, None]
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    V = line[:, None] + (np.cos(a)[None, :, None] * side * w[:, None, None]) + np.sin(a)[None, :, None] * nor * np.minimum(w * .30, .0055)[:, None, None]
    u = np.linspace(0, 1, m + 1)
    uv = np.stack(np.broadcast_arrays(u[None], (.80 + .18 * q)[:, None]), -1).reshape(-1, 2)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(m), indexing="ij"))
    F = np.stack([i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j], 1)
    G = np.stack([i * (m + 1) + j, i * (m + 1) + j + 1, (i + 1) * (m + 1) + j + 1, (i + 1) * (m + 1) + j], 1)
    return _outward(V.reshape(-1, 3), F, uv, G, "skin")


def _outward(V, F, uv, G, cell):
    c = V.mean(0)
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if ((V[F].mean(1) - c) * N).sum() < 0:
        F, G = F[:, ::-1], G[:, ::-1]
    return V, F, uv, G, cell


def _thorn(at, d, L, tier, thick=.32, flat=.45, lean=None, cell="spike"):
    """One flattened spike, `at` a little inside the skin"""
    d = geom.normalize(np.asarray(d, float))
    n, m = {1: (10, 12), 2: (3, 6), 3: (2, 4), 4: (1, 4)}[tier]
    q = np.linspace(0, 1, n + 1)
    bend = np.array([0, -.25, -.35]) if lean is None else np.asarray(lean, float)
    P = at + (d * q[:, None] + bend * (q ** 2)[:, None] * .5) * L
    R = L * thick * (1 - q) ** .85 + 1e-4
    V, F, uv, G, _ = tube(P, R, m, cell, wide=1.0, flat=1.0)
    # flat blade: squeeze across the body
    s = np.array([1.0, 0, 0]) if abs(d[0]) < .7 else np.array([0, 0, 1.0])
    s = geom.normalize(s - d * (s @ d))
    V = V - ((V - at) @ s)[:, None] * s * (1 - flat)
    return V, F, uv, G, cell


# ---------------------------------------------------------------- crests
def _midline(ch):
    """The line over the skull and down the spine on this body: points, normals, base vertex to follow, and the way along it in cm"""
    b = model.base()
    Q = [(0, y, z) for y, z in ((168.5, 11.6), (171.5, 9.6), (174, 6.5), (175.2, 3), (175, -.8), (173.2, -4.5), (170.2, -7.2), (166.5, -8.6), (162.5, -8.9), (158.5, -8.4), (155, -7.6), (151.5, -7.0), (148, -7.2), (144.5, -8.2), (140.5, -9.6), (136, -11), (131, -12),
                                 (126, -12.2), (121, -12), (116, -11.2), (111, -10.4), (106, -9.8), (101, -9.8))]
    Q = np.array(Q, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.arange(0, s[-1], .5)
    Q = np.stack([np.interp(t, s, Q[:, i]) for i in range(3)], 1)
    T = ground(Q)
    V = ch.shape.V.astype(float)
    N = model.vertex_normals(ch.shape.V, b).astype(float)
    P, n = np.asarray(T @ V), geom.normalize(np.asarray(T @ N))
    P[:, 0] = np.convolve(np.pad(P[:, 0], 4, "edge"), np.ones(9) / 9, "valid")
    return P, n, T, t


def crest(ch, tier):
    v = ch.values
    s = v["crest.style"]
    if s == "none":
        return []
    k, out = 1.7 ** float(v["crest.size"]), []
    P, N, T, t = _midline(ch)
    along = geom.normalize(np.gradient(P, axis=0))
    if s == "spikes":
        m = {1: 26, 2: 24, 3: 16, 4: 10}[tier]
        for i in np.linspace(12 if v["fantasy.croc_face"] < .3 else np.searchsorted(t, 33.0), len(t) - 6, m).astype(int):  # not on the forehead, with crocodiles from the nape on
            q = t[i] / t[-1]
            L = (1.5 + 3.4 * np.exp(-((q - .20) / .16) ** 2) + 1.7 * np.exp(-((q - .62) / .16) ** 2)) * k * .01
            out.append((*_thorn(P[i] - N[i] * .004, N[i] * .8 + along[i] * .55, L + .004, tier, .34, .55, along[i] * .5 - N[i] * .1), "skin", T[i]))
    elif s == "fin":
        e = int(np.searchsorted(t, 62 if v["crest.length"] > .5 else 34 + 40 * v["crest.length"]))
        rays = max(int(e / 5), 5)
        m = rays * {1: 6, 2: 3, 3: 2, 4: 1}[tier]
        n = {1: 14, 2: 6, 3: 3, 4: 1}[tier]
        x = np.linspace(0, 1, m + 1)
        at = x * (e - 1)
        I = lambda A: np.stack([np.interp(at, np.arange(len(A)), A[:, i]) for i in range(3)], 1)
        p, nn, al = I(P), geom.normalize(I(N)), geom.normalize(I(along))
        H = 6.5 * np.sin(np.pi * np.clip(x * .98 + .01, 0, 1) ** .85) ** 1.25 * (1 - .30 * x) * k * .01  # rises out of the skin and sinks back into it
        ray = np.abs(np.sin(np.pi * x * rays)) ** .8
        q = np.linspace(0, 1, n + 1)[:, None]
        h = H[None] * (q * (1 - .13 * ray[None] * q ** 2))
        X = p[None] - nn[None] * .004 + (nn[None] * (.92 - .25 * q[..., None]) + al[None] * (.25 + .75 * q[..., None])) * (h + .004 * (1 - q))[..., None]
        X[..., 0] += .0022 * np.sin(2 * np.pi * x * rays)[None] * q
        V = X.reshape(-1, 3)
        F, G = _grid(n, m)
        uv = np.stack(np.broadcast_arrays((x * rays / 6)[None] % 1.0001, q), -1).reshape(-1, 2)
        n_ = geom.vertex_normals(V, F)
        th = ((.0012 + .0010 * (1 - ray[None])) * (1 - q) + .0003).reshape(-1, 1)
        W = T[np.clip(np.round(np.broadcast_to(at, (n + 1, m + 1)).ravel()).astype(int), 0, len(t) - 1)]
        G = G.copy()
        for sg in (1, -1):
            out.append((V + sg * n_ * th, F[:, ::sg], uv, G[:, ::sg], "fin", "skin", W))
    elif s == "crystals":
        r = ch.rng("crystals")
        spots = [((1.0, 175, 2.5), 1.0), ((4.2, 173.4, 0), .8), ((2.0, 171.8, -6), .8), ((15.2, 143.0, -3.0), 1.25), ((11.5, 143.8, -5.5), .8), ((6.5, 137, -11.5), 1.0), ((7.5, 128, -13), .8), ((19.0, 134.5, -3.0), .8)]
        for at, big in spots:
            for side in (1, -1):
                T1 = ground(np.array(at) * [side, 1, 1])
                c = np.asarray(T1 @ ch.shape.V.astype(float))[0]
                n0 = geom.normalize(np.asarray(T1 @ model.vertex_normals(ch.shape.V, model.base()).astype(float))[0])
                for _ in range({1: 6, 2: 5, 3: 3, 4: 1}[tier]):
                    d = geom.normalize(n0 + r.normal(size=3) * .42 + [0, .35, 0])
                    L = big * k * .01 * float(r.uniform(2.2, 6.2))
                    off = r.normal(size=3) * .009
                    out.append((*_prism(c + off - n0 * (n0 @ off) - d * .008, d, L + .008, L * float(r.uniform(.13, .20)) + .002, r), "skin", T1[0]))
    return out


def _prism(at, d, L, w, r):
    """A six-sided crystal with a crooked point; sharp edges because every face has points of its own"""
    a = geom.normalize(np.cross(d, r.normal(size=3)))
    b = np.cross(d, a)
    ang = np.arange(6) * np.pi / 3 + r.normal(size=6) * .12
    ring = (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b) * w
    lo, hi = at + ring * 1.05, at + ring + d * L * (.72 + .08 * r.normal(size=6))[:, None]
    tip = at + d * L + a * w * float(r.normal() * .35)
    V, F, uv = [], [], []
    for i in range(6):
        j = (i + 1) % 6
        k = len(V)
        V += [lo[i], lo[j], hi[j], hi[i], hi[i], hi[j], tip]
        F += [(k, k + 1, k + 2, k + 3), (k + 4, k + 5, k + 6, k + 6)]
        x = (i + float(r.random()) * .3) / 7
        uv += [(x, 0), (x + .14, 0), (x + .14, .7), (x, .7), (x, .7), (x + .14, .7), (x + .07, 1)]
    F = np.array(F)
    return np.array(V), F, np.clip(np.array(uv), 0, 1), F.copy(), "crystal"


# ---------------------------------------------------------------- built things
def antennas(ch, tier):
    v = ch.values
    s = v["antenna.style"]
    if s == "none":
        return []
    out, k = [], _scale(ch)
    V = ch.shape.V.astype(float)
    n, m = {1: 48, 2: 14, 3: 8, 4: 5}[tier], {1: 16, 2: 8, 3: 6, 4: 4}[tier]
    x = 1.5 ** float(v["antenna.length"])
    for side in (1, -1):
        if s == "rods":
            T1 = ground(np.array([7.4, 157.6, 3.6]) * [side, 1, 1])
            c = np.asarray(T1 @ V)[0]
            o = np.array([side, 0, 0.0])
            q = np.array([-.012, .0, .004, .0045, .009, .0095, .013, .0135])
            r = np.array([.027, .027, .026, .023, .022, .015, .014, .0005])
            out.append((*tube(c + o * q[:, None], r * k, max(m * 2, 8), "metal"), "head", None))
            P = c + o * .006 + np.array([0, 1.0, -.10]) * (np.linspace(0, .15 * x * k, 6)[:, None] + .012)
            out.append((*tube(P, np.array([.0030, .0030, .0022, .0020, .0020, .0032]) * k, m, "metal"), "head", None))
        else:
            c = np.asarray(ground(np.array([2.6, 169.8, 9.6]) * [side, 1, 1]) @ V)[0]
            t = np.linspace(0, 1, n)[:, None]
            L = (.17 if s == "feelers" else .10) * x * k
            P = c + L * (np.array([.30 * side, .85, .45]) * t + np.array([.35 * side, -.25, .55]) * t ** 2.2) - np.array([0, .004, .003])
            r = (.0030 - .0019 * t[:, 0] + (.0042 if s == "feelers" else .0085) * np.exp(-((t[:, 0] - .965) / .045) ** 2)) * k
            r[-1] = .0008
            out.append((*tube(P, r, m, "skin" if s == "feelers" else "skin", v0=.0, v1=.6), "head", None))
            if s == "lures":
                e = P[-max(n // 14, 1)]
                a = np.linspace(.05, np.pi - .05, max(m // 2, 4))
                out.append((*tube(e + np.array([0, 1.0, 0]) * (-np.cos(a) * .0098 * k)[:, None], np.sin(a) * .0098 * k, m, "crystal", close=False), "head", None))
    return out


def halo(ch, tier):
    s = ch.values["halo.style"]
    if s == "none":
        return []
    X = ch.shape.V[model.base().group("head")]
    c = np.array([X[:, 0].mean(), X[:, 1].max() + .055, .5 * (X[:, 2].min() + X[:, 2].max()) - .02])
    R = .105 * 1.5 ** float(ch.values["halo.size"])
    n, m = {1: 120, 2: 48, 3: 24, 4: 14}[tier], {1: 14, 2: 8, 3: 5, 4: 4}[tier]
    out = []

    def ring(R, r, y=0.0, a0=0.0, a1=2 * np.pi):
        a = np.linspace(a0, a1, n + 1)
        P = c + np.stack([np.sin(a) * R, y + .10 * np.cos(a) * R * -1, np.cos(a) * R], 1)
        return (*tube(P, np.full(n + 1, r), m, "crystal", close=False, v0=.2, v1=.8), "head", None)

    if s == "broken":
        out += [ring(R, .0042, 0, .15, 1.9), ring(R, .0042, .006, 2.1, 4.3), ring(R, .0042, -.004, 4.5, 6.1)]
    else:
        out.append(ring(R, .0045))
    if s == "sun":
        k = {1: 24, 2: 24, 3: 16, 4: 8}[tier]
        for i in range(k):
            a = 2 * np.pi * i / k
            d = np.array([np.sin(a), -.10 * np.cos(a), np.cos(a)])
            out.append((*_thorn(c + d * (R + .006), d, .040 if i % 2 else .022, tier, .10, 1.0, (0, 0, 0), "crystal"), "head", None))
    return out


def eye_housing(ch, tier):
    """A steel ring set into the skin around a machine eye, with bolts and a cable to the temple"""
    v = ch.values
    if v["cyber.eye"] == "none":
        return []
    out = []
    V = ch.shape.V.astype(float)
    n, m = {1: 96, 2: 32, 3: 16, 4: 10}[tier], {1: 12, 2: 6, 3: 5, 4: 4}[tier]
    covered = {"half_left": (1,), "half_right": (-1,), "full": (1, -1)}.get(v["face_plate.style"], ())  # those plates bring their own ring
    for side in ((1, -1) if v["cyber.eye"] == "both" else (1,) if v["cyber.eye"] == "left" else (-1,)):
        if side in covered:
            continue
        a = np.linspace(0, 2 * np.pi, n + 1)
        Q = np.stack([(3.15 + 2.42 * np.cos(a)) * side, 160.35 + 1.92 * np.sin(a), 12.6 - 1.5 * np.maximum(np.cos(a), 0) ** 2], 1)
        T = ground(Q)
        P = np.asarray(T @ V)
        N = geom.normalize(np.asarray(T @ model.vertex_normals(ch.shape.V, model.base()).astype(float)))
        for _ in range(max(n * n // 90, 2)):
            w = .25 * (np.roll(P[:-1], 1, 0) + np.roll(P[:-1], -1, 0)) + .5 * P[:-1]
            P = np.concatenate([w, w[:1]])
        T2 = sp.vstack([T[i] for i in np.repeat(np.arange(n + 1), m)]).tocsr()
        for r, up, wide in ((.0023, .0006, 1.0), (.0013, .0024, 1.0)):
            p = tube(P + N * up, np.full(n + 1, r), m, "metal", close=False)
            out.append((*p, "skin", T2))
        for i in np.linspace(0, n, 7).astype(int)[:-1] if tier <= 3 else ():
            o = N[i]
            q = np.array([-.002, .0022, .0030, .0032])
            out.append((*tube(P[i] + o * q[:, None], np.array([.0019, .0019, .0014, .0002]), 6 if tier > 1 else 12, "metal"), "skin", T[i]))
        # a cable over the temple
        t = np.linspace(0, 1, {1: 40, 2: 12, 3: 7, 4: 4}[tier])
        C = np.stack([(5.4 + 1.9 * t) * side, 161.2 + 2.6 * np.sin(t * 2.4), 11.6 - 8.6 * t], 1)
        Tc = ground(C)
        pc = np.asarray(Tc @ V) + geom.normalize(np.asarray(Tc @ model.vertex_normals(ch.shape.V, model.base()).astype(float))) * (.0016 + .0035 * np.sin(np.pi * t))[:, None]
        cable = tube(pc, np.full(len(t), .0019), m, "metal", bumps=(lambda u, s: 1 + .16 * np.sign(np.sin(s * 150))) if tier == 1 else None, close=False)
        out.append((*cable, "skin", sp.vstack([Tc[i] for i in np.repeat(np.arange(len(t)), m)]).tocsr()))
    return out


def tusks(ch, tier):
    """Tusks that stand between the lips and curve up over the upper lip. They ride on the lower lip."""
    a = float(ch.values.get("teeth.tusks", 0))
    if a < TUSK:
        return []
    from . import creature

    b, k, out = model.base(), _scale(ch), []
    n, m = {1: 56, 2: 14, 3: 8, 4: 5}[tier], {1: 28, 2: 10, 3: 6, 4: 4}[tier]
    rng, snapped = ch.rng("tusks"), ch.values.get("fantasy.broken_tusk", "none")
    for side in (1, -1):
        gone = snapped in ("both", "left" if side > 0 else "right")
        P, r, i = creature.tusk_path(ch, side, a, n, rng, k, gone)
        f = rng.uniform(0, 6.28, 4)
        lumpy = lambda u, s: 1 + .030 * np.sin(12.57 * u + f[0] + 5 * s) + .022 * np.sin(31.4 * u + f[1]) * (1 - s) + .020 * np.sin(23 * s + f[2] + 3 * np.sin(6.28 * u + f[3]))
        T = sp.csr_matrix(([1.0], ([0], [i])), shape=(1, b.nv))
        if gone:
            out.append((*_stump(P[:-2], r[:-2], m, lumpy if tier < 3 else None, tier, side, rng), "skin", T))
            continue
        out.append((*tube(P, r, m, "horn", flat=.84, bumps=lumpy if tier < 3 else None, v1=1.0 if snapped == "none" else .90), "skin", T))
    return out


def _stump(P, r, m, bumps, tier, side, rng, flat=.84, top=.90):
    """A tusk or a horn that snapped: a slanting, ragged edge and a rough face with a hollow in the middle. The top tenth of the picture is the fresh face (paint.ivory)"""
    q = np.array({1: (.95, .84, .70, .54, .36, .16), 2: (.90, .58, .24), 3: (.5,), 4: (.4,)}[tier])
    n, d = len(P), geom.normalize(P[-1:] - P[-2:-1])[0]
    V, F, uv, G, cell = tube(np.r_[P, P[-1] + d * np.arange(1, len(q) + 1)[:, None] * 2e-5], np.r_[r, r[-1] * q], m, "horn", flat=flat, bumps=bumps)
    w = np.array([side * .75, .25, .6]) - d * float(np.dot([side * .75, .25, .6], d))
    w /= np.linalg.norm(w)
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    f = rng.uniform(0, 6.28, 4)
    edge = .17 * np.sin(3 * a + f[0]) + .12 * np.sin(7 * a + f[1]) + .08 * np.sin(13 * a + f[2])
    for j, k in enumerate((1.0, *q)):  # the rim, then the rings of the broken face
        i = slice((n - 1 + j) * m, (n + j) * m)
        V[i] += w * r[-1] * (0 if j else .0) + d * (.62 * ((V[i] - P[-1]) @ w) + r[-1] * (edge * k ** 2 - .34 * (1 - k ** 2) + (rng.uniform(-.13, .13, m) if tier < 3 and j else 0)))[:, None]
    V[-1] = P[-1] - d * .40 * r[-1]
    v = np.r_[np.linspace(0, top, n), 1 - .075 * q]
    uv[:-1, 1], uv[-1, 1] = np.repeat(v, m + 1), 1.0
    return V, F, uv, G, cell


def side_teeth(ch, tier):
    """The teeth of a crocodile: upper ones that lie outside the lower jaw, lower ones between them, all along the closed mouth. They follow the lips."""
    a = float(ch.values["fantasy.side_teeth"])
    if a < .05:
        return []
    from . import creature

    line = creature._mouth_line()[0]
    line = line[line[:, 0] > .25]
    line = line[np.argsort(line[:, 0])]
    b, k, V, out = model.base(), _scale(ch) * .01, ch.shape.V.astype(float), []
    N = model.vertex_normals(ch.shape.V, b).astype(float)
    way = lambda P: np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    many, n, m = {1: 13, 2: 12, 3: 8, 4: 4}[tier], {1: 18, 2: 6, 3: 4, 4: 3}[tier], {1: 14, 2: 7, 3: 5, 4: 4}[tier]
    rng = ch.rng("side teeth")
    big = np.array([.75, .95, .70, 1.35, 1.05, .70, .80, 1.0, 1.30, 1.05, .85, .70, .6])  # as they stand in a real jaw
    for side in (1, -1):
        L3 = line * [side, 1, 1]
        for upper in (True, False):
            foot = L3 + ([0, .30, .10] if upper else [0, -.34, .10])
            T0 = ground(foot)
            P = np.asarray(T0 @ V)
            w = way(P)
            for i in range(many if upper else many - 1):
                x = (i + (.35 if upper else .85) + .12 * rng.normal()) / many * .93 * w[-1]
                j = int(np.argmin(np.abs(w - x)))
                T = T0[j]
                nn = geom.normalize(np.asarray(T @ N)[0])
                size = float(np.interp(i / many * 12, np.arange(13), big)) * (1.0 if upper else .72) * a * rng.uniform(.88, 1.1)
                d = geom.normalize(np.array([nn[0] * .34, -1.0 if upper else 1.0, nn[2] * .20 + .06]) + .05 * rng.normal(size=3))
                q = np.linspace(0, 1, n)[:, None]
                root = P[j] - nn * .10 * k - d * .16 * k
                Q = root + (d * q - nn * .16 * q ** 2) * 1.05 * size * k
                r = .235 * size ** .6 * k * np.maximum(1 - q[:, 0] ** 1.5, .04) ** .8
                out.append((*tube(Q, r, m, "horn", flat=.85), "skin", T))
    return out


def tusk_lips(ch):
    """The lips part where tusks pass between them"""
    a = float(ch.values.get("teeth.tusks", 0))
    if a < TUSK:
        return None
    from . import creature

    return creature.tusk_lips() * np.float32(.62 + .38 * min(a, 1.2))


TUSK = .35  # smaller ones stay behind the lips (hm/shape_defs.py makes those)


def lower_canines(ch):
    """Takes the long canines behind the lips back when tusks() draws the visible ones"""
    a = float(ch.values.get("teeth.tusks", 0))
    if a < TUSK:
        return None
    from ..character import _data

    d = _data()
    return -np.float32(a) * np.asarray(d["M"][:, [d["plus"][d["at"]["teeth.tusks"]]]].todense(), np.float32).reshape(-1, 3)


# ---------------------------------------------------------------- fur on tails
def tufts(P, R, long, tier, rng, style):
    """Cards of fur all over a tail: (V, F, uv, along)"""
    count = {1: 5200, 2: 900, 3: 260, 4: 80}[tier]
    if long < .02:
        count = {1: 4200, 2: 620, 3: 160, 4: 0}[tier]
    T, A, B = _frames(P)
    n = len(P)
    s = np.sort(rng.random(count)) * .985
    x = s * (n - 1)
    i = np.minimum(x.astype(int), n - 2)
    f = (x - i)[:, None]
    lerp = lambda M: M[i] * (1 - f) + M[i + 1] * f
    p, t, a, b = lerp(P), geom.normalize(lerp(T)), lerp(A), lerp(B)
    r = np.interp(s, np.linspace(0, 1, n), R)[:, None]
    ang = rng.random(count) * 2 * np.pi
    o = geom.normalize(np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b)
    body = np.sin(np.pi * np.clip(s * .86 + .10, 0, 1)) ** .7 if long > .02 else np.full(count, 1.0)
    L = (long * (.35 + .75 * body) * rng.uniform(.75, 1.2, count) + .006)[:, None]
    w = L * {1: .20, 2: .34, 3: .55, 4: .9}[tier] + (.002 if tier > 1 else .0006)
    side = geom.normalize(np.cross(t, o))
    d0 = geom.normalize(t * .75 + o * (.62 if long > .02 else .28) + rng.normal(size=(count, 3)) * .10)
    d1 = geom.normalize(t * 1.0 + o * .10 + [0, -.18, 0] + rng.normal(size=(count, 3)) * .08)
    base = p + o * r * .80
    mid = base + d0 * L * .5
    tip = mid + d1 * L * .55
    V = np.stack([base - side * w * .5, base + side * w * .5, mid + side * w * .55, mid - side * w * .55, tip + side * w * .42, tip - side * w * .42], 1).reshape(-1, 3)
    k = np.arange(count)[:, None] * 6
    F = np.concatenate([k + [[0, 1, 2, 3]], k + [[3, 2, 4, 5]]])
    c = rng.integers(0, 4, count)[:, None]
    uv = np.stack([(c + np.array([[.04, .96, .96, .04, .96, .04]])) / 4, np.broadcast_to([[0, 0, .5, .5, 1, 1]], (count, 6))], -1).reshape(-1, 2)
    N = np.repeat(geom.normalize(o + t * .3), 6, 0)
    return V, F, uv, np.repeat(s, 6), N


# ---------------------------------------------------------------- into the scene
def wanted(v):
    return [n for n, k in (("horns", "horns.style"), ("ears", "animal_ears.style"), ("tail", "tail.style"), ("crest", "crest.style"), ("antennas", "antenna.style"), ("halo", "halo.style"), ("eye", "cyber.eye")) if v[k] != "none"]


def _mesh(ch, pieces, name, material, atlas=(4, 2), cells=CELLS):
    """Join pieces to one mesh with bones: fixed to a bone, or following the skin where they stand"""
    b = model.base()
    V, F, U, G, W, B, kv, ku = [], [], [], [], [], [], 0, 0
    bone = lambda n, k: sp.csr_matrix((np.ones(k, np.float32), (np.arange(k), np.full(k, b.deform_names.index(n)))), shape=(k, len(b.deform_names)))
    for v, f, uv, g, cell, how, T in pieces:
        c = cells[cell]
        x, y = c % atlas[0], c // atlas[0]
        pad = .012
        V.append(v), F.append(f + kv), G.append(g + ku)
        U.append((np.clip(uv, 0, 1) * (1 - 2 * pad) + pad + [x, y]) / atlas)
        n = len(v)
        if how == "skin":
            if T.shape[0] == 1:
                T = sp.vstack([T] * n) if n > 1 else T
            elif T.shape[0] != n:
                T = sp.vstack([T, sp.vstack([T[-1]] * (n - T.shape[0]))])
            B.append(T.tocsr())
            W.append((T @ b.weights).tocsr())
        else:
            B.append(sp.csr_matrix((n, b.nv), dtype=np.float32))
            W.append(bone("hips" if how == "tail" else "head", n))
        kv, ku = kv + n, ku + len(uv)
    m = Mesh(name, "accessory", np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32), np.concatenate(U).astype(np.float32), np.concatenate(G).astype(np.int32), material, sp.vstack(W).tocsr().astype(np.float32), {}, meta={"part": "fantasy"})
    bind = sp.vstack(B).tocsr()
    if bind.nnz:
        from .. import tiers

        m.bind = bind.astype(np.float32)
        m.morphs = tiers.morph_table(m.bind)
    return m


def apply(ch, scene, tier, opts):
    from . import paint

    v = ch.values
    todo = wanted(v)
    if v["beak.style"] != "none":
        from . import beak

        beak.material(ch, scene, tier)
        scene.add_mesh(_mesh(ch, beak.pieces(ch, tier), "fantasy_beak", "fantasy_beak", (1, 1), {"horn": 0}))
    ivory = tusks(ch, tier) + side_teeth(ch, tier)
    if ivory:
        paint.ivory(ch, scene, tier)
        m = _mesh(ch, ivory, "fantasy_tusks", "fantasy_tusks", (1, 1), {"horn": 0})
        scene.add_mesh(m)
    if not todo:
        return
    chains, fur, fixed, soft = [], None, [], []
    if "horns" in todo:
        fixed += horns(ch, tier)
    if "ears" in todo:
        fixed += ears(ch, tier)
    if "crest" in todo:
        fixed += crest(ch, tier)
    if "antennas" in todo:
        fixed += antennas(ch, tier)
    if "halo" in todo:
        fixed += halo(ch, tier)
    if "eye" in todo:
        fixed += eye_housing(ch, tier)
    if "tail" in todo:
        soft, fur, chains = tail(ch, tier)
    size = int(opts.get("fantasy_pixels", {1: 4096, 2: 2048, 3: 1024, 4: 512}[tier]))
    used = {p[4] for p in fixed + soft}
    paint.material(ch, scene, used, size, tier)
    if fixed:
        scene.add_mesh(_mesh(ch, fixed, "fantasy_parts", "fantasy_parts"))
    if soft:
        m = scene.add_mesh(_mesh(ch, soft, "fantasy_tail", "fantasy_parts"))
        m.meta["chains"] = chains
    if fur is not None and 1 < tier <= 4:  # tier 1 has real hairs, see fur.tail_hairs
        P, R, long, style = fur
        X, F, uv, s, N = tufts(P, R, long, tier, ch.rng("fur"), style)
        if len(X):
            paint.fur_material(ch, scene, tier)
            uv = uv.copy()
            uv[:, 1] = (uv[:, 1] + (0 if style != "fox" else 0)) * .5 + np.where(s > .80, .5, 0) * (style in ("fox", "wolf"))
            b = model.base()
            n = len(X)
            W = sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), np.full(n, b.deform_names.index("hips")))), shape=(n, len(b.deform_names)))
            m = scene.add_mesh(Mesh("fantasy_tail_fur", "accessory", X.astype(np.float32), F.astype(np.int32), uv.astype(np.float32), F.astype(np.int32), "fantasy_fur", W, {}, N=N.astype(np.float32), meta={"part": "fantasy", "two_sided": True}))
