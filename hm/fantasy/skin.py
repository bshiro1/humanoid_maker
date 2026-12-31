"""Scales, fur, stone, bark, crystal, rot, metal, seams, coat patterns, gills and light, laid into the finished pictures of the skin.

apply() runs after hm.skin: it reads the colour, roughness and height (or normal) pictures of skin_head and skin_body, paints into copies at their own
size and gives them back. Where the new surface covers, pores and wrinkles underneath fade.
"""
from __future__ import annotations

import functools
import pathlib

import cv2
import numpy as np

from .. import noise
from ..registry import linear
from ..skin.atlas import atlas
from ..skin.canvas import _bleed, up
from ..skin.kernels import _normals
from . import kernels as K
from .sculpt import EYE, step

FILE = pathlib.Path(__file__).resolve().parents[2] / "data" / "fantasy" / "plates.npz"
MODE = {"stone": 0, "bark": 1, "crystal": 2, "rotten": 3, "metal": 4, "fine_scales": 5}
SCATTER = {"scales": .30, "fur": .0, "stone": .0, "bark": .0, "crystal": 1.6, "metal": .0, "rotten": .8, "fine_scales": .5, "bandages": .0}  # how far light still spreads below


@functools.lru_cache(maxsize=1)
def _plates():
    z = np.load(FILE)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- where on the body
class Place:
    """The template position of every spot of one skin picture, in centimetres, and useful coordinates made of it."""

    def __init__(self, part, C, earless=False):
        self.part, self.C = part, C
        self.A = A = atlas(part, C)
        self.P = A["P"].astype(np.float32) * 100
        if earless and part == "head":  # patterns run on over the place where the ears were
            self.P = self.P + earless_shift(A)
        self.x, self.y, self.z = (np.ascontiguousarray(self.P[..., i]) for i in range(3))
        self.ax = np.abs(self.x)
        self.N = A["N"].astype(np.float32)
        self.head = step(143, 147, self.y).astype(np.float32)
        # along and around the arm (A-pose): from the shoulder to the hand
        s, e = np.array([17.6, 137.1, -1.3]), np.array([53.2, 101.8, 3.5])
        d = (e - s) / np.linalg.norm(e - s)
        q = np.stack([self.ax - s[0], self.y - s[1], self.z - s[2]], -1)
        self.t = (q @ d).astype(np.float32)  # cm from the shoulder joint
        r = q - self.t[..., None] * d
        side = np.cross(d, [0, 0, 1.0])
        self.arm = np.float32(step(14.5, 19.0, self.ax) * step(84, 90, self.y) * (np.linalg.norm(r, axis=-1) < 15))
        self.turn = np.arctan2(r @ side, r[..., 2]).astype(np.float32)  # 0 in front
        self.leg = np.float32(step(86, 78, self.y) * (self.arm < .5))

    def fbm(self, f, seed, octaves=3):
        return noise.fbm(self.P, f, octaves, seed=seed).astype(np.float32)


def earless_shift(A):
    """How far every spot of the picture moves when the ears are drawn in, centimetres"""
    from . import sculpt
    from .parts import ground

    v = A.v
    P = v["P"].astype(np.float64) * 100
    d = np.zeros((len(P), 3), np.float32)
    i = np.nonzero((np.abs(P[:, 0]) > 5.5) & (np.abs(P[:, 1] - 157.4) < 8))[0]
    d[i] = ground(P[i]) @ (sculpt.field("no_ears") * 100)
    return A.fill(A.raster.interpolate(d, v["F"]))


@functools.lru_cache(maxsize=6)
def place(part, C, earless=False):
    return Place(part, C, earless)


def openings(p, lips=False):
    """1 on open skin, 0 on the rims of the lids, the lips (unless covered too) and inside nostrils"""
    if p.part != "head":
        return np.float32(1 - .75 * p.A["r_palm"] - .75 * p.A["r_sole"])
    c = step(.6, 4.0, p.A["eye_s"]) * (1 - step(-2.6, .4, p.A["lip_s"]) if not lips else 1 - step(5.0, 7.5, p.A["lip_s"])) * (1 - .8 * p.A["r_nostril"])
    return np.float32(c * step(158, 159, p.y) + c * (1 - step(158, 159, p.y)))


def cover(p, area, amount, seed, lips=False, opened=None):
    """How strongly a new surface shows (0..1) for the choice of area. opened: where it may lie at all (else openings)"""
    if area == "all":
        c = np.ones_like(p.x)
        if amount < 1:
            f = p.fbm(.16, seed) * 1.6 + .5
            c = np.float32(step(1 - amount - .10, 1 - amount + .10, np.clip(f, 0, 1)))
    else:
        f = p.fbm(.42, seed + 3) + .5 * p.fbm(1.4, seed + 4)
        back = step(.15, -.55, p.N[..., 2])
        if area == "patches":  # temples, cheekbones, neck, shoulders, the outside of arms and legs
            w = p.head * (1.25 * np.exp(-((p.ax - 7.0) / 1.9) ** 2 - ((p.y - 160.2) / 3.6) ** 2) + 1.0 * np.exp(-((p.ax - 6.3) / 1.7) ** 2 - ((p.y - 156.6) / 1.5) ** 2) + .9 * np.exp(-((p.y - 169.5) / 3) ** 2 - ((p.ax - 3.5) / 3.2) ** 2) + .8 * step(5, 7, p.ax) * step(151, 147, p.y))
            w = w + (1 - p.head) * (.75 * np.exp(-((p.y - 139) / 7) ** 2) * step(7, 13, p.ax) + .8 * p.arm * step(-.2, .7, -np.cos(p.turn) + .5 * np.abs(np.sin(p.turn))) + .8 * p.leg * step(.1, .8, p.N[..., 0] * np.sign(p.x)) + .55 * back * step(9, 2, p.ax) + .9 * np.exp(-((p.y - 92) / 9) ** 2) * step(8, 15, p.ax))
        elif area == "back_limbs":
            w = p.head * (.9 * step(4, -4, p.z) + .5 * step(163, 168, p.y)) + (1 - p.head) * np.maximum(back * .95, .8 * (p.arm + p.leg) * step(-.6, .8, -np.cos(p.turn) * p.arm + p.leg * .5))
        elif area == "legs":
            w = step(101, 91, p.y) * (1 - p.arm) * (p.head < .5) * 1.35
        elif area == "face":
            w = p.head * step(3, 7, p.z) * 1.2
        elif area == "limbs":
            w = np.maximum(p.arm * step(6, 22, p.t), step(62, 44, p.y)) * 1.15
        elif area == "left_half":
            w = step(-.6, .6, p.x + .7 * f * 2) * 1.2
        else:
            w = np.ones_like(p.x)
        c = np.float32(step(.42, .62, w * (.45 + .75 * amount) + .55 * f))
        if area == "legs":  # no lost tuft on chest or face
            c = c * np.float32(np.clip(w * 5, 0, 1))
    if area in ("patches", "all") and amount < .9:  # a single patch on the tip of the nose looks like the nose of a dog
        c = c * np.float32(1 - p.head * np.exp(-((p.ax / 2.4) ** 2 + ((p.y - 156.8) / 2.9) ** 2) ** 2) * step(12.6, 14.0, p.z))
    return c * (openings(p, lips) if opened is None else opened)


# ---------------------------------------------------------------- coat patterns
def pattern(p, name):
    """(kernel mode, phase, strength) of a coat pattern. Strength is how wide a band is, or where dots sit."""
    y, z, ax = p.y, p.z, p.ax
    open_ = openings(p)
    if name in ("tiger", "tabby", "zebra"):
        per, w = {"tiger": (4.4, .60), "tabby": (3.4, .42), "zebra": (4.6, .74)}[name]
        body = (y + 2.2 * np.minimum(ax, 12) / 12 + .25 * z) / per
        limb = p.t / (per * .8)
        ph = body * (1 - p.arm) + limb * p.arm
        ph = np.where(p.leg > .5, y / (per * .85), ph)
        # head: bars over the brow that fan out, and sweeps from the eyes and the mouth back
        a = np.arctan2(p.x, np.maximum(y - 156.0, .5) * .9 + np.maximum(6 - z, 0) * .5)
        top, side = np.abs(a) * 3.0 + .5, (y - .30 * (13 - z) * .5) / 1.75 + .15
        hp = np.where(y > 161.8, top, side)
        ph = ph * (1 - p.head) + hp * p.head
        front = step(.2, .9, p.N[..., 2]) * step(9, 3, ax) * (p.arm < .5) * (1 - p.head) * (p.leg < .5)
        s = w * (1 - .85 * front) * (1 - p.head * step(4.4, 2.2, ax) * step(161.2, 159.5, y)) * (1 - .9 * p.head * np.exp(-((y - 161.8) / .45) ** 2) * (ax < 9))
        return 0, np.float32(ph), np.float32(s * open_)
    if name == "leopard":
        face = p.head * step(6, 10, z)
        return 1, np.zeros_like(y), np.float32((.65 - .4 * face * step(162, 158, y)) * open_)
    if name == "spots":
        w = p.head * (step(2.2, 5.5, ax) * step(154, 158, y) + step(163, 167, y)) + (1 - p.head) * (step(.5, -.4, p.N[..., 2]) + .8 * step(8, 14, ax))
        return 2, np.zeros_like(y), np.float32(np.clip(w, 0, 1) * .62 * open_)
    # mask: dark back of the hands and feet and around the eyes
    socks = np.maximum(p.arm * step(24, 40, p.t), step(38, 20, y))
    eyes = p.head * np.exp(-(np.linalg.norm((np.stack([ax, y, z], -1) - EYE) * [.62, 1.0, .6], axis=-1) / 2.3) ** 4) * .72
    return 3, np.zeros_like(y), np.float32(np.maximum(socks + .25 * p.fbm(.6, 3) * (socks > .02), eyes) * open_)


def underside(p):
    """Paler throat, muzzle, chest and belly"""
    front = step(.05, .85, p.N[..., 2]) * step(13, 5, p.ax) * (1 - p.arm)
    b = (1 - p.head) * front * step(66, 84, p.y)
    h = p.head * np.maximum(step(157.4, 152.0, p.y + .5 * p.fbm(.5, 8)) * step(6.4, 2.2, p.ax) * step(5, 9, p.z), .85 * step(151.0, 147.0, p.y) * step(6.5, 3.5, p.ax) * step(2, 6, p.z))
    return np.float32(np.clip(b + h, 0, 1))


# ---------------------------------------------------------------- seams and joints
def seams(p, style, joints, amount, lines=None):
    """(centimetres to the nearest seam, joints). lines: a list that receives every seam as a field of its own (cm, with the side as the sign)"""
    x, y, z, ax = p.x, p.y, p.z, p.ax
    D = np.full_like(x, 99.0)

    def add(g, where=None, need=0.0):
        nonlocal D
        if amount < need:
            return
        if lines is not None:
            lines.append(np.where(True if where is None else where, g, 99.0))
        g = np.abs(g)
        D = np.minimum(D, g if where is None else np.where(where, g, 99.0)).astype(np.float32)

    h, body = p.head > .5, p.head <= .5
    if p.part == "head" and style == "seams":  # a face made in one piece: one closed line round it, in front of the ears and below the jaw
        from .panels import _round

        q = np.stack([(z - 5.9 - .13 * (y - 157)) * .98, y - 146.9 - .22 * (z - 3), 171.0 - y])
        add(_round([a.ravel() for a in q], 2.2).reshape(x.shape).astype(np.float32))
        add((y - 143.6 - .30 * (z - 3)), None, .4)
    elif p.part == "head":
        add((z - 6.4 - .13 * (y - 157)) * .98, h & (y > 150.6) & (y < 170.5))  # the face is one shell
        add((y - 170.5) * .8, h & (z > 6.4 + .13 * 13.5))
        add((ax - 3.0 - .16 * (153 - y)), h & (y < 152.4) & (z > 5.5), .3)  # the jaw moves
        add((y - 158.4 + .22 * (ax - 5.0)), h & (ax > 5.1) & (z > 5.8), .5)  # cheek plates
        add((y - 146.8 - .30 * (z - 3)), None, .1)
        add((y - 143.6 - .30 * (z - 3)), None, .4)
        if style == "plates":
            add(ax, h & (y > 163.4) | h & (z < 2), .3)
            add((y - 163.6 + .10 * ax), h & (z > 4), .4)
            add((ax - 5.2 + .10 * (y - 164)), h & (y > 163.6) & (y < 176), .5)
            add((z - 1.0), h & (y > 150), .5)
            add((y - 156.0), h & (ax > 3.4) & (z > 5.8) & (z < 13.0), .7)
    else:
        arm, leg = p.arm > .5, p.leg > .5
        tor = ~arm & ~leg
        add(p.t - 1.5, p.ax > 15, .0)
        for t in (12.5, 22.5, 28.5, 46.0, 49.0):
            add(p.t - t, arm, .2)
        add(np.sin(p.turn) * 4, arm & (p.t > 28.5) & (p.t < 46) & (np.cos(p.turn) > 0), .6)
        for t in (56.6, 60.5):
            add(p.t - t, arm, .5)
        add(x, tor & (y > 104) & (y < 139), .3)
        add((y - 126.5 + .24 * ax), tor & (ax < 15.5) & (z > 0), .3)
        add((y - 108.5 + .10 * ax), tor, .3)
        add((y - 100.5), tor, .6)
        add((y - 84.5 - .85 * (ax - 4)), ~arm & (y > 80) & (y < 97), .2)
        for q in (72.0, 53.5, 46.5, 24.0, 11.5):
            add(y - q, ~arm, .3)
        add((ax - 6.6 - .03 * (y - 60)), leg & (z > 0) & (y > 53.5) & (y < 72), .7)
        add((ax - 13.5 + .02 * (y - 30)), leg & (z > 0) & (y > 24) & (y < 46.5), .7)
        if style == "plates":
            add((ax - 9.5), tor & (y > 108) & (y < 124), .5)
            add((y - 133.5 - .35 * (ax - 8)), tor & (z > 0) & (ax < 15), .6)
    B = np.zeros_like(x)

    def band(t, a, c, n, where):
        nonlocal B
        k = np.where(where & (t > a) & (t < c), 1 + (t - a) / (c - a) * n, 0)
        B = np.maximum(B, k.astype(np.float32))

    if joints > 0:
        if p.part == "head":
            band(y - .30 * (z - 3), 143.6, 146.8, 4, p.head > -1)
        else:
            arm = p.arm > .5
            band(p.t, 22.5, 28.5, 5, arm)
            band(p.t, 46.0, 49.0, 3, arm)
            band(y, 46.5, 53.5, 5, ~arm)
            band(y, 8.8, 11.5, 2, ~arm)
    return D, B


def _plate(p, name):
    """Centimetres inside the edge of a face plate (negative outside)"""
    x, y, z, ax = p.x, p.y, p.z, p.ax
    shell = np.minimum(z - 5.4 - .10 * (y - 157), np.minimum(y - 150.4 + .0 * z, 169.2 - y))  # the front of the head
    if name == "temple":
        return np.where(ax > 5, 1.05 - np.hypot(z - 7.4, y - 162.4), -9)
    if name.startswith("half"):
        s = x if name == "half_left" else -x
        edge = s - np.interp(y, [148, 152, 155.5, 158, 160.5, 163, 166, 170], [2.2, 2.6, 3.0, 1.25, .9, 1.3, 2.0, 1.4])  # beside the mouth and the nose, not a straight cut
        return np.minimum(edge, shell)
    if name == "jaw":
        return np.minimum(np.minimum(152.2 + .42 * np.maximum(ax - 2.4, 0) - y, z - 3.2), y - 147.6)
    if name == "brow":
        return np.minimum(np.minimum(y - 162.6 - .06 * ax, 168.6 - y), 6.0 - ax)
    if name == "cheeks":
        return np.minimum(np.minimum(ax - 3.3 - .35 * np.maximum(155.0 - y, 0), 158.0 + .10 * ax - y), np.minimum(y - 151.6, z - 6.2))
    return shell


# ---------------------------------------------------------------- light on the skin: runes and circuits
def _glyphs(rng, n=36, s=64):
    """Signs of an invented script: a few straight strokes on a small grid"""
    out = []
    pts = [(x, y) for x in (16, 32, 48) for y in (8, 24, 40, 56)]
    for _ in range(n):
        im = np.zeros((s, s), np.uint8)
        x = int(rng.choice((16, 32, 48)))
        cv2.line(im, (x, 8), (x, 56), 255, 4, cv2.LINE_AA)
        for _ in range(int(rng.integers(2, 5))):
            a = pts[int(rng.integers(12))]
            c = pts[int(rng.integers(12))]
            if a != c and (a[0] != c[0]):
                cv2.line(im, a, c, 255, 4, cv2.LINE_AA)
        if rng.random() < .3:
            cv2.circle(im, pts[int(rng.integers(12))], 5, 255, -1, cv2.LINE_AA)
        out.append(im)
    return out


@functools.lru_cache(maxsize=4)
def _sheet(kind, seed):
    """A square picture (0..1) that repeats; 16 cm wide"""
    rng = np.random.default_rng(seed + 77)
    S = 1024
    im = np.zeros((S, S), np.uint8)
    if kind == "runes":
        g = _glyphs(rng)
        for i in range(8):
            for j in range(8):
                im[i * 128 + 8:i * 128 + 120, j * 128 + 8:j * 128 + 120] = cv2.resize(g[int(rng.integers(len(g)))], (112, 112), interpolation=cv2.INTER_AREA)
    else:
        big = np.zeros((S * 3, S * 3), np.uint8)
        for _ in range(110):  # traces run straight, bend by 45 degrees and end in a pad
            x, y = (int(q) * 32 + 16 for q in rng.integers(0, 32, 2))
            d = int(rng.integers(4)) * 2
            P = [(x, y)]
            for _ in range(int(rng.integers(2, 5))):
                L = int(rng.integers(1, 7)) * 32
                dx, dy = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)][d % 8]
                x, y = x + dx * L, y + dy * L
                P.append((x, y))
                d += int(rng.choice((-1, 1)))
            for ox in range(3):
                for oy in range(3):
                    Q = np.array(P) + [ox * S, oy * S]
                    cv2.polylines(big, [Q.astype(np.int32)], False, 255, 5, cv2.LINE_AA)
                    for e in (Q[0], Q[-1]):
                        cv2.circle(big, tuple(int(v) for v in e), 13, 255, 5, cv2.LINE_AA)
        im = big[S:2 * S, S:2 * S]
    return im.astype(np.float32) / 255


def _drawn(p, kind, amount, size, zoom, seed):
    """Runes in columns or circuits in fields, as a picture of light (uint8)"""
    b = lambda a: up(a, size)
    y, ax = p.y, p.ax
    ang = np.arctan2(p.x, np.maximum(np.abs(p.z + 1.0), .1) * np.sign(p.z + 1.0) + 1e-6)
    U = np.where(p.head > .5, ang * 7.6, ang * 12.0)
    U = np.where(p.arm > .5, p.turn * 4.2 * np.sign(p.x), U)
    V = np.where(p.arm > .5, -p.t, y)
    legs = p.leg > .5
    U = np.where(legs, np.arctan2(p.ax - 10.5, p.z + 1.5) * 6.5 * np.sign(p.x), U)
    U, V = U.astype(np.float32), V.astype(np.float32)
    op = openings(p)
    if kind == "runes":
        cell = 2.0 * zoom
        col = np.zeros_like(U)

        def line(u0, where, k=1.0):
            nonlocal col
            col = np.maximum(col, np.where(where, (np.abs(U - u0 * np.sign(p.x)) < cell * .47) * k, 0))

        h = p.head > .5
        line(4.4 * 1.05, h & (y > 150) & (y < 157.6))
        line(0, h & (y > 163.2) & (y < 167.2))
        t = ~h & ~(p.arm > .5) & ~legs
        line(cell * .5 + .2, t & (p.z > 0) & (y > 112) & (y < 136), 1 if amount > .25 else 0)
        line(5.5, t & (p.z < 0) & (y > 100) & (y < 142), 1 if amount > .4 else 0)
        line(0, (p.arm > .5) & (p.t > 4) & (p.t < 47), 1)
        line(6.4, (p.arm > .5) & (p.t > 24) & (p.t < 46), 1 if amount > .6 else 0)
        line(3.2, legs & (y > 14) & (y < 78), 1 if amount > .5 else 0)
        c0 = np.where(np.abs(U) > .01, U, 0)
        off = np.float32(0)
        # centre every glyph in its column
        uu = np.zeros_like(U)
        for u0, m in ((4.4 * 1.05, h & (y < 158)), (0, h & (y >= 158)), (cell * .5 + .2, t & (p.z > 0)), (5.5, t & (p.z <= 0)), (3.2, legs)):
            uu = np.where(m, c0 - u0 * np.sign(p.x), uu)
        uu = np.where(p.arm > .5, np.where(np.abs(np.abs(U) - 6.4) < cell * .5, U - 6.4 * np.sign(p.x), U), uu)
        mu = (uu / cell + .5 + 3 + (p.x > 0) * 2 + p.head * 1 + (p.arm > .5) * 3 + off) / 8
        mv = -V / cell / 8
        field = col.astype(np.float32)
    else:
        cell = 14.0 * zoom
        mu, mv = np.abs(U) / cell, -V / cell
        f = p.fbm(.11, seed + 2)
        lim = .32 - .55 * amount
        field = np.float32(step(lim, lim + .06, f) * np.where(p.head > .5, step(3.2, 4.6, ax) + step(163, 165, y), 1))
    img = _sheet(kind, seed)
    S = img.shape[0]
    MU, MV, F = b(np.float32(mu)), b(np.float32(mv)), b(field * op)
    out = cv2.remap(img, np.float32((MU % 1.0) * S), np.float32((MV % 1.0) * S), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * np.clip(F, 0, 1)
    soft = cv2.GaussianBlur(out, (0, 0), size / 700)
    return np.uint8(np.clip(out + .35 * soft, 0, 1) * 255)


# ---------------------------------------------------------------- gills
def _gills(p, size, amount):
    """Four slits on each side of the neck: (height in micrometres, how red, how dark)"""
    q = p.y - 148.2 + .30 * (p.z - 1.5) - .05 * (p.z - 1.5) ** 2  # a little bent, falling to the front
    along = p.z - 1.4
    P = 1.45
    t = q / P + 2.0
    k = np.floor(t)
    on = ((k >= 0) & (k < 4)) * step(3.6, 2.4, np.abs(along + .35 * (k - 1.5))) * step(3.2, 4.0, p.ax) * (p.ax < 8.5) * step(139, 142, p.y)
    f = t - k
    a, F = up(np.float32(on), size), up(np.float32(np.where(on > 0, f, .5)), size)
    slit = np.exp(-((F - .30) / .13) ** 2) * a
    flap = K_step(.34, .52, F) * (1 - K_step(.62, 1.0, F)) * a
    return np.float32(amount * (-1900 * slit + 1500 * flap)), np.float32(slit), np.float32(np.exp(-((F - .27) / .24) ** 2) * a)


def K_step(a, c, x):
    t = np.clip((x - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- everything together
def _mix(a, c, t):
    return tuple(float(x * (1 - t) + y * t) for x, y in zip(a, c))


def colours(ch, kind):
    """The two colours of a surface: chosen, or taken from the skin"""
    from ..skin import paint, pigment

    v = ch.values
    m, b, tint = paint.tone(ch)
    skin = tuple(float(q) for q in np.clip(np.asarray(pigment.rgb(m, b)).ravel() * tint, .003, .9))
    c = v["fantasy.skin_color"]
    c1 = tuple(linear(c)) if c else {"metal": (.56, .57, .58), "crystal": _mix(skin, (.35, .62, .85), .45), "bark": _mix(skin, (.13, .085, .05), .35), "bandages": (.36, .285, .185)}.get(kind, skin)
    if kind in ("scales", "fine_scales"):  # horn over dark skin: duller and darker than bare skin of the same name
        grey = .3 * c1[0] + .6 * c1[1] + .1 * c1[2]
        c1 = tuple(.66 * (.68 * q + .32 * grey) for q in c1)
    d = v["fantasy.skin_color2"]
    c2 = tuple(linear(d)) if d else {"scales": tuple(q * .30 for q in c1), "fine_scales": tuple(q * .34 for q in c1), "fur": tuple(q * .55 for q in c1), "stone": tuple(min(q * 1.5 + .03, .8) for q in c1), "bark": _mix(c1, (.10, .16, .045), .65),
                                     "crystal": (.86, .94, .98), "metal": (.10, .10, .11)}.get(kind, c1)
    return c1, c2


def coat_colour(ch, p, part, earless=False):
    """Colour of the fur (linear light) on a grid of 512 over one skin picture"""
    from . import fur

    q = place(part, 512, earless) if p.C != 512 else p
    out = np.full((512, 512, 3), .1, np.float32)
    m = cv2.dilate(q.A.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out[m] = fur.undercoat(ch, q.P[m], q.N[m])
    return out


def folds(ch):
    from . import creature

    return {n: float(ch.values.get("fantasy." + n, 0) or 0) if n != "beast_nose" else creature.padded(ch.values) for n in creature.FOLDS}


def needed(ch):
    v = ch.values
    return any(q > 0 for q in folds(ch).values()) or v["fantasy.hide"] > 0 or v["fantasy.warts"] > 0 or v["fantasy.shading"] > 0 or v["fantasy.growth"] != "none" or v["fantasy.skull_side"] != "none" or v["fantasy.skin"] != "none" and v["fantasy.skin_amount"] > 0 or v["fantasy.markings"] != "none" or v["fantasy.glow"] != "none" and v["fantasy.glow_amount"] > 0 or v["fantasy.panels"] > 0 or v["cyber.joints"] > 0 or v["cyber.arms"] != "none" or v["cyber.legs"] != "none" or v["fantasy.gills"] > 0 or v["face_plate.style"] != "none"


def apply(ch, scene, tier, opts):
    from . import parts

    roots = parts.roots(ch)
    if not (needed(ch) or roots):
        return
    for part in ("head", "body"):
        mat = scene.materials.get("skin_" + part)
        if mat is None or "base_color" not in mat.maps or "roughness" not in mat.maps:
            continue
        if part == "body" and not needed(ch) and all(r["part"] == "head" for r in roots):
            continue
        _one(ch, scene, mat, part, roots)


def _one(ch, scene, mat, part, roots):
    from . import panels

    v, T = ch.values, scene.textures
    rgb = np.array(T[mat.maps["base_color"]].data)
    rough = np.array(T[mat.maps["roughness"]].data)
    S = rgb.shape[0]
    rough = rough if rough.shape[0] == S else cv2.resize(rough, (S, S))
    earless = v["fantasy.no_ears"] > .5 and part == "head"
    p = place(part, min(S, 1024), earless)
    C = p.C
    from ..skin import micro

    mask = micro.coverage(atlas(part, min(2048, max(S, 512))), S)
    mask = np.asarray(mask, bool)
    h, keep = np.zeros((S, S), np.float32), np.ones((S, S), np.float32)
    metal = np.zeros((S, S), np.uint8)
    if "metallic" in mat.maps:
        metal[:] = cv2.resize(np.asarray(T[mat.maps["metallic"]].data), (S, S))
    seed = int(ch.rng("fantasy skin", 0).integers(1, 4000))
    P3 = (p.x, p.y, p.z)
    kind, amount, k = v["fantasy.skin"], float(v["fantasy.skin_amount"]), float(v["fantasy.skin_size"])
    zoom = float(2.0 ** (k * 1.1))
    relief = float(v["fantasy.skin_relief"])
    shown = 0.0
    if v["fantasy.shading"] > 0:
        from . import water

        bare = colours(ch, "none")[0]
        water.shade(p, mask, float(v["fantasy.shading"]), linear(v["fantasy.shading_color"]) if v["fantasy.shading_color"] else np.array(bare) * [.26, .33, .38], bare, seed, rgb, keep)
        if part == "head":
            water.dry_lips(p, S, float(v["fantasy.shading"]), rough)
    if v["fantasy.markings"] == "flecks":
        from . import water

        bare = colours(ch, "none")[0]
        water.spots(p, mask, float(v["fantasy.markings_amount"]), linear(v["fantasy.markings_color"]) if v["fantasy.markings_color"] else np.array(bare) * [.28, .27, .27], bare, seed, rgb)
    if kind != "none" and amount > 0 and v["fantasy.skin_area"] == "rise" and kind in ("scales", "fine_scales"):
        from . import water

        water.rise(p, mask, _plates(), ("large" if k > .25 else "fine") + ("_earless" if earless else ""), water.rows(p, amount, seed), amount, zoom, linear(v["fantasy.skin_color"]) if v["fantasy.skin_color"] else np.array(colours(ch, "none")[0]) * [.5, .56, .58], seed, relief, rgb, rough, h, keep)
    elif kind != "none" and amount > 0:
        c1, c2 = colours(ch, kind)
        from . import fur

        # hairs and scales reach the rims of the lids and the line where the lips meet
        f = cover(p, v["fantasy.skin_area"], amount, seed, kind in ("metal", "stone", "bark", "crystal"), fur.openings(p) if kind in ("fur", "scales", "fine_scales") else None) if kind != "rotten" else np.float32(cover(p, v["fantasy.skin_area"], 1.0, seed) * amount)
        if part == "head" and v["fantasy.snout"] > .3:
            from . import creature

            f = np.float32(f * step(1.05, 1.5, creature.nostril(p.P)))
        if kind == "fur" and part == "head" and fur.kind(ch) in fur.SKIN_FACE:
            f = np.float32(f * fur.framed(p.P))
        shown = float(f[p.A.mask].mean())
        c1, c2 = np.array(c1, np.float64), np.array(c2, np.float64)
        if kind == "fur":  # the hairs come from fur.py and take their colour from this picture
            z = fur.lay(ch, 2 if scene.meta.get("real_time") else scene.tier, part, earless, f, mask, rgb, rough, keep) if shown > 1e-4 else None  # level 1 for engines has no strands above the skin: its hairs are drawn
            h = h if z is None else h + z
        elif kind == "scales":
            bare = cv2.GaussianBlur(cv2.dilate(f, np.ones((49, 49), np.uint8)), (0, 0), 7)  # bare skin round eyes and mouth has the same dull colour
            K.stain(np.float32(.88 * bare), .60 * c1, rgb)
            z = _plates()
            n = ("large" if k > .25 else "fine") + ("_earless" if earless else "")
            rnd = p.fbm(.21, seed + 5) + .4 * p.fbm(.7, seed + 6)
            back = step(.35, -.5, p.N[..., 2]) * (1 - p.arm) + p.arm * step(.3, -.6, np.cos(p.turn))
            dark = np.float32(np.clip(.85 * back * (1 - p.head) + p.head * step(9, 0, p.z) * .8 + .9 * step(.04, .34, rnd), 0, 1))
            light = underside(p) * .75
            near = z[f"{n}_{part}"]
            first, many = near[..., 0].ravel(), len(z[n + "_r"])
            once = [np.float32(cv2.resize(q, near.shape[1::-1], interpolation=cv2.INTER_AREA)).ravel() for q in (dark, np.float32(light))]  # every scale has one colour
            count = np.bincount(first, minlength=many)
            once = [np.where(count > 0, np.bincount(first, q, many) / np.maximum(count, 1), -1).astype(np.float32) for q in once]
            K.plates(*P3, mask, near, z[n + "_P"].astype(np.float64), z[n + "_r"].astype(np.float64), z[n + "_N"].astype(np.float64), z[n + "_d"].astype(np.float64), f, dark, np.float32(light), *once, c1, c2, seed, relief, rgb, rough, h, keep)
            if v["fantasy.sheen"] > 0:  # the colour of the scale itself shines, uneven, not between the scales
                q = up(np.float32(f * (.55 + .6 * p.fbm(.5, seed + 12)) * (1 - .55 * underside(p))), S) * (keep < .35)
                metal[:] = np.maximum(metal, np.uint8(np.clip(q * float(v["fantasy.sheen"]) * .85, 0, 1) * 255))
        elif kind == "rotten":
            from . import decay

            decay.apply(p, mask, np.minimum(f / max(amount, .05), 1), amount, seed, relief, rgb, rough, h, keep)
        elif kind == "bandages":
            from . import wraps

            shown = wraps.apply(p, S, mask, c1, cover(p, v["fantasy.skin_area"], amount, seed, opened=1.0), seed, relief, rgb, rough, h, keep)
        else:
            K.solid(*P3, mask, f, MODE[kind], zoom, c1, c2, seed, relief, rgb, rough, metal, h, keep)
    if (v["fantasy.hide"] > 0 or v["fantasy.warts"] > 0) and shown < .5:
        from . import leather

        leather.apply(p, mask, float(v["fantasy.hide"]), float(v["fantasy.warts"]), seed, rgb, rough, h, keep)
    if kind not in ("none", "rotten", "fur", "scales", "fine_scales", "bandages") and amount > 0 and part == "head":  # lips
        q = np.float32(step(-2.4, .6, p.A["lip_s"]) * min(shown * 1.6, 1.0) * .86)
        K.stain(q, .55 * np.array(c1) + .12 * np.array(c2), rgb)
        if kind in ("stone", "bark"):  # dry, not painted
            q = up(q, S)
            rough[:] = np.uint8(rough * (1 - q) + 150 * q)
    if part == "head":
        from . import creature

        for q, c, r in creature.leather(ch, p):
            K.stain(q, c, rgb)
            q = up(q, S)
            rough[:] = np.uint8(rough * (1 - q) + 255 * r * q)
        from . import manyeyes

        manyeyes.sockets(ch, p, S, rgb, rough, h)
    if part == "body" and panels.body_wanted(ch):  # the shells themselves are objects, see panels.py
        panels.under_body(p, S, v["cyber.arms"], v["cyber.legs"], panels.whole(ch), rgb, rough, metal, h, keep, seed)
    for r in roots:
        if r["part"] == part and r.get("early"):
            _root(p, r, S, rgb, h, rough)
    if part == "head" and panels.head_style(ch) != "none":
        panels.under(p, S, panels.head_style(ch), rgb, rough, metal, h, keep, seed)
    if v["fantasy.markings"] not in ("none", "flecks") and kind != "fur":  # fur is painted hair by hair
        m, phase, w = pattern(p, v["fantasy.markings"])
        c = v["fantasy.markings_color"]
        K.marks(*P3, phase, np.float32(w * v["fantasy.markings_amount"]), mask, m, np.array(linear(c) if c else (.020, .014, .011), np.float64), seed, rgb)
    if v["fantasy.gills"] > 0 and part in ("head", "body"):
        from . import water

        gh, inner, edge = water.gills(p, S, float(v["fantasy.gills"]), seed)
        h += gh
        inner = np.minimum(inner * min(float(v["fantasy.gills"]), 1.2), 1)
        on = np.nonzero((inner > .004) | (edge > .004))
        for i, (deep, warm) in enumerate(((.16, 1.06), (.075, .95), (.07, .93))):  # soft folds: flesh in the depth, the edge a little warmer
            o = K.LUT[rgb[..., i][on]]
            q = o * (1 - .90 * inner[on]) + o * deep * .90 * inner[on]
            rgb[..., i][on] = np.uint8(np.clip(_srgb(q * (1 + (warm - 1) * edge[on])), 0, 1) * 255 + .5)
        rough[:] = np.uint8(rough * (1 - .25 * inner))
    if (v["fantasy.panels"] > 0 or v["cyber.joints"] > 0) and not panels.whole(ch):
        D, B = seams(p, v["fantasy.panel_style"], v["cyber.joints"], v["fantasy.panels"])
        if v["fantasy.panels"] <= 0:
            D[:] = 99
        op = openings(p)
        D = np.where(op > .3, D, 99).astype(np.float32)
        heavy = v["fantasy.panel_style"] == "plates"
        K.lines(D, B, mask, .052 if heavy else .030, 620.0 if heavy else 560.0, 1.0 if heavy else .35, np.array((.045, .046, .05)), rgb, rough, metal, h, keep)
    if v["fantasy.glow"] != "none" and v["fantasy.glow_amount"] > 0:
        _light(ch, scene, mat, p, part, S, mask, seed, zoom, rgb, h)
    for r in roots:
        if r["part"] == part and not r.get("early"):
            _root(p, r, S, rgb, h, rough)
    if part == "head" and any(q > 0 for q in folds(ch).values()):
        from . import creature

        h += up(creature.relief(p, folds(ch)), S)
    from . import growth, halfskull

    growth.apply(ch, p, S, mask, seed, mat, rgb, rough, h, keep)
    if part == "head" and halfskull.side(v):
        halfskull.paint_skin(p, S, halfskull.side(v), mask, seed, rgb, rough, h, keep)
    # ---- back into the scene
    o, i = _bleed(part, S)
    for a in (rgb, rough, metal):
        q = a.reshape(S * S, -1)
        q[o] = q[i]
    T[mat.maps["base_color"]].data = rgb
    T[mat.maps["roughness"]].data = rough
    if metal.any():
        mat.maps["metallic"] = scene.add_texture(mat.name + "_metallic", metal, "data")
    if "displacement" in mat.maps:
        t = T[mat.maps["displacement"]]
        old = (np.asarray(t.data, np.float32) / 65535 - .5) * mat.params["displacement_scale"] * 1e6
        old = up(old, S) * keep + h
        m = float(max(np.abs(old[mask]).max(), 1.0)) * 2.002
        d = np.clip(old / m + .5, 0, 1)
        d[~mask] = .5
        d = (d * 65535 + .5).astype(np.uint16)
        q = d.reshape(-1)
        q[o] = q[i]
        t.data, mat.params["displacement_scale"] = d, m * 1e-6
    elif "normal" in mat.maps:
        t = T[mat.maps["normal"]]
        n = np.empty((S, S, 3), np.uint8)
        _normals(h, atlas(part, min(2048, max(S, 512)))["J"], mask, n)
        a = np.asarray(t.data)
        a = a if a.shape[0] == S else cv2.resize(a, (S, S))
        K_add(a, n, keep, n)
        q = n.reshape(S * S, 3)
        q[o] = q[i]
        t.data = n
    if v["fantasy.shading"] > 0 and "sss_radius" in mat.params:  # cold blood: hardly any red glow
        mat.params["sss_radius"] = tuple(float(q) * (1 - k * min(float(v["fantasy.shading"]), 1.0)) for q, k in zip(mat.params["sss_radius"], (.55, .15, 0)))
    hide = float(np.clip(.35 * v["fantasy.folds"] + .45 * v["fantasy.hide"], 0, .6))  # thick leather lets less light through than the skin of a human
    if hide > 0 and "sss_radius" in mat.params:
        mat.params["sss_radius"] = tuple(float(q) * (1 - hide) for q in mat.params["sss_radius"])
    if shown > .02:
        s = 1 - shown * (1 - SCATTER.get(kind, 1.0))
        if s < .06:
            mat.params["sss_weight"] = 0.0
        elif "sss_radius" in mat.params:
            mat.params["sss_radius"] = tuple(float(q) * s for q in mat.params["sss_radius"])
        if kind == "metal":
            mat.params.update(coat=.0)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


import numba as nb  # noqa: E402


@nb.njit(cache=True, parallel=True)
def K_add(a, b, keep, out):
    """Two normal maps laid on top of each other; the first fades to `keep`"""
    for y in nb.prange(a.shape[0]):
        for x in range(a.shape[1]):
            az, bz = max(a[y, x, 2] / 127.5 - 1, .05), max(b[y, x, 2] / 127.5 - 1, .05)
            k = keep[y, x]
            nx = (a[y, x, 0] / 127.5 - 1.00392) / az * k + (b[y, x, 0] / 127.5 - 1.00392) / bz
            ny = (a[y, x, 1] / 127.5 - 1.00392) / az * k + (b[y, x, 1] / 127.5 - 1.00392) / bz
            q = 1 / np.sqrt(nx * nx + ny * ny + 1)
            out[y, x, 0] = int(min(max((nx * q * .5 + .5) * 255 + .5, 0), 255))
            out[y, x, 1] = int(min(max((ny * q * .5 + .5) * 255 + .5, 0), 255))
            out[y, x, 2] = int(min(max((q * .5 + .5) * 255 + .5, 0), 255))


def _rim(p, edge, inside, S, rgb):
    """Irritated skin around the socket of a machine limb"""
    e = up(np.float32(edge * (inside < .5)), S)[..., None]
    if e.max() <= 0:
        return
    rgb[:] = np.uint8(rgb * (1 - e * np.array([.12, .38, .36])))


def _root(p, r, S, rgb, h, rough):
    """Skin around something that grows out of the head: swollen, darker, dry and cracked at the edge"""
    q = np.minimum(*(np.linalg.norm(p.P - np.asarray(r["at"], np.float32) * [s, 1, 1], axis=-1) for s in ((1, -1) if r.get("both", True) else (1, 1)))) / r["radius"]
    n = p.fbm(1.7, 31) * .22
    d = up(np.float32(q + n), S)
    w = np.float32(1 - K_step(1.0, 1.85, d))
    if w.max() <= 0:
        return
    tone = np.array(r.get("tone", (.45, .32, .30)), np.float32)
    k = 1 - w[..., None] * (1 - tone)
    rgb[:] = np.uint8(rgb * k)
    fine = up(p.fbm(3.2, 32), S)
    h += w * (900 * fine)
    rough[:] = np.uint8(np.clip(rough + 45.0 * w, 0, 255))


def _light(ch, scene, mat, p, part, S, mask, seed, zoom, rgb, h):
    v = ch.values
    name, amount = v["fantasy.glow"], float(v["fantasy.glow_amount"])
    G = min(S, 4096 if part == "head" and S > 4096 else S)
    col = np.array(linear(v["fantasy.glow_color"] or "#45d6ff"), np.float64)
    if name in ("runes", "circuits"):
        L = _drawn(p, name, amount, G, zoom, seed % 97)
    else:
        L = np.zeros((G, G), np.uint8)
        op = openings(p)
        if name == "spots":  # rows of light along the sides
            w = p.head * (step(3.4, 5.0, p.ax) * step(150, 154, p.y) + step(162.5, 165, p.y)) + (1 - p.head) * (step(.75, .2, np.abs(p.N[..., 2])) * .9 + .5 * step(0, -.6, p.N[..., 2]))
            c = np.float32(np.clip(w, 0, 1) * op * step(-.25 - .2 * amount, .15 - .3 * amount, p.fbm(.25, seed)))
        else:
            c = np.float32((.12 + .95 * amount) * op)
        K.glow(p.x, p.y, p.z, mask, c, {"veins": 0, "cracks": 1, "spots": 2}[name], zoom, seed, L)
    if not L.any():
        return
    K.burn(L, col, rgb, h, {"cracks": 700.0, "runes": 160.0, "circuits": 60.0}.get(name, 0.0))
    e = np.empty((G, G, 3), np.uint8)
    q = np.arange(256) / 255.0
    for i in range(3):  # the hottest places turn paler
        e[..., i] = np.uint8(_srgb(col[i] * q ** 1.3 + (1 - col[i]) * .55 * np.clip(q - .72, 0, 1) / .28 * q) * 255 + .5)[L]
    mat.maps["emission"] = scene.add_texture(mat.name + "_emission", e)
    mat.params.update(emission_color=(1.0, 1.0, 1.0), emission_strength=float(2.0 * v["fantasy.glow_strength"]))
