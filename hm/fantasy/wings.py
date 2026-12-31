"""Wings that grow out of the shoulder blades: feathers one by one, or the clear film of insects.

    apply(ch, scene, tier, opts)    adds the mesh fantasy_wings with its own picture

Feathers: a wing is a curved sheet with places (u outwards, w up, n away from the back) in centimetres, see _Sheet. Along its leading edge stand rows of single feathers:
flight feathers, then greater, median and lesser coverts on both faces, over an arm covered with down. Every feather is a strip of its own, cambered, turned a little about
its shaft so that neighbours lie like roof tiles, and slightly out of order. The picture holds 8 flight feathers and 6 coverts with split vanes, a quill and down.
Insect wings: long veins that sweep to the trailing edge, ladders and polygons of cross veins between them, a dark cell near the tip, a torn margin.
Everything hangs on the skin of the shoulder blade (constant weights), so it stays stiff and follows the blade.
"""
from __future__ import annotations

import cv2
import numpy as np
import scipy.sparse as sp

from .. import geom, model
from ..scene import Material, Mesh
from .sculpt import step

STYLES = ("feather", "dragonfly", "lacewing")
#            flights (across, along), coverts, share of the coverts, rows of small ones on the arm, points round the arm
DETAIL = {1: ((6, 22), (4, 7), 1.0, 5, 16), 2: ((3, 11), (2, 4), .85, 4, 10), 3: ((2, 5), (1, 2), .62, 4, 8), 4: ((1, 3), (1, 1), .55, 2, 5)}
PLUMAGE = {"ivory": ((.77, .735, .665), (.40, .33, .25), .30, .0), "tawny": ((.52, .37, .22), (.13, .08, .045), .55, .55), "dove": ((.42, .41, .40), (.12, .115, .12), .55, .12), "eagle": ((.15, .095, .058), (.045, .030, .021), .5, .25)}


def _lin(c):
    q = np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(q <= .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4)


def _u8(c):
    c = np.clip(c, 0, 1)
    return np.uint8(np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055) * 255 + .5)


def _noise1(rng, x, f):
    """Smooth noise along x (any shape), -1..1"""
    q = np.asarray(x) * f
    t = rng.uniform(-1, 1, 4099)
    i = np.floor(q).astype(int)
    a = q - i
    a = a * a * (3 - 2 * a)
    return t[i % 4099] * (1 - a) + t[(i + 1) % 4099] * a


# ---------------------------------------------------------------- the picture of feathers
def _feather(h, w, L, W, kind, pal, rng, wear):
    """colour, alpha, height (cm), roughness of one feather L x 2 W centimetres; the quill is at the bottom"""
    base, dark, tipped, bars = pal
    base, dark = np.array(base), np.array(dark)
    y = np.broadcast_to(((np.arange(h) + .5) / h)[::-1, None], (h, w))
    x = np.broadcast_to(((np.arange(w) + .5) / w * 2 - 1)[None], (h, w))
    flight = kind != "covert"
    s0 = {"primary": -.42, "secondary": -.16, "covert": 0.0}[kind] + .03 * rng.normal()
    s = s0 * (1 - .55 * y ** 2) + .05 * np.sin(2.2 * y + rng.uniform(0, 6))
    dx = (x - s) * W
    ad, right = np.abs(dx), dx > 0
    # vanes: how wide on both sides along the feather
    if flight:
        grow = step(.045, .16, y)
        end = np.sqrt(np.clip(1 - np.clip((y - .80) / .195, 0, 1) ** (2.0 if kind == "secondary" else 1.7), 0, 1))
        notch = 1 - (.30 * step(.42, .62, y) if kind == "primary" else 0)
        wide = np.where(right, (.96 - s) * notch, (s + .96) * (1 - (.25 * step(.5, .8, y) if kind == "primary" else 0))) * W * grow * end
    else:
        wide = np.where(right, .93 - s, s + .93) * W * step(-.02, .30, y) ** .7 * np.sqrt(np.clip(1 - np.clip((y - .52) / .47, 0, 1) ** 2.3, 0, 1))
    slope = 1.25 if flight else 1.0
    t = y * L - ad * slope  # one barb = one t
    side = np.where(right, 0.0, 517.0)
    small = not flight and L < 12  # the little ones are soft: hardly a shaft, loose barbs
    down = step(.62 if small else .34 if not flight else .17, .16 if small else .10 if not flight else .07, y - .10 * np.clip(ad / W, 0, 1))
    rag = _noise1(rng, t + side, 7.0) * .035 + _noise1(rng, t + side, 1.6) * .03 + _noise1(rng, t + side, 28.0) * .03 + down * (.30 * _noise1(rng, t + side + ad * 1.5, 16.0) + .05)
    if small:  # soft fringe instead of a cut edge
        rag = rag + .10 * np.abs(_noise1(rng, t + side, 5.0)) + .12 * _noise1(rng, t + side + .6 * ad, 13.0)
    d = wide * (1 - np.clip(rag + .035, -.02, 1)) - ad
    px = 2 * W / w
    al = np.clip(d / (px * 1.6) + .5, 0, 1)
    for k in range(rng.poisson((5 if flight else 2.0) * (.6 + 1.6 * wear))):  # the vane parts between two barbs
        tk, sg, d0 = rng.uniform(.18, .96) * L, rng.random() < .62, rng.uniform(.05, .65)
        g = rng.uniform(.03, .11) * (1 + 1.6 * wear) * (L / 40) ** .5 * np.clip(ad / np.maximum(wide, .05) - d0, 0, 1) / (1 - d0)
        al = np.minimum(al, np.where(right == sg, np.clip((np.abs(t - tk + .15 * ad * np.sin(tk)) - g) / (px * 2.0) + np.clip(1 - g / (px * 1.0), 0, 1), 0, 1), 1))
    al = al * (1 - down * .55 * (np.abs(_noise1(rng, t + side + .8 * ad, 11.0)) < .22) * np.clip(ad / W * 3, 0, 1))
    # colour: barbs in bundles, darker towards the tip, bars across, edges bleached by the sun
    f1, f2, f3 = _noise1(rng, t + side, 1.1), _noise1(rng, t + side, 5.0), _noise1(rng, t + side + .1 * ad, 19.0)
    m = np.clip(tipped * step(.45, 1.0, y + .10 * f1) * (1.1 if flight else .55) + .16 * f1 * tipped, 0, 1)
    if bars:
        b = np.sin((y * L + .35 * ad + .5 * f1) * 6.28 / (7.5 if flight else L / 2.6) + rng.uniform(0, 6))
        m = np.clip(m + bars * step(.25, .75, b) * step(.12, .3, y), 0, 1)
    if kind == "primary":
        m = np.clip(m + .25 * ~right * tipped, 0, 1)
    col = base[None, None] * (1 - m[..., None]) + dark[None, None] * m[..., None]
    f4 = _noise1(rng, t + side + .05 * ad, 37.0)  # the single barbs
    col = col * np.exp(.035 * f1 + .045 * f2 + .085 * f3 + .07 * f4 + rng.normal(0, .06) - .22 * down - (.10 * (1 - y) if not flight else 0))[..., None]
    col = col * np.exp(np.array([.045, 0, -.07]) * (rng.normal(.55 if not flight else 0, .55)))  # some are creamier than others
    if not flight:  # a warm cloud in the middle of the coverts
        col = col * (1 - (step(1.0, .25, ad / np.maximum(wide, .2)) * step(.25, .55, y) * step(1.02, .7, y))[..., None] * np.array([.05, .10, .19]) * rng.uniform(.2, 1.3))
    pale = step(.35, .0, d) * (.30 if m.mean() > .3 else .14)
    col = col * (1 - pale[..., None]) + (base * 1.15)[None, None] * pale[..., None]
    # shaft
    r = (.17 if flight else .022 if small else .050) * (1 - .86 * np.clip(y, 0, 1)) * (1.0 if y.size else 1)
    on = np.clip((r - ad) / px + .5, 0, 1) * (y < .985)
    al = np.maximum(al, on)
    horn = (np.array([.56, .47, .34]) * (1 - y[..., None]) ** 1.2 + np.array([.27, .215, .16]) * (1 - (1 - y[..., None]) ** 1.2)) * (1 - .6 * m[..., None]) + dark * .6 * m[..., None] if flight else col * (.88 if small else np.array([.78, .72, .63]))
    col = col * (1 - on[..., None]) + horn * on[..., None]
    H = .0022 * f1 + .0024 * f2 + .0024 * f3 + .0008 * f4 + np.sqrt(np.clip(r * r - ad * ad, 0, None)) * .9 - .05 * np.exp(-((ad - r) / .12) ** 2) * (ad > r)
    return col, al, H, .46 + .07 * f3 + .04 * f2 - .12 * on + .20 * down


def _colour(ch):
    rng = ch.rng("wings colour")
    name = ("ivory", "ivory", "ivory", "ivory", "ivory", "dove", "dove", "tawny")[int(rng.integers(8))]  # "an angel" makes people think of pale wings
    pal = PLUMAGE[name]
    c = ch.values["grown_wings.color"]
    if c:
        c = _lin(c)
        pal = (tuple(c), tuple(c * .36), .35, .0)
    return pal


def feather_picture(ch, S):
    from . import plumage

    pal, rng, wear = _colour(ch), ch.rng("wings picture"), float(ch.values["grown_wings.wear"])
    C, A, N, O = np.zeros((S, S, 3), np.uint8), np.zeros((S, S), np.uint8), np.full((S, S, 3), (128, 128, 255), np.uint8), np.full((S, S, 3), (255, 140, 0), np.uint8)
    w = S // 8

    def put(cx, y0, h, q, L, W):
        c, a, H, ro = q
        # colour bleeds under the edge, so that no dark rim shows when the picture shrinks
        k = max(w // 24, 2) * 2 + 1
        m = np.float32(a > .5)
        soft = cv2.blur(np.float32(c) * m[..., None], (k, k)) / np.maximum(cv2.blur(m, (k, k)), 1e-3)[..., None]
        far = (np.float32(c) * m[..., None]).sum((0, 1)) / max(m.sum(), 1)
        fill = np.where((cv2.blur(m, (k, k)) > .01)[..., None], soft, far)
        c = np.where((a > .5)[..., None], c, fill)
        H = cv2.GaussianBlur(np.float32(H), (0, 0), .7)
        gx, gy = np.gradient(H, axis=1) * w / (2 * W), -np.gradient(H, axis=0) * h / L
        n = 1 / np.sqrt(gx * gx + gy * gy + 1)
        s = slice(y0, y0 + h), slice(cx * w, cx * w + w)
        C[s], A[s] = _u8(c), np.uint8(np.clip(a, 0, 1) * 255)
        N[s] = np.uint8(np.stack([-gx * n, -gy * n, n], -1) * 127.5 + 127.5)
        O[s][..., 1] = np.uint8(np.clip(ro, .1, 1) * 255)

    for i in range(8):
        put(i, 0, S // 2, _feather(S // 2, w, 95 if i < 4 else 58, 4.4 if i < 4 else 5.0, "primary" if i < 4 else "secondary", pal, rng, wear), 95 if i < 4 else 58, 4.4 if i < 4 else 5.0)
    for i in range(14):
        y0 = S // 2 + (i // 8) * (S // 4)
        L, W = ((17, 3.0), (11, 2.5), (6.5, 2.0))[i % 3]
        q = _feather(S // 4, w, L, W, "covert", pal, rng, wear * .6) if i % 3 == 0 else plumage.covert(ch, S // 4, w, pal, rng)
        put(i % 8, y0, S // 4, q, L, W)
    y0, h = 3 * S // 4, S // 4
    U, V = np.meshgrid(np.linspace(0, 1, w), np.linspace(1, 0, h))
    put(6, y0, h, (np.array([.50, .42, .30])[None, None] * np.exp(.15 * _noise1(rng, V * 20 + U, 3.0) - .5 * V)[..., None], np.ones((h, w)), .0 * U, .38 + 0 * U), 10, 3)
    f = _noise1(rng, V * 60 + 2.2 * np.sin(U * 25), 3.0) * .5 + _noise1(rng, V * 60 + 4 * np.abs((U * 14) % 1 - .5), 1.5)
    put(7, y0, h, (np.array(pal[0])[None, None] * np.exp(.16 * f - .12)[..., None], np.ones((h, w)), .03 * f, .7 + 0 * U), 60, 8)
    return C, A, N, O


def _cell(i):
    """(x, y from below, width, height) in the picture: 0-7 flight feathers, 8-21 coverts, 22 quill, 23 down"""
    if i < 8:
        return i / 8, .5, 1 / 8, .5
    j = i - 8
    return (j % 8) / 8, .25 if j < 8 else 0.0, 1 / 8, .25


# ---------------------------------------------------------------- a wing of feathers
FOLDED = [(-1.0, -7.0), (2.5, .5), (8, 10), (14, 22), (20.5, 31.5), (27, 33.5), (32, 28), (35, 18), (36.5, 8)]
OPEN = [(-1.0, -5.0), (5, 2), (16, 11), (30, 23), (47, 33), (61, 37), (75, 37), (90, 32), (104, 24)]


class _Sheet:
    def __init__(self, root, side, spread, k):
        self.root, self.side, self.p, self.k = root, side, spread, k

    def __call__(self, u, w, n):
        """Metres. The sheet leaves the back, runs outwards and bends forward again at the hand; the long feathers swing away from the legs"""
        p = self.p
        z = -(1.0 + (.62 - .30 * p) * u - (.0068 - .0050 * p) * u * u) - .050 * np.clip(-w - 10, 0, None) + .0011 * np.clip(-w - 10, 0, 70) ** 2 * (1 - p)
        return self.root + np.stack([self.side * (u + .10 * n), w - .02 * n, z - n], -1) * .01 * self.k


def _edge(spread):
    from .creature import smooth_curve

    P = np.array(FOLDED) * (1 - spread) + np.array(OPEN) * spread
    P = np.asarray(smooth_curve(np.c_[P, np.zeros(len(P))], 12))[:, :2]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.linspace(0, s[-1], 240)
    P = np.stack([np.interp(q, s, P[:, i]) for i in range(2)], 1)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    return P, np.stack([T[:, 1], -T[:, 0]], 1), s[-1]  # points, inwards (below the arm), length


def _strip(sheet, base, ang, L, W, n0, rise, roll, camber, curl, bend, cell, nx, ny, taper, flip=1):
    """One feather. base (u, w), ang: direction in the sheet, all in centimetres and degrees"""
    y = np.linspace(0, 1, ny + 1)
    x = np.linspace(-1, 1, nx + 1)
    Y, X = np.meshgrid(y, x, indexing="ij")
    env = np.ones_like(y) if taper <= 0 or ny < 5 else np.clip(np.where(y > .80, np.sqrt(np.clip(1 - ((y - .80) / .24) ** 2, .12, 1)), 1) * np.clip(.35 + y * 6, 0, 1), 0, 1)
    X = X * env[:, None]
    a = np.radians(ang + bend * y)
    d = np.stack([np.cos(a), np.sin(a)], 1)
    mid = np.asarray(base) + np.concatenate([[[0, 0]], np.cumsum((d[1:] + d[:-1]) * .5, 0)]) * L / ny
    P = mid[:, None] + X[..., None] * W * np.stack([-d[:, 1], d[:, 0]], 1)[:, None]
    h = n0 + rise * np.minimum(Y * 1.4, 1) + np.tan(np.radians(roll)) * X * W - camber * W * X * X + curl * L * Y ** 2.4
    V = sheet(P[..., 0], P[..., 1], flip * h).reshape(-1, 3)
    cx, cy, cw, ch_ = _cell(cell)
    uv = np.stack([cx + cw * (.5 + .485 * X * sheet.side * 1.0), cy + ch_ * (.006 + .988 * Y)], -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    i, j = i.ravel(), j.ravel()
    q = nx + 1
    F = np.stack([i * q + j, i * q + j + 1, (i + 1) * q + j + 1, (i + 1) * q + j], 1)
    return V, F if flip * sheet.side > 0 else F[:, ::-1], uv


def _arm_height(d, thick):
    """How far the covered arm stands out of the sheet, d centimetres below the leading edge"""
    return thick * np.sqrt(np.clip(1 - ((np.minimum(d, 7.0) - 3.2) / 3.9) ** 2, .02, 1)) * (1 - .75 * step(5.0, 11.0, d)) + .25


def feather_wing(ch, tier, side, root):
    from . import parts

    v = ch.values
    rng, order = ch.rng("wings feathers", int(side > 0)), ch.rng("wings order")
    spread = float(np.clip(v["grown_wings.spread"] + .035 * rng.normal(), 0, 1))
    k = float(np.clip(ch.height_cm / 172, .75, 1.25)) * 1.4 ** float(v["grown_wings.size"])
    wear = float(v["grown_wings.wear"])
    sheet = _Sheet(root, side, spread, k)
    E, I, total = _edge(spread)
    (fx, fy), (cx, cy), share, rows, round_ = DETAIL[tier]
    at = lambda s, M: np.stack([np.interp(np.asarray(s) * 239, np.arange(240), M[:, c]) for c in range(2)], -1)
    thick = lambda s: np.interp(s, [0, .12, .5, .8, 1], [3.4, 3.0, 2.3, 1.6, .8])
    # the way feathers point along the wing: at the body down, at the hand outwards when the wing is open
    way = lambda s: np.interp(s, [0, .3, .6, .8, 1], np.array([-93, -91, -89, -86.5, -83]) * (1 - spread) + np.array([-98, -92, -80, -58, -14]) * spread)
    long = lambda s: np.interp(s, [0, .10, .30, .50, .66, .78, .88, .95, 1], np.array([20, 34, 50, 60, 76, 98, 106, 98, 80]) * (1 - spread) + np.array([22, 34, 46, 52, 62, 82, 92, 88, 72]) * spread)
    out = []
    add = lambda *a, **q: out.append(_strip(sheet, *a, **q))
    # flight feathers: one side of each lies under its neighbour
    m = {1: 36, 2: 28, 3: 22, 4: 13}[tier]
    lost = int(rng.integers(6, 20)) if wear > .25 and tier < 3 else -1
    for i, s in enumerate(np.linspace(.05, .985, m)):
        if i == lost:
            continue
        hand = s > .64
        b = at(s, E) + at(s, I) * np.interp(s, [0, .7, 1], [5.5, 4.5, 1.5])
        W = (4.7 if hand else 5.1) * (30 / m) ** (.72 if tier > 2 else .25)
        inner = 1 - step(.05, .30, s) if tier > 2 else 0  # broad cards beside the spine: narrower, and lifted off the back
        W *= 1 - .40 * inner
        L = long(s) * (1 + .025 * rng.normal())
        a = way(s) + 1.1 * rng.normal() * (1 + wear) + (rng.normal(0, 5) if rng.random() < .05 + .12 * wear else 0)
        cell = int(order.integers(4)) + (0 if hand else 4)
        lay = dict(n0=.15 + .05 * rng.random() + 1.6 * inner, rise=.25, roll=5.5 + 1.2 * rng.normal(), camber=.10, curl=.018 * (1 if hand else .5) + .006 * rng.normal(), bend=(-5 if hand else -2.5) * (1 - .4 * spread) + 1.2 * rng.normal())
        add(b, a, L, W, cell=cell, nx=fx, ny=fy, taper=1, **lay)
        if tier == 1:  # the shaft is round
            y = np.linspace(0, .93, 26)
            aa = np.radians(a + lay["bend"] * y)
            mid = b + np.concatenate([[[0, 0]], np.cumsum(np.stack([np.cos(aa), np.sin(aa)], 1)[1:], 0)]) * L * .93 / 25
            sx = (({True: -.42, False: -.16}[hand]) * (1 - .55 * y ** 2)) * side * W * .97
            nn = np.stack([-np.sin(aa), np.cos(aa)], 1)
            h = lay["n0"] + lay["rise"] * np.minimum(y * 1.4, 1) + np.tan(np.radians(lay["roll"])) * sx - lay["camber"] * sx ** 2 / W + lay["curl"] * L * y ** 2.4
            P = sheet(*(mid + nn * sx[:, None]).T, h)
            V, F, uv, G, _ = parts.tube(P, (.17 * (1 - y) + .025) * .01 * k, 6, "x")
            c = _cell(22)
            out.append((V, F, uv * [c[2] * .9, c[3] * .9] + [c[0] + c[2] * .05, c[1] + c[3] * .05], G))
    # coverts on both faces, from the flight feathers up to the leading edge
    band = [(8.6, .30, 3.1, 26, 0, 1.0), (5.6, .19, 2.6, 34, 1, 1.0), (3.7, .115, 2.1, 42, 2, 1.0), (2.1, .092, 1.8, 48, 2, 1.0), (.8, .080, 1.6, 54, 2, .9), (-.1, .070, 1.45, 58, 2, .8)][:rows + 1]
    if tier == 4:
        band = [(8.6, .30, 3.1, 26, 0, 1), (4.4, .22, 2.8, 32, 1, 1), (.5, .17, 2.6, 38, 1, 1)]
    if tier < 3:  # the edge itself: tiny ones that wrap round it
        band.append((-.45, .062, 1.35, 96 if tier == 1 else 40, 2, .8))
    for face in (1, -1):
        for r, (d, rel, W, count, form, _) in enumerate(band):
            c = max(int(count * share), 5)
            for s in (np.arange(c) + .5 * (r % 2) + .25) / c * .985 + .01:
                s = float(np.clip(s + rng.normal(0, .12 / c), .005, .995))
                if face < 0 and s < (.22 if tier == 4 else .07):
                    continue  # between wing and back there is no room for them
                th, fold = thick(s), np.interp(s, [0, .6, 1], [1, .92, .55])
                b = at(s, E) + at(s, I) * d * fold
                L = np.interp(rel, [.07, .3], [6.2, 21]) * np.interp(s, [0, .15, .7, 1], [.72, 1, 1.12, .95]) * (1 + .07 * rng.normal())
                a = way(s) + np.interp(d, [0, 8], [10, 0]) * (1 if s > .5 else -.2) + 3.6 * rng.normal() + (rng.normal(0, 16) if rng.random() < .03 + .08 * wear else 0)
                along = np.interp(d, [-.5, .8, 2.1, 5.0], [.90, .72, .50, 0]) if tier < 4 else 0  # the small ones follow the edge of the wing towards its tip: no torn rim
                if along:
                    q = (1 - along) * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) + along * np.array([-at(s, I)[1], at(s, I)[0]])
                    a = float(np.degrees(np.arctan2(q[1], q[0]))) + 3 * rng.normal()
                n0 = _arm_height(max(d, .35) * 1.0, th) if d > -.4 else rng.uniform(-.10, .25)
                soft = 1.0 if r < 2 else .7 if r == 2 else .35  # the little ones on the arm lie close, like the coat of an animal
                inner = 1 - step(.05, .30, s) if tier > 2 and face > 0 else 0
                n0, W_ = n0 + 1.6 * inner, W * (1 - .35 * inner)
                low = 1.6 * inner + _arm_height(d * fold + L * .75 * (1 - along), th) + .22 + .055 * (len(band) - r)
                cell = 8 + form + 3 * int(order.integers(4))
                add(b, a, L, W_ * share ** -.8 * (1 + .05 * rng.normal()), n0 - .1, max(low - n0, -1.6) + .12 * rng.random() * soft, (7 + 2.5 * rng.normal()) * soft, .16 * soft, (.012 + .010 * rng.normal()) * soft, 4 * rng.normal(), cell=cell, nx=cx if r < 3 else max(cx // 2, 1), ny=cy if r < 2 else max(cy - 2, 1), taper=0 if tier > 3 else 1, flip=face)
    # the arm under them
    s = np.linspace(0, 1, {1: 60, 2: 24, 3: 18, 4: 13}[tier])
    a = np.linspace(0, 2 * np.pi, round_ + 1)
    C = at(s, E) + at(s, I) * 3.7 * np.interp(s, [0, .6, 1], [1, .85, .55])[:, None]
    J = at(s, I)
    half = 3.0 * np.interp(s, [0, .6, 1], [1, .85, .5])
    th = np.array([thick(q) for q in s]) * .86
    U = C[:, None] + J[:, None] * (np.cos(a)[None] * half[:, None])[..., None]
    V = sheet(U[..., 0], U[..., 1], np.sin(a)[None] * th[:, None])[:, :-1].reshape(-1, 3)
    i, j = [q.ravel() for q in np.meshgrid(np.arange(len(s) - 1), np.arange(round_), indexing="ij")]
    F = np.stack([i * round_ + j, i * round_ + (j + 1) % round_, (i + 1) * round_ + (j + 1) % round_, (i + 1) * round_ + j], 1)
    G = np.stack([i * (round_ + 1) + j, i * (round_ + 1) + j + 1, (i + 1) * (round_ + 1) + j + 1, (i + 1) * (round_ + 1) + j], 1)
    c = _cell(23)
    uv = np.stack(np.broadcast_arrays(a[None] / 6.2832 * .94 + .03, s[:, None] * .94 + .03), -1).reshape(-1, 2) * [c[2], c[3]] + [c[0], c[1]]
    out.append((V, F, uv, G))
    return out


def _root_down(ch, tier, side, at, k):
    """Small feathers on the skin round the root: no wing begins with a line"""
    if tier > 2:
        return []
    b = model.base()
    from .parts import ground

    rng = ch.rng("wings down", int(side > 0))
    n = {1: 200, 2: 84}[tier]
    r, a = rng.random(n) ** .95 * 6.0, rng.random(n) * 6.283
    Q = np.array(at) + np.stack([side * r * np.cos(a) * .72, r * np.sin(a) * 1.35 - 1.5, np.full(n, -1.5)], 1)
    T = ground(Q)
    P, N = np.asarray(T @ ch.shape.V.astype(float)), geom.normalize(np.asarray(T @ geom.vertex_normals(ch.shape.V, b.F).astype(float)))
    out = []
    for i in range(n):
        away = np.array([side * np.cos(a[i]) * .8, np.sin(a[i]) * .55 - .75, 0]) + rng.normal(0, .18, 3)
        d = geom.normalize(away - N[i] * (away @ N[i]))
        x = np.cross(N[i], d)
        L, W = (.026 + .012 * rng.random()) * (1.25 - .75 * r[i] / 6.0) * k, (.0072 + .002 * rng.random()) * (1.15 - .5 * r[i] / 6.0) * k
        nx, ny = (2, 4) if tier == 1 else (1, 2)
        Y, X = np.meshgrid(np.linspace(0, 1, ny + 1), np.linspace(-1, 1, nx + 1), indexing="ij")
        V = P[i] + d * (Y * L)[..., None] + x * (X * W)[..., None] + N[i] * (.0008 + .006 * np.sin(Y * 2.0) * (1 - .6 * r[i] / 6.0) - .002 * X * X + .002 * rng.random())[..., None]
        c = _cell(8 + 2 + 3 * int(rng.integers(4)))
        uv = np.stack([c[0] + c[2] * (.5 + .485 * X), c[1] + c[3] * (.02 + .97 * Y)], -1).reshape(-1, 2)
        I, J = [q.ravel() for q in np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")]
        q = nx + 1
        out.append((V.reshape(-1, 3), np.stack([I * q + J, I * q + J + 1, (I + 1) * q + J + 1, (I + 1) * q + J], 1), uv))
    return out


# ---------------------------------------------------------------- wings of insects
SPAN = {"dragonfly": ((66, 14.5, .62, 30, 84), (57, 18.0, .42, 0, 76)), "lacewing": ((68, 22.0, .66, 38, 84), (52, 19.0, .55, 0, 78))}  # length, width, widest place, raised, turned outwards from straight back
RATIO = 3.0  # length to width of the strip a wing lies in (its picture is a quarter as high as wide)


def _outline(style, hind, t):
    L, H, at, *_ = SPAN[style][hind]
    p = np.log(.5) / np.log(at)
    body = np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** p), 0, 1)
    top = H * .27 * np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** .9), 0, 1) ** .55 * (1 - .035 * np.exp(-((t - .5) / .05) ** 2))
    low = -H * .73 * body ** (.62 if style == "dragonfly" else .72) * (.45 + .55 * step(0, .30, t))
    return top, low


def insect_picture(ch, S, style):
    """Four strips: left and right front wing, left and right hind wing"""
    from scipy.spatial import Voronoi

    wear = float(ch.values["grown_wings.wear"])
    rng0 = ch.rng("wings picture")
    c = ch.values["grown_wings.color"]
    film = _lin(c) if c else np.array([(.34, .30, .14), (.22, .30, .17), (.36, .25, .15)][int(rng0.integers(3))])
    vein = film * .10 + np.array([.030, .020, .012])
    h = S // 4
    C, A, O = np.zeros((S, S, 3), np.uint8), np.zeros((S, S), np.uint8), np.zeros((S, S, 3), np.uint8)
    up = 2 if S <= 2048 else 1
    for row in range(4):
        hind, rng = row // 2, ch.rng("wings veins", row)
        same = ch.rng("wings plan", hind)  # both sides are built after one plan, the small cells differ
        L, H, *_ = SPAN[style][hind]
        w_, h_ = S * up, int(S * up / RATIO)
        px = w_ / L
        X = lambda t: t * L * px
        Yp = lambda y: h_ * .36 - y * px  # leading edge up
        ts = np.linspace(0, 1, 500)
        top, low = _outline(style, hind, ts)
        Q0 = np.array([1.0, .955, .90, .76, .62, .47, .32, .17, 0])
        ends = np.array([9, 9, 9, 1.02, .94, .84, .72, .58, 9.0]) + np.r_[0, 0, 0, same.normal(0, .02, 5), 0]
        lines = []
        for q, e in zip(Q0, ends):
            base = .80 + .10 * (q - .5)
            f = base + (q - base) * step(0, .34, ts) ** .8
            f = f * (1 - step(e - .38, e, ts)) if e < 5 else f
            lines.append(low + (top - low) * f)
        lines = np.array(lines)
        # cells between neighbouring veins: ladders where they are close, polygons where they are far apart
        pts = []
        for i in range(8):
            gap = lines[i] - lines[i + 1]
            t = .02
            while t < .995:
                g = float(np.interp(t, ts, gap))
                n = max(int(round(g / (.95 if i > 2 else 9))), 1)
                if g > .12:
                    a, b = np.interp(t, ts, lines[i + 1]), g
                    for j in range(n):
                        pts.append(((t * L) + rng.normal(0, .07) + (.32 if j % 2 else 0), a + b * (j + .5) / n + rng.normal(0, .05 * min(g, 1))))
                t += (np.clip(.45 * g / n + .42, .42, 1.15) if i > 1 else .95) * (1 + .15 * rng.normal()) * (1 + .5 * (t < .3)) / L
        pts = np.array(pts)
        vo = Voronoi(np.concatenate([pts, [[-50, -50], [L + 50, -50], [-50, 50], [L + 50, 50]]]))
        img = np.zeros((h_, w_), np.float32)
        G = np.stack([X(vo.vertices[:, 0] / L), Yp(vo.vertices[:, 1])], 1)
        thin = max(int(round(.055 * px)), 1)
        for a, b in vo.ridge_vertices:
            if a >= 0 and b >= 0 and np.abs(G[a] - G[b]).max() < 5 * px:
                cv2.line(img, tuple(np.int32(np.clip(G[a], -9999, 9999) * 16)), tuple(np.int32(np.clip(G[b], -9999, 9999) * 16)), .82, thin, cv2.LINE_AA, 4)
        for i, l in enumerate(lines):
            thick = [.26, .13, .22, .12, .12, .10, .10, .09, .085][i]
            P = np.stack([X(ts), Yp(l)], 1)
            for j in range(0, 499, 3):
                z = thick * (1.35 - .8 * ts[j]) * px
                cv2.line(img, tuple(np.int32(P[j] * 16)), tuple(np.int32(P[min(j + 3, 499)] * 16)), 1.0, max(int(round(z)), 1), cv2.LINE_AA, 4)
        xx = (np.arange(w_) + .5) / w_
        T, B = _outline(style, hind, xx)
        yy = (h_ * .36 - (np.arange(h_) + .5)[:, None]) / px
        inside = np.clip(np.minimum(T[None] - yy, yy - B[None]) * px + thin * .8, 0, 1).astype(np.float32)
        # the margin has seen some summers
        hole = np.zeros_like(img)
        for _ in range(int(rng.integers(1, 4) + 6 * wear)):
            t = rng.uniform(.35, .97)
            y0 = float(np.interp(t, ts, low))
            deep, wide = rng.uniform(.5, 1.6) * (1 + 1.6 * wear), rng.uniform(.25, .8) * (1 + wear)
            m = 9
            left = np.c_[t * L - wide * np.linspace(1, 0, m) ** .8 + rng.normal(0, .07, m), y0 - .3 + (deep + .3) * np.linspace(0, 1, m)]
            right = np.c_[t * L + wide * np.linspace(0, 1, m) ** 1.2 + rng.normal(0, .07, m) + .1, y0 - .3 + (deep + .3) * np.linspace(1, 0, m)]
            P = np.concatenate([left, right]) + [[.35 * deep * np.sin(t * 40), 0]]
            cv2.fillPoly(hole, [np.int32(np.stack([X(P[:, 0] / L), Yp(P[:, 1])], 1) * 16)], 1.0, cv2.LINE_AA, 4)
        inside *= 1 - hole
        small = lambda q: cv2.resize(q, (S, h), interpolation=cv2.INTER_AREA)
        img, inside = small(np.clip(img, 0, 1)), small(inside)
        tt, ww = np.meshgrid((np.arange(S) + .5) / S, (.36 - (np.arange(h) + .5) / h) * L / RATIO)
        near = cv2.GaussianBlur(img, (0, 0), max(S / L * .14, .6))
        cloud = cv2.resize(np.float32(rng.normal(0, 1, (8, 28))), (S, h), interpolation=cv2.INTER_CUBIC)
        stigma = step(.0, .012, tt - .855) * step(.0, .012, .915 - tt) * step(-.95, -.75, ww - np.interp(tt, ts, top))
        young = step(.30, .0, tt)
        a = np.clip(.13 + .05 * cloud + .28 * near + .30 * young, .05, .7)
        a = a * (1 - img) + img * .96
        a = a * (1 - .95 * stigma) + .95 * stigma
        col = film[None, None] * np.exp(.22 * cloud - .7 * near - .35 * young)[..., None]
        k = np.clip(img + stigma * .85, 0, 1)[..., None]
        col = col * (1 - k) + vein[None, None] * np.exp(.25 * cloud)[..., None] * k
        s = slice(row * h, (row + 1) * h)
        C[s], A[s] = _u8(col), np.uint8(np.clip(a * inside, 0, 1) * 255)
        O[s] = np.stack([np.full((h, S), 255.0), 255 * np.clip(.20 + .35 * k[..., 0] + .05 * cloud, .08, 1), np.zeros((h, S))], -1)
        z = max(S // 64, 4)  # a piece of plain chitin for veins and roots that are round
        C[(row + 1) * h - z:(row + 1) * h, S - z:], A[(row + 1) * h - z:(row + 1) * h, S - z:] = _u8(vein[None, None] * 1.4), 255
        O[(row + 1) * h - z:(row + 1) * h, S - z:, 1] = 110
    return C, A, O


def insect_wing(ch, tier, side, root, style):
    from . import parts

    v = ch.values
    k = float(np.clip(ch.height_cm / 158, .75, 1.3)) * 1.4 ** float(v["grown_wings.size"])
    rng = ch.rng("wings pose", int(side > 0))
    out = []
    for hind in (0, 1):
        L, H, at, lift, turn = SPAN[style][hind]
        p = float(v["grown_wings.spread"])
        e, z = np.radians(lift + (8 - 16 * hind) * p + 1.6 * rng.normal()), np.radians(turn - 24 + (14 if hind else 30) * p + 2.0 * rng.normal())  # the hind pair never swings into the arms
        a = np.array([side * np.cos(e) * np.sin(z), np.sin(e), -np.cos(e) * np.cos(z)])
        b = geom.normalize(np.array([0, 1.0, 0]) - a * a[1])
        n = np.cross(a, b) * side
        tw = np.radians(18 - 8 * hind)
        b, n = b * np.cos(tw) + n * np.sin(tw), n * np.cos(tw) - b * np.sin(tw)
        nx, ny = {1: (90, 16), 2: (34, 8), 3: (14, 3), 4: (7, 1)}[tier]
        t = np.linspace(0, 1, nx + 1)
        top, low = _outline(style, hind, t)
        start = root + np.array([0, -2.6 * hind, 0]) * .01 * k

        def place(t, y, q):
            """q 0..1 from the trailing to the leading edge: the film is folded like a fan near the body and hangs at the tip"""
            fold = .22 * np.sin(q * 6.283 * 3.5) * np.exp(-t * 3.2) * step(0, .08, t) * (q < .97)
            drop = -(3.6 + 1.2 * hind) * t ** 2.2 - .020 * y * y * step(0, .3, t) + .30 * np.sin(5 * t + 2.4 * q + hind) * t * (1 - q)
            return start + ((t * L + .4)[..., None] * a + y[..., None] * b + (fold + drop)[..., None] * n) * .01 * k

        q = np.linspace(0, 1, ny + 1)
        T_, Q = np.meshgrid(t, q, indexing="ij")
        pad = .12
        Y = (low - pad)[:, None] + (top - low + 2 * pad)[:, None] * Q
        V = place(T_, Y, Q)
        row = hind * 2 + (side < 0)
        # y from the picture's middle line (36 % from the top of the strip)
        uv = np.stack([np.clip(T_, .0005, .9995), 1 - (row + np.clip(.36 - Y / (L / RATIO), .002, .998)) / 4], -1)
        i, j = [x.ravel() for x in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")]
        w = ny + 1
        F = np.stack([i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1], 1)
        out.append((V.reshape(-1, 3), F, uv.reshape(-1, 2)))
        spot = np.array([1 - .5 / 64, 1 - (row + 1 - .5 / 16) / 4])
        if tier < 4:  # round veins and a stout joint
            m = {1: 70, 2: 22, 3: 8}[tier]
            s = np.linspace(0, .985, m)
            Tq, Lq = _outline(style, hind, s)
            for f, r in ((1.0, .13), (.90, .11), (.76, .06), (.62, .055))[:{1: 4, 2: 2, 3: 1}[tier]]:
                base = .80 + .10 * (f - .5)
                g = base + (f - base) * step(0, .34, s) ** .8
                if f < .8:
                    g = g * (1 - step((1.02 if f > .7 else .94) - .38, 1.02 if f > .7 else .94, s))
                P = place(s, Lq + (Tq - Lq) * g, g)
                Vt, Ft, ut, Gt, _ = parts.tube(P, np.interp(s, [0, .3, 1], [2.0, 1.15, .45]) * r * .01 * k, {1: 7, 2: 5, 3: 3}[tier], "x")
                out.append((Vt, Ft, spot + (ut - .5) * [.006, .006], Gt))
        m = {1: 14, 2: 8, 3: 4, 4: 3}[tier]
        s = np.linspace(-.045, .055, m)
        P = start + (s[:, None] * L + .2) * a * .01 * k
        Vt, Ft, ut, Gt, _ = parts.tube(P, np.interp(s, [-.045, -.01, .015, .055], [1.5, 1.15, .75, .10]) * .01 * k, {1: 14, 2: 8, 3: 5, 4: 4}[tier], "x", flat=.7)
        out.append((Vt, Ft, spot + (ut - .5) * [.006, .006], Gt))
    return out


# ---------------------------------------------------------------- into the scene
ROOT = {"feather": (6.4, 137.0, -11.0), "dragonfly": (3.6, 134.5, -10.0), "lacewing": (3.6, 134.5, -10.0)}


def pieces(ch, tier):
    """[(points, faces, uv, uv faces)] and the weights of the two roots"""
    from .parts import ground

    b, style = model.base(), ch.values["grown_wings.style"]
    V, F, U, G, W, nv, nu = [], [], [], [], [], 0, 0
    for side in (1, -1):
        at = np.array(ROOT[style]) * [side, 1, 1]
        T = ground(at)
        root = np.asarray(T @ ch.shape.V.astype(float))[0]
        if style == "feather":
            k = float(np.clip(ch.height_cm / 172, .75, 1.25))
            got = feather_wing(ch, tier, side, root + np.array([0, 0, .006])) + _root_down(ch, tier, side, at, k)
        else:
            got = insect_wing(ch, tier, side, root, style)
        n0 = nv
        for v, f, uv, *g in got:
            V.append(v), F.append(f + nv), U.append(uv), G.append((g[0] if g else f) + nu)
            nv, nu = nv + len(v), nu + len(uv)
        w = sp.csr_matrix(T @ b.weights)
        n = nv - n0
        W.append(sp.csr_matrix((np.tile(w.data, n), np.tile(w.indices, n), np.arange(n + 1) * w.nnz), shape=(n, w.shape[1])))
    return np.concatenate(V), np.concatenate(F), np.concatenate(U), np.concatenate(G), sp.vstack(W).tocsr()


def apply(ch, scene, tier, opts):
    style = ch.values.get("grown_wings.style", "none")
    if style == "none":
        return
    S = int(opts.get("fantasy_pixels", {1: 4096, 2: 2048, 3: 1024, 4: 512}[tier]))
    if style == "feather":
        C, A, N, O = feather_picture(ch, S)
        m = Material("fantasy_wings", "feather", (.6, .56, .5), .55, params={"alpha_mode": "MASK", "alpha_cutoff": .42, "translucent": .22, "specular": .35})
        m.maps["normal"] = scene.add_texture("fantasy_wings_normal", N, "data")
    else:
        C, A, O = insect_picture(ch, S, style)
        m = Material("fantasy_wings", "membrane", (.3, .28, .15), .25, params={"alpha_mode": "BLEND", "specular": .5})
    m.maps.update(base_color=scene.add_texture("fantasy_wings_color", C), alpha=scene.add_texture("fantasy_wings_alpha", A, "data"), orm=scene.add_texture("fantasy_wings_orm", O, "data"))
    scene.add_material(m)
    V, F, U, G, W = pieces(ch, tier)
    scene.add_mesh(Mesh("fantasy_wings", "accessory", V.astype(np.float32), F.astype(np.int32), U.astype(np.float32), G.astype(np.int32), "fantasy_wings", W.astype(np.float32), {}, meta={"part": "fantasy", "two_sided": True}))
