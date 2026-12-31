"""Builds data/prints: fonts, outlines for graphics (shapes.npz), repeating drawn motifs (patterns.npz) and the list of sources.

    python tools/build_prints.py fonts <folder with ttf and licences>
    python tools/build_prints.py shapes <folder with <author>_<name>.svg>
    python tools/build_prints.py patterns [names]        draws the motifs below, about a minute
    python tools/build_prints.py sources <folder of the svg files>

patterns.npz holds per motif <name>: uint8 (H, W, 5) = how much of colour areas 1-4 plus shade (127 = as is), row 0 on top, and <name>_size in metres."""
import json
import math
import pathlib
import re
import os
import shutil
import sys
import zipfile

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "prints"
FONTS = {"block": ("Anton", "Vernon Adams"), "narrow": ("Bebas Neue", "Ryoichi Tsunekawa"), "college": ("Graduate", "Eduardo Tunni"), "script": ("Pacifico", "Vernon Adams and others"), "gothic": ("Pirata One", "Rodrigo Fuenzalida, Nicolas Massi"), "stencil": ("Saira Stencil One", "Omnibus-Type"),
         "army": ("Black Ops One", "James Grieshaber, Eben Sorkin"), "pixel": ("Press Start 2P", "CodeMan38"), "marker": ("Permanent Marker", "Font Diner"), "western": ("Rye", "Nicole Fally"), "scifi": ("Audiowide", "Brian J. Bonislawsky (Astigmatic)"), "typewriter": ("Special Elite", "Brian J. Bonislawsky (Astigmatic)"),
         "horror": ("Creepster", "Sideshow"), "comic": ("Bangers", "Vernon Adams"), "neon": ("Monoton", "Vernon Adams"), "retro": ("Righteous", "Brian J. Bonislawsky (Astigmatic)"), "serif": ("Abril Fatface", "TypeTogether"), "brush": ("Sedgwick Ave Display", "Pedro Vergani, Kevin Burke")}


# ---------------------------------------------------------------- outlines from svg
def outline(d):
    """Contours of an svg path string as arrays of points."""
    pos, n = 0, len(d)
    num = re.compile(r"[\s,]*([-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?)")
    flag = re.compile(r"[\s,]*([01])")
    word = re.compile(r"[\s,]*([MmZzLlHhVvCcSsQqTtAa])")
    out, cur, p, start, cmd, ctrl = [], [], np.zeros(2), np.zeros(2), "", None

    def take(k, kinds=None):
        nonlocal pos
        r = []
        for i in range(k):
            m = (flag if kinds and kinds[i] == "f" else num).match(d, pos)
            r.append(float(m[1]))
            pos = m.end()
        return r

    def bezier(c):
        q = np.array(c)
        k = int(np.clip(np.abs(np.diff(q, axis=0)).sum() / 5, 3, 24))
        t = np.linspace(0, 1, k + 1)[1:, None]
        if len(q) == 4:
            return (1 - t) ** 3 * q[0] + 3 * (1 - t) ** 2 * t * q[1] + 3 * (1 - t) * t ** 2 * q[2] + t ** 3 * q[3]
        return (1 - t) ** 2 * q[0] + 2 * (1 - t) * t * q[1] + t ** 2 * q[2]

    def arc(a, rx, ry, phi, large, sweep, b):
        if np.allclose(a, b) or rx == 0 or ry == 0:
            return [b]
        phi = math.radians(phi)
        R = np.array([[math.cos(phi), math.sin(phi)], [-math.sin(phi), math.cos(phi)]])
        q = R @ (a - b) / 2
        rx, ry = abs(rx), abs(ry)
        k = (q[0] / rx) ** 2 + (q[1] / ry) ** 2
        if k > 1:
            rx, ry = rx * math.sqrt(k), ry * math.sqrt(k)
        top = max(rx ** 2 * ry ** 2 - rx ** 2 * q[1] ** 2 - ry ** 2 * q[0] ** 2, 0)
        c = (1 if large != sweep else -1) * math.sqrt(top / (rx ** 2 * q[1] ** 2 + ry ** 2 * q[0] ** 2)) * np.array([rx * q[1] / ry, -ry * q[0] / rx])
        mid = R.T @ c + (a + b) / 2
        t0 = math.atan2((q[1] - c[1]) / ry, (q[0] - c[0]) / rx)
        t1 = math.atan2((-q[1] - c[1]) / ry, (-q[0] - c[0]) / rx)
        dt = (t1 - t0) % (2 * math.pi) if sweep else -((t0 - t1) % (2 * math.pi))
        t = t0 + dt * np.linspace(0, 1, max(4, int(abs(dt) * 8)))[1:]
        return list((R.T @ np.stack([rx * np.cos(t), ry * np.sin(t)])).T + mid)

    while pos < n:
        m = word.match(d, pos)
        if m:
            cmd, pos = m[1], m.end()
            if cmd in "Zz":
                if len(cur) > 2:
                    out.append(np.array(cur))
                cur, p, ctrl = [], start.copy(), None
                continue
        elif not num.match(d, pos):
            break
        rel, c, o = cmd.islower(), cmd.upper(), p if cmd.islower() else np.zeros(2)
        if c == "M":
            if len(cur) > 2:
                out.append(np.array(cur))
            p = o + take(2)
            start, cur, cmd, ctrl = p.copy(), [p], "l" if rel else "L", None
            continue
        if not cur:
            cur = [p]
        if c == "L":
            q, new = o + take(2), None
            pts = [q]
        elif c == "H":
            q, new = np.array([o[0] * rel + take(1)[0], p[1]]), None
            pts = [q]
        elif c == "V":
            q, new = np.array([p[0], o[1] * rel + take(1)[0]]), None
            pts = [q]
        elif c in "CS":
            v = np.array(take(6 if c == "C" else 4)).reshape(-1, 2) + o
            a = v[0] if c == "C" else (2 * p - ctrl[0] if ctrl is not None and ctrl[1] == "C" else p)
            pts, new = bezier([p, a, v[-2], v[-1]]), (v[-2], "C")
        elif c in "QT":
            v = np.array(take(4 if c == "Q" else 2)).reshape(-1, 2) + o
            a = v[0] if c == "Q" else (2 * p - ctrl[0] if ctrl is not None and ctrl[1] == "Q" else p)
            pts, new = bezier([p, a, v[-1]]), (a, "Q")
        else:
            v = take(7, "nnnffnn")
            pts, new = arc(p, *v[:5], o + v[5:]), None
        cur.extend(pts)
        p, ctrl = np.array(pts[-1]), new
    if len(cur) > 2:
        out.append(np.array(cur))
    return out


def shapes(folder):
    res = {}
    for f in sorted(pathlib.Path(folder).glob("*.svg")):
        name = f.stem.split("_", 1)[1]
        C = []
        for d in re.findall(r'\sd="([^"]+)"', f.read_text(encoding="utf8")):
            if not re.match(r"\s*M0[ ,]?0h512v512H0", d):
                C += outline(d)
        A = np.concatenate(C)
        lo, hi = A.min(0), A.max(0)
        A = (A - (lo + hi) / 2) / ((hi - lo).max() / 2) * [1, -1]
        res[name], res[name + "_n"] = np.round(A * 10000).astype(np.int16), np.array([len(c) for c in C], np.int32)
    np.savez_compressed(OUT / "shapes.npz", **res)
    print(len(res) // 2, "outlines,", (OUT / "shapes.npz").stat().st_size // 1024, "KB")


# ---------------------------------------------------------------- the drawing board for repeating motifs
def st(d, w):
    return np.clip(d / w + .5, 0, 1)


class Tile:
    """A cloth repeat of w x h metres; everything drawn over the border comes in again on the other side."""

    def __init__(self, w, h=None, seed=1, n=2048):
        h = h or w
        self.w, self.h, self.k, self.W, self.H = w, h, n / w, n, int(round(n * h / w / 8)) * 8
        self.a, self.s = np.zeros((self.H, self.W, 4), np.float32), np.full((self.H, self.W), .5, np.float32)
        self.rng = np.random.default_rng(seed)

    def at(self, x, y, size, f, turn=0.0, flip=False, r=1.1):
        """f(u, v, w) -> [(cover, area 0-4, shade)], u v in units of `size` metres around (x, y), turned counter-clockwise by `turn` degrees."""
        k, R = self.k, r * size * self.k + 2
        cx, cy = x * k, self.H - y * k
        X, Y = np.meshgrid(np.arange(math.floor(cx - R), math.ceil(cx + R)), np.arange(math.floor(cy - R), math.ceil(cy + R)))
        ix = (Y % self.H, X % self.W)
        U, V = ((X + .5 - cx) / k / size).astype(np.float32), ((cy - Y - .5) / k / size).astype(np.float32)
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        u, v = U * c + V * s, V * c - U * s
        a, sh = self.a[ix], self.s[ix]
        for m, area, shade in f(-u if flip else u, v, 1 / (k * size)):
            m = np.clip(m, 0, 1).astype(np.float32)
            a = a * (1 - m[..., None])
            if area:
                a[..., area - 1] += m
            sh = sh * (1 - m) + m * np.clip(np.asarray(shade, np.float32) * .5, 0, 1)
        self.a[ix], self.s[ix] = a, sh
        return self

    def poly(self, P, area, shade=1.0, at=(0, 0), size=1.0, turn=0.0, flip=False):
        """Filled contours (list of (n, 2), y up) in units of `size` metres."""
        from hm.outfit.prints import raster

        P = [P] if np.ndim(P[0][0]) == 0 else P
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        Q = []
        for p in P:
            p = np.asarray(p, float) * [-1 if flip else 1, 1]
            Q.append(np.stack([(at[0] + size * (p[:, 0] * c - p[:, 1] * s)) * self.k, self.H - (at[1] + size * (p[:, 0] * s + p[:, 1] * c)) * self.k], -1))
        lo, hi = np.floor(np.min([q.min(0) for q in Q], 0)).astype(int) - 2, np.ceil(np.max([q.max(0) for q in Q], 0)).astype(int) + 2
        m = raster([q - lo for q in Q], hi[0] - lo[0], hi[1] - lo[1]).astype(np.float32) / 255
        X, Y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        ix = (Y % self.H, X % self.W)
        a = self.a[ix] * (1 - m[..., None])
        if area:
            a[..., area - 1] += m
        self.a[ix], self.s[ix] = a, self.s[ix] * (1 - m) + m * shade * .5
        return self

    def stroke(self, p, width, area, shade=1.0, **k):
        """A line whose width (units) may change along the way."""
        p = np.asarray(p, float)
        d = np.gradient(p, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], -1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        h = np.broadcast_to(np.asarray(width, float) / 2, len(p))[:, None]
        return self.poly(np.concatenate([p + nrm * h, (p - nrm * h)[::-1]]), area, shade, **k)

    def spread(self, n, tries=60):
        """n points that keep away from each other, also across the border."""
        P = []
        for i in range(n):
            q = self.rng.random((tries, 2)) * [self.w, self.h]
            if P:
                d = np.abs(q[:, None] - np.array(P)[None])
                d = np.minimum(d, np.array([self.w, self.h]) - d)
                q = q[np.argmax(np.hypot(d[..., 0], d[..., 1]).min(1))]
            else:
                q = q[0]
            P.append(q)
        return P

    def drop(self, nx, ny):
        """Points of a half-drop repeat (ny even rows)."""
        return [((i + .5 * (j % 2) + .25) * self.w / nx, (j + .5) * self.h / ny) for j in range(ny) for i in range(nx)]

    def save(self, paint=.10):
        """Hand-made look: the colour lies a little uneven. Reduced to 1024 across."""
        from scipy.ndimage import gaussian_filter

        n = self.rng.standard_normal(self.s.shape).astype(np.float32)
        z = sum(g / g.std() * a for g, a in ((gaussian_filter(n, q, mode="wrap"), b) for q, b in ((5, .3), (18, .5), (60, .6))))
        s = np.clip(self.s * (1 + paint * z * (self.a.sum(-1))), 0, 1)
        a = np.dstack([self.a, s])
        a = cv2.resize(a[..., :4], (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA), cv2.resize(a[..., 4], (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA)
        return (np.dstack(a).clip(0, 1) * 255 + .5).astype(np.uint8), np.array([self.w, self.h], np.float32)


# ---------------------------------------------------------------- plants
def leaf(area=4, width=.22, veins=9, light=1.0, bend=0.0, both=0, stem=.0):
    """Lies along v from 0 to 1. both: a second colour for the other half."""

    def f(u, v, w):
        t = np.clip(v, 0, 1)
        x = u - bend * np.sin(np.pi * t * .85)
        h = width * np.clip(np.sin(np.pi * t ** .72), 0, 1) ** .85 * (1 - .12 * t)
        q = np.abs(x) / np.maximum(h, 1e-3)
        m = st(np.where((v > 0) & (v < 1), (h - np.abs(x)) * .85, -1), w)
        side = .5 + .5 * np.clip(x / (.03 + w), -1, 1)
        rib = st(.013 * (1.15 - t) - np.abs(x), w)
        z = (v - np.abs(x) * 1.1) * veins
        vein = st(.055 - np.abs(z % 1 - .5), w * veins) * (q < .93) * (t < .93)
        sh = light * (1.08 - .30 * side) * (1.12 - .25 * q) * (1 + .45 * rib + .26 * vein)
        L = [(m, area, sh)]
        if both:
            L.append((m * side, both, sh * 1.1))
        if stem:
            L.insert(0, (st(np.where((v > -stem) & (v < .1), .014 - np.abs(u), -1), w), area, .8 * light))
        return L

    return f


def blossom(area=1, middle=3, n=5, notch=.30, inner=.20, seed=0, heart=.0, light=1.0):
    j = np.random.default_rng(seed).uniform(-1, 1, (n + 1, 3))

    def f(u, v, w):
        r, a = np.hypot(u, v), np.arctan2(v, u)
        z = (a / (2 * np.pi) * n) % n
        i = np.floor(z).astype(int) % n
        q = (z % 1 - .5) * 2  # -1..1 across a petal
        R = (1 + .05 * j[i, 0]) * (1 - notch * np.abs(q) ** 2.6 - heart * np.exp(-(q / .22) ** 2)) - .02 * np.cos(q * 9 + j[i, 1])
        m = st((R - r) * .85, w)
        s = (.70 + .42 * np.clip(r, 0, 1)) * (1 + .10 * np.cos(q * 15 + 3 * j[i, 1]) * r) * (1.0 - .16 * q) * (1 - .45 * np.exp(-((1 - np.abs(q)) * r / .035) ** 2)) * light
        s = s * (1 - .35 * np.exp(-np.clip(r - inner, 0, 9) / .10))
        dots = .85 + .5 * np.cos(u * 70) * np.cos(v * 70 + 1)
        return [(m, area, s), (st(inner - r, w), middle, dots * (1.15 - .3 * r / inner))]

    return f


def rose(area=1, seed=0, light=1.0):
    rng = np.random.default_rng(seed)
    L = []
    for i, (R, n) in enumerate(((1.0, 6), (.86, 5), (.70, 5), (.54, 4), (.39, 3), (.26, 3), (.15, 2))):
        a0 = rng.uniform(0, 6.28)
        L.append((R, [(a0 + 2 * np.pi * k / n + rng.normal(0, .10), rng.uniform(.93, 1.09), rng.uniform(-1, 1)) for k in range(n)]))

    def f(u, v, w):
        out, r = [], np.hypot(u, v)
        for i, (R, petals) in enumerate(L):
            for ang, g, z in petals:
                c, s = math.cos(ang), math.sin(ang)
                p, q = u * c + v * s, v * c - u * s
                d = .57 * R * g - np.hypot((p - .43 * R) * 1.06, q * (.90 + .05 * z)) + .012 * R * np.sin(q / R * 13 + z * 9)
                e = np.clip(d / (.57 * R), 0, 1)
                sh = (.50 + .80 * np.exp(-e * 4.2)) * (.72 + .42 * np.clip(r / (R + .05), 0, 1)) * (1.06 + .16 * z) * (1 + .05 * np.sin(q / R * 26))
                out += [(st(d + .030, w) * .75, area, .28 * light), (st(d, w), area, sh * light)]
        return out

    return f


def monstera(area=1, light=1.0):
    def f(u, v, w):
        x = np.abs(u)
        t = (v + .15 * (1 - np.exp(-x / .10))) / 1.15
        h = .50 * np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** .60), 0, 1) ** .72
        q = x / np.maximum(h, 1e-3)
        z = (v - x * .50 + .03 * (u > 0)) * 7.2
        k = np.abs(z % 1 - .5) * 2  # 0 between the veins, 1 on them
        slot = np.clip((q - .42) / .58, 0, 1) ** .55 * .46
        hole = np.clip(1 - ((q - .24) / .075) ** 2, 0, 1) ** .5 * .24
        d = np.minimum((h - x) * .8, np.minimum(k - slot, np.where(np.abs(q - .24) < .075, k - hole, 1)) * .07)
        m = st(np.where((t > 0) & (t < 1), d, -1), w)
        rib = st(.013 * (1.2 - np.clip(v, 0, 1)) - x, w)
        vein = np.exp(-((1 - k) / .10) ** 2) * (q < .95)
        s = light * (1.12 - .22 * (u > 0)) * (1.05 - .2 * q) * (1 + .5 * rib + .35 * vein)
        return [(st(np.where((v > -.42) & (v < .02), .014 - np.abs(u + .10 * v * v * 2), -1), w), area, .8 * light), (m, area, s)]

    return f


def palm(T, x, y, size, turn, area=1, light=1.0, n=21, bend=.35, flip=False):
    c, s, g = math.cos(math.radians(turn)), math.sin(math.radians(turn)), -1 if flip else 1
    t = np.linspace(0, 1, 60)
    axis = np.stack([g * bend * t ** 2 * .5, t], -1)
    T.stroke(axis, .022 * (1.2 - t), area, .75 * light, at=(x, y), size=size, turn=turn)
    for i in range(n):
        k = .10 + .88 * i / (n - 1)
        px, py = g * bend * k ** 2 * .5, k
        L = .46 * math.sin(math.pi * (.16 + .80 * k)) ** .7
        for side in (-1, 1):
            a = -side * (62 - 38 * k) - g * math.degrees(math.atan(bend * k))
            T.at(x + size * (px * c - py * s), y + size * (px * s + py * c), size * L, leaf(area, .055, 0.01, light * (1.05 if side > 0 else .86), .05 * side), turn + a, r=1.05)


def hibiscus(area=1, seed=0):
    j = np.random.default_rng(seed).uniform(-1, 1, (5, 4))

    def f(u, v, w):
        out, r, a = [], np.hypot(u, v), np.arctan2(v, u)
        for i in range(5):
            b = (a - 2 * np.pi * i / 5 + np.pi) % (2 * np.pi) - np.pi
            q = b / .80  # -1..1 across
            R = (1 + .05 * j[i, 0]) * (1 - .34 * np.abs(np.clip(q, -1, 1)) ** 2.4) + .022 * np.sin(b * 17 + 5 * j[i, 1]) + .014 * np.sin(b * 39 + 5 * j[i, 2])
            m = np.where(np.abs(q) < 1, st((R - r) * .9, w) * st((1 - np.abs(q)) * r * .80, w), 0)
            s = (.62 + .45 * np.clip(r, 0, 1)) * (1 + .12 * np.cos(b * 34 + 2 * j[i, 3] + 1.2 * r) * np.clip(r * 1.3, 0, 1)) * (1 + .20 * q)
            out.append((np.where(np.abs(q) < 1.04, st((R + .018 - r), w) * st((1.04 - np.abs(q)) * r * .8, w), 0) * .7, area, .35))
            out.append((m, area, s))
            out.append((m * np.clip(1.35 - r / (.30 + .10 * np.cos(b * 13)), 0, 1), 3, .9))
        ca, sa = math.cos(.9), math.sin(.9)
        p, q = u * ca + v * sa, v * ca - u * sa - .10 * (u * ca + v * sa) ** 2
        out.append((st(np.where((p > 0) & (p < .86), .024 - .010 * p - np.abs(q), -1), w), 2, .9))
        for k in range(20):
            t, o = .50 + .36 * (k / 19), (.055 + .03 * math.sin(k * 5.1)) * (1 if k % 2 else -1)
            out.append((st(.021 - np.hypot(p - t, q - o), w), 2, 1.05 + .25 * math.sin(k * 3)))
        return out

    return f


# ---------------------------------------------------------------- paisley
def boteh(shrink=0.0, n=150, curl=1.0):
    """The bent drop: (outline, axis, half width). Round end near (0, -.35), length about 1.2."""
    u = np.linspace(0, 1, n)
    a = np.pi / 2 + .25 - curl * 2.9 * np.clip(u - .40, 0, 1) ** 1.35 * 1.45
    ax = np.cumsum(np.stack([np.cos(a), np.sin(a)], -1), 0) * 1.32 / n + [.06, -.62]
    h = np.where(u < .27, .335 * np.sqrt(np.clip(1 - ((u - .27) / .27) ** 2, 0, 1)), .335 * np.clip(1 - (u - .27) / .73, 0, 1) ** .92) - shrink
    ok = h > .004
    nrm = np.stack([-np.sin(a), np.cos(a)], -1)
    if shrink:  # the round end moves in as well
        ok &= u > shrink / 1.32 * .75
    ax, h, nrm = ax[ok], h[ok][:, None], nrm[ok]
    return np.concatenate([ax + nrm * h, (ax - nrm * h)[::-1]]), ax, h[:, 0]


def beads(T, p, gap, r, area, shade, at, size, turn, flip):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[p, p[:1]], axis=0), axis=1))]
    k = max(int(d[-1] / gap), 3)
    s = np.arange(k) * d[-1] / k
    q = np.r_[p, p[:1]]
    P = np.stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], -1)
    c = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    T.poly([np.stack([x + r * np.cos(c), y + r * np.sin(c)], -1) for x, y in P], area, shade, at, size, turn, flip)


def paisley(T, x, y, size, turn, flip, areas, light=1.0):
    k = dict(at=(x, y), size=size, turn=turn, flip=flip)
    a, b, c, d = areas
    beads(T, boteh(-.055)[0], .062, .021, a, 1.0 * light, **k)
    for s, q, l in ((0, a, 1.05), (.035, b, .9), (.105, a, 1.0), (.125, c, 1.0), (.185, d, 1.05), (.205, b, .95)):
        T.poly(boteh(s)[0], q, l * light, **k)
    beads(T, boteh(.070)[0], .050, .014, d, 1.05, **k)
    beads(T, boteh(.155)[0], .045, .010, a, 1.05, **k)
    c0, s0, g = math.cos(math.radians(turn)), math.sin(math.radians(turn)), -1 if flip else 1
    to = lambda p: (x + size * (g * p[0] * c0 - p[1] * s0), y + size * (g * p[0] * s0 + p[1] * c0))
    T.at(*to((.035, -.30)), size * .115, blossom(a, c, 7, .5, .30), turn)
    for t, L in ((-.13, .11), (0.0, .10), (.11, .075)):
        for o in (-1, 1):
            T.at(*to((-.02 - .10 * max(t, 0), t - .02)), size * L, leaf(d if o > 0 else a, .20, .01), turn + g * (o * 48 + 12), r=1.05)


# ---------------------------------------------------------------- all the repeats
def crescent(area=1):
    def f(u, v, w):
        d = np.minimum(1 - np.hypot(u, v), np.hypot(u - .42, v - .12) - .80)
        return [(st(d, w), area, 1.08 - .25 * np.clip(-u, 0, 1) + .06 * np.sin(u * 9) * np.cos(v * 11))]

    return f


def star(n=5, inner=.42, area=1, light=1.0):
    q = np.arange(2 * n)
    a, r = np.pi / 2 + q * np.pi / n, np.where(q % 2 == 0, 1.0, inner)
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def disc(area, light=1.0, ring=0.0, round_=0.0):
    def f(u, v, w):
        r = np.hypot(u, v)
        return [(st(1 - r, w) * (st(r - 1 + ring, w) if ring else 1), area, light * (1 + round_ * (.35 * v - .3 * u - .55 * r ** 3)))]

    return f


def icon(name):
    from hm.outfit.prints import outline as o

    return o(name)


def d_floral():
    T = Tile(.26, seed=3)
    P = T.spread(13)
    for i, (x, y) in enumerate(P):
        big = i < 5
        R = (.030 if big else .019) * T.rng.uniform(.9, 1.1)
        a0 = T.rng.uniform(0, 360)
        for k in range(4 if big else 3):
            a = a0 + k * (360 / (4 if big else 3)) + T.rng.uniform(-22, 22)
            q = math.radians(a + 90)
            T.at(x + .72 * R * math.cos(q), y + .72 * R * math.sin(q), R * T.rng.uniform(1.0, 1.35), leaf(4, .24, 8, T.rng.uniform(.75, 1.25), T.rng.uniform(-.12, .12)), a)
    for i, (x, y) in enumerate(P):
        R = (.030 if i < 5 else .019) * T.rng.uniform(.95, 1.08)
        T.at(x, y, R, blossom(1 if i % 3 else 2, 3, 5 if i % 2 else 6, .32, .20, i, .05), T.rng.uniform(0, 360))
    for x, y in T.spread(60)[13:]:
        if T.a[int((T.H - y * T.k) % T.H), int(x * T.k) % T.W].sum() < .1:
            T.at(x, y, .0042, blossom(int(T.rng.integers(1, 3)), 3, 5, .35, .32), T.rng.uniform(0, 90))
    return T


def d_ditsy():
    T = Tile(.115, seed=5)
    P = T.spread(26)
    for i, (x, y) in enumerate(P):
        a = T.rng.uniform(0, 360)
        for k in range(2):
            T.at(x, y, .0085, leaf(4, .22, 4, 1.05 if k else .85, stem=0), a + 150 * k, r=1.05)
        T.at(x, y, .0060 if i % 3 else .0072, blossom(3 if i % 3 == 0 else 1, 2, 5, .40, .28, i), a)
    for x, y in T.spread(120)[26:]:
        if T.a[int((T.H - y * T.k) % T.H), int(x * T.k) % T.W].sum() < .1:
            T.at(x, y, .0008, disc(int(T.rng.choice([1, 2, 4]))))
    return T


def d_roses():
    T = Tile(.30, seed=11)
    P = T.spread(10)
    size = [(.041 if i < 4 else .029 if i < 7 else .020) for i in range(10)]
    for (x, y), R in zip(P, size):
        a0 = T.rng.uniform(0, 360)
        for k in range(5):
            a = a0 + 72 * k + T.rng.uniform(-18, 18)
            q = math.radians(a + 90)
            T.at(x + .75 * R * math.cos(q), y + .75 * R * math.sin(q), R * T.rng.uniform(.95, 1.25), leaf(3 if k % 2 else 4, .27, 8, T.rng.uniform(.8, 1.2), T.rng.uniform(-.1, .1)), a)
    for i, ((x, y), R) in enumerate(zip(P, size)):
        T.at(x, y, R, rose(2 if i in (1, 5, 8) else 1, i, 1.15), T.rng.uniform(0, 360), r=1.12)
    return T


def d_tropical():
    T = Tile(.56, seed=8)
    P = T.spread(9)
    for i, (x, y) in enumerate(P[:5]):
        palm(T, x, y - .06, .25, T.rng.uniform(-70, 70), 2, T.rng.uniform(.75, 1.05), flip=bool(i % 2))
    for i, (x, y) in enumerate(P):
        T.at(x + .03, y - .04, .17 * T.rng.uniform(.8, 1.1), monstera(1 if i % 3 else 2, T.rng.uniform(.85, 1.2)), T.rng.uniform(-120, 120), r=1.15)
    for i, (x, y) in enumerate(T.spread(16)[9:14]):
        palm(T, x, y, .19, T.rng.uniform(0, 360), 1, T.rng.uniform(.9, 1.3), 17, .5, bool(i % 2))
    for i, (x, y) in enumerate(P[2:6]):
        T.at(x + .05, y + .09, .052, hib2(i), T.rng.uniform(0, 360), r=1.12)
    return T


def hib2(seed):
    """The hibiscus in pink with a yellow heart, for the jungle."""
    g = hibiscus(3, seed)
    return lambda u, v, w: [(m, 4 if a in (2, 3) and i % 3 == 2 or a == 2 else 3, s) for i, (m, a, s) in enumerate(g(u, v, w))]


def d_hibiscus():
    T = Tile(.42, seed=4)
    P = T.spread(8)
    for i, (x, y) in enumerate(P):
        for k in range(2):
            T.at(x, y, .115, monstera(4, T.rng.uniform(.75, 1.0)), T.rng.uniform(0, 360), r=1.15)
    for i, (x, y) in enumerate(P):
        T.at(x, y, .062 if i < 5 else .044, hibiscus(1, i), T.rng.uniform(0, 360), r=1.12)
    return T


def _paisley(areas, seed, w, small):
    T = Tile(w, seed=seed)
    a, b, c, d = areas
    for i, (x, y) in enumerate(T.drop(2, 2)):
        paisley(T, x, y, w * .235, 24 if i % 2 else -156, bool(i // 2 % 2), areas)
    for i, (x, y) in enumerate(T.drop(2, 2)):
        X, Y = x + w * .245, y + w * .03
        for k in range(6):
            T.at(X, Y, w * .062, leaf(d if small else c, .20, .01, 1), k * 60 + 30, r=1.05)
        T.at(X, Y, w * .040, blossom(a, c, 6, .45, .30, i), 15)
    for x, y in T.spread(230):
        q = T.a[np.ix_(np.arange(int(T.H - y * T.k) - 26, int(T.H - y * T.k) + 26) % T.H, np.arange(int(x * T.k) - 26, int(x * T.k) + 26) % T.W)]
        if q.sum() < 5:
            T.at(x, y, w * .0062, disc(a)) if small else T.at(x, y, w * .0105, blossom(a if T.rng.random() < .6 else c, d, 5, .4, .3), 20)
    return T


def d_paisley():
    return _paisley((1, 2, 3, 4), 2, .27, False)


def d_bandana():
    return _paisley((1, 2, 2, 1), 6, .25, True)


def d_damask():
    w, h = .22, .34
    T = Tile(w, h, seed=9)
    y = np.linspace(-h / 2, h / 2, 200)
    for x0 in (0, w):
        for g in (-1, 1):
            x = x0 + g * (w / 4 + w / 4 * np.cos(2 * np.pi * y / h))
            T.stroke(np.stack([x, y + h / 2], -1), .0048 + .0022 * np.cos(4 * np.pi * y / h), 3, 1.0)
    for ox, oy in ((0, h / 2), (w / 2, 0)):
        for i, t in enumerate(np.linspace(-.44, .44, 13)):  # leaves along the frame
            for g in (-1, 1):
                Y = t * h
                X = g * (w / 4 + w / 4 * math.cos(2 * math.pi * t))
                slope = math.degrees(math.atan2(1, -g * w / 4 * 2 * math.pi / h * math.sin(2 * math.pi * t)))
                T.at(ox + X, oy + Y, .019, leaf(3 if i % 2 else 2, .26, 5, 1.05, .08), slope - 90 + g * (38 if t > 0 else 142), r=1.05)
        for g in (-1, 1):  # scrolls
            for by, R, a0, up in ((-.052, .026, 0, 1), (.012, .018, 0, 1), (-.092, .015, 0, -1)):
                a = np.linspace(0, 2.6 * np.pi, 120)
                r = R * (1 - a / (2.6 * np.pi)) ** .8 + .0012
                p = np.stack([ox + g * (R * 1.15 + r * np.cos(np.pi - a)), oy + by + up * r * np.sin(a) * 1.0], -1)
                T.stroke(p, .0046 * (1 - a / (2.6 * np.pi)) + .0016, 1, 1.05)
                T.at(*p[-1], R * .20, disc(1, 1.1))
        for n, (ang, L, wd) in enumerate(((104, .040, .24), (78, .050, .23), (54, .060, .21), (30, .068, .20), (0, .080, .17))):
            for g in (-1, 1) if ang else (1,):
                T.at(ox, oy + .006, L, leaf(1 if n % 2 == 0 else 2, wd, 7, 1.0 if g > 0 else .92, .16 * g), -g * ang, r=1.05)
        for ang, L in ((135, .042), (160, .056), (180, .068)):
            for g in (-1, 1) if ang < 180 else (1,):
                T.at(ox, oy - .030, L, leaf(2 if ang != 160 else 1, .20, 6, 1.0, .10 * g), -g * ang, r=1.05)
        T.at(ox, oy + .004, .012, blossom(4, 1, 8, .5, .4), 0)
        T.at(ox, oy + h / 2, .015, blossom(1, 4, 8, .45, .35), 0)
    return T


def _toss(w, n, seed, shapes, size, turn=25, half=None):
    """Motifs thrown on the cloth: shapes = [(contours, area, weight)]."""
    T = Tile(w, seed=seed)
    k = np.array([s[2] for s in shapes], float)
    P = T.drop(*half) if half else T.spread(n)
    for x, y in P:
        P_, area, _ = shapes[int(T.rng.choice(len(shapes), p=k / k.sum()))]
        T.poly(P_, area, 1.0, (x, y), size * T.rng.uniform(.85, 1.12), T.rng.uniform(-turn, turn))
    return T


def d_stars():
    T = Tile(.16, seed=2)
    P = T.spread(34)
    for i, (x, y) in enumerate(P):
        T.poly(star(), 1 if i % 5 else 2, 1.0, (x, y), (.0088, .0058, .0036)[min(i // 9, 2)], T.rng.uniform(-30, 30))
    return T


def d_hearts():
    from hm.outfit.prints import HEART

    T = Tile(.16, seed=3)
    for i, (x, y) in enumerate(T.drop(4, 6)):
        T.poly(HEART, 1 if (i // 4) % 2 == 0 else 2, 1.0, (x, y), .0088 if (i // 4) % 2 == 0 else .0062, 12 if i % 2 else -12)
    return T


def d_skulls():
    T = Tile(.18, seed=5)
    for i, (x, y) in enumerate(T.drop(3, 4)):
        T.poly(icon("skull"), 1, 1.0, (x, y), .0155, T.rng.uniform(-16, 16))
        T.poly(star(4, .30), 2 if i % 2 else 3, 1.0, (x + .030, y), .0046, 0)
        T.at(x + .030, y + .014, .0011, disc(3)).at(x + .030, y - .014, .0011, disc(3))
    return T


def d_moons():
    T = Tile(.20, seed=6)
    P = T.spread(44)
    for i, (x, y) in enumerate(P):
        if i < 8:
            T.at(x, y, .0135 * T.rng.uniform(.8, 1.1), crescent(1), T.rng.uniform(-40, 60))
        elif i < 12:
            T.at(x, y, .0085, disc(3, 1.0, round_=.5)).stroke(np.stack([1.75 * np.cos(np.linspace(-.3, np.pi + .3, 40) + np.pi), .42 * np.sin(np.linspace(-.3, np.pi + .3, 40) + np.pi)], -1), .16, 1, 1.0, at=(x, y), size=.0085, turn=22)
        else:
            T.poly(star(4 if i % 3 else 5, .30 if i % 3 else .42), 2, 1.0, (x, y), T.rng.uniform(.0018, .0052), T.rng.uniform(-10, 10))
    return T


def d_clouds():
    T = Tile(.34, seed=7)

    def cloud(seed):
        j = np.random.default_rng(seed)
        C = [(x, .30 * math.sin(math.pi * (x + 1) / 2) * j.uniform(.5, 1.1), .24 + .24 * math.sin(math.pi * (x + 1) / 2) * j.uniform(.8, 1.1)) for x in np.linspace(-.74, .74, 7)]

        def f(u, v, w):
            d = np.max([r - np.hypot(u - x, v - y) for x, y, r in C], 0)
            e = np.max([r - np.hypot(u - x - .03, v - y - .13) for x, y, r in C], 0)
            base = np.minimum(d, v + .24)
            return [(st(base, w), 2, 1.0), (st(np.minimum(np.minimum(d, e), v + .10 + .04 * np.sin(u * 9)), w * 3), 1, 1.0)]

        return f

    P = T.spread(11)
    for i, (x, y) in enumerate(P):
        if i in (1, 5):
            for k in range(12):
                a = k * math.pi / 6
                T.stroke([(x + .021 * math.cos(a), y + .021 * math.sin(a)), (x + .028 * math.cos(a), y + .028 * math.sin(a))], .0026, 3)
            T.at(x, y, .0175, disc(3, 1.0))
            T.at(x + .016, y - .013, .030, cloud(i + 50))
        else:
            T.at(x, y, T.rng.uniform(.030, .047), cloud(i), flip=bool(i % 2))
    return T


def d_butterflies():
    T = Tile(.24, seed=8)
    from hm.outfit.prints import BUTTERFLY

    t_ = np.linspace(0, 2 * np.pi, 40)
    for i, (x, y) in enumerate(T.spread(15)):
        s, t = T.rng.uniform(.013, .023), T.rng.uniform(-50, 50)
        k = dict(at=(x, y), size=s, turn=t)
        for wing, spots in BUTTERFLY:
            for g in (1, -1):
                T.poly([wing * [g, 1]], 4, 1.0, **k)
                T.poly([((wing - wing.mean(0)) * [.82, .80] + wing.mean(0) + [-.02, 0]) * [g, 1]], 1 + i % 3, 1.1, **k)
                for q in spots:  # veins
                    q, n = np.array(q) * .9, np.array([-q[1], q[0]]) * .035
                    T.poly([np.array([(.04, 0), q + n, q - n]) * [g, 1]], 4, 1.0, **k)
        T.poly([np.stack([.07 * np.cos(t_), -.04 + .38 * np.sin(t_)], -1)], 4, 1.0, **k)
    for x, y in T.spread(60)[15:]:
        if T.a[int((T.H - y * T.k) % T.H), int(x * T.k) % T.W].sum() < .1:
            T.at(x, y, .0013, disc(int(T.rng.integers(1, 4))))
    return T


def d_cherries():
    T = Tile(.17, seed=9)
    for i, (x, y) in enumerate(T.drop(3, 4)):
        g = -1 if i // 3 % 2 else 1
        top = (x + g * .003, y + .017)
        for q, (bx, by) in enumerate(((-.0085, -.010), (.0085, -.013))):
            t = np.linspace(0, 1, 30)[:, None]
            a, b, c = np.array(top), np.array([x + g * bx * .4, y + .008]), np.array([x + g * bx, y + by + .006])
            T.stroke((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t ** 2 * c, .0012, 3)
            T.at(x + g * bx, y + by, .0080, disc(1, 1.12, round_=.9), r=1.15)
            T.at(x + g * bx - .0028, y + by + .0030, .0019, disc(4, 1.1))
        T.at(*top, .017, leaf(2, .24, 7, 1.05, .1), -g * 72, r=1.05).at(*top, .011, leaf(2, .24, 5, .85, .1), g * 58, r=1.05)
    return T


def d_leaves():
    T = Tile(.24, seed=10)
    for i, (x, y) in enumerate(T.spread(19)):
        a, area, L = T.rng.uniform(0, 360), 1 + i % 4, T.rng.uniform(.9, 1.15)
        q = math.radians(a + 90)
        n = 4
        S = .052 * L
        T.stroke([(x, y), (x + S * .9 * math.cos(q), y + S * .9 * math.sin(q))], .0011, area, .8)
        for k in range(n):
            px, py = x + S * (.18 + .20 * k) * math.cos(q), y + S * (.18 + .20 * k) * math.sin(q)
            for g in (-1, 1):
                T.at(px, py, S * (.46 - .05 * k), leaf(area, .22, 6, 1.0 if g > 0 else .84, .08 * g), a + g * 50, r=1.05)
        T.at(x + S * .86 * math.cos(q), y + S * .86 * math.sin(q), S * .36, leaf(area, .22, 6, 1.0), a, r=1.05)
    return T


def d_bolts():
    from hm.outfit.prints import BOLT

    return _toss(.18, 20, 4, [(BOLT, 1, 3), (BOLT, 2, 1)], .0135, 24)


def d_memphis():
    T = Tile(.30, seed=12)
    P = T.spread(42)
    for i, (x, y) in enumerate(P):
        a, t = int(T.rng.integers(1, 5)), T.rng.uniform(0, 360)
        k = i % 9
        z = np.linspace(-1, 1, 90)
        if k == 0:
            T.stroke(np.stack([z, .22 * np.sin(z * 3 * np.pi)], -1), .11, a, at=(x, y), size=.024, turn=t)
        elif k == 1:
            T.poly([(-1, -.7), (1, -.7), (0, 1)], a, at=(x, y), size=.0125, turn=t)
        elif k == 2:
            T.at(x, y, .0125, disc(a, ring=.26))
        elif k == 3:
            for u in range(4):
                for v in range(4):
                    T.at(x + (u - 1.5) * .0052, y + (v - 1.5) * .0052, .0012, disc(4))
        elif k == 4:
            T.stroke(np.stack([z, .30 * (np.abs((z * 3) % 2 - 1) * 2 - 1)], -1)[::3], .12, a, at=(x, y), size=.022, turn=t)
        elif k == 5:
            for g in ((1, .22), (.22, 1)):
                T.poly([(-g[0], -g[1]), (g[0], -g[1]), g, (-g[0], g[1])], a, at=(x, y), size=.0085, turn=t % 90)
        elif k == 6:
            b = np.linspace(0, np.pi, 40)
            T.poly(np.stack([np.cos(b), np.sin(b)], -1), a, at=(x, y), size=.016, turn=t)
        elif k == 7:
            for u in range(5):
                T.stroke([(-1, u * .4 - .8), (1, u * .4 - .8)], .13, 4, at=(x, y), size=.0115, turn=t)
        else:
            T.at(x, y, .0060, disc(a))
    return T


def d_circuit():
    T = Tile(.22, seed=13)
    n = 44
    g, used, rng = T.w / n, np.zeros((n, n), bool), T.rng
    D = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    chips = [(5, 6, 9, 9), (26, 28, 11, 7), (30, 8, 7, 7), (8, 30, 8, 8)]
    starts = []
    for x, y, w, h in chips:
        used[np.ix_(np.arange(x - 1, x + w + 1) % n, np.arange(y - 1, y + h + 1) % n)] = True
        starts += [(x + i, y - 2, 6) for i in range(0, w, 1)] + [(x + i, y + h + 1, 2) for i in range(0, w, 1)] + [(x - 2, y + i, 4) for i in range(0, h, 1)] + [(x + w + 1, y + i, 0) for i in range(0, h, 1)]
    starts += [(int(a), int(b), int(c) * 2) for a, b, c in zip(rng.integers(0, n, 150), rng.integers(0, n, 150), rng.integers(0, 4, 150))]
    for i, (x, y, d) in enumerate(starts):
        p = [(x, y)] if i >= sum(2 * (c[2] + c[3]) for c in chips) else [(x - D[d][0] * 1.4, y - D[d][1] * 1.4), (x, y)]
        if used[x % n, y % n]:
            continue
        used[x % n, y % n] = True
        for _ in range(int(rng.integers(5, 26))):
            if rng.random() < .22:
                d = (d + int(rng.choice([-1, 1]))) % 8
            q = None
            for e in (d, (d + 1) % 8, (d - 1) % 8):
                a, b = x + D[e][0], y + D[e][1]
                if not used[a % n, b % n] and not (e % 2 and used[a % n, y % n] and used[x % n, b % n]):
                    q, d = (a, b), e
                    break
            if q is None:
                break
            x, y = q
            used[x % n, y % n] = True
            p.append(q)
        if len(p) < 3:
            continue
        q = np.array(p, float) * g
        for a, b in zip(q[:-1], q[1:]):
            T.stroke([a - (b - a) * .12, b + (b - a) * .12], .0011, 3 if i % 11 == 0 else 1, 1.0)
        for e in (q[0], q[-1]) if len(p) and p[0] == (int(p[0][0]), int(p[0][1])) else (q[-1],):
            T.at(*e, .0019, disc(2)).at(*e, .0008, disc(0))
    for x, y, w, h in chips:
        X, Y = (x - .5) * g, (y - .5) * g
        T.poly([(X, Y), (X + w * g, Y), (X + w * g, Y + h * g), (X, Y + h * g)], 1, .55)
        T.poly([(X + .0006, Y + .0006), (X + w * g - .0006, Y + .0006), (X + w * g - .0006, Y + h * g - .0006), (X + .0006, Y + h * g - .0006)], 4, 1.0)
        for i in range(3):
            T.poly([(X + .004, Y + h * g - .008 - i * .0045), (X + w * g * (.75 - .2 * i), Y + h * g - .008 - i * .0045), (X + w * g * (.75 - .2 * i), Y + h * g - .0062 - i * .0045), (X + .004, Y + h * g - .0062 - i * .0045)], 1, .5)
    return T


def d_tribal():
    """Bands in the manner of printed bark cloth: teeth, hooks, spears, combs."""
    T = Tile(.24, .36, seed=14)
    y, W = 0.0, T.w

    def rule(h, area=1):
        nonlocal y
        T.poly([(-.001, y), (W + .001, y), (W + .001, y + h), (-.001, y + h)], area)
        y += h

    def teeth(n, h, up=True, area=1, fill=1.0):
        nonlocal y
        for i in range(n):
            a = W * i / n
            T.poly([(a, y if up else y + h), (a + W / n * fill, y if up else y + h), (a + W / n * fill / 2, y + h if up else y)], area)
        y += h

    def hooks(n, h):
        nonlocal y
        for i in range(n):
            x0 = W * (i + .5) / n
            a = np.linspace(0, 3.3 * np.pi, 160)
            r = .46 * h * (1 - a / (3.3 * np.pi)) ** .85 + .0008
            g = 1 if i % 2 else -1
            p = np.stack([x0 + g * r * np.cos(a + np.pi / 2), y + h / 2 + g * r * np.sin(a + np.pi / 2)], -1)
            q = np.stack([x0 - g * np.linspace(W / n * .86, 0, 30), y + h / 2 + g * np.full(30, .46 * h)], -1)
            T.stroke(np.concatenate([q[:-1], p]), np.r_[np.linspace(.0010, .0050, 29), .0050 * (1 - a / (3.3 * np.pi)) + .0018], 1)
        y += h

    def spears(n, h):
        nonlocal y
        for i in range(n):
            x0 = W * (i + .5) / n
            for k, (s, area) in enumerate(((1, 1), (.66, 0), (.36, 2))):
                T.poly([(x0, y + h / 2 + h / 2 * s), (x0 + W / n / 2 * s, y + h / 2), (x0, y + h / 2 - h / 2 * s), (x0 - W / n / 2 * s, y + h / 2)], area)
        y += h

    def comb(n, h, lean):
        nonlocal y
        for i in range(n):
            x0 = W * i / n
            T.poly([(x0, y), (x0 + W / n * .5, y), (x0 + W / n * .5 + lean, y + h), (x0 + lean, y + h)], 1)
        y += h

    rows = [lambda: rule(.006), lambda: teeth(16, .020), lambda: rule(.004, 2), lambda: teeth(16, .020, False), lambda: rule(.006), lambda: gap(.006), lambda: hooks(6, .046), lambda: gap(.006), lambda: rule(.004), lambda: comb(30, .016, .008), lambda: rule(.0025), lambda: comb(30, .016, -.008), lambda: rule(.004), lambda: gap(.005),
            lambda: spears(8, .040), lambda: gap(.005), lambda: rule(.006), lambda: teeth(24, .013, True), lambda: gap(.004), lambda: teeth(24, .013, True), lambda: rule(.003, 2), lambda: gap(.006), lambda: hooks(8, .034), lambda: gap(.006), lambda: rule(.0065), lambda: teeth(12, .026, False, 1, .92), lambda: gap(.0)]

    def gap(h):
        nonlocal y
        y += h

    for r in rows:
        r()
    k = T.h / y  # the bands fill the repeat exactly
    T.a = cv2.resize(T.a[T.H - int(round(y * T.k)):], (T.W, T.H), interpolation=cv2.INTER_AREA) if k > 1 else T.a
    T.s = cv2.resize(T.s[T.H - int(round(y * T.k)):], (T.W, T.H), interpolation=cv2.INTER_AREA) if k > 1 else T.s
    return T


def patterns(names=()):
    f = OUT / "patterns.npz"
    try:
        old = dict(np.load(f)) if f.exists() else {}
    except (OSError, ValueError, zipfile.BadZipFile):
        old = {}
    for k, g in list(globals().items()):
        if k.startswith("d_") and (not names or k[2:] in names):
            T = g()
            old[k[2:]], old[k[2:] + "_size"] = T.save(.06 if k[2:] in ("stars", "bolts", "memphis", "circuit", "bandana", "hearts", "skulls", "clouds") else .12)
            print(k[2:], old[k[2:]].shape, "cover %.2f" % (T.a.sum(-1).mean()), flush=True)
            tmp = f.with_name("patterns_new.npz")  # never leave half a file behind
            np.savez_compressed(tmp, **old)
            os.replace(tmp, f)
    print(f.stat().st_size // 1024, "KB")


def sources(folder):
    from collections import defaultdict

    by = defaultdict(list)
    for f in sorted(pathlib.Path(folder).glob("*.svg")):
        a, n = f.stem.split("_", 1)
        by[a].append(n)
    L = [{"files": [f"fonts/{k}.ttf", *[f"fonts/{q.name}" for q in (OUT / "fonts").glob(f"{k}-*.txt")]], "title": t, "author": a, "licence": "Apache-2.0" if list((OUT / "fonts").glob(f"{k}-APACHE.txt")) else "OFL-1.1", "url": "https://github.com/google/fonts", "changes": "none, renamed"} for k, (t, a) in FONTS.items()]
    names = {"lorc": "Lorc", "delapouite": "Delapouite", "carl-olsen": "Carl Olsen", "caro-asercion": "Caro Asercion", "skoll": "Skoll", "badges": "game-icons.net badges"}
    L += [{"files": ["shapes.npz"], "title": "Icons: " + ", ".join(n), "author": names.get(a, a), "licence": "CC-BY-3.0", "url": "https://game-icons.net", "changes": "outlines only, scaled, used inside own compositions"} for a, n in by.items()]
    L.append({"files": ["patterns.npz"], "title": "Drawn repeats", "author": "Humanoid Maker (tools/build_prints.py)", "licence": "Apache-2.0", "url": "", "changes": "skulls and butterflies use outlines from shapes.npz"})
    (OUT / "SOURCES.json").write_text(json.dumps(L, indent=1), encoding="utf8")
    print(len(L), "sources")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "fonts":
        (OUT / "fonts").mkdir(exist_ok=True)
        for f in pathlib.Path(rest[0]).iterdir():
            shutil.copy2(f, OUT / "fonts" / f.name)
        print(len(list((OUT / "fonts").glob("*.ttf"))), "fonts")
    else:
        {"shapes": shapes, "patterns": lambda *n: patterns(n), "sources": sources}[what](*rest)
