"""Paints one nail: the natural nail with its bed, half moon and white edge, what life did to it, then polish and nail art.

Everything is drawn in millimetres on a small picture of the nail; the result is colour (linear), roughness, metal, shine (clear coat)
and height (mm), which `__init__` packs into the shared nail atlas.
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from ..noise import fbm, worley
from ..registry import linear
from .plate import ROOT, Nail, rows, smooth, split

FINISHES = ("cream", "gloss", "matte", "jelly", "metallic", "chrome", "glitter", "holographic", "magnetic")
DESIGNS = ("plain", "french", "half_moon", "ombre", "stripes", "dots", "tips", "flowers", "hearts", "flames", "gems", "galaxy", "checker", "accent", "all_different")
ART = ("french", "half_moon", "ombre", "stripes", "dots", "tips", "flowers", "hearts", "flames", "checker")
MOON = (3.4, 2.1, 1.9, 1.3, .5, 3.0, .8, .6, .4, .2)  # height of the half moon in mm, thumb to little toe


@dataclasses.dataclass
class Look:
    """What one nail wears."""

    color: str = ""
    color2: str = ""
    finish: str = "cream"
    design: str = "plain"
    chipped: float = 0.0
    gel: float = 0.0
    condition: str = "clean"
    amount: float = .7
    age: float = 0.0  # 0 at 25 .. 1 at 85
    male: float = .5
    skin: tuple = (.02, .011, (1, 1, 1))  # melanin, blood, tint of the skin
    seed: int = 1


class Sheet:
    """The picture of one nail: where each pixel lies (mm), and the layers painted so far."""

    def __init__(self, n: Nail, size):
        self.n, self.size = n, size
        g = (np.arange(size, dtype=np.float32) + .5) / size
        s, v = np.meshgrid((g - .5) / .485, g)
        self.vb, self.ve = split(n)
        self.under = v > self.ve + .004
        s = np.clip(s, -1.03, 1.03)
        y = rows(n, np.clip(s, -1, 1), np.minimum(v, self.ve)).astype(np.float32)
        self.s, self.v, self.y = s, v, y
        self.w = np.float32(n.half_width(y) * n._taper(y))
        self.x = s * self.w
        self.dc = (y - n.cuticle(np.clip(s, -1, 1))).astype(np.float32)  # from the cuticle
        self.db = (y - n.band(np.clip(s, -1, 1))).astype(np.float32)  # + beyond the pink bed
        self.de = (n.end(np.clip(s, -1, 1)) - y).astype(np.float32)  # from the free edge
        self.ds = self.w * (1 - np.abs(s))  # from the nearer side
        self.len = float(n.tip() - n.p[4])
        self.t = np.clip((y - n.p[4]) / self.len, 0, 1)
        self.C = np.zeros((size, size, 3), np.float32)
        self.R = np.full((size, size), .36, np.float32)
        self.M = np.zeros((size, size), np.float32)
        self.K = np.zeros((size, size), np.float32)
        self.H = np.zeros((size, size), np.float32)
        self.px = 2 * float(n.p[2]) / (.97 * size)  # mm per pixel across

    def noise(self, mm, seed, octaves=3, stretch=1.0):
        """-1..1 with features of `mm`; stretch > 1 makes them longer along the nail."""
        return self._fbm(mm, octaves, lambda x, y: (x / mm, y / (mm * stretch), .37), seed)

    def across(self, mm, seed, octaves=3):
        """Noise that only changes across the nail: growth ridges. Drifts a little along it."""
        return self._fbm(mm, octaves, lambda x, y: (x / mm, y / 26, .7), seed)

    def _fbm(self, mm, octaves, at, seed):
        r = int(np.clip(mm / 2 ** (octaves - 1) / (2.2 * self.px), 1, 8))  # coarse noise needs few points
        i = np.arange(r // 2, self.size, r)
        a = at(self.x[np.ix_(i, i)], self.y[np.ix_(i, i)])
        z = self.x[np.ix_(i, i)]
        P = np.stack([np.broadcast_to(np.asarray(q, np.float32), z.shape) for q in a], -1).astype(np.float32)
        f = fbm(P, 1.0, octaves, seed=int(seed) % 100003).astype(np.float32) / .33
        return f if r == 1 else cv2.resize(f, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

    def over(self, a, color):
        self.C += a[..., None] * (np.asarray(color, np.float32) - self.C)


def mix(a, b, t):
    return a + (b - a) * t


def natural(S: Sheet, L: Look, rng):
    """Bare nail."""
    from ..skin import pigment

    n = S.n
    m, b, tint = L.skin
    dark = float(np.clip((np.log(m) - np.log(.02)) / (np.log(.12) - np.log(.02)), 0, 1))
    mel = float(np.clip(m * .34, .0055, .040))
    sd = int(rng.integers(1 << 30))
    old, amt = L.age, L.amount
    tint = np.asarray(tint, np.float32)
    keratin = np.array([1.0, .965, .90], np.float32) ** (1 + 1.5 * old)
    bed = pigment.rgb(mel, .0175 - .005 * old) * keratin * tint * 1.04
    deep = pigment.rgb(mel * 1.15, .036) * keratin * tint
    pale = pigment.rgb(mel * .8, .0065) * np.array([1.02, 1.0, .97], np.float32) * tint
    # light passes through the plate: the pink deepens towards the free edge and at the sides, fades behind the middle
    n1, n2 = S.noise(3.2, sd + 1), S.noise(1.1, sd + 2, 2)
    S.C[:] = bed
    S.over(np.clip(.34 * smooth(.35, .95, S.t * S.len / max(n.bed_end - n.p[4], 1)) + .10 * n1 + .05 * n2 + .22 * smooth(1.6, .2, S.ds), 0, 1) * 1.0, deep)
    S.over(np.clip(.22 * np.exp(-((S.x / (.55 * S.w)) ** 2 + ((S.t - .42) / .22) ** 2)) + .06 * n1, 0, 1), pale)
    # half moon
    h = MOON[n.index] * float(np.clip(1 + .35 * rng.standard_normal(), .3, 1.6)) * (1 - .55 * old) * (1 - .35 * dark)
    moon = smooth(.75, -.65, S.dc - h * np.sqrt(np.clip(1 - (S.x / (.80 * S.w)) ** 2, 0, 1)) + .16 * n1 + .06 * n2) * smooth(.2, 1.3, h)
    S.over(.40 * moon, (.55 * bed + .45 * np.array([.80, .68, .61], np.float32)) * (1 - .15 * dark))
    # reddish line before the white edge, then the white edge with what is behind it
    S.over(.34 * np.exp(-.5 * ((S.db + .50 + .10 * n1) / .40) ** 2) * smooth(.0, 1.0, S.db + 2.0), pigment.rgb(mel * 1.6, .050) * tint)
    white = np.array([.665, .600, .515] if not n.toe else [.52, .44, .355], np.float32) * keratin * (1 - (.10 if not n.toe else .22) * dark)
    seen = pigment.rgb(m * .5, b * 1.6) * tint * .62  # the finger tip shows through the clear edge, darker the closer
    free = smooth(-.14, .20, S.db + .10 * S.noise(.9, sd + 3, 2) + .08 * n1)
    S.over(free, white + (seen - white) * ((.42 if not n.toe else .60) * np.exp(-np.maximum(S.db, 0) / .8) + (.12 if not n.toe else .25))[..., None])
    S.C *= (1 - .22 * smooth(.32, .02, S.de) * smooth(0, .3, S.db))[..., None]  # the cut edge
    if dark > .3:  # brown lines are common in dark skin
        for _ in range(int(rng.integers(0, 3))):
            c = rng.uniform(-.7, .7)
            S.over(.22 * dark * np.exp(-.5 * ((S.x - c * S.w) / rng.uniform(.12, .5)) ** 2) * smooth(1.2, -.2, S.db), pigment.rgb(m * .9, .012) * tint)
    # relief: fine growth lines, stronger with age; a slight wave so reflections are not perfectly straight
    ridge = (.0016 + .0125 * old ** 1.2 + .0008 * L.male) * (4.5 * amt + 1 if L.condition == "ridged" else 1)
    r1 = S.across(.55, sd + 5, 3)
    S.H += ridge * r1 + .010 * S.across(3.4, sd + 6, 2) + .010 * S.noise(4.5, sd + 7, 2)
    S.H += .00045 * S.noise(.10, sd + 8, 2, 2.5)
    S.C *= (1 + (.012 + .05 * (L.condition == "ridged") + .02 * old) * r1)[..., None]
    S.R[:] = .30 + .045 * S.noise(1.3, sd + 9, 3) + .07 * old + .04 * L.male
    S.K[:] = .30 * (1 - .45 * L.male) * (1 - .6 * old)
    if L.condition == "ridged":
        for _ in range(3):  # cross grooves
            y0 = rng.uniform(.2, .85) * S.len + n.p[4]
            g = np.exp(-.5 * ((S.y - y0 + .35 * (S.x / S.w) ** 2 * 1.2 + .15 * n1) / .35) ** 2)
            S.H -= .035 * amt * g * rng.uniform(.5, 1)
        S.R += .08 * amt
    elif L.condition == "yellowed":
        a = amt * np.clip(.62 + .22 * n1 + .25 * S.t, 0, 1)
        S.over(a * .92, np.array([.52, .345, .118], np.float32))
        S.over(a * .30 * smooth(.2, .8, n2 * .5 + .5) * smooth(.4, 1, S.t), np.array([.27, .155, .05], np.float32))
        S.H += .02 * amt * S.noise(.8, sd + 12, 3)
        S.R += .14 * amt
        S.K *= .4
    elif L.condition == "brittle":
        k = amt * smooth(-2.6, .4, S.db + .9 * n1)
        flake = smooth(-.1, .35, S.noise(1.3, sd + 13, 4, .45) + .35 * n2)
        S.over(.62 * k * flake, np.array([.80, .77, .70], np.float32))
        S.H -= .035 * k * flake
        for _ in range(4):  # splits that run back from the edge
            c, d = rng.uniform(-.85, .85), rng.uniform(1.2, 4.0) * amt
            line = np.exp(-.5 * ((S.x - c * S.w - .22 * S.noise(1.2, sd + 14 + int(d * 90), 2)) / .055) ** 2) * smooth(d + .3, d - .3, S.de)
            S.C *= (1 - .55 * line)[..., None]
            S.H -= .05 * line
        S.R += .16 * amt * np.clip(k + .3, 0, 1)
        S.K *= .3
    if L.condition == "bruised" and (n.index in (0, 1, 5) or rng.random() < .28):
        big = amt * (1.0 if n.index in (0, 5) else rng.uniform(.45, .9))
        cx, cy = rng.uniform(-.25, .25) * n.p[2], n.p[4] + S.len * rng.uniform(.28, .5)
        d = np.sqrt(((S.x - cx) / (n.p[2] * (.45 + .55 * big))) ** 2 + ((S.y - cy) / (S.len * (.20 + .30 * big))) ** 2) + .20 * n1 + .07 * n2
        S.over(.55 * smooth(1.35, .75, d), np.array([.25, .075, .085], np.float32))
        S.over(.93 * smooth(1.02, .62, d), np.array([.030, .009, .014], np.float32))
    # thin skin that creeps onto the plate, rough and pale
    skin = pigment.rgb(m * .85, b * 1.35) * tint
    creep = smooth(.62, .08, S.dc + .16 * S.noise(.55, sd + 20, 3) + .10 * n1)
    S.over(.60 * creep, skin)
    S.R += .22 * creep
    S.H += .030 * creep
    S.over(.40 * smooth(.55, .05, S.ds + .12 * n2), skin * np.array([.80, .66, .62], np.float32))
    S.K *= 1 - creep


def dirt(S: Sheet, L: Look, rng):
    a = L.amount
    sd = int(rng.integers(1 << 30))
    n1, n2 = S.noise(1.6, sd, 4), S.noise(.35, sd + 1, 3)
    soil = np.array([.040, .027, .017], np.float32)
    S.over(np.clip(.97 * smooth(-.25, .30, S.db + .30 * n1 + .10 * n2) * smooth(-.05, .35, S.de + .25 * a + .16 * n1), 0, 1) * min(1, .45 + a), soil)
    rim = np.maximum(smooth(.75, .05, S.dc + .18 * n1), smooth(.70, .05, S.ds + .15 * n1))
    S.over(np.clip(.85 * a * rim * (.75 + .25 * n2), 0, 1), soil * 1.3)
    S.over(np.clip(a * (.16 + .20 * n1 + .22 * smooth(.25, .9, n2)), 0, .8), soil * 2.6)
    S.R += .22 * a
    S.K *= 1 - .8 * a


# ---------------------------------------------------------------- polish
def _hsv(h, s, v):
    h = (h % 1.0) * 6
    k = np.stack([np.abs(h - 3) - 1, 2 - np.abs(h - 2), 2 - np.abs(h - 4)], -1).clip(0, 1)
    return (v * (1 - s))[..., None] + (v * s)[..., None] * k


class Coat:
    """Colour, gloss and metal of a lacquer, before it is laid on the nail."""

    def __init__(self, S, color, finish, rng):
        c = np.asarray(color, np.float32)
        z = S.size
        self.C = np.tile(c, (z, z, 1)).astype(np.float32)
        self.R, self.M = np.full((z, z), .17, np.float32), np.zeros((z, z), np.float32)
        self.H, self.K, self.cover = np.zeros((z, z), np.float32), np.full((z, z), .85, np.float32), 1.0
        sd = int(rng.integers(1 << 30))
        if finish == "gloss":
            self.R[:], self.K[:] = .07, 1.0
        elif finish == "matte":
            self.R[:], self.K[:] = .62, 0.0
            self.H += .0012 * S.noise(.12, sd, 2)
        elif finish == "jelly":
            self.cover = .68
            self.C *= .92
            self.R[:], self.K[:] = .06, 1.0
        elif finish in ("metallic", "holographic", "glitter", "magnetic"):
            size = {"metallic": .070, "holographic": .085, "glitter": .20, "magnetic": .055}[finish] * max(1.0, S.px / .035)
            P = np.stack([S.x, S.y, np.zeros_like(S.x)], -1).astype(np.float32)
            f1, _, ids = worley(P, 1 / size, .9, sd % 100003)[:3]
            r1, r2 = _cell(ids, 1), _cell(ids, 2)
            tilt = r1 * 2 - 1
            if finish == "metallic":
                self.C *= (.86 + .22 * r1)[..., None]
                self.R[:], self.M[:] = .30, .92
                self.H += .0011 * tilt
            elif finish == "holographic":
                hue = .075 * S.x + .055 * S.y + .30 * r1 + .10 * S.noise(4, sd + 2, 2)
                rainbow = _hsv(hue, np.full_like(hue, .62), np.ones_like(hue))
                self.C = np.clip(mix(np.clip(c * 1.1 + .25, 0, 1), rainbow, .55) * (.70 + .45 * r2)[..., None], 0, 1)
                self.R[:], self.M[:] = .24, 1.0
                self.H += .0016 * tilt
            elif finish == "glitter":
                flake = (r2 > .34) & (f1 < .62)
                hue = _hsv(r1 * 3.0, np.full_like(r1, .35), np.ones_like(r1))
                bright = .35 + 1.0 * r1 ** 2
                self.C *= .62
                self.C[flake] = np.clip((np.clip(c * 1.25 + .10, 0, 1) * mix(np.ones(3, np.float32), hue, .35) * bright[..., None])[flake], 0, 1)
                self.R[:], self.M[flake] = .16, 1.0
                self.H += np.where(flake, .010 * tilt * (f1 - .3), 0) + .004 * flake
            else:  # magnetic "cat eye": a bright line of aligned pigment that hangs in dark lacquer
                a = .55 + .25 * float(rng.uniform(-1, 1))
                d = (S.x * np.cos(a) + (S.y - S.n.p[4] - .5 * S.len) * np.sin(a) * .55 + .28 * S.noise(3, sd + 3, 2)) / 1.25
                glow = np.exp(-np.abs(d) ** 1.5) + .16 * np.exp(-.5 * (d / 2.6) ** 2)
                self.C = np.clip(c * .16 + (c * 1.1 + .10) * (glow * (.72 + .55 * r1))[..., None], 0, 1).astype(np.float32)
                self.R[:], self.M[:] = .26, .85
        elif finish == "chrome":
            self.C = np.clip(c * .82 + .16, 0, 1) * np.ones((z, z, 1), np.float32)
            self.R[:], self.M[:], self.K[:] = .045, 1.0, .35


def _cell(ids, k):
    """Another random number per cell, 0..1, from the one the noise gives."""
    x = ids.astype(np.float64) * (7919.37 + 1031.7 * k) + .137 * k
    return (x - np.floor(x)).astype(np.float32)


def lay(S: Sheet, coat: Coat, mask, thick=.055):
    """Put a lacquer on the nail where mask is 1."""
    a = np.clip(mask * coat.cover, 0, 1)
    if coat.cover < 1:  # sheer: tints what is below
        tinted = S.C * np.clip(coat.C / max(float(coat.C.max()), .05), 0, 1) ** .9
        S.C += (mask * .55)[..., None] * (tinted - S.C)
        a = a * .62
    S.C += a[..., None] * (coat.C - S.C)
    for k in ("R", "M", "K"):
        o = getattr(S, k)
        o += mask * (getattr(coat, k) - o)
    S.H *= 1 - .8 * mask  # lacquer fills the ridges
    S.H += mask * (coat.H + thick)


def _soft(d, px, k=1.2):
    """Signed distance in mm -> antialiased mask."""
    return np.clip(.5 + d / (k * px), 0, 1)


def art(S: Sheet, design, rng):
    """Mask of the second colour for a design, 0..1, and optional extra (mask, colour) spots."""
    n, px = S.n, S.px
    x, y0 = S.x, S.y - n.p[4]
    u = S.x / S.w
    w = float(n.p[2])
    L = S.len
    extra = []
    if design == "french":
        depth = max(L * .17, L - (n.bed_end - n.p[4]) + .35)
        d = S.t * L - (L - depth) + (.36 * w) * (np.abs(u) ** 2.1) - .10 * w
        m = _soft(d, px, 1.6)
    elif design == "half_moon":
        h = max(.26 * L, 2.0)
        m = _soft(h * np.sqrt(np.clip(1 - (x / (.92 * w)) ** 2, 0, 1)) - y0 - .2, px, 1.6)
    elif design == "ombre":
        m = smooth(.18, .86, S.t + .10 * S.noise(.30 * max(1, px / .04), int(rng.integers(1 << 30)), 3))
    elif design == "stripes":
        a = float(rng.choice([0, .6, -.6, np.pi / 2]))
        q = (x * np.cos(a) + y0 * np.sin(a)) / 2.05
        m = _soft((.27 - np.abs((q % 1) - .5)) * 2.05, px)
    elif design == "checker":
        k = w / 2.0
        q = np.sin(np.pi * (x / k)) * np.sin(np.pi * (y0 / k))
        m = np.clip(.5 + q * k / (px * 3.2), 0, 1)
    elif design == "dots":
        k = w * .52
        r = np.floor(y0 / (k * .87))
        cx = (x / k + .5 * (r % 2)) % 1 - .5
        cy = (y0 / (k * .87)) % 1 - .5
        m = _soft(k * (.27 - np.sqrt(cx ** 2 + (cy * .87) ** 2)), px)
    elif design == "tips":
        m = _soft(y0 - L * .58 - np.abs(x) * .95 * L / (2.6 * w) + .0, px, 1.6)
    elif design == "flames":
        m = np.zeros_like(x)
        for i, c in enumerate(np.linspace(-.78, .78, 5)):
            h = L * (.50 + .28 * ((i * 7) % 3) / 2) * (1 - .12 * abs(c))
            q = np.clip((L - y0) / h, 0, 1)
            half = w * .27 * (1 - q) ** .8 * (1 + .25 * np.sin(q * 5 + i))
            cx = c * w + w * .20 * np.sin(q * 4.2 + i * 1.7) * q
            m = np.maximum(m, _soft(half - np.abs(x - cx), px) * (y0 > L - h - .1))
        m = np.maximum(m, smooth(L * .80, L * .86, y0))
    elif design in ("flowers", "hearts"):
        m = np.zeros_like(x)
        k = 3 if L > 10 else 2
        spots = [(rng.uniform(-.45, .45) * w, L * (i + .5 + rng.uniform(-.12, .12)) / k, rng.uniform(.8, 1.12)) for i in range(k)]
        for cx, cy, g in spots:
            r = min(.50 * w, .19 * L) * g
            X, Y = (x - cx) / r, (y0 - cy) / r
            if design == "hearts":
                Yh = -Y * 1.05 + .10
                q = np.sqrt(np.abs(X)) * .72 - Yh * 1.0
                d = 1 - np.sqrt(X ** 2 * 1.15 + (Yh - .62 * np.sqrt(np.abs(X) + 1e-6)) ** 2 * 1.45)
                m = np.maximum(m, _soft(d * r * .8, px))
            else:
                rho, th = np.hypot(X, Y), np.arctan2(Y, X) + g * 3
                petal = .62 + .34 * np.abs(np.cos(2.5 * th))
                m = np.maximum(m, _soft((petal - rho) * r, px))
                extra.append((_soft((.27 - rho) * r, px), (.83, .50, .05)))
                leaf = np.hypot((X - .95) / .55, (Y - .75) / .24)
                extra.append((_soft((1 - np.hypot(((X - .9) * .8 + (Y - .8) * .6) / .52, (-(X - .9) * .6 + (Y - .8) * .8) / .22)) * r * .25, px) * (1 - _soft((petal - rho) * r, px)), (.08, .23, .06)))
    else:
        m = np.zeros_like(x)
    return m.astype(np.float32), extra


def lacquer(S: Sheet, L: Look, rng):
    """Base colour, art, top coat, chips."""
    n = S.n
    sd = int(rng.integers(1 << 30))
    design = L.design
    c1 = np.array(linear(L.color)) if L.color else None
    if L.color2:
        c2 = np.array(linear(L.color2))
    elif design in ("french", "half_moon", "tips") and c1 is None or design == "french":
        c2 = np.array([.90, .88, .84])
    else:
        lum = .5 if c1 is None else float(c1 @ [.21, .72, .07])
        c2 = np.array([.90, .87, .82]) if lum < .35 else np.array([.025, .022, .028])
    wob = .06 * S.noise(1.6, sd, 2)
    edge = np.minimum(S.dc - .30, S.ds - .10) + wob  # painted by hand: a small gap at the skin
    cover = _soft(edge, S.px, 2.2)
    side = np.clip(np.minimum(edge, S.de + .12) / .42, 0, 1)
    dome = np.sqrt(np.clip(side * (2 - side), 0, 1))  # lacquer rounds off at its edge
    if c1 is None:  # bare or sheer base under the art
        base = Coat(S, (.86, .58, .50), "jelly", rng)
        base.cover = .22
    else:
        base = Coat(S, c1, L.finish, rng)
    if design == "galaxy":
        a, b, c = S.noise(3.0, sd + 1, 4), S.noise(1.6, sd + 2, 4), S.noise(.9, sd + 3, 3)
        deep = np.array([.010, .008, .030], np.float32) if c1 is None else (c1 * .10 + .004).astype(np.float32)
        base = Coat(S, deep, "gloss", rng)
        g1 = np.array([.42, .05, .42], np.float32) if not L.color2 else np.asarray(c2, np.float32)
        base.C += (smooth(-.1, 1.0, a) ** 1.3)[..., None] * (g1 - base.C) * .85
        base.C += (smooth(.15, 1.1, b) ** 1.5)[..., None] * (np.array([.05, .28, .62], np.float32) - base.C) * .75
        base.C += (smooth(.5, 1.25, a * .6 + b * .5 + c * .3))[..., None] * (np.array([.92, .78, .88], np.float32) - base.C) * .7
        P = np.stack([S.x, S.y, np.zeros_like(S.x)], -1).astype(np.float32)
        f1, _, ids = worley(P, 1 / .62, 1.0, sd % 100003)[:3]
        star = _soft((.02 + .085 * _cell(ids, 3) ** 4 - f1 * .62), S.px, 1.0) * (_cell(ids, 4) > .35)
        base.C += star[..., None] * (1 - base.C)
    lay(S, base, cover, 0)
    H = .055 * dome * cover
    if design not in ("plain", "galaxy", "gems"):
        m, extra = art(S, design, rng)
        fin = L.finish if L.finish not in ("jelly", "magnetic") else "gloss"
        if design in ("french", "half_moon", "tips", "ombre") and c1 is None:
            fin = "gloss"
        top = Coat(S, c2, fin if design not in ("flowers", "hearts", "flames", "dots") else ("gloss" if fin in ("holographic", "chrome", "metallic", "glitter") else fin), rng)
        k = m * cover
        lay(S, top, k, 0)
        H = H + .022 * cv2.GaussianBlur(k, (0, 0), max(.05 / S.px, .6))
        for q, col in extra:
            q = q * cover
            lay(S, Coat(S, col, "matte" if L.finish == "matte" else "gloss", rng), q, 0)
            H = H + .012 * q
        if design == "flames" and not L.color2:  # hot core
            q = m * cover * smooth(.35, .75, S.t)
            S.over(.9 * q, (.90, .13, .02) if c1 is None or c1[0] < .3 else (.95, .62, .05))
    if L.finish == "matte":
        S.K *= 1 - cover
    if L.gel > 0:  # thick, very smooth, mirror-like
        a = L.gel * cover
        S.K += a * (1 - S.K)
        S.R += a * (.05 - S.R) * (S.M < .5)
        H = H * (1 + 2.2 * L.gel)
    if L.chipped > 0:
        a = L.chipped
        rag = .55 * S.noise(1.5, sd + 9, 4) + .30 * S.noise(.45, sd + 10, 3)
        tip = S.de / (.55 + 3.0 * a) + rag * 1.15 - .25
        isle = S.noise(2.6, sd + 11, 3) - (1.45 - 1.15 * a) + .25 * rag
        gone = np.maximum(smooth(.10, -.10, tip), smooth(-.03, .10, isle + .5 * smooth(.35, 1, S.t)))
        gone = np.clip(np.maximum(gone, smooth(.10, -.12, (S.ds + 2 * S.dc * .4) / (.30 + .8 * a) + rag - .2)), 0, 1)
        k = _soft((gone - .5) * .5, S.px, 2.5) * cover
        old = S.bare
        for q in "CRMK":
            o = getattr(S, q)
            f = k[..., None] if o.ndim == 3 else k
            o += f * (old[q] - o)
        H = H * (1 - k)
        S.H += k * (old["H"] - S.H)
    S.H += H


def paint(n: Nail, L: Look, rng, size) -> Sheet:
    S = Sheet(n, size)
    natural(S, L, rng)
    if L.color or L.design != "plain":
        S.bare = {q: getattr(S, q).copy() for q in "CRMKH"}
        lacquer(S, L, rng)
    if L.condition == "dirty":
        dirt(S, L, rng)
    # underside and rim: what is seen from below or at the edge
    u = S.under
    col = np.array([.62, .55, .44], np.float32) * (.45 if L.condition == "dirty" else 1)
    if L.color and S.n.length > 2.5:
        col = col * .7 + .3 * np.array(linear(L.color), np.float32)
    S.C[u], S.R[u], S.M[u], S.K[u], S.H[u] = col, .45, 0, 0, 0
    np.clip(S.C, 0, 1, S.C)
    np.clip(S.R, .035, .95, S.R)
    np.clip(S.K, 0, 1, S.K)
    np.clip(S.M, 0, 1, S.M)
    return S


def normal(S: Sheet, strength=1.0):
    """Tangent-space normal picture of the height layer, uint8 OpenGL."""
    H = S.H
    # picture steps in mm: x along a row, y along a column
    sx = np.maximum(np.gradient(S.x, axis=1), 1e-4)
    sy = np.maximum(np.gradient(S.y, axis=0), 1e-4)
    gx = np.gradient(H, axis=1) / sx * strength
    gy = np.gradient(H, axis=0) / sy * strength
    gx[S.under | (S.v > S.ve - .004)] = 0
    gy[S.under | (S.v > S.ve - .004)] = 0
    gx, gy = np.clip(gx, -1.2, 1.2), np.clip(gy, -1.2, 1.2)
    k = 1 / np.sqrt(gx * gx + gy * gy + 1)
    N = np.stack([-gx * k, -gy * k, k], -1)
    return ((N * .5 + .5) * 255 + .5).astype(np.uint8)
