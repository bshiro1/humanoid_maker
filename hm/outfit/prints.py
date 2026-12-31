"""Prints on clothes: words, numbers, graphics and own pictures, as ink, cracked ink, puff ink, embroidery, foil or glitter.

A print is a dictionary: art (id from ARTS, "text", "number" or "image"), text, image (path), place (id from PLACES), size (1 = usual), colors (up to three
'#rrggbb'), style (id from STYLES), font (id from FONTS), x y (metres sideways and up from the usual spot), angle (degrees).

The place is found on the garment itself (collar, sleeve, hem), and the print lies flat on the cloth panels there, so it works on every item. Shapes come from
data/prints/shapes.npz (outlines, see data/prints/SOURCES.json); the compositions are made here."""
from __future__ import annotations

import functools
import math
import pathlib

import cv2
import numpy as np

from .. import geom
from . import fabric
from . import paint_kernels as K
from . import pattern as pt

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "prints"
FONTS = {"block": "Block", "narrow": "Narrow", "college": "College", "script": "Script", "gothic": "Gothic", "stencil": "Stencil", "army": "Army", "pixel": "Pixel", "marker": "Marker", "western": "Western", "scifi": "Science fiction", "typewriter": "Typewriter", "horror": "Horror",
         "comic": "Comic", "neon": "Neon lines", "retro": "Retro", "serif": "Elegant", "brush": "Brush"}
STYLES = {"ink": "Flat ink", "cracked": "Cracked old ink", "puff": "Raised puff ink", "embroidered": "Embroidered", "foil": "Metal foil", "glitter": "Glitter"}
PLACES = {  # id: (label, usual width in metres)
    "chest": ("Chest", .27), "left_chest": ("Left chest", .085), "right_chest": ("Right chest", .085), "belly": ("Low on the front", .24), "back": ("Back", .30), "neck_back": ("Below the neck", .08), "left_sleeve": ("Left sleeve", .075), "right_sleeve": ("Right sleeve", .075),
    "hem": ("Front hem", .07), "left_leg": ("Left leg", .085), "right_leg": ("Right leg", .085), "seat": ("Seat", .19),
}


# ---------------------------------------------------------------- drawing
def raster(contours, w, h, ss=2):
    """Coverage 0..255 of outlines (pixels, y down) where the winding number is not zero."""
    im = np.zeros((h * ss, w * ss), np.int8)
    for p in contours:
        q = np.asarray(p, np.float64) * ss
        x0, y0 = np.floor(q.min(0)).astype(int) - 1
        x1, y1 = np.ceil(q.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w * ss), min(y1, h * ss)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((q - [x0, y0] - .5) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        area = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        im[y0:y1, x0:x1] += m.astype(np.int8) * (1 if area > 0 else -1)
    return cv2.resize(((im != 0) * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)


@functools.lru_cache(maxsize=1)
def _shapes():
    return np.load(DATA / "shapes.npz")


@functools.lru_cache(maxsize=96)
def outline(name):
    """Contours of a stored shape, its longer side reaching from -1 to 1, y up."""
    z = _shapes()
    P, n = z[name].astype(np.float32) / 10000, z[name + "_n"]
    return np.split(P, np.cumsum(n)[:-1])


@functools.lru_cache(maxsize=40)
def font(name, size):
    from PIL import ImageFont

    f = DATA / "fonts" / f"{name if name in FONTS else 'block'}.ttf"
    return ImageFont.truetype(str(f), size)


def _open_zero(g):
    """Some faces have a dot in the middle of their zero: on a shirt a 10 reads as 18."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((g > 100).astype(np.uint8), connectivity=8)
    if n < 3:
        return g
    ring = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    away = cv2.dilate(((lab > 0) & (lab != ring)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(away & (lab != ring), 0, g).astype(g.dtype)


class Art:
    """A picture made of up to four inks. Coordinates: the design is `w` x `h` units, (0, 0) is its middle, y up."""

    def __init__(self, w, h, px):
        self.w, self.h, self.k = w, h, px / w
        self.W, self.H = int(round(px)), int(round(px * h / w))
        self.a = np.zeros((self.H, self.W, 4), np.float32)

    def xy(self):
        return np.meshgrid((np.arange(self.W) + .5) / self.k - self.w / 2, self.h / 2 - (np.arange(self.H) + .5) / self.k)

    def lay(self, m, ink):
        """m: coverage 0..1 (H, W); ink 1-4, or 0 to take ink away."""
        m = np.asarray(m, np.float32)
        self.a *= 1 - m[..., None]
        if ink:
            self.a[..., ink - 1] += m
        return self

    def px(self, p):
        p = np.asarray(p, np.float64)
        return np.stack([(p[..., 0] + self.w / 2) * self.k, (self.h / 2 - p[..., 1]) * self.k], -1)

    def poly(self, polys, ink, border=0, border_ink=0):
        polys = [polys] if np.ndim(polys[0][0]) == 0 else polys
        return self._bordered(raster([self.px(p) for p in polys], self.W, self.H).astype(np.float32) / 255, ink, border, border_ink)

    def _bordered(self, m, ink, border, border_ink):
        if border:
            r = max(1, int(round(border * self.k)))
            self.lay(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)), border_ink)
        return self.lay(m, ink)

    def line(self, p, width, ink, closed=False):
        im = np.zeros((self.H * 2, self.W * 2), np.uint8)
        q = [np.round(self.px(x) * 2 * 16).astype(np.int32) for x in ([p] if np.ndim(p[0][0]) == 0 else p)]
        cv2.polylines(im, q, closed, 255, max(1, int(round(width * self.k * 2))), cv2.LINE_AA, 4)
        return self.lay(cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_AREA) / 255, ink)

    def disc(self, x, y, r, ink):
        X, Y = self.xy()
        return self.lay(np.clip((r - np.hypot(X - x, Y - y)) * self.k + .5, 0, 1), ink)

    def ring(self, x, y, r, width, ink):
        X, Y = self.xy()
        return self.lay(np.clip((width / 2 - np.abs(np.hypot(X - x, Y - y) - r)) * self.k + .5, 0, 1), ink)

    def rect(self, x, y, w, h, ink):
        return self.poly([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)], ink)

    def rays(self, x, y, r0, r1, n, ink, duty=.5, turn=0.0):
        X, Y = self.xy()
        r, a = np.hypot(X - x, Y - y), np.arctan2(Y - y, X - x) + turn
        d = (duty / 2 - np.abs((a / (2 * np.pi) * n) % 1 - .5)) * 2 * np.pi / n * r
        return self.lay(np.clip(d * self.k + .5, 0, 1) * np.clip((r - r0) * self.k, 0, 1) * np.clip((r1 - r) * self.k, 0, 1), ink)

    def shape(self, name, x, y, size, ink, angle=0, flip=False, border=0, border_ink=0):
        """A stored outline; size: half of its longer side."""
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        out = []
        for p in outline(name):
            u, v = p[:, 0] * (-1 if flip else 1) * size, p[:, 1] * size
            out.append(np.stack([x + u * ca - v * sa, y + u * sa + v * ca], -1))
        return self.poly(out, ink, border, border_ink)

    def text(self, s, x, y, height, ink, face="block", width=None, arc=0.0, border=0, border_ink=0, gap=.02):
        """One line, `height` units tall (capitals), squeezed to `width`. arc: degrees the line spans (up like a rainbow when positive)."""
        from PIL import Image, ImageDraw

        s = s.strip()
        if not s:
            return self
        n = max(12, int(round(height * self.k * 1.4)))
        f = font(face, min(n, 900))
        cap = max(-f.getbbox("H", anchor="ls")[1], 1)
        k = height * self.k / cap
        adv = [f.getlength(c) + gap * n for c in s]
        total = (sum(adv) - gap * n) * k / self.k
        sx = min(1.0, width / total) if width else 1.0
        M = np.zeros((self.H, self.W), np.float32)
        pos = -total * sx / 2
        R = total * sx / max(math.radians(abs(arc)), 1e-6) if arc else 0
        for c, a in zip(s, adv):
            wide = a * k * sx / self.k
            if c != " ":
                L, T, Rr, B = f.getbbox(c, anchor="ls")
                g = Image.new("L", (Rr - L + 4, B - T + 4), 0)
                ImageDraw.Draw(g).text((2 - L, 2 - T), c, 255, f, anchor="ls")
                g = _open_zero(np.asarray(g)) if c == "0" else np.asarray(g)
                mid = pos + (wide - gap * n * k * sx / self.k) / 2
                if arc:
                    t = mid / R * (1 if arc > 0 else -1)
                    ox, oy = x + R * math.sin(t) * (1 if arc > 0 else -1), y + (R * math.cos(t) - R) * (1 if arc > 0 else -1)
                    turn = -t
                else:
                    ox, oy, turn = x + mid, y, 0.0
                q = self.px((ox, oy))
                ca, sa = math.cos(-turn), math.sin(-turn)  # rows run down
                half = f.getlength(c) / 2
                A = np.array([[k * sx * ca, -k * sa], [k * sx * sa, k * ca]])
                b = q - A @ np.array([2 - L + half, 2 - T])
                M = np.maximum(M, cv2.warpAffine(g, np.c_[A, b], (self.W, self.H), flags=cv2.INTER_AREA if k < .6 else cv2.INTER_LINEAR).astype(np.float32) / 255)
            pos += wide
        return self._bordered(M, ink, border, border_ink)

    def cut(self, keep):
        self.a *= np.asarray(keep, np.float32)[..., None]
        return self


# ---------------------------------------------------------------- the graphics
ARTS = {}


def art(id, label, inks, w=2.0, h=2.0, text="", words=()):
    """Decorator: a design of w x h units with its usual ink colours and words."""

    def deco(f):
        ARTS[id] = dict(label=label, inks=inks, w=w, h=h, text=text, words=words, draw=f)
        return f

    return deco


def star(x, y, r, turn=0, n=5, inner=.42):
    a = np.pi / 2 + turn + np.arange(2 * n) * np.pi / n
    q = np.where(np.arange(2 * n) % 2 == 0, r, r * inner)
    return np.stack([x + q * np.cos(a), y + q * np.sin(a)], -1)


BOLT = np.array([(.12, 1), (-.46, .02), (-.08, .02), (-.30, -1), (.48, .26), (.08, .26), (.40, 1)])
t_ = np.linspace(0, 2 * np.pi, 120, endpoint=False)
HEART = np.stack([16 * np.sin(t_) ** 3, 13 * np.cos(t_) - 5 * np.cos(2 * t_) - 2 * np.cos(3 * t_) - np.cos(4 * t_) + 2.5], -1) / 16.5
_W, _K, _R, _Y, _B, _G, _O, _C = "#f3f0e8", "#17181b", "#c5272d", "#eeb63a", "#2a5a8c", "#3f7a4e", "#e2702b", "#f0e2c4"


def _smooth(p, n=12):
    """Closed curve through the points (Catmull-Rom)."""
    p = np.asarray(p, float)
    t = (np.arange(n) / n)[:, None]
    q = [np.roll(p, k, 0) for k in (1, 0, -1, -2)]
    return np.concatenate([.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(*q)])


BUTTERFLY = [  # right wings: outline and where the veins end
    (_smooth([(.03, .10), (.22, .42), (.55, .78), (.88, .90), (1.0, .78), (.93, .48), (.80, .20), (.62, .02), (.30, -.04)]), [(.90, .80), (.90, .56), (.80, .30)]),
    (_smooth([(.03, .0), (.35, -.02), (.62, -.08), (.76, -.30), (.68, -.58), (.50, -.72), (.42, -.92), (.33, -.70), (.18, -.50), (.05, -.20)]), [(.66, -.26), (.60, -.50), (.40, -.68)]),
]


def _badge(A, name, words, sun=2, ink=1, size=.62, y=.10, arc=150, face="block", extra=None):
    """The classic T-shirt badge: a round field, a figure on it, words around."""
    A.disc(0, y, .74, sun)
    if extra:
        extra(A)
    A.shape(name, 0, y, size, ink)
    return A.text(words, 0, -.92, .20, 3, face, 1.9)


@art("sunset", "Sunset with palms", ("#1f2a44", _Y, "#e2563b", "#f6e3b8"), 2, 2.25, "ENDLESS SUMMER", ("beach", "surf", "summer", "palm"))
def _sunset(A, T):
    X, Y = A.xy()
    A.disc(0, .25, .80, 2)
    A.lay(np.clip((.80 - np.hypot(X, Y - .25)) * A.k, 0, 1) * np.clip((.35 - Y) / .9, 0, 1), 3)
    for i in range(6):
        A.lay(np.clip((.012 + .011 * i - np.abs(Y - (.16 - .125 * i))) * A.k + .5, 0, 1), 0)
    A.shape("palm-tree", -.50, .02, .72, 1).shape("palm-tree", .60, -.12, .50, 1, flip=True)
    A.poly([(-.95, -.62), (-.5, -.55), (0, -.60), (.5, -.55), (.95, -.62), (.6, -.68), (0, -.66), (-.6, -.68)], 1)
    A.text(T, 0, -1.02, .24, 3, "retro", 1.95)


@art("mountains", "Mountain badge", (_W, "#d9733a", "#6f8f94", "#24333d"), 2, 2, "WILD AND FREE", ("hiking", "outdoor", "camping", "nature"))
def _mountains(A, T):
    A.disc(0, 0, .98, 1).disc(0, 0, .92, 4).ring(0, 0, .60, .025, 1)
    X, Y = A.xy()
    B = Art(A.w, A.h, A.W)
    B.disc(.18, .20, .20, 2).poly([(-.7, -.30), (-.22, .30), (.02, .02), (.25, .36), (.75, -.30)], 3)
    B.poly([(-.22, .30), (-.36, .125), (-.27, .15), (-.21, .06), (-.14, .14), (-.075, .13)], 1).poly([(.25, .36), (.09, .155), (.18, .17), (.25, .07), (.33, .17), (.405, .155)], 1)
    for i in range(13):
        x, s = -.62 + i * .105, .16 + .06 * math.sin(i * 2.3)
        for q in range(3):
            B.poly([(x - s * (.42 - .1 * q), -.44 + s * q * .42), (x + s * (.42 - .1 * q), -.44 + s * q * .42), (x, -.44 + s * (q * .42 + .72))], 4 if q > 5 else 1 if False else 4)
    B.rect(0, -.55, 1.4, .24, 4)
    keep = np.clip((.585 - np.hypot(X, Y)) * A.k, 0, 1)
    for i in range(4):
        A.lay(B.a[..., i] * keep, i + 1)
    A.text(T, 0, .70, .15, 1, "block", 1.9, arc=150).text("STAY OUTSIDE", 0, -.83, .10, 1, "block", 1.2, arc=-85)
    A.poly(star(-.76, -.12, .055), 2).poly(star(.76, -.12, .055), 2)


def _simple(id, label, shape, inks, text, words=(), face="block", size=.66, ground=2, **k):
    @art(id, label, inks, 2, 2.1, text, words)
    def f(A, T):
        _badge(A, shape, T, ground, 1, size, .22, face=face, **k)

    return f


_simple("wolf", "Howling wolf", "wolf-howl", ("#20242e", "#d9dde2", "#d9dde2", "#6d7f9c"), "LONE WOLF", ("moon", "animal"), "gothic")
_simple("great_wave", "Big wave", "big-wave", ("#f3f0e8", "#c5342d", "#f3f0e8", "#23456b"), "SURF CLUB", ("sea", "ocean", "japan"), "block", .70)
_simple("samurai", "Samurai", "samurai-helmet", ("#151518", "#c9252b", "#c9252b", "#d9b25a"), "NO FEAR", ("japan", "warrior"), "brush")
_simple("oni", "Oni mask", "oni", ("#f1ece0", "#a81e22", "#f1ece0", "#151518"), "DEMON DAYS", ("japan", "demon"), "brush")
_simple("dragon", "Dragon", "dragon-head", ("#141519", "#d8a23a", "#d8a23a", "#a02020"), "FIRE BORN", ("fantasy",), "gothic", .70)
_simple("stag", "Stag", "stag-head", ("#2a211b", "#d98a45", "#2a211b", "#5e7a5a"), "NORTH WOODS", ("deer", "forest"), "western")
_simple("bear", "Bear", "bear-head", ("#2b1f18", "#d2a165", "#2b1f18", "#5e7a5a"), "BIG BEAR LODGE", ("forest", "animal"), "western")
_simple("astronaut", "Astronaut", "astronaut-helmet", ("#f3f0e8", "#3c4fa0", "#f3f0e8", "#e2702b"), "NEED MORE SPACE", ("space", "nasa style"), "scifi")
_simple("cactus", "Desert cactus", "cactus", ("#2f5a45", "#f0a24b", "#8f3a26", "#f0e2c4"), "DESERT SOUL", ("western",), "western", .60)
_simple("shark", "Shark jaws", "shark-jaws", ("#1c2f42", "#7fb6c9", "#1c2f42", "#c5272d"), "BITE BACK", ("sea",), "horror")
_simple("turtle", "Sea turtle", "sea-turtle", ("#1f4f55", "#9fd3c6", "#1f4f55", "#e8c46a"), "OCEAN HEART", ("sea", "animal"), "retro")
_simple("unicorn", "Unicorn", "unicorn", ("#8a5bb0", "#f7c4d8", "#e25f97", "#8fd0e0"), "STAY MAGIC", ("fantasy", "cute"), "script", .66)
_simple("panda", "Panda", "panda", ("#17181b", "#e9efe6", "#17181b", "#6fa35a"), "BAMBOO CLUB", ("cute", "animal"), "comic", .60)
_simple("owl", "Night owl", "barn-owl", ("#f0dfb8", "#2b2f55", "#f0dfb8", "#d9a441"), "NIGHT SHIFT", ("animal",), "typewriter", .64)
_simple("robot", "Toy robot", "vintage-robot", ("#22303f", "#f0b63a", "#22303f", "#d94f3d"), "BEEP BOOP", ("retro", "machine"), "pixel", .62)
_simple("horse", "Mustang", "horse-head", ("#2b1c14", "#d79a55", "#2b1c14", "#a8472c"), "WILD WEST RIDERS", ("western", "cowboy"), "western", .66)
_simple("raven", "Raven", "raven", ("#0f1013", "#a8adb5", "#a8adb5", "#8a1f24"), "MIDNIGHT", ("bird", "goth"), "gothic", .70)
_simple("frog", "Frog", "frog", ("#24502f", "#b6d36a", "#24502f", "#e9c04a"), "HOP ALONG", ("cute", "animal"), "comic", .62)
_simple("crab", "Crab", "crab", ("#c8402f", "#f2dfb6", "#c8402f", "#3d8a9c"), "BEACH CLUB", ("sea", "summer"), "retro", .64)
_simple("fox", "Fox", "fox-head", ("#f3ece0", "#d8692a", "#d8692a", "#2a211b"), "SLY SOCIETY", ("animal",), "retro", .60)


@art("tiger", "Tiger", ("#17130f", "#e8872e", "#f3ece0", _R), 2, 2.2, "FEARLESS", ("animal", "wild"))
def _tiger_art(A, T):
    A.rays(0, .22, .30, .98, 40, 4, .45)
    A.disc(0, .22, .70, 2).shape("tiger-head", 0, .22, .62, 1)
    A.text(T, 0, -.98, .28, 2, "brush", 1.95, border=.022, border_ink=1)


@art("lion", "Lion crest", ("#d8a63c", "#17181b", "#d8a63c", _W), 2, 2.3, "HOUSE OF KINGS", ("royal", "animal", "heraldry"))
def _lion(A, T):
    s = np.array([(-.80, 1.05), (.80, 1.05), (.80, .1), (.62, -.45), (0, -.86), (-.62, -.45), (-.80, .1)])
    A.poly(s, 1).poly(s * .93 + [0, .012], 2).shape("lion", 0, .20, .62, 1).text(T, 0, -1.10, .17, 1, "serif", 1.9)
    for i in range(3):
        A.poly(star(-.3 + .3 * i, .86, .075), 1)


@art("eagle", "Eagle", ("#1f2f4f", "#c5272d", "#f0e2c4", _Y), 2, 2.1, "STAY TRUE", ("usa style", "bird"))
def _eagle(A, T):
    A.shape("eagle-emblem", 0, .18, .95, 1)
    for i in range(5):
        A.poly(star(-.5 + .25 * i, .98 - .06 * (2 - abs(i - 2)) * -1 - .12, .07), 2)
    A.text(T, 0, -.96, .27, 2, "western", 1.9)


@art("skull_roses", "Skull and roses", (_W, "#b01c33", "#3f7a4e", _K), 2, 2, "", ("rock", "biker", "metal"))
def _skull_roses(A, T):
    A.shape("rose", -.55, -.42, .46, 3, 12, border=.02, border_ink=4).shape("rose", .55, -.42, .46, 3, -12, True, border=.02, border_ink=4)
    A.shape("shut-rose", 0, .74, .30, 2)
    A.shape("skull", 0, .14, .62, 1, border=.035, border_ink=4)
    A.text(T, 0, -.97, .18, 1, "gothic", 1.9)


@art("skull", "Skull", (_W, _R, _W, _K), 2, 2.2, "", ("rock", "biker", "metal", "punk", "goth"))
def _skull(A, T):
    A.shape("skull", 0, .14 if T else 0, .82 if T else .98, 1).text(T, 0, -1.0, .24, 2, "horror", 1.95)


@art("crossed_axes", "Crossed axes", (_W, "#8c8f94", "#c08a3e", _K), 2, 2.1, "NORTHMEN", ("viking", "warrior"))
def _axes(A, T):
    A.ring(0, .22, .76, .035, 3).rays(0, .22, .80, .92, 48, 3, .4).shape("crossed-axes", 0, .22, .66, 1).text(T, 0, -.95, .24, 1, "gothic", 1.9)


@art("crossed_swords", "Swords and shield", (_W, "#7c1f2b", "#d8a63c", _K), 2, 2.1, "KNIGHTS GUILD", ("medieval", "knight", "fantasy"))
def _swords(A, T):
    s = np.array([(-.52, .82), (0, .92), (.52, .82), (.52, .25), (.36, -.12), (0, -.36), (-.36, -.12), (-.52, .25)])
    A.poly(s, 3).poly((s - [0, .28]) * .90 + [0, .28], 2).shape("crossed-swords", 0, .26, .82, 1, border=.018, border_ink=4).text(T, 0, -.92, .20, 3, "gothic", 1.9)


@art("rocket", "Rocket", (_W, "#e2702b", "#5aa6c4", _Y), 2, 2.2, "TO THE MOON", ("space", "retro"))
def _rocket(A, T):
    A.disc(.45, .62, .24, 4).disc(.55, .68, .22, 0)
    A.shape("rocket", -.08, .15, .74, 1, 180)
    for x, y, r in ((-.8, .8, .08), (.75, -.05, .07), (-.75, -.1, .05), (.2, 1.0, .05), (-.35, .98, .04), (.85, .35, .04)):
        A.poly(star(x, y, r, n=4, inner=.28), 4)
    A.text(T, 0, -1.0, .24, 2, "scifi", 1.95)


@art("planet", "Ringed planet", ("#e8a15a", "#c4552d", "#8fb8c9", _W), 2, 1.8, "", ("space", "saturn"))
def _planet(A, T):
    A.shape("ringed-planet", 0, .08 if T else 0, .82, 1)
    for i in range(26):
        x, y = (pt.lot(i, 1) - .5) * 1.9, (pt.lot(i, 2) - .5) * 1.7
        A.poly(star(x, y, .02 + .035 * pt.lot(i, 3) ** 3, n=4, inner=.3), 4)
    A.text(T, 0, -.85, .18, 3, "scifi", 1.9)


@art("ufo", "Flying saucer", ("#b9e36a", "#8a8f98", "#1f2430", _W), 2, 2.2, "NOT ALONE", ("alien", "space"))
def _ufo(A, T):
    X, Y = A.xy()
    A.lay(np.clip((np.where(Y < .35, .10 + (.35 - Y) * .52, 0) - np.abs(X)) * A.k, 0, 1) * (Y > -.62) * (.45 + .55 * ((Y * 14) % 1 > .5)), 1)
    A.shape("ufo", 0, .52, .62, 2).shape("palm-tree", -.72, -.42, .26, 3).shape("horse-head", .0, -.36, .20, 3)
    A.rect(0, -.65, 1.9, .05, 3).text(T, 0, -1.0, .23, 1, "scifi", 1.9)


@art("cassette", "Cassette", (_K, "#e2563b", _Y, _W), 2, 1.7, "MIX TAPE", ("music", "80s", "retro"))
def _cassette(A, T):
    for i, k in enumerate((2, 3, 4)):
        A.rect(0, .62 - .10 * i, 1.7, .075, k)
    A.shape("audio-cassette", 0, .02, .78, 1, border=.03, border_ink=4).text(T, 0, -.80, .23, 2, "retro", 1.9)


@art("headphones", "Headphones", (_W, "#22c1c3", "#e2327f", _K), 2, 2.1, "TURN IT UP", ("music", "dj"))
def _headphones(A, T):
    for i in range(17):
        h = .10 + .36 * abs(math.sin(i * 1.1) * math.cos(i * .45 + .4))
        A.rect(-.80 + i * .10, .12, .055, h * 2, 2 if i % 3 else 3)
    A.shape("headphones", 0, .22, .72, 1, border=.03, border_ink=4).text(T, 0, -.95, .24, 3, "block", 1.9)


@art("gamepad", "Game pad", (_W, "#6a4bd0", "#22c98b", "#e8475a"), 2, 1.75, "PLAYER ONE", ("gaming", "gamer", "video game"))
def _gamepad(A, T):
    A.shape("retro-controller", 0, .20, .84, 1)
    for i in range(24):
        A.rect(-.86 + (i % 12) * .157, .80 - .10 * (i // 12), .07, .07, 2 + (i * 7 % 3))
    A.text(T, 0, -.80, .20, 3, "pixel", 1.9)


@art("guitar", "Electric guitar", (_W, "#e8b92f", _R, _K), 2, 2.3, "LOUD", ("music", "rock", "band"))
def _guitar(A, T):
    A.poly(BOLT * [1.05, .98] + [.05, .20], 2).shape("guitar", 0, .18, .90, 1, border=.035, border_ink=4).text(T, 0, -1.08, .32, 3, "horror", 1.9)


@art("butterfly", "Butterfly", ("#17181b", "#e88a3c", "#5f8fc4", "#f3e2a8"), 2, 1.9, "", ("insect", "pretty"))
def _butterfly(A, T):
    y = .10 if T else 0
    for g in (1, -1):
        for wing, spots in BUTTERFLY:
            w = wing * [g, 1] * .95 + [0, y]
            A.poly(w, 1).poly((w - w.mean(0)) * [.86, .84] + w.mean(0) + [-.02 * g, 0], 2)
            for a, b in spots:  # dark veins from the body, pale spots on the rim
                A.line(np.array([(.06 * g, .02 + y), (a * g * .84, b * .84 + y)]), .018, 1).disc(a * g * .885, b * .885 + y, .032, 4)
        t = np.linspace(0, 1, 20)[:, None]
        A.line(((1 - t) ** 2 * [.01, .26] + 2 * t * (1 - t) * np.array([.06, .60]) + t ** 2 * [.24, .74]) * [g, 1] + [0, y], .018, 1).disc(.24 * g, .74 + y, .028, 1)
    t = np.linspace(0, 2 * np.pi, 60)
    A.poly(np.stack([.055 * np.cos(t) * (1 + .25 * np.sin(t)), -.04 + .36 * np.sin(t)], -1) + [0, y], 1).text(T, 0, -.88, .20, 1, "script", 1.8)


@art("mushroom", "Mushroom", ("#b8352e", "#f0e2c4", "#5e7a5a", _Y), 2, 2.2, "", ("cottage", "forest", "psychedelic"))
def _mushroom(A, T):
    A.rays(0, .25, .55, .98, 26, 4, .42).disc(0, .25, .62, 2).shape("mushroom-gills", 0, .22, .58, 1).text(T, 0, -1.0, .22, 1, "retro", 1.9)


@art("dinosaur", "Dinosaur", ("#5f9a4a", "#23351f", "#e2702b", _Y), 2, 2.0, "RAWR", ("trex", "kids"))
def _dino(A, T):
    A.disc(-.35, .45, .38, 4).shape("dinosaur-rex", 0, .14, .84, 1, border=.03, border_ink=2).text(T, 0, -.92, .34, 3, "comic", 1.9, border=.02, border_ink=2)


@art("scarab", "Scarab", ("#d8a63c", "#1d7f86", "#d8a63c", _K), 2, 2, "", ("egypt", "beetle"))
def _scarab(A, T):
    A.ring(0, 0, .93, .03, 1).ring(0, 0, .86, .012, 1).rays(0, 0, .70, .84, 60, 2, .5).shape("scarab-beetle", 0, 0, .66, 1).text(T, 0, -.98, .12, 1, "serif", 1.4)


@art("bee", "Bee", ("#1b1712", _Y, "#c98a1e", _W), 2, 2, "BEE KIND", ("insect", "nature"))
def _bee(A, T):
    A.poly(np.stack([.92 * np.cos(np.arange(6) * np.pi / 3), .86 * np.sin(np.arange(6) * np.pi / 3) + .14], -1), 2).shape("bee", 0, .16, .58, 1).text(T, 0, -.95, .19, 1, "retro", 1.7)


@art("scorpion", "Scorpion", (_K, _R, "#d8a63c", _W), 2, 2.1, "", ("desert", "animal", "zodiac"))
def _scorpion(A, T):
    A.shape("heraldic-sun", 0, .08, .96, 3).disc(0, .08, .56, 2).shape("scorpion", 0, .08, .50, 1).text(T, 0, -1.02, .16, 2, "western", 1.8)


@art("eye", "All-seeing eye", ("#d8a63c", "#1c1e2b", "#d8a63c", _W), 2, 2, "", ("mystic", "pyramid", "occult"))
def _eye(A, T):
    A.rays(0, .05, .62, .99, 44, 1, .30).shape("all-seeing-eye", 0, .05, .60, 1).text(T, 0, -.98, .14, 1, "serif", 1.8)


@art("dream_catcher", "Dream catcher", ("#7a4b2a", "#2f8a8f", "#c9a24a", _W), 1.6, 2.2, "", ("boho",))
def _dream(A, T):
    A.shape("dream-catcher", 0, .02, 1.04, 1)


@art("dove", "Peace dove", ("#f6f4ee", "#5f93b8", "#5f93b8", _G), 2, 2, "PEACE", ("love", "hippie"))
def _dove(A, T):
    A.disc(0, .20, .74, 2).shape("peace-dove", 0, .20, .60, 1).text(T, 0, -.92, .26, 3, "retro", 1.7)


@art("yin_yang", "Yin and yang", (_K, _W, _K, _W), 2, 2, "", ("balance", "zen"))
def _yin(A, T):
    X, Y = A.xy()
    r = np.hypot(X, Y)
    A.disc(0, 0, .97, 1).disc(0, 0, .92, 2)
    side = np.where(Y > 0, np.hypot(X, Y - .46) - .46, -(np.hypot(X, Y + .46) - .46))
    m = np.clip(((X > 0) * 1.0 - .5) * 1e3, -1, 1)
    d = np.where(np.hypot(X, Y - .46) < .46, 1.0, np.where(np.hypot(X, Y + .46) < .46, -1.0, m))
    A.lay(cv2.GaussianBlur((d > 0).astype(np.float32), (0, 0), .7) * np.clip((.92 - r) * A.k, 0, 1), 1)
    A.disc(0, .46, .14, 2).disc(0, -.46, .14, 1)


@art("wings", "Angel wings", (_W, "#c9ccd1", _W, _K), 2.4, 1.9, "", ("angel", "back print"))
def _wings(A, T):
    A.shape("angel-wings", 0, .05, 1.15, 1).text(T, 0, -.90, .18, 1, "gothic", 2.2)


@art("devil", "Devil", (_R, _K, _W, _Y), 2, 2.2, "BAD IDEA", ("demon", "punk"))
def _devil(A, T):
    A.shape("devil-mask", 0, .20, .80, 1).text(T, 0, -.98, .24, 1, "horror", 1.9)


@art("crown", "Crown", (_Y, _K, _R, _W), 2, 1.9, "ROYAL", ("king", "queen"))
def _crown(A, T):
    A.shape("crown", 0, .25, .74, 1).text(T, 0, -.86, .38, 1, "gothic", 1.95)


@art("spider", "Spider", (_K, _R, _R, _W), 2, 2, "", ("goth", "halloween"))
def _spider(A, T):
    for i in range(12):
        a = i * np.pi / 6
        A.line([(0, 0), (.99 * math.cos(a), .99 * math.sin(a))], .010, 1)
    for r in (.22, .42, .62, .82, .98):
        A.line([(r * math.cos(a) * (1 - .10 * (k % 2)), r * math.sin(a) * (1 - .10 * (k % 2))) for k, a in enumerate(np.arange(24) * np.pi / 12)], .010, 1, True)
    A.shape("spider-alt", 0, 0, .52, 2, border=.02, border_ink=1)


@art("dagger_rose", "Dagger and rose", ("#d9dbe0", "#b01c33", "#3f7a4e", _K), 2.1, 2.1, "", ("tattoo", "biker"))
def _dagger(A, T):
    A.shape("dagger-rose", 0, 0, .98, 1, border=.03, border_ink=4)


@art("octopus", "Octopus", ("#b8452f", "#f0e2c4", "#23455c", _Y), 2, 2.2, "DEEP SEA CLUB", ("kraken", "sea"))
def _octopus(A, T):
    A.disc(0, .22, .78, 2).ring(0, .22, .84, .02, 3).shape("octopus", 0, .22, .72, 1).text(T, 0, -.98, .21, 3, "retro", 1.95)


@art("anchor", "Anchor", ("#1f2f4f", _R, "#1f2f4f", _W), 2, 2.1, "HARBOR CREW", ("sailor", "navy", "sea"))
def _anchor(A, T):
    a = np.linspace(0, 2 * np.pi, 121)
    A.ring(0, .20, .76, .055, 1)
    for i in range(44):
        q = i * 2 * np.pi / 44
        A.line([(.733 * math.cos(q), .20 + .733 * math.sin(q)), (.787 * math.cos(q + .06), .20 + .787 * math.sin(q + .06))], .010, 4)
    A.shape("anchor", 0, .20, .54, 1).poly(star(-.88, -.80, .07), 2).poly(star(.88, -.80, .07), 2).text(T, 0, -.90, .19, 1, "stencil", 1.55)


@art("compass", "Compass", ("#d9c08a", "#8c2f2b", "#d9c08a", _K), 2, 2, "", ("travel", "sailor", "explorer"))
def _compass(A, T):
    A.shape("compass", 0, 0, .95, 1)


@art("fist", "Raised fist", (_R, _K, _Y, _W), 2, 2.2, "STAND UP", ("protest", "power", "punk"))
def _fist(A, T):
    A.rays(0, .20, .20, .98, 28, 3, .5).shape("fist", 0, .18, .62, 1, border=.035, border_ink=2).text(T, 0, -1.0, .26, 1, "marker", 1.9)


@art("flame", "Flame", ("#d8401f", _O, _R, _Y), 2, 2, "", ("fire", "hot"))
def _flame(A, T):
    A.shape("flame", 0, 0, .96, 1).shape("flame", 0, -.36, .52, 2).shape("flame", 0, -.56, .26, 4)


@art("smiley", "Smiley", (_K, "#f6cf34", _K, _W), 2, 2, "", ("happy", "rave", "90s"))
def _smiley(A, T):
    A.disc(0, 0, .97, 1).disc(0, 0, .90, 2)
    for s in (-1, 1):
        A.poly(np.stack([s * .30 + .105 * np.cos(t_), .26 + .20 * np.sin(t_)], -1), 1)
    a = np.linspace(np.pi * 1.13, np.pi * 1.87, 50)
    A.line(np.stack([.60 * np.cos(a), -.02 + .60 * np.sin(a)], -1), .085, 1)
    for s in (-1, 1):
        A.line([(s * .52, -.27), (s * .62, -.20)], .07, 1)


@art("bolt", "Lightning bolt", ("#f6cf34", _K, _W, _R), 1.4, 2, "", ("thunder", "electric", "speed"))
def _bolt(A, T):
    A.poly(BOLT * .93, 1, .05, 2)


@art("heart", "Heart", (_R, "#f08aa0", _W, _K), 2, 2, "", ("love",))
def _heart(A, T):
    A.poly(HEART * .93, 1)
    a = np.linspace(2.2, 3.1, 30)
    A.line(np.stack([-.40 + .40 * np.cos(a) + .06, .34 + .36 * np.sin(a) * 1.0], -1), .05, 2)
    A.text(T, 0, -.02, .26, 3, "script", 1.45)


@art("star", "Star", (_Y, "#c98a1e", _W, _K), 2, 2, "", ("rock", "captain"))
def _star_art(A, T):
    A.poly(star(0, -.06, 1.0), 1)
    for k in range(5):
        a = np.pi / 2 + k * 2 * np.pi / 5
        b = a + np.pi / 5
        A.poly([(0, -.06), (math.cos(a), math.sin(a) - .06), (.42 * math.cos(b), .42 * math.sin(b) - .06)], 2)


@art("target", "Target rings", (_B, _W, _R, _K), 2, 2, "", ("mod", "60s", "archery"))
def _target(A, T):
    A.disc(0, 0, .97, 1).disc(0, 0, .66, 2).disc(0, 0, .34, 3)


@art("retro_rainbow", "Retro rainbow", ("#a63c2a", "#e2702b", _Y, "#3f7f7a"), 2, 1.5, "GOOD DAYS", ("70s", "vintage"))
def _rainbow(A, T):
    for i in range(4):
        r = .92 - .155 * i
        a = np.linspace(0, np.pi, 90)
        A.line(np.concatenate([np.stack([r * np.cos(a), -.28 + r * np.sin(a)], -1), [(-r, -.40)]]), .125, i + 1).line([(r, -.40), (r, -.28)], .125, i + 1)
    A.text(T, 0, -.70, .22, 1, "retro", 1.9)


@art("mountain_lines", "Contour lines", (_W, _O, _W, _K), 2.0, 2.0, "", ("minimal", "lines", "map", "topographic", "hiking"))
def _lines_art(A, T):
    X, Y = A.xy()
    h = 1.15 * np.exp(-(((X + .28) / .42) ** 2 + ((Y - .22) / .36) ** 2)) + .85 * np.exp(-(((X - .42) / .34) ** 2 + ((Y + .30) / .42) ** 2)) + .22 * pt.noise(X, Y, .9, 3, 17)
    gy, gx = np.gradient(h, 1 / A.k)
    v = h / .085
    d = np.abs(v - np.round(v)) * .085 / np.maximum(np.hypot(gx, gy), .05)
    wide = np.where(np.round(v) % 5 == 0, .011, .0055)
    A.lay(np.clip((wide - d) * A.k + .5, 0, 1) * np.clip((.97 - np.hypot(X, Y)) * A.k, 0, 1), 1).ring(0, 0, .97, .022, 1)
    A.poly([(-.30, .34), (-.21, .18), (-.39, .18)], 2)


@art("barcode", "Barcode", (_K, _W, _R, _K), 2, 1.4, "NO REFUNDS", ("cyberpunk", "minimal"))
def _barcode(A, T):
    A.rect(0, 0, 1.96, 1.36, 2)
    x = -.82
    i = 0
    while x < .80:
        w = .012 + .034 * pt.lot(i, 1)
        A.rect(x + w / 2, .14, w, .86, 1)
        x += w + .012 + .028 * pt.lot(i, 2)
        i += 1
    A.text(T, 0, -.56, .15, 1, "typewriter", 1.7)


@art("glitch", "Glitch words", (_W, "#22e0e6", "#ff2e6e", _K), 2.4, .9, "ERROR 404", ("cyberpunk", "hacker", "tech"))
def _glitch(A, T):
    A.text(T, -.022, -.205, .42, 2, "scifi", 2.2).text(T, .022, -.225, .42, 3, "scifi", 2.2).text(T, 0, -.215, .42, 1, "scifi", 2.2)
    a = A.a.copy()
    for i in range(4):
        y, h, d = int(pt.lot(i, 1) * A.H * .9), max(2, int(A.H * (.02 + .07 * pt.lot(i, 2)))), int((pt.lot(i, 3) - .5) * .05 * A.W)
        a[y:y + h] = np.roll(A.a[y:y + h], d, 1)
    A.a = a


@art("warning", "Warning sign", ("#f2c12e", _K, _K, _W), 2, 2.1, "KEEP OUT", ("hazard", "danger", "industrial"))
def _warning(A, T):
    p = np.array([(0, .98), (.92, -.52), (-.92, -.52)])
    A.poly(p, 1).line([p[0] * .9 + [0, 0], p[1] * [.86, .84], p[2] * [.86, .84]], .05, 2, True)
    A.poly([(-.10, .42), (.10, .42), (.055, -.08), (-.055, -.08)], 2).disc(0, -.25, .085, 2).text(T, 0, -.96, .28, 1, "stencil", 1.9)


@art("vapor_sun", "Neon sun and grid", ("#ff5fa2", "#ffb347", "#22d3ee", "#2a1b4d"), 2, 2, "", ("80s", "vaporwave", "synthwave", "retro"))
def _vapor(A, T):
    X, Y = A.xy()
    d = np.hypot(X, Y - .30)
    m = np.clip((.62 - d) * A.k, 0, 1) * (Y > -.22)
    A.lay(m, 1).lay(m * np.clip((Y - .1) / .7, 0, 1), 2)
    for i in range(6):
        A.lay(np.clip((.010 + .008 * i - np.abs(Y - (.28 - .095 * i))) * A.k + .5, 0, 1), 0)
    for i in range(9):
        y = -.24 - .74 * (i / 8) ** 1.9
        A.rect(0, y, 1.94, .012 + .004 * i, 3)
    A.line([[(k * .10, -.24), (k * .40, -.98)] for k in range(-9, 10)], .012, 3)
    A.cut(np.abs(X) < .97).text(T, 0, -.62, .30, 1, "script", 1.8, border=.02, border_ink=4)


@art("college", "College crest", (_W, "#7c1f2b", _Y, _K), 2.2, 1.7, "NORTHSIDE", ("university", "varsity", "school", "team"))
def _college(A, T):
    A.text(T, 0, .22, .36, 1, "college", 2.1, arc=62, border=.03, border_ink=2)
    A.rect(0, -.16, 1.5, .05, 1).text("ATHLETIC DEPT", 0, -.40, .15, 1, "college", 1.6).text("EST. 1987", 0, -.72, .15, 3, "college", 1.2)


@art("moon_phases", "Moon phases", ("#efe3c0", "#8d86c9", _W, _K), 2.4, .8, "", ("mystic", "witch", "night"))
def _moons_art(A, T):
    for i in range(7):
        x, r = -1.02 + i * .34, .13 + .05 * (3 - abs(i - 3)) / 3
        A.disc(x, .05, r, 1)
        if i != 3:
            A.disc(x + (1 if i < 3 else -1) * -1 * r * (.45 + .42 * (3 - abs(i - 3)) / 1.6) * -1 * -1, .05, r * 1.02, 0)
    for i in range(12):
        A.poly(star(-1.1 + 2.2 * pt.lot(i, 4), -.30 + .7 * pt.lot(i, 5), .025, n=4, inner=.3), 1)


@art("racing", "Racing flag", (_K, _W, _R, _Y), 2.2, 1.7, "SPEED SHOP", ("car", "motor", "garage"))
def _racing(A, T):
    X, Y = A.xy()
    y = Y - .30 - .07 * np.sin(X * 3.4)
    m = (np.abs(y) < .36) & (np.abs(X) < .98)
    q = (np.floor(X / .16) + np.floor(y / .16)) % 2 == 0
    A.lay(cv2.GaussianBlur((m * 1.0).astype(np.float32), (0, 0), .7), 2).lay(cv2.GaussianBlur((m & q).astype(np.float32), (0, 0), .7), 1)
    A.text(T, 0, -.70, .30, 3, "comic", 2.1, border=.018, border_ink=1)


# ---------------------------------------------------------------- words, numbers, own pictures
# ---------------------------------------------------------------- coats of arms: one colour, made to be read from afar on tabards and surcoats
def _arms(id, label, draw, ink, words, w=2.0, h=2.0):
    ARTS[id] = dict(label=label, inks=(ink, _W, _W, _K), w=w, h=h, text="", words=("coat of arms", "heraldry", "knight", "medieval", "tabard") + words, draw=draw)


def _mirrored(p):
    p = np.asarray(p, float)
    return np.concatenate([p, p[::-1] * [-1, 1]])


def _cross(A, T):
    A.rect(0, 0, .42, 2.26, 1).rect(0, .22, 1.92, .42, 1)


def _cross_even(A, T):
    A.rect(0, 0, .62, 1.86, 1).rect(0, 0, 1.86, .62, 1)


def _cross_pattee(A, T):
    v = np.linspace(0, 1, 24)
    arm = _mirrored(np.stack([.10 + .33 * v ** 1.9, .08 + .88 * v], -1))
    for k in range(4):
        c, s = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        A.poly(arm @ np.array([[c, s], [-s, c]]), 1)
    A.disc(0, 0, .135, 1)


def _lily(A, T):
    top = _smooth([(0, 1.06), (.10, .78), (.255, .42), (.235, .10), (.105, -.20)])
    A.poly(_mirrored(top), 1)
    side = np.array([(.155, -.20), (.20, .06), (.36, .40), (.66, .52), (.90, .32), (.93, .02), (.80, -.17), (.62, -.19), (.52, -.05), (.60, .08), (.69, .06), (.66, .20), (.53, .19), (.41, .02), (.33, -.20)])
    low = np.array([(0, -.36), (.12, -.36), (.20, -.52), (.36, -.62), (.45, -.56), (.52, -.72), (.36, -.86), (.17, -.80), (.10, -.72), (0, -1.02)])
    for m in (1, -1):
        A.poly(_smooth(side) * [m, 1], 1)
    A.poly(_mirrored(low), 1).rect(0, -.28, .98, .115, 1)


def _tower(A, T):
    A.poly([(-.62, -.98), (-.62, -.80), (-.50, -.72), (-.50, .28), (-.70, .42), (-.70, .90), (-.44, .90), (-.44, .66), (-.14, .66), (-.14, .90), (.14, .90), (.14, .66), (.44, .66), (.44, .90), (.70, .90), (.70, .42), (.50, .28), (.50, -.72), (.62, -.80), (.62, -.98)], 1)
    a = np.linspace(0, np.pi, 20)
    A.poly(np.concatenate([[(.19, -.98)], np.stack([.19 * np.cos(a), -.50 + .22 * np.sin(a)], -1), [(-.19, -.98)]]), 0)
    A.poly(np.concatenate([[(.07, -.08)], np.stack([.07 * np.cos(a), .14 + .08 * np.sin(a)], -1), [(-.07, -.08)]]), 0)


_arms("cross", "Cross, coat of arms", _cross, _R, ("crusader", "templar", "saint"), 2, 2.3)
_arms("cross_even", "Cross with even arms", _cross_even, _R, ("medic", "first aid", "swiss", "plus"))
_arms("cross_pattee", "Cross with flared arms", _cross_pattee, _R, ("templar", "crusader", "order", "iron", "maltese"))
_arms("arms_lily", "Fleur-de-lis, coat of arms", _lily, _Y, ("fleur", "lis", "lily", "france", "royal", "musketeer"), 2, 2.2)
_arms("arms_tower", "Castle tower, coat of arms", _tower, _Y, ("tower", "castle", "keep"))
for _id, _shape, _label, _ink, _more in (("lion", "lion", "Lion", _Y, ("lion",)), ("sun", "heraldic-sun", "Sun", _Y, ("sun",)), ("eagle", "eagle-emblem", "Eagle", _K, ("eagle", "bird", "falcon", "hawk")), ("dragon", "dragon-head", "Dragon", _R, ("dragon", "wyvern")),
                                         ("stag", "stag-head", "Stag", _W, ("stag", "deer", "hart")), ("wolf", "wolf-head", "Wolf", _W, ("wolf",)), ("bear", "bear-head", "Bear", _K, ("bear",)), ("raven", "raven", "Raven", _K, ("raven", "crow")), ("rose", "rose", "Rose", _R, ("rose",)),
                                         ("horse", "horse-head", "Horse", _W, ("horse",)), ("unicorn", "unicorn", "Unicorn", _W, ("unicorn",)), ("serpent", "snake-totem", "Serpent", _G, ("serpent", "snake")), ("crown", "crown", "Crown", _Y, ("crown",)), ("swords", "crossed-swords", "Crossed swords", _W, ("swords",)),
                                         ("moon", "moon", "Moon", _Y, ("moon", "crescent")), ("flame", "flame", "Flame", _O, ("flame", "fire")), ("fox", "fox-head", "Fox", _O, ("fox",))):
    _arms("arms_" + _id, _label + ", coat of arms", (lambda s: lambda A, T: A.shape(s, 0, 0, .96, 1))(_shape), _ink, _more)
_arms("arms_star", "Star, coat of arms", lambda A, T: A.poly(star(0, -.06, 1.0), 1), _Y, ("star",))
EMBLEMS = {"templar cross|maltese cross|iron cross|cross patt[eé]e|flared cross|crusader cross": "cross_pattee", "cross": "cross", "lions?": "arms_lion", "suns?|sunburst": "arms_sun", "eagles?|falcon|hawk|phoenix": "arms_eagle", "dragons?|wyvern|griffin|gryphon": "arms_dragon", "stags?|deer|hart": "arms_stag",
           "wolf|wolves|direwolf": "arms_wolf", "bears?|boars?": "arms_bear", "ravens?|crows?": "arms_raven", "roses?": "arms_rose", "horses?|stallion": "arms_horse", "unicorns?": "arms_unicorn", "serpents?|snakes?|vipers?": "arms_serpent", "crowns?": "arms_crown", "(?:crossed )?swords?": "arms_swords", "(?:crescent )?moons?|crescents?": "arms_moon",
           "flames?|fire": "arms_flame", "fox": "arms_fox", "stars?": "arms_star", "fleurs?[- ]de[- ]lis|fleur|lil(?:y|ies)": "arms_lily", "towers?|castles?": "arms_tower"}  # what a sentence calls it -> the design


def _hex(h):
    return fabric.to_linear(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8))


def _words(text, face, px, number=False):
    rows = [r for r in text.replace("|", "\n").split("\n") if r.strip()][:5] or [" "]
    f = font(face, 200)
    cap = max(-f.getbbox("H", anchor="ls")[1], 1)
    wide = max(f.getlength(r) for r in rows) / cap  # in capital heights
    pad = .16
    A = Art(wide + 2 * pad + .02 * max(len(r) for r in rows) * 1.5, 1.42 * len(rows) - .42 + 2 * pad + (.35 if any(c in "gjpqy," for r in rows for c in r) else 0), px)
    for i, r in enumerate(rows):
        A.text(r, 0, A.h / 2 - pad - 1 - 1.42 * i, 1.0, 1, face, A.w - 2 * pad, border=.075 if number else 0, border_ink=2)
        if number:  # a second line around the figures, as on team shirts
            pass
    return A


@functools.lru_cache(maxsize=24)
def _picture(path, stamp, most):
    from PIL import Image

    im = Image.open(path)
    im.thumbnail((most, most), Image.LANCZOS)
    a = np.asarray(im.convert("RGBA"))
    return a


@functools.lru_cache(maxsize=24)
def make(art, text, image, face, colors, style, width, texel):
    """(picture (h, w, 4) uint8 with square-rooted linear colour and coverage, height (h, w) in metres, width, height in metres, roughness, metal, weave hidden)."""
    px = int(np.clip(width / max(texel * .75, .00016), 48, 1500))
    if art == "image":
        a = _picture(image, pathlib.Path(image).stat().st_mtime, px)
        col, al = fabric.to_linear(a[..., :3]), a[..., 3].astype(np.float32) / 255
        inks = None
        tall = width * a.shape[0] / a.shape[1]
        if tall > width * 1.4:
            width, tall = width * width * 1.4 / tall, width * 1.4
    else:
        D = ARTS.get(art)
        if D is None:
            A, usual = _words(text or ("23" if art == "number" else "HELLO"), face or ("college" if art == "number" else "block"), px, art == "number"), (_W, _K if art == "number" else _W, _W, _W)
        else:
            A, usual = Art(D["w"], D["h"], px), D["inks"]
            D["draw"](A, D["text"] if text is None else text)
        tall = width * A.h / A.w
        inks = np.array([_hex(colors[i]) if i < len(colors) and colors[i] else _hex(usual[i]) for i in range(4)], np.float32)
        w = np.clip(A.a, 0, 1)
        al = np.clip(w.sum(-1), 0, 1)
        col = (w @ inks) / np.maximum(w.sum(-1), 1e-4)[..., None]
        near = cv2.GaussianBlur(np.dstack([w @ inks, w.sum(-1)]), (0, 0), 2)
        col = np.where(al[..., None] > .02, col, near[..., :3] / np.maximum(near[..., 3:], 1e-4))
    h, w_ = al.shape
    m = width / w_  # metres per pixel
    x, y = np.meshgrid((np.arange(w_, dtype=np.float32) + .5) * m, -(np.arange(h, dtype=np.float32) + .5) * m)
    hgt, rough, metal, hide = al * .00005, .56, 0.0, .55
    if style == "cracked":
        d1, d2, _ = pt.cells(x + .0012 * pt.noise(x, y, 300, 2, 5), y, .0065, 1.0, 6)
        e1, e2, _ = pt.cells(x, y, .0026, 1.0, 7)
        rub = pt.noise(x, y, 26, 4, 8)
        crack = np.minimum((d2 - d1) * .0065, (e2 - e1) * .0026 + .0006 * np.clip(-rub + .1, 0, 1) * 4)
        al = al * np.clip(crack / max(.00032, m) - .25, 0, 1) * np.clip(1.25 - 1.6 * np.clip(rub - .12, 0, 1) - .5 * np.clip(pt.noise(x, y, 700, 2, 9) + .15, 0, 1), 0, 1) * .96
        hgt, rough, hide = al * .00007, .72, .40
    elif style == "puff":
        d = cv2.distanceTransform(np.pad((al > .5).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * m
        hgt = .0012 * np.sqrt(np.clip(1 - (1 - np.clip(d / .0016, 0, 1)) ** 2, 0, 1)) + .00005 * pt.noise(x, y, 900, 3, 11) * (al > .5)
        col, rough, hide = col * (1 + .05 * pt.noise(x, y, 1500, 2, 12))[..., None], .84, 1.0
    elif style == "embroidered":
        k = np.zeros(al.shape, int) if inks is None else w.argmax(-1)
        a = np.radians(np.array([28, -38, 72, 4]))[k]
        u, v = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
        th = max(.00042, 2.4 * m)
        j = np.floor(v / th)
        r = np.abs(v / th - j - .5) * 2
        end = np.abs(((u + pt.lot(j, 3) * .0042) / .0042) % 1 - .5) * 2  # where the needle went in
        jag = cv2.GaussianBlur(al, (0, 0), 1.0) + (pt.lot(j, 7) - .5) * .35 * (al > .02) * (al < .98)
        al = np.clip((jag - .5) * 3 + .5, 0, 1)
        d = cv2.distanceTransform(np.pad((al > .5).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * m
        hgt = (.00055 * np.sqrt(np.clip(d / .0009, 0, 1)) + .00016 * np.sqrt(np.clip(1 - r * r, 0, 1)) - .00012 * np.clip(end * 6 - 5, 0, 1)) * al
        col = col * ((.70 + .34 * np.sqrt(np.clip(1 - r * r, 0, 1))) * (1 - .25 * np.clip(end * 6 - 5, 0, 1)) * (.93 + .14 * pt.lot(j, 11)))[..., None]
        rough, hide = .46, 1.0
    elif style == "foil":
        n = pt.noise(x, y, 60, 4, 21)
        hgt = al * (.00005 + .00012 * n)
        al = al * np.clip(1.3 - 2.2 * np.clip(pt.noise(x, y, 220, 3, 22) - .38, 0, 1), 0, 1)
        rough, metal, hide = .19, 1.0, .85
    elif style == "glitter":
        d1, _, i = pt.cells(x, y, max(.00055, 2.5 * m), 1.0, 31)
        tx, ty = pt.lot(np.floor(i * 9999), 1) - .5, pt.lot(np.floor(i * 9999), 2) - .5
        hgt = al * (tx * np.sin(x * 9000) + ty * np.cos(y * 9000)) * .00012
        col = np.clip(col * (.55 + 1.3 * i)[..., None], 0, .95)
        rough, metal, hide = .24, .9, 1.0
    if inks is not None and col.max() < .02:
        col = np.maximum(col, .012)
    pic = (np.dstack([np.sqrt(np.clip(col, 0, 1)), np.clip(al, 0, 1)]) * 255 + .5).astype(np.uint8)
    pic[[0, -1]], pic[:, [0, -1]] = pic[[0, -1]] * [1, 1, 1, 0], pic[:, [0, -1]] * [1, 1, 1, 0]
    return np.ascontiguousarray(pic.astype(np.uint8)), np.ascontiguousarray(hgt.astype(np.float32)), width, tall, rough, metal, hide


# ---------------------------------------------------------------- where on the garment
def _frame(item, place, wide, tall):
    """(point, right, up, outward) of a print on the reference body, seen by somebody who looks at it."""
    from .paint import joints

    J = joints(item)
    V, F = item.V.astype(np.float64), item.F
    C = V[F].mean(1)
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    X, Y, Z = np.eye(3)
    side = 1 if "left" in place else -1
    if place in ("chest", "left_chest", "right_chest", "belly", "hem"):
        mid = (np.abs(C[:, 0]) < .045) & (N[:, 2] > .2)
        near = mid if mid.any() else N[:, 2] > .2
        top = min(np.quantile(C[near, 1], .995) if near.any() else 1.3, J["neck"][1] - .02)
        low = np.quantile(C[N[:, 2] > .2, 1], .01) if (N[:, 2] > .2).any() else top - .5
        x, y = {"chest": (0, top - .060 - tall / 2), "belly": (0, min(top - .24 - tall / 2, .5 * (top + low))), "hem": (.105, low + .045 + tall / 2)}.get(place, (side * .082, top - .105))
        return np.array([x, max(y, low + tall * .3), 0]), X, Y, Z
    if place in ("back", "neck_back", "seat"):
        b = N[:, 2] < -.2
        mid = b & (np.abs(C[:, 0]) < .045)
        top = min(np.quantile(C[mid if mid.any() else b, 1], .995) if b.any() else 1.4, J["neck"][1] + .03)
        y = {"back": top - .085 - tall / 2, "neck_back": top - .035 - tall / 2, "seat": J["left_leg"][1] + .06}[place]
        return np.array([0, y, 0]), -X, Y, -Z
    s = "left" if side > 0 else "right"
    if "sleeve" in place:
        a, b, end = J[s + "_arm"], J[s + "_elbow"], J[s + "_hand"]
        d = (b - a) / np.linalg.norm(b - a)
        u = (C - a) @ d
        far = np.linalg.norm(C - a - u[:, None] * d, axis=1)
        reach = np.quantile(u[(far < .13) & (u > 0)], .98) if ((far < .13) & (u > 0)).sum() > 5 else .2
        out = np.array([d[1] * -side * 1.0, d[0] * side, 0.0]) * 1.0
        out = np.array([-d[1] * side, d[0] * side, .12])
        out[0], out[1] = abs(out[0]) * side, abs(out[1])
        out /= np.linalg.norm(out)
        p = a + d * min(.50 * np.linalg.norm(b - a), max(reach - tall / 2 - .02, .05))
    else:
        a, b = J[s + "_leg"], J[s + "_knee"]
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([side * .80, 0, .60])
        p = a + d * (.46 * np.linalg.norm(b - a))
    up = -d
    out = out - up * (out @ up)
    out /= np.linalg.norm(out)
    return p, np.cross(up, out), up, out


def _panels(item, P, right, up, out, reach):
    """The cloth panels under a print: [(panel, R (2, 2), b)] with print metres = R @ sheet metres + b. No stretching: a print keeps its shape on the cloth."""
    from .paint import shifts

    V, F = item.V.astype(np.float64), item.F
    C, c = V[F].mean(1), item.uv[item.uvF].mean(1).astype(np.float64) * item.metres
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    q = np.stack([(C - P) @ right, (C - P) @ up], -1)
    w = geom.face_areas(V, F) * np.exp(-(q ** 2).sum(1) / (2 * reach ** 2)) * (np.abs((C - P) @ out) < .24)
    isl = shifts(item)[0]
    faces = np.bincount(isl, w * (N @ out), isl.max() + 1) > 0  # the turned-in hems of the front look backwards: the print of the back does not belong there
    w = w * ((N @ out) > .15) * faces[isl]
    W = np.bincount(isl, w, isl.max() + 1)
    res = []
    for i in np.flatnonzero(W > .015 * W.max()) if W.max() > 0 else []:
        k = (isl == i) & (w > 0)
        ww = w[k] / w[k].sum()
        cm, qm = ww @ c[k], ww @ q[k]
        M = ((q[k] - qm) * ww[:, None]).T @ (c[k] - cm)
        if k.sum() < 4 or np.linalg.norm(M) < 1e-9:
            continue
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        res.append((int(i), R, qm - R @ cm))
    return res


def _put(S, W, panel, R, b, art_, regions=None):
    pic, hgt, wide, tall, rough, metal, hide = art_
    T, m = S.texel, S.item.metres
    c = np.array([[-wide / 2, -tall / 2], [wide / 2, -tall / 2], [wide / 2, tall / 2], [-wide / 2, tall / 2]])
    s = (c - b) @ R  # back to sheet metres
    x0, x1 = int(max(np.floor(s[:, 0].min() / T) - 1, 0)), int(min(np.ceil(s[:, 0].max() / T) + 1, S.size))
    y0, y1 = int(max(np.floor((m - s[:, 1].max()) / T) - 1, 0)), int(min(np.ceil((m - s[:, 1].min()) / T) + 1, S.size))
    if x1 <= x0 or y1 <= y0:
        return
    ok = S.mask[y0:y1, x0:x1] & (S.panel[y0:y1, x0:x1] == panel)
    if regions is not None:
        ok &= np.isin(S.region[y0:y1, x0:x1], regions)
    A = (R @ np.array([[T, 0], [0, -T]])).astype(np.float64)
    bb = R @ np.array([x0 * T, m - y0 * T]) + b
    K.stamp(pic, hgt, ok, x0, y0, np.ascontiguousarray(A), float(bb[0]), float(bb[1]), wide / 2, tall / 2, W.col, W.rough, W.metal, W.slope, W.cover, float(rough), float(metal), float(hide), 1.0)


def usable(item):
    return item.moves == "cloth"


HERALDIC = {"moon_phases": "arms_moon", "vapor_sun": "arms_sun", "dagger_rose": "arms_rose", "crossed_swords": "arms_swords"}


def apply(item, S, W, style):
    arms = item.info.get("arms")  # a tabard shows its coat of arms in front and behind, as wide as the chest
    armed = lambda p: next((p | {"art": a} for a in (HERALDIC.get(p.get("art")), f"arms_{p.get('art')}") if a in ARTS), p)  # the lion of a T-shirt becomes the lion of a coat of arms
    for p in [q for p in style["prints"] for q in ([armed(p) | {"place": k, "wide": arms, "y": .022} for k in ("chest", "back")] if arms and p.get("place") in (None, "", "auto", "chest") else [p])]:
        try:
            one(item, S, W, p)
        except (OSError, KeyError, ValueError) as e:  # a missing picture must not stop the character
            style.setdefault("notes", []).append(f"print left out: {e}")


def _readable(item, S, W, place, kind, colors, wide):
    """Inks that nobody chose and that would vanish on this cloth become dark on pale cloth and pale on dark cloth."""
    colors = (colors + [""] * 4)[:4]
    P, right, up, out = _frame(item, place, wide, wide)
    C = item.V[item.F].mean(1)
    f = int((((C - P) ** 2) @ (1 - out ** 2)  - .02 * (C - P) @ out).argmin())
    x, y = (item.uv[item.uvF[f]].mean(0) * [1, -1] + [0, 1]) * S.size
    r = max(2, int(.02 / S.texel))
    y0, x0 = max(int(y) - r, 0), max(int(x) - r, 0)
    ok = S.mask[y0:y0 + 2 * r, x0:x0 + 2 * r]
    if not ok.any():
        return tuple(colors)
    ground = np.sqrt(np.median(W.col[y0:y0 + 2 * r, x0:x0 + 2 * r][ok], 0).clip(0, 1))
    usual = ARTS[kind]["inks"] if kind in ARTS else (_W, _K if kind == "number" else _W, _W, _W)
    other, back = (_K, _W) if ground.mean() > .55 else (_W, _K)
    if kind not in ARTS:
        if not colors[0] and abs(np.sqrt(_hex(usual[0])) @ [.3, .6, .1] - ground @ [.3, .6, .1]) < .40:
            colors[0] = other
        if kind == "number" and not colors[1]:
            colors[1] = back if colors[0] else usual[1]
        if kind == "number" and colors[1] == colors[0]:
            colors[1] = other
        return tuple(colors)
    for i, h in enumerate(usual):
        if not colors[i] and np.abs(np.sqrt(_hex(h)) - ground).max() < .13:
            colors[i] = other
    return tuple(colors)


def one(item, S, W, p):
    kind = p.get("art") or ("image" if p.get("image") else "text")
    if kind in ("", "none") or (kind == "image" and not pathlib.Path(p.get("image") or "").is_file()):
        return
    place = p.get("place") if p.get("place") in PLACES else ("chest" if item.slot != "bottom" else "left_leg")
    if item.slot == "bottom" and place in ("chest", "left_chest", "right_chest", "belly", "back", "neck_back", "left_sleeve", "right_sleeve", "hem"):
        place = {"back": "seat", "right_chest": "right_leg", "right_sleeve": "right_leg"}.get(place, "left_leg")
    wide = (p.get("wide") or PLACES[place][1]) * float(p.get("size") or 1)
    if kind == "number":
        wide *= 1.0 if place in ("back", "chest") else .75
    colors = tuple(p.get("colors") or ()) if kind == "image" else _readable(item, S, W, place, kind, list(p.get("colors") or ()), wide)
    a = make(kind, p.get("text"), str(p.get("image") or ""), p.get("font") or "", colors, p.get("style") or "ink", round(wide, 4), S.texel)
    P, right, up, out = _frame(item, place, a[2], a[3])
    P = P + right * float(p.get("x", 0)) + up * float(p.get("y", 0))
    t = math.radians(float(p.get("angle", 0)))
    right, up = right * math.cos(t) + up * math.sin(t), up * math.cos(t) - right * math.sin(t)
    for panel, R, b in _panels(item, P, right, up, out, max(.045, .32 * max(a[2], a[3]))):
        _put(S, W, panel, R, b, a)


# ---------------------------------------------------------------- mended places
PATCH = [("denim", "#4a6a8f", ""), ("flannel", "#8e2a26", "plaid"), ("canvas", "#a8895c", ""), ("twill", "#4e5a3c", ""), ("denim_dark", "#26334a", ""), ("poplin", "#d9d2c0", "gingham"), ("corduroy", "#7a4b2c", ""), ("twill", "#2d3550", "polka_dots")]


@functools.lru_cache(maxsize=32)
def _patch(kind, wide, tall, seed, texel):
    m = max(texel * .75, .00016)
    w, h = int(wide / m), int(tall / m)
    x, y = np.meshgrid((np.arange(w, dtype=np.float32) + .5) * m - wide / 2, tall / 2 - (np.arange(h, dtype=np.float32) + .5) * m)
    f, color, design = PATCH[kind % len(PATCH)]
    T = fabric.tile(f, m)
    ground = _hex(color)
    col = pt.paint(design, x, y, [ground], m) if design else np.broadcast_to(ground, x.shape + (3,))
    look = lambda a: cv2.remap(a, ((x / T["size"][0]) % 1 * a.shape[1]).astype(np.float32), ((-y / T["size"][1]) % 1 * a.shape[0]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    col = col * look(T["ratio"])
    r = .006
    e = r - np.hypot(np.maximum(np.abs(x) - (wide / 2 - .003 - r), 0), np.maximum(np.abs(y) - (tall / 2 - .003 - r), 0)) + .0009 * pt.noise(x, y, 60, 2, seed)  # metres from the edge, inwards
    e = np.where((np.abs(x) < wide / 2 - .003 - r) & (np.abs(y) < tall / 2 - .003 - r), np.minimum(wide / 2 - .003 - np.abs(x), tall / 2 - .003 - np.abs(y)), e)
    al = np.clip(e / m + .5, 0, 1)
    hgt = .0009 * np.sqrt(np.clip(e / .0012, 0, 1)) + .00035 * pt.noise(x, y, 45, 3, seed + 1) * np.exp(-np.abs(e - .0045) / .006)
    top = np.abs(np.abs(y) - tall / 2) < np.abs(np.abs(x) - wide / 2)
    along = np.where(top, x, y)
    on = np.clip((.00042 - np.abs(e - .0042)) / m + .5, 0, 1) * (np.abs((along / .0044) % 1 - .5) < .34)
    col = col * (1 - .35 * np.exp(-((e - .0042) / .0009) ** 2))[..., None] * (1 - .25 * np.exp(-np.clip(e, 0, 1) / .0007))[..., None]
    col = col + (np.float32([.68, .60, .42]) - col) * on[..., None]
    hgt = hgt + .00045 * on - .0004 * np.exp(-((e - .0042) / .0008) ** 2) * (1 - on)
    pic = (np.dstack([np.sqrt(np.clip(col, 0, 1)), al]) * 255 + .5).astype(np.uint8)
    pic[[0, -1], :, 3] = 0
    pic[:, [0, -1], 3] = 0
    return np.ascontiguousarray(pic), np.ascontiguousarray(hgt.astype(np.float32)), wide, tall, .85, 0.0, 1.0


def patches(item, S, W, sites, cloth):
    for uv, panel, rng in sites:
        wide, tall = rng.uniform(.045, .085), rng.uniform(.05, .095)
        a = _patch(int(rng.integers(len(PATCH))), round(wide, 3), round(tall, 3), int(rng.integers(99)), S.texel)
        t = rng.uniform(-.22, .22)
        R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        _put(S, W, panel, R, -R @ np.asarray(uv, float), a)
