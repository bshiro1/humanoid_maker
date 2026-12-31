"""One small picture for everything: swatches whose V axis is the painted light, an area for the face, the eyes and a few cloth patterns.

Because light is a coordinate and not a pixel, a triangle can fade from shade to sun with four texels, borders between colours are as sharp
as the mesh, and the number of colour tones is only a matter of how the swatches are filled."""
from __future__ import annotations

import colorsys

import functools

import cv2
import numpy as np

BASE = .62  # the light value that shows a colour as it was chosen
FACE = (0, 0, 192, 256)  # x, y, width, height in a 512 picture
EYES = {"L": (192, 0, 96, 96), "R": (288, 0, 96, 96)}
ROOM = ((384, 0, 128, 256), (192, 96, 192, 160), (0, 256, 512, 128))  # where small pictures of clothes go
CELL = (16, 64)  # one swatch
FIRST_ROW = 384

_M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
_M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])
_I1, _I2 = np.linalg.inv(_M1), np.linalg.inv(_M2)


def lch(rgb):
    """Linear RGB -> (lightness 0..1, colourfulness, hue in radians), the way eyes see it (OKLCH)."""
    lab = np.cbrt(np.maximum(np.asarray(rgb, float), 0) @ _M1.T) @ _M2.T
    return np.stack([lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.arctan2(lab[..., 2], lab[..., 1])], -1)


def rgb(x):
    x = np.asarray(x, float)
    lab = np.stack([x[..., 0], x[..., 1] * np.cos(x[..., 2]), x[..., 1] * np.sin(x[..., 2])], -1)
    out = (lab @ _I2.T) ** 3 @ _I1.T
    # colours a screen cannot show lose some strength instead of changing their hue
    grey = np.maximum(x[..., :1], 0) ** 3
    lo, hi = out.min(-1, keepdims=True), out.max(-1, keepdims=True)
    k = np.minimum(np.where(lo < 0, grey / np.maximum(grey - lo, 1e-9), 1), np.where(hi > 1, (1 - grey) / np.maximum(hi - grey, 1e-9), 1)).clip(0, 1)
    return np.clip(grey + (out - grey) * k, 0, 1)


def to_srgb(x):
    x = np.clip(np.asarray(x, float), 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def to_linear(x):
    x = np.asarray(x, float)
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def _toward(h, target, k):
    return h + k * np.arctan2(np.sin(target - h), np.cos(target - h))


MOODS = {
    "natural": "True colours, a little fresher", "vivid": "Strong, happy colours", "pastel": "Light and soft", "earthy": "Muted and warm", "sunset": "Warm evening light", "moonlight": "Cool and blue",
    "candy": "Sweet and bright", "retro": "Few, slightly faded colours", "noir": "Almost black and white", "toxic": "Greenish and strange",
}


def mood(c, name, kind="cloth"):
    """Moves one linear colour into the palette of a mood."""
    L, C, h = lch(c)
    skin = kind in ("skin", "lip")
    if kind != "eye":
        dark_ = .13 if kind != "hair" else .045  # nothing is pitch black: shape stays visible. Black hair has to stay black, lifted like cloth it is the hair of an old man
        L = dark_ + (.37 - dark_) / .35 * L if L < .35 else L * .965 + .032
        C = C * (1.16 if not skin else 1.06)
        if skin:
            L, h = L + .055 * np.clip((L - .45) / .25, 0, 1), h - .05
    if name == "vivid":
        C, L = C * (1.45 if not skin else 1.15), .5 + (L - .5) * 1.06
    elif name == "pastel":
        L, C = L * .60 + .37 if not skin else L * .85 + .13, C * (.80 if not skin else .95)
    elif name == "earthy":
        C, h, L = C * .72, _toward(h, 1.15, .28), L * .95
    elif name == "sunset":
        h, C, L = _toward(h, .85, .22), C * 1.05 + .018, L * .98
    elif name == "moonlight":
        h, C, L = _toward(h, -1.75, .30 if not skin else .16), C * .8 + .016, L * .92
    elif name == "candy":
        L, C, h = L * .72 + .24 if not skin else L * .93 + .06, C * 1.30, _toward(h, -.1, .08)
    elif name == "retro":
        L, C = np.round(L * 7) / 7 * .92 + .05 if not skin else L, C * .82
        h = _toward(h, 1.3, .10)
    elif name == "noir":
        C, L = C * .10, .5 + (L - .5) * 1.12
    elif name == "toxic":
        h, C = _toward(h, 2.35, .30), C * 1.12 + .01
    return rgb(np.array([np.clip(L, .06, .985), np.clip(C, 0, .33), h]))


CONTRAST = {"skin": .80, "lip": .8, "hair": 1.15, "cloth": 1.0, "metal": 1.75, "leather": 1.1, "eye": .5, "flat": 0.0, "glass": 1.4}


def ramp(c, s, kind="cloth"):
    """Linear colours for light values s (array): shade gets deeper and a little cooler (skin: warmer), sun lighter and warmer."""
    L, C, h = lch(c)
    k = CONTRAST.get(kind, 1.0)
    d = (np.asarray(s, float) - BASE) * k
    lo, hi = np.clip(-d, 0, 1), np.clip(d, 0, 1)
    cool = .62 if kind in ("skin", "lip") else -1.45  # orange-red for skin, blue for the rest
    sun = .46 if kind != "hair" else .46 * np.clip((L - .10) / .42, .28, 1)  # dark hair shines, it does not turn into milk coffee
    Ls = L * (1 - .74 * lo) + (1 - L) * sun * hi + .10 * L * hi
    Cs = C * (1 + .28 * lo - .10 * hi) + (.018 if kind != "skin" else .010) * lo
    hs = h + (.20 * lo if kind == "skin" else .26 * lo) * np.sin(cool - h) + .12 * hi * np.sin(1.5 - h)
    return rgb(np.stack([Ls, Cs, np.broadcast_to(hs, Ls.shape)], -1))


def steps(s, tones):
    """Light in a few flat tones (0 = smooth)."""
    if not tones:
        return s
    if tones == 1:
        return np.full_like(s, BASE)
    edge = np.linspace(.30, .80, tones - 1) if tones > 2 else np.array([.50])
    val = np.linspace(.26, .84, tones) if tones > 2 else np.array([.34, .66])
    return val[np.searchsorted(edge, s)]


@functools.lru_cache(maxsize=4096)
def _tones(key, name):
    """Colours of one key from shade to light, 65 steps."""
    return ramp(mood(np.array(key[1:4]), name, key[0]), np.linspace(0, 1, 65), key[0]).astype(np.float32)


_TABLE = np.round(to_srgb((np.arange(4096) / 4095.0) ** 2) * 255).astype(np.uint8)


class Picture:
    """The texture while it is being filled."""

    def __init__(self, size=512, tones=0, mood_name="natural"):
        self.size, self.k, self.tones, self.mood = size, size / 512, tones, mood_name
        self.im = np.zeros((size, size, 3), np.float32)  # linear
        self.im[:] = .5
        self.cells = {}

    def color(self, key):
        """(kind, r, g, b) -> linear colour in the mood of the palette."""
        return mood(np.array(key[1:4]), self.mood, key[0])

    def box(self, r):
        return tuple(int(round(v * self.k)) for v in r)

    def tone(self, key, s):
        """Colours of a key for light values s, out of a table."""
        t = _tones(key, self.mood)
        x = np.clip(s, 0, 1) * 64
        i = np.minimum(x.astype(np.int64), 63)
        f = (x - i)[..., None]
        return t[i] * (1 - f) + t[i + 1] * f

    def cell(self, key):
        """Index of the swatch of a colour; new ones are painted when they are asked for first."""
        if key in self.cells:
            return self.cells[key]
        w, h = self.box(CELL)
        per = self.size // w
        i = len(self.cells)
        rows = (self.size - self.box((0, FIRST_ROW))[1]) // h
        if i >= per * rows:  # full: the nearest colour that is there
            c = lch(self.color(key))
            return min(self.cells.items(), key=lambda kv: float(np.abs(lch(self.color(kv[0])) - c)[:2].sum()))[1]
        self.cells[key] = i
        y0, x0 = self.box((0, FIRST_ROW))[1] + (i // per) * h, (i % per) * w
        s = 1 - (np.arange(h) + .5 - 1.5) / (h - 3)
        self.im[y0:y0 + h, x0:x0 + w] = self.tone(key, steps(np.clip(s, 0, 1), self.tones))[:, None]
        return i

    def swatch_uv(self, cells, s, spread):
        """uv of corners: swatch number, light value, 0..1 place across the swatch."""
        w, h = self.box(CELL)
        per = self.size // w
        y0 = self.box((0, FIRST_ROW))[1] + (cells // per) * h
        x = (cells % per) * w + w * (.3 + .4 * spread)
        y = y0 + 1.5 + (1 - np.clip(s, 0, 1)) * (h - 3)
        return np.stack([x / self.size, 1 - y / self.size], -1)

    def area_uv(self, area, u, v):
        """uv for a place 0..1 inside an area (v up)."""
        x, y, w, h = area
        return np.stack([(x + u * w) / 512, 1 - (y + (1 - v) * h) / 512], -1)

    def put(self, area, img):
        x, y, w, h = self.box(area)
        if img.shape[:2] != (h, w):
            img = cv2.resize(np.asarray(img, np.float32), (w, h), interpolation=cv2.INTER_AREA)
        self.im[y:y + h, x:x + w] = img

    def place(self, w, h):
        """A free place of w x h pixels for a small picture: (x, y), or None when the texture is full."""
        if not hasattr(self, "shelves"):
            self.shelves = [[self.box(r), 0, 0, 0] for r in ROOM]  # area, x, y, height of the open shelf
        for q in self.shelves:
            (X, Y, W, H), x, y, tall = q
            if x + w > W:
                x, y, tall = 0, y + tall, 0
            if x + w <= W and y + h <= H and (tall == 0 or h <= tall):
                q[1:] = x + w, y, max(tall, h)
                return X + x, Y + y
        return None

    def free(self):
        return sum(self.box(r)[2] * self.box(r)[3] for r in ROOM)

    def bytes(self):
        return _TABLE[(np.sqrt(np.clip(self.im, 0, 1)) * 4095 + .5).astype(np.uint16)]


def key(kind, c):
    """A colour key: kind and a linear colour, rounded so that equal colours share a swatch."""
    return (kind,) + tuple(round(float(x), 3) for x in np.asarray(c, float)[:3])
