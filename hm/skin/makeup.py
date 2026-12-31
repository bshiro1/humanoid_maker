"""Make-up: base, cheeks, eyes, lips, glitter and face paint, laid over the finished skin.

Everything is placed with the eye, lip and face coordinates of the template, so it sits right on every face. Each product has a
finish that decides how opaque it is, how it shines and whether it fills lines and pores. LOOKS are complete looks; any single
control that is set by hand wins over the look.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .. import registry
from ..noise import fbm
from . import draw, stencil
from .draw import Lines, places, smooth, taper
from .looks import FINISH, LINERS, LOOKS
from .stencil import INNER, OUTER, Stencil

KEYS = {  # control id -> name inside a look
    "makeup.coverage": "coverage", "makeup.shade": "shade", "makeup.base_finish": "base_finish", "makeup.concealer": "concealer", "makeup.contour": "contour", "makeup.contour_color": "contour_color", "makeup.bronzer": "bronzer",
    "blush.amount": "blush", "blush.color": "blush_color", "blush.style": "blush_style", "highlight.amount": "highlight", "highlight.color": "highlight_color",
    "eyeshadow.style": "eyeshadow", "eyeshadow.amount": "shadow", "eyeshadow.lid": "lid", "eyeshadow.crease": "crease", "eyeshadow.outer": "outer", "eyeshadow.finish": "lid_finish", "eyeshadow.lower": "shadow_lower", "eyeshadow.height": "shadow_height",
    "eyeliner.style": "liner", "eyeliner.color": "liner_color", "eyeliner.thickness": "liner_thickness", "eyeliner.wing": "liner_wing", "eyeliner.waterline": "waterline", "eyeliner.smudge": "smudge", "eyeliner.lower": "liner_lower",
    "brows.makeup": "brow", "brows.makeup_color": "brow_color", "mascara.amount": "mascara",
    "lipstick.amount": "lipstick", "lipstick.color": "lip_color", "lipstick.finish": "lip_finish", "lipstick.style": "lip_style", "lipstick.liner": "lip_liner", "lipstick.liner_color": "lip_liner_color", "lipstick.overline": "overline", "lipstick.second_color": "lip_color2",
    "glitter.amount": "glitter", "glitter.color": "glitter_color", "glitter.place": "glitter_place", "glitter.size": "glitter_size", "makeup.accents": "under_marks",
    "face_paint.design": "face_paint", "face_paint.color": "paint_color", "face_paint.color2": "paint_color2", "face_paint.color3": "paint_color3", "face_paint.amount": "paint_amount", "face_paint.wear": "paint_wear", "makeup.wear": "wear",
}


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def chosen(ch):
    """The look with everything the user set by hand on top of it."""
    v, d = ch.values, registry.defaults()
    out = {n: d[k] for k, n in KEYS.items()}
    look = LOOKS.get(v["makeup.look"], {})
    amount = v["makeup.amount"]
    scale = {"coverage", "concealer", "contour", "bronzer", "blush", "highlight", "shadow", "shadow_lower", "lipstick", "lip_liner", "glitter", "brow", "mascara", "paint_amount"}
    for n, x in look.items():
        out[n] = min(x * amount, 1.0) if n in scale else x
    if look:
        out["shadow"] = look.get("shadow", .8) * min(amount, 1.2) if "eyeshadow" in look else out["shadow"]
    out["own"] = own = set()  # set by hand: taken exactly as given
    for k, n in KEYS.items():
        if v[k] != d[k]:
            out[n] = v[k]
            own.add(n)
    if "eyeshadow" in own and out["eyeshadow"] == "smoky" and "lid" not in look and not own & {"lid", "crease", "outer"}:  # "smoky eyes" and no word about colour: charcoal, smudged along the lashes
        for n in ("lid", "crease", "outer", "shadow", "shadow_lower", "waterline", "liner", "mascara"):
            if n not in own:
                out[n] = LOOKS["smoky"][n]
    return out


def lin(c):
    return np.array(registry.linear(c), np.float32)


def suit(c, tone):
    """A look is mixed for the face that wears it, as an artist does. Beige, brown, nude and rose keep their distance to the skin (on dark skin the beige of a
    pale lid is chalk and a nude lipstick is milk), strong colours only get a little deeper."""
    from ..eyes.colour import lin_to_lab, lin_to_srgb

    x = np.array(registry.linear(c))
    _, a, b = lin_to_lab(x)
    C, h = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    near = step(58, 34, C) * step(5, 28, h) * step(112, 95, h)  # 1: a colour that skin has too
    f = min(float(np.dot(tone, [.2126, .7152, .0722])) / .36, 1.1) ** (.20 + .48 * near)
    return "#%02x%02x%02x" % tuple(int(round(255 * float(q))) for q in lin_to_srgb(np.clip(x * f, .003, .95)))


SUITED = ("lid", "crease", "outer", "blush_color", "lip_color", "lip_color2", "lip_liner_color", "highlight_color")


class Face:
    """Coordinates every product is placed with, cut to the front of the face at full size."""

    def __init__(self, cv):
        self.cv, A = cv, cv.A
        self.P = A["P"] * 1000
        self.x, self.y, self.z = self.P[..., 0], self.P[..., 1], self.P[..., 2]
        self.S, self.c, self.n = A["eye_s"], A["eye_c"], A["eye_n"]
        self.ls, self.lu, self.ly = getattr(cv, "lip_s", None), A["lip_u"], A["lip_y"]
        if self.ls is None:
            self.ls = A["lip_s"]
        self.front = step(20, 45, self.z) * (1 - np.clip(A["r_ear"] * 3, 0, 1)) * (1 - np.clip(A["r_cavity"] * 1.5, 0, 1)) * (1 - A["r_scalp"])
        self.skin = self.front * step(.3, 1.2, self.S) * step(-.3, -1.6, self.ls)

    def noise(self, mm, seed, octaves=3):
        return fbm(self.P, 1 / mm, octaves, seed=self.cv.seed % 9973 + seed) / .33

    def blob(self, x, y, rx, ry, turn=0.0, power=2.0, both=True):
        """Soft oval on both sides of the face (front view, mm)."""
        X = np.abs(self.x) if both else self.x
        a = np.radians(turn)
        dx, dy = X - x, self.y - y
        u, v = (np.cos(a) * dx + np.sin(a) * dy) / rx, (-np.sin(a) * dx + np.cos(a) * dy) / ry
        return np.exp(-(np.abs(u) ** power + np.abs(v) ** power)).astype(np.float32)


def lay(cv, cover, colour, finish="matte", amount=1.0, cavity=0.0, opacity=None, full=None, dry=0.0):
    """One product. cover: control map 0..1 (or give `full`, a full-size map, for crisp edges). dry: powder lies on the ridges of the skin and leaves lines and pores a little bare."""
    op, rough, spec, metal, relief, spark, size = FINISH[finish]
    op = op if opacity is None else opacity
    colour = np.maximum(colour, .004 + .022 * float(np.max(colour))).astype(np.float32)  # the purest red paint still throws a little white light back
    c = np.clip(cover * amount, 0, 1).astype(np.float32) if full is None else np.clip(cv.small(full) * amount, 0, 1)
    C = cv.big(c) if full is None else np.clip(full * amount, 0, 1).astype(np.float32)
    if cavity:
        C = np.clip(C * (1 + cavity * (cv.mk[..., 1].astype(np.float32) / 128 - .6)), 0, 1)
    if dry:
        y, x = np.nonzero(c.max(1) > .003)[0], np.nonzero(c.max(0) > .003)[0]
        if len(y):
            k = cv.size / cv.C
            b = slice(int(y[0] * k), int((y[-1] + 1) * k)), slice(int(x[0] * k), int((x[-1] + 1) * k))
            m = cv.mk[b].astype(np.float32) / 255
            C[b] *= np.clip(1.06 - dry * (.62 * m[..., 1] + .80 * m[..., 0] + .22 * (1 - m[..., 2])), .2, 1.1)
            np.clip(C[b], 0, 1, out=C[b])
    cv.paint_full(C, colour, geo=1 - op)
    if rough is not None:
        cv.rough = cv.rough * (1 - c) + rough * c
        cv.spec = cv.spec * (1 - c) + spec * c
    if relief < 1:
        cv.h *= 1 - (1 - relief) * C
    if metal > 0:
        cv.metal = np.maximum(getattr(cv, "metal", None) if getattr(cv, "metal", None) is not None else 0, 0) * (1 - c) + metal * c
    if spark > 0:
        sparkle(cv, C * C, colour, spark, size, coarse=metal < .2)  # flakes are pressed on where the colour is full, its soft edge up to the brow carries none
    return C


def sparkle(cv, C, colour, share, size, tint=.35, coarse=True):
    """Tiny tilted flakes that each catch the light on their own.

    A texture too coarse to draw them gets fewer, larger flakes on a rough metallic sheen instead (what all those little mirrors
    look like from afar), so glitter does not vanish at tiers 3 and 4. coarse=False leaves that out: the product shines by itself.
    """
    pix = np.sqrt(np.median(np.abs(cv.A["J"][..., 0] * cv.A["J"][..., 3] - cv.A["J"][..., 1] * cv.A["J"][..., 2])[cv.A.mask])) / cv.size
    light = np.clip(np.asarray(colour) * (1 - tint) + tint, 0, 1).astype(np.float32)
    least = 1.6 * pix  # the smallest flake this texture can show, mm
    if size < least:
        if not coarse:
            return
        keep = .55 * (size / least) ** .7 if least < 1.5 else 0.0
        lost = np.clip(np.asarray(C, np.float32) * share * (1 - keep) * 1.15, 0, 1)
        cv.paint_full(lost, light * .9, .15)
        c = cv.small(lost)
        cv.rough = cv.rough * (1 - c) + .36 * c
        cv.metal = (0 if cv.metal is None else cv.metal) * (1 - c) + .8 * c
        if keep <= 0:
            return
        share, size = share * keep, least
    if cv.flakes is None:
        cv.flakes = np.zeros((cv.size, cv.size), np.uint8)
    old = cv.flakes > 0
    draw.flakes(cv.h, cv.rgb, cv.flakes, C, cv.A["J"], cv.mask, light, float(share), float(size), int(cv.seed % 7919))
    y, x = np.nonzero((cv.flakes > 0) & ~old)
    if len(y):  # at any moment only some of them face the lamp: all of them equally bright look like grains of salt
        s = cv.C / cv.size
        n = fbm(cv.A["P"][(y * s).astype(np.int64), (x * s).astype(np.int64)].astype(np.float32) * 1000, 1 / (1.6 * float(size)), 2, seed=cv.seed % 7919 + 5) / .33
        cv.rgb[y, x] *= np.clip(.60 + .62 * n, .22, 1.3)[:, None]


def eye_shadow(F, m, cv):
    """Lid, crease and outer corner from eye coordinates."""
    style = m["eyeshadow"]
    if style == "none" or m["shadow"] <= 0:
        return
    k, S, c, n = m["shadow"], F.S, F.c, F.n
    up = step(-.10, .16, n + .12 * step(.5, 1, c))
    h = np.exp(.45 * m["shadow_height"])
    crease = (7.2 + 1.0 * n) * h  # where the lid folds, mm above the lashes
    top = 15.5 * h + 2.5 * np.clip(c, 0, 1)
    j = .85 * F.noise(8, 201, 3)  # millimetres: nobody blends an even edge
    fade = lambda d, wide, p=1.5: np.exp(-(np.maximum(d, 0) / wide) ** p)  # a brush runs out slowly, without an end that can be seen
    dens = np.clip(.93 + .09 * F.noise(2.4, 202, 3), .6, 1.05)
    lid = up * step(-1.2, .3, S) * fade(S + j - (crease - 3.6), 3.1, 1.8) * (1 - .30 * step(1, 8, S)) * (.35 + .65 * step(-1.05, -.40, c)) * dens  # densest at the lashes, thin at the nose
    above = up * step(crease - 5.0, crease + .8, S) * fade(S + 1.4 * j - (crease + .8), 4.4 * h + 1.3 * np.clip(c, 0, 1)) * (.22 + .78 * step(-.80, .35, c)) * dens  # deepest in the fold, smoked out toward the brow
    outer = step(-.30, .22, n) * step(.18, .98, c) * fade(S + j - 3.2, 5.0 * h, 1.7) * dens
    low = step(.14, -.18, n) * step(-.6, .5, S) * fade(S + .5 * j - .4, 2.3 * h) * (.35 + .65 * step(-.6, .7, c)) * dens
    Lid, Crease, Outer, fin = lin(m["lid"]), lin(m["crease"]), lin(m["outer"]), m["lid_finish"]
    soft = "matte" if fin in ("matte", "velvet", "natural", "sheer") else fin
    on = {"matte": .74, "satin": .70}.get(soft)  # powder is never as closed as paint: the skin under it stays part of the colour
    dust = lambda cover, colour, finish, amount, opacity=None: lay(cv, cover, colour, finish, amount, opacity=opacity, dry=.55 if finish == "matte" else .35)
    if style == "wash":
        dust(np.maximum(above * .60, outer * .5), Crease, "matte", .62 * k, .50)
        dust(lid, Lid, soft, .72 * k, on)
    elif style == "gradient":
        dust(np.maximum(above, outer * .8), Crease, "matte", .72 * k, .60)
        dust(lid * (1 - .85 * outer), Lid, soft, .80 * k, on)
        dust(np.maximum(outer, .50 * above * step(-.2, .8, c)), Outer, "matte", .74 * k, .66)
    elif style == "smoky":
        f = up * step(-1.2, .2, S) * fade(S + 1.6 * j - 3.0, 7.6 * h, 1.9) * (.45 + .55 * step(-1.0, -.35, c)) * dens
        dust(f, Crease, "matte", .84 * k, .66)
        dust(np.maximum(lid, outer * .9), Lid, soft, .84 * k, on)
        dust(np.maximum(up * step(-1.2, .2, S) * fade(S + .6 * j - .8, 2.6, 1.4), outer * .75), Outer, "matte", .86 * k, .76)
    elif style == "cut_crease":
        band = up * np.exp(-np.maximum(S - crease, 0) / (4.6 * h)) * step(crease - .25, crease + .25, S)
        lay(cv, np.maximum(band, outer * step(crease - 3, crease, S + 3 * step(.6, 1, c))), Crease, "matte", k, opacity=.85)
        lay(cv, up * step(-1.2, .1, S) * step(crease + .30, crease - .75, S + .12 * j) * (1 - .9 * step(.55, .93, c)) * (.55 + .45 * step(-1.0, -.55, c)), Lid, fin, k)  # crisp above, melting into the outer corner, thinner at the nose
        lay(cv, outer * step(.55, .92, c), Outer, "matte", .95 * k, opacity=.85)
    elif style == "halo":
        dust(above, Crease, "matte", .72 * k, .60)
        dust(lid * step(.10, .92, np.abs(c) + .10 * j), Outer if m["outer"] else Crease, "matte", .80 * k, .70)
        dust(lid * step(.85, .10, np.abs(c) + .10 * j), Lid, "metallic" if fin == "matte" else fin, .92 * k)
    elif style == "outer_v":
        dust(lid, Lid, soft, .72 * k, on)
        v = np.maximum(outer, up * step(-.1, .9, c) * np.exp(-((S + j - crease) / 2.8) ** 2))
        dust(v, Outer, "matte", .82 * k, .70)
    elif style == "block":
        dust(up * step(-1.2, .1, S) * fade(S + j - (crease + 1.2 * h), 3.0 * h, 2.4) * (.5 + .5 * step(-1.05, -.5, c)) * dens, Lid, soft, .90 * k, .82 if soft in ("matte", "satin") else None)
        if m["crease"] != m["lid"]:
            dust(up * np.exp(-((S + j - (crease + 4.0 * h)) / (1.7 * h)) ** 2) * dens, Crease, "matte", k * .75, .75)
    elif style == "wing_out":  # editorial: colour pulled out to the temples
        X = np.abs(F.x)
        wing = step(-3.5, .0, (F.y - 1599) - .28 * (X - 40)) * step(27, 17, (F.y - 1599) - .52 * np.maximum(X - 36, 0) + 2 * j) * step(69, 52, X + 1.5 * j) * step(24, 34, X)
        t = np.clip((X - 18) / 42, 0, 1)
        base = np.maximum(up * step(-1.2, .1, S) * step(top + 2, crease + 2, S + j), wing)
        base = base * dens
        t = t + .035 * j
        dust(base * step(.46, .10, t), Lid, soft, .92 * k, on)
        dust(base * step(.06, .40, t) * step(.92, .50, t), Crease, soft, .92 * k, on)
        dust(base * step(.42, .84, t), Outer, soft, .92 * k, on)
    if m["shadow_lower"] > 0:
        dust(low, Outer if style in ("smoky", "gradient", "cut_crease", "halo") else Crease, "matte", m["shadow_lower"] * .78, .66)
    if fin not in ("matte", "velvet") or m["highlight"] > .3:  # a touch of light at the inner corner
        lay(cv, step(-.62, -1.0, c) * step(3.6, .3, S + j) * np.maximum(up, .6), np.clip(Lid * .85 + .08, 0, 1), "shimmer", .22 * k)


def even(uv, over=2.5):
    """A drawn line without the small steps of the pixel lookup."""
    return gaussian_filter1d(uv, over, axis=0, mode="nearest")


def eye_liner(F, m, cv, ch):
    style = m["liner"]
    dark = lin(m["liner_color"])
    q = places("head")
    if style != "none":
        t0, t1, t2, wing, angle, lower, soft = LINERS[style]
        k = np.exp(.75 * m["liner_thickness"])
        soft = soft + 1.6 * m["smudge"]
        wing = wing * np.exp(.8 * m["liner_wing"]) if wing else max(m["liner_wing"], 0) * 7
        S = cv.size
        C = np.zeros((S, S), np.float32)
        L, drawn, P = Lines(), [], stencil.places_of(ch, cv)
        for sd in (1, -1):
            a = np.linspace(np.pi * .985, OUTER + .03, 76)
            u = np.linspace(0, 1, 76)
            th = k * np.where(u < .5, t0 + (t1 - t0) * step(0, .5, u), t1 + (t2 - t1) * step(.5, 1, u))
            if th.max() > .02:
                line = th * (1 - .8 * step(.84, .98, u)) if wing > .5 else th  # runs out where the tip takes over
                uv = even(q.eye(sd, line * .5 - .12, a)[0])
                L.add(uv, np.maximum(line * .5 + .12, .02), step(.02, .2, th / max(th.max(), 1e-3) + (0 if t0 < .05 else 1)))
            if wing > .5:
                drawn.append(Stencil(cv, P, q, sd, .05, OUTER, max(24.0, wing + 14)))
                stencil.wing(drawn[-1], a, th, wing, angle, slim=style in ("foxy", "siren", "puppy", "egyptian", "kohl", "smudged"))
            low = max(lower, m["liner_lower"])
            if low > 0:
                a = np.linspace(INNER - 2 * np.pi + .05 if style in ("kohl", "egyptian", "siren", "smudged") else -np.pi * .55, OUTER - .03, 60)
                uv = even(q.eye(sd, .15 + .1 * low, a)[0], 4)
                L.add(uv, k * min(low, 1.6) * (.22 + .34 * np.linspace(.3, 1, 60)), np.linspace(.75, 1, 60))
            if style == "double_wing":
                drawn[-1].spike(drawn[-1].eye(1.0, -.30)[0], 16, wing * .72, 1.5 * k)
            if style in ("graphic", "floating"):
                a = np.linspace(2.75, .25, 60)
                uv, _, _ = q.eye(sd, 10.2 + 1.2 * np.sin(np.linspace(0, np.pi, 60)), a)
                L.add(uv, .55 * k * np.minimum(1, taper(60, .15, .05) + .2), 1.0)
                w = q.walk(q.eye(sd, 10.2, .25)[1][0], np.radians(8), 8, np.radians(10), step=.35)
                L.add(q.at(w)[0], .55 * k * np.linspace(1, .15, len(w)), 1.0)
            if style in ("siren", "foxy", "egyptian"):  # sharpened inner corner
                drawn.append(Stencil(cv, P, q, sd, .2, INNER - .1, 14.0))
                drawn[-1].spike((0, 0), 198, 4.2, 1.0 * k, 0)
        draw.ribbons(C, cv.A["J"], cv.mask, *L.arrays(), soft)
        for x in drawn:
            x.lay(C, soft)
        C *= cv.big(step(-1.6, -.5, F.S))
        n = cv.big(np.clip(1 - .30 * m["smudge"] * (.5 + F.noise(2.2, 210, 3)), .2, 1))
        lay(cv, None, dark, "matte" if soft > .6 else "satin", full=C * n * .97)
        if style not in ("floating", "reverse"):  # the line also darkens the wet edge under the upper lashes, or a bright rim shows between liner and eye
            lay(cv, step(.30, -.10, F.S) * step(-3.0, -1.6, F.S) * step(.02, .16, F.n), dark, "satin", {"thin": .70, "classic": .88}.get(style, .95), opacity=.92)
        if m["smudge"] > .2 or style == "smudged":  # soot around the line
            h = step(6.0, .2, F.S) * step(-.8, .2, F.S) * (.4 + .6 * step(-.8, .8, F.c))
            lay(cv, h * (.75 + .3 * F.noise(3, 211)), dark, "matte", .55 * max(m["smudge"], .5), opacity=.7)
    if m["waterline"]:
        lay(cv, step(.35, -.15, F.S) * step(-2.4, -1.2, F.S), lin(m["waterline"]), "satin", .85)


def lips(F, m, cv):
    k = m["lipstick"]
    over = 1.05 * m["overline"]
    fuzz = .09 * F.noise(3.5, 220, 2) + .07 * F.noise(1.1, 219, 2)  # nobody draws a perfect edge
    S = F.ls + over * step(1.0, .5, np.abs(F.lu)) + fuzz
    front = step(1.05, .93, np.abs(F.lu)) * (F.z > 95)  # fades just before the corners of the mouth
    J = cv.size / cv.C
    full = lambda s, w: cv.big(np.clip((s) / w + .5, 0, 1).astype(np.float32) * front)
    col = lin(m["lip_color"])
    if k > 0:
        from ..eyes.colour import lin_to_lab

        q = float(step(42, 66, np.hypot(*lin_to_lab(col.astype(float))[1:])))
        col = (col * (1 - .42 * q) + .030 * q * float(col.max())).astype(np.float32)  # a strong red swallows more light on a lip than on the swatch and throws a little white light back: at full brightness and purity it looks like plastic
        edge = full(S + .10, 1.05)
        style, fin = m["lip_style"], m["lip_finish"]
        inner = step(.5, 5.5, F.ls)
        if style == "gradient":
            cover = edge * cv.big(.30 + .70 * step(.6, 5.2, F.ls + .5 * F.noise(4, 221)))
        elif style == "blurred":
            cover = cv.big(step(-1.8, 2.4, S + .7 * F.noise(3, 222)) * front)
        elif style == "petite":
            cover = edge * cv.big(step(.62, .40, np.abs(F.lu)))
        elif style == "worn":
            cover = edge * cv.big(np.clip(1.15 - .9 * inner - .35 * F.noise(1.6, 223), .05, 1))
        else:
            cover = edge
        own = cv.big((.90 - .24 * step(4.5, 8.5, F.ls) - .08 * np.clip(F.noise(2.0, 226, 3), -1, 1)).astype(np.float32))  # worn thin where the lips meet and in small patches: the lip under it shows
        lay(cv, None, np.minimum(col * 1.07, 1) if fin in ("matte", "velvet") else col, fin, k, full=cover * np.clip(own, .3, 1))
        del own
        if fin in ("matte", "velvet"):  # also a matte lipstick keeps a soft sheen on the fullest part, without it lips look cut out of paper
            c = np.clip(cv.small(cover) * k, 0, 1)
            cv.rough, cv.spec = cv.rough - c * (.17 if fin == "matte" else .20), cv.spec + c * .13
        if fin not in ("sheer", "natural", "stain"):  # thicker and darker in the lip lines, thinner where the lips are domed
            q = np.nonzero(front > .01)
            if len(q[0]):
                b = tuple(slice(int(a.min() * J), max(int((a.max() + 1) * J), int(a.min() * J) + 1)) for a in q)  # only this corner of the sheet
                groove, dome = cv.mk[b][..., 1].astype(np.float32) / 255, cv.mk[b][..., 2].astype(np.float32) / 255
                patch = cv.big(np.clip(F.noise(2.6, 225, 3), -1, 1).astype(np.float32))[b]
                deep = {"gloss": .15, "vinyl": .12, "matte": .23, "velvet": .21}.get(fin, .19)
                rim = cv.big((step(2.6, .2, F.ls) + 1.1 * step(4.2, 8.5, F.ls) + .45 * step(-.5, 1.5, F.ly)).astype(np.float32))[b]  # lips turn away at the border and where they meet: the colour gathers and darkens there
                cv.rgb[b] *= (1 - np.clip(cover[b] * k, 0, 1) * (deep * groove - .13 * (dome - .5) - .08 * patch + (.24 if fin not in ("gloss", "vinyl") else .18) * rim))[..., None]
        if style in ("ombre", "two_tone"):
            c2 = lin(m["lip_color2"]) if m["lip_color2"] else col * .28
            mask = step(4.2, .4, F.ls + .4 * F.noise(4, 224)) if style == "ombre" else (F.ly > 0).astype(np.float32)
            lay(cv, None, c2, fin, k, full=edge * cv.big(mask.astype(np.float32)))
    if m["lip_liner"] > 0:
        c = lin(m["lip_liner_color"]) if m["lip_liner_color"] else col * .45
        line = np.where(S < .35, np.clip(1 + (S - .35) / .75, 0, 1) ** .8, np.clip(1 - (S - .35) / 2.6, 0, 1) ** 1.5)  # crisp outside, blended inside
        lay(cv, line * front, c, "matte", m["lip_liner"] * .9)


def brow_area(ch, F, wide=1.25):
    """Where brow powder goes: along the person's own brows, `wide` times as wide as the hairs. (cover, own colour, True when no hair grows there)"""
    z = np.zeros_like(F.x)
    own, bare = np.array([.030, .019, .013], np.float32), False
    from ..hair import facial, space

    b = facial.brow_params(ch)
    if b["n"] <= 0:
        bare = True
    else:
        from .. import hair

        own = np.clip(np.asarray(hair.shade(ch, all=True)["brow"], np.float32) * .75, .004, .5)
    if min(b["w"]) <= 0 or max(b["w"]) < .3:  # a shaved brow is drawn at a normal width
        b["w"] = (4.6, 5.2, 4.6, 3.2, 1.0)
    i = np.nonzero(F.cv.A.mask & (F.y > 1585) & (F.y < 1645) & (F.z > 70) & (np.abs(F.x) < 78))
    h = space.hcm(F.cv.A["P"][i])
    t = np.linspace(-.06, 1.02, 130)
    w = np.interp(t, [0, .15, .5, .75, 1], np.array(b["w"], float) * .1)
    out = np.zeros(len(h))
    from scipy.spatial import cKDTree

    for side in (1, -1):
        r = ch.rng("brow", "shape", side).normal(size=2) * [.05, .07] * b["asym"] / .3  # the same small left-right difference as the hairs
        c = space.on_template(facial.brow_line(b, t, side, r) + np.array([0, .02, 0]))[2]  # the line floats before the skin: the hairs grow where it meets it
        d, k = cKDTree(c).query(h)
        v = .72 * d / np.maximum(.5 * wide * w[k], .03)
        front = .45 + .55 * step(.02, .34, t[k])  # soft at the nose, crisp toward the tail
        out = np.maximum(out, step(.90, .40, v) * step(-.055, .10, t[k]) * step(1.015, .95, t[k]) * front)
    z[i] = out
    return z.astype(np.float32), own, bare


def brow_hairs(ch, cv):
    """The hairs of the brows drawn on the skin, each in its own place (full size, 0..1; None without brows). Hair cards are thinner than a pixel from two metres
    on; a brow of paint alone is a grey patch, one of painted hairs is a brow."""
    import cv2
    from ..hair import cards, facial, space

    d = facial.get(ch, "brows")
    if d is None or not len(d["P"]):
        return None
    P = np.asarray(d["P"], np.float32)
    h = cards.BL.body(ch).h(P.reshape(-1, 3)).reshape(P.shape)
    p = (np.asarray(d["h"])[:, None, :2] + (h - h[:, :1])[..., :2]) * 10  # millimetres on the template, seen from the front
    lo, hi, k = p.min((0, 1)) - 1, p.max((0, 1)) + 1, 20.0
    img = np.zeros((int((hi[1] - lo[1]) * k) + 1, int((hi[0] - lo[0]) * k) + 1), np.uint8)
    q = np.round((p - lo) * k * 16).astype(np.int32)
    n, x = P.shape[1], np.abs(p[:, 0, 0])
    u = (x - np.percentile(x, 1)) / max(np.ptp(np.percentile(x, (1, 99))), 1)
    much = np.round(4 * (.42 + .58 * step(0, .22, u)) * (1 - .4 * step(.82, 1.0, u)))  # a brow begins softly beside the nose and ends in single hairs
    for lev in (1, 2, 3, 4):
        for a, b, w in ((0, n // 2 + 1, 2), (n // 2, n, 1)):  # a hair ends in a point
            cv2.polylines(img, list(q[much == lev][:, a:b]), False, 63.75 * lev, w, cv2.LINE_AA, 4)
    X = space.hcm(cv.A["P"][..., :3].reshape(-1, 3)).reshape(cv.C, cv.C, 3)[..., :2] * 10
    ok = cv.A.mask & (X > lo).all(-1) & (X < hi).all(-1) & (cv.A["P"][..., 2] > .07)
    y, x = np.nonzero(ok)
    if not len(y):
        return None
    b, s = (y.min(), y.max() + 1, x.min(), x.max() + 1), cv.size / cv.C
    size = int(round((b[3] - b[2]) * s)), int(round((b[1] - b[0]) * s))
    m = ((X[b[0]:b[1], b[2]:b[3]] - lo) * k).astype(np.float32)
    m = cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)
    texel = np.median(np.hypot(np.diff(m[::8, :, 0], axis=1), np.diff(m[::8, :, 1], axis=1)))  # one step on the skin map, in steps of the drawing
    img = cv2.GaussianBlur(img, (0, 0), max(.9, .5 * float(texel)))  # finer than the map can hold turns into dots
    got = cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR).astype(np.float32) / 255 * cv2.resize(ok[b[0]:b[1], b[2]:b[3]].astype(np.float32), size)
    out, a, c = np.zeros((cv.size, cv.size), np.float32), int(round(b[0] * s)), int(round(b[2] * s))
    out[a:a + size[1], c:c + size[0]] = got
    return out


ROOTS = {1: (.26, .78), 2: (.55, .56), 3: (.92, .80), 4: (1.0, .88)}  # tier: how strongly brows and lash line are painted below the hair cards


def roots(ch, cv, F):
    """Brows and lash line as a soft tint of the skin. From a few steps away the hair cards of tiers 2 to 4 are thinner than a pixel and vanish in every
    engine, and a face without brows looks like nobody. Paint gets smaller with the picture and stays."""
    from .. import hair
    from ..hair import facecards, facial, masks

    kb, kl = ROOTS.get(getattr(cv, "tier", 1), (0, 0))
    if not kb:
        return
    skin = np.median(cv.rgb[::16, ::16][cv.mask[::16, ::16]], 0).astype(np.float32)
    seen = hair.shade(ch, all=True)
    n = facial.brow_params(ch)["n"]
    if n > 0:
        z, _, _ = brow_area(ch, F, 1.0)
        c = np.sqrt(np.asarray(seen["brow"]) * masks.seen_mix(facecards.tones(ch)["brows"]))  # between one hair and many
        c = np.minimum(c.astype(np.float32) * (skin / skin.mean()) ** .4, skin * .62)  # skin shines through the hairs: grey brows on it are not green
        full = float(np.clip((n / 590) ** .6, .35, 1.0)) * (.45 if ch["brows.slits"] or ch["brows.style"] == "slit" else 1)
        drawn = brow_hairs(ch, cv) if cv.tier in (2, 3) else None
        lay(cv, z * F.front * (.90 + .05 * F.noise(1.1, 241)), c, "stain", kb * (1 - .18 * ch.sex) * full * (1 if drawn is None else .62), opacity=.92)
        if drawn is not None:
            lay(cv, None, np.minimum(np.asarray(seen["brow"], np.float32), skin * .42), "stain", .74, full=drawn, opacity=.92)
    if ch["lashes.style"] != "none":
        c = np.minimum(np.asarray(seen["lashes"], np.float32), skin * .45)
        # eye_c is over .88 from the middle of the lid to its outer corner: a cut at .86 painted the lashes of the inner half only
        up_ = np.where(F.c < 0, step(.04, .45, F.n), step(-.12, .0, F.n)) + .22 * step(-.10, -.35, F.n)
        w = 1 + .45 * step(-.4, .8, F.c) * (F.n > 0)  # thicker toward the outer corner
        film = cv.tier == 1
        if film:  # a neutral shade: brown hair colour under glowing skin made a golden rubber band of the lid
            c = (.30 * c + .70 * c.mean() * np.array([1.05, .98, .97], np.float32)).astype(np.float32)
        # real lashes stand here in four or five rows: the skin between their roots is dark, or the eye has no edge and stares. A shade, no liner
        z = step((1.05 if film else 1.25) * w, (.20 if film else .30) * w, F.S) * step(-1.25 if film else -1.0, -.55 if film else -.35, F.S) * up_
        if film and not ch["eyeliner.waterline"]:  # the wet rim of the lids is pale pink, not the colour of the cheek
            lay(cv, step(-.40, -1.0, F.S) * step(-3.4, -2.2, F.S), skin * np.array([1.0, .95, 1.14], np.float32), "stain", .55, opacity=.92)
        lay(cv, z * np.clip(.86 + .30 * F.noise(.55, 243), .35, 1.1) if film else z, c, "stain", kl * (1 - .35 * ch.sex), opacity=.92)


def _under_marks(F, m, cv):
    kind = m["under_marks"]
    if kind == "none":
        return
    q = places("head")
    dark = lin("#0c0a0b")
    D = lambda pts, r, col, fin="satin": _dots(cv, q, pts, r, col, fin)
    if kind == "dots":
        for sd in (1, -1):
            D([(sd * x, y) for x, y in ((26, 1585), (31.5, 1584.5), (37, 1586), (42, 1589), (46, 1593.5))], [.8, 1.0, 1.2, 1.0, .8], lin("#f7f4ee"))
    elif kind == "hearts":
        for sd in (1, -1):
            for x, y, s in ((36, 1582, 1.7), (43, 1586, 1.1)):
                P = [(sd * x + sd * .8 * s * a, y + b * s) for a, b in ((-.62, .35), (.62, .35))]
                D(P, [.72 * s] * 2, dark)
                L = Lines()
                for t in np.linspace(-1, 1, 7):
                    L.add(q.front(smooth(np.array([[sd * x + 1.12 * s * t, y + .22 * s], [sd * x + .1 * t, y - 1.25 * s]]), .2))[0], .24 * s, 1.0)
                C = np.zeros((cv.size, cv.size), np.float32)
                draw.ribbons(C, cv.A["J"], cv.mask, *L.arrays(), .14)
                lay(cv, None, dark, "satin", full=C)
    elif kind == "bindi":
        D([(0, 1620)], [3.2], lin("#a30d1c"), "matte")
        D([(0, 1626.5)], [.9], lin("#e8b64c"), "metallic")
    elif kind == "freckles":
        r = np.random.default_rng(cv.seed % 99991)
        x = r.normal(0, 24, 90)
        y = 1577 + r.normal(0, 6.5, 90) - .05 * np.abs(x)
        D(list(zip(x, y)), list(np.clip(.45 * np.exp(.35 * r.standard_normal(90)), .2, 1.1)), lin("#7a4a2e"), "stain")
    elif kind == "stars":
        for sd in (1, -1):
            for x, y, s in ((35, 1583, 2.2), (43, 1588, 1.5), (49, 1595, 1.0)):
                L = Lines()
                for a in np.arange(5) * 2 * np.pi / 5 + np.pi / 2:
                    p = smooth(np.array([[sd * x, y], [sd * x + s * 1.5 * np.cos(a), y + s * 1.5 * np.sin(a)]]), .2)
                    L.add(q.front(p)[0], np.linspace(.50 * s, .04, len(p)), 1.0)
                C = np.zeros((cv.size, cv.size), np.float32)
                draw.ribbons(C, cv.A["J"], cv.mask, *L.arrays(), .14)
                lay(cv, None, lin("#f1c75b"), "metallic", full=C)


def _dots(cv, q, pts, r, colour, finish):
    uv, _, _ = q.front(np.array(pts, float))
    n = len(uv)
    C = np.zeros((cv.size, cv.size, 1), np.float32)
    draw.blobs(C, cv.A["J"], cv.mask, uv, np.asarray(r, float), np.ones(n), np.zeros(n), np.full(n, .03), np.full(n, .16), np.random.default_rng(3).random((n, 4)), np.ones((n, 1)), 0.0)
    lay(cv, None, colour, finish, full=np.minimum(C[..., 0], 1))


def _run_down(ch, F, m, cv):
    """Tears took mascara and liner along: dark trails from the lower lids down the cheeks."""
    ink = max(m["mascara"], .85 if m["liner"] != "none" else 0) * float(step(.75, .95, m["wear"])) * min(1.5 * ch["eyes.tear_tracks"], 1)
    if ink < .05:
        return
    r, q, L = ch.rng("makeup", "run_down"), places("head"), Lines()
    dark = lin(m["liner_color"]) if m["liner"] != "none" and m["liner_color"] else lin("#0c0a0b")
    for sd in (1, -1):
        for x0, drift, down in ((23.5, 7, 62), (29.5, 5, 92), (35.5, 3, 78), (41.5, 1, 46)):
            t = np.linspace(0, 1, 60)
            x = x0 + r.normal() + drift * t ** .7 + .8 * np.sin(2 * np.pi * (t * (1.2 + r.random()) + r.random())) * t
            y = 1592 - .0035 * (x0 - 32) ** 2 - down * (.8 + .4 * r.random()) * t
            L.add(q.front(np.stack([sd * x, y], 1))[0], (1.5 - .8 * t + .5 * np.exp(-((t - .97) / .03) ** 2)) * (.8 + .4 * r.random()), (1 - .55 * t) * step(1.0, .96, t))
    C = np.zeros((cv.size, cv.size), np.float32)
    draw.ribbons(C, cv.A["J"], cv.mask, *L.arrays(), .5)
    lay(cv, F.blob(33, 1589.5, 15, 5.5) * F.skin, dark, "matte", .5 * ink, opacity=.6)
    lay(cv, None, dark, "satin", full=np.minimum(C, 1) * cv.big((F.front * step(-.3, -1.6, F.ls)).astype(np.float32)) * .85 * ink)


def apply(ch, cv):
    """Lays the whole make-up on a painted head canvas."""
    from . import facepaint

    m = chosen(ch)
    F = Face(cv)
    tone = np.median(cv.rgb[::16, ::16][cv.mask[::16, ::16]], 0).astype(np.float32)
    f = F.front
    for n in SUITED:
        if m[n] and n not in m["own"] and m["face_paint"] in ("none", "circuit", "scales"):
            m[n] = suit(m[n], tone)
    if m["paint_amount"] > 0 and m["face_paint"] in facepaint.BASE_FIRST:
        facepaint.apply(ch, cv, F, m)
    # base: evens out the colour toward the clean skin tone
    k = m["coverage"]
    if k > 0:
        base = np.clip(tone * np.exp(.55 * m["shade"] * np.array([.8, .9, 1.0])), .003, .92)
        lay(cv, F.skin * step(1455, 1500, F.y), base, m["base_finish"], .72 * k, cavity=.12, opacity=.62)
    k = m["concealer"]
    if k > 0:
        z = step(.05, -.4, F.n) * step(1.0, 3.0, F.S) * step(19, 7, F.S + 5 * step(.0, 1.0, F.c)) * step(1.0, .3, F.c)
        lay(cv, np.maximum(z, .5 * F.blob(0, 1590, 4.5, 20, both=False)) * F.skin, np.clip(tone * np.array([1.07, 1.05, 1.02]), 0, .95), "natural", .55 * k, opacity=.70)
    if m["contour"] > 0:
        z = np.maximum.reduce([F.blob(54, 1556, 26, 6.5, 24), .8 * F.blob(60, 1648, 9, 22, -12), .75 * F.blob(9.8, 1586, 2.0, 15, 0), .7 * step(1512, 1496, F.y) * step(1476, 1490, F.y) * step(10, 40, np.abs(F.x)), .45 * F.blob(0, 1518, 8, 2.4, both=False)])
        lay(cv, z * F.skin, lin(m["contour_color"]) if m["contour_color"] else tone * np.array([.42, .38, .38]), "matte", .55 * m["contour"], opacity=.45)
    if m["bronzer"] > 0:
        z = np.maximum.reduce([F.blob(50, 1570, 22, 13, 18), .8 * F.blob(40, 1657, 26, 9, -18), .5 * F.blob(0, 1580, 12, 10, both=False), .4 * F.blob(30, 1508, 22, 9, 20)])
        lay(cv, z * F.skin, tone * np.array([.74, .56, .42]), "matte", .60 * m["bronzer"], opacity=.35)
    if m["blush"] > 0:
        st = m["blush_style"]
        z = {"apples": lambda: F.blob(38, 1571, 15, 12), "draped": lambda: np.maximum(F.blob(52, 1580, 24, 9, 32), .8 * F.blob(62, 1602, 9, 16, -10)), "sunkissed": lambda: np.maximum.reduce([F.blob(33, 1574, 18, 10), .9 * F.blob(0, 1578, 17, 6.5, both=False), .5 * F.blob(0, 1508, 9, 6, both=False)]),
             "under_eye": lambda: F.blob(35, 1583, 17, 6.5, 6), "doll": lambda: F.blob(38, 1566, 10.5, 10.5, 0, 3.2), "temple": lambda: np.maximum(F.blob(47, 1600, 12, 13, 20), .5 * F.blob(42, 1580, 15, 8)), "lifted": lambda: F.blob(50, 1577, 22, 8, 28)}[st]()
        lay(cv, z * F.skin * (.92 + .10 * F.noise(4, 230)), lin(m["blush_color"]), "matte", .56 * m["blush"], opacity=.30)
    if m["highlight"] > 0:
        z = np.maximum.reduce([F.blob(48, 1584.5, 14, 4.2, 22), .75 * F.blob(0, 1588, 1.9, 16, both=False), .85 * F.blob(0, 1568, 3.4, 3.4, both=False), .45 * F.blob(3.4, 1546.5, 2.6, 1.6), .55 * F.blob(38, 1609.5, 11, 2.6, 10)])
        lay(cv, z * F.skin, lin(m["highlight_color"]) if m["highlight_color"] else np.clip(tone * 1.35 + np.array([.05, .04, .025]), 0, 1), "shimmer", .50 * m["highlight"], opacity=.35)
    eye_shadow(F, m, cv)
    if m["paint_amount"] > 0 and m["face_paint"] != "none" and m["face_paint"] not in facepaint.BASE_FIRST:
        facepaint.apply(ch, cv, F, m)
    roots(ch, cv, F)
    eye_liner(F, m, cv, ch)
    _run_down(ch, F, m, cv)
    if m["brow"] > 0:
        z, own, bare = brow_area(ch, F)
        lay(cv, z * f * (.9 + .12 * F.noise(1.6, 240)), lin(m["brow_color"]) if m["brow_color"] else own, "matte", (.95 if bare else .45) * m["brow"], opacity=.75 if bare else .45)
    lips(F, m, cv)
    if m["glitter"] > 0:
        place = m["glitter_place"]
        z = {"lids": lambda: step(-.1, .2, F.n) * step(-.6, .3, F.S) * step(10, 6.5, F.S), "cheekbones": lambda: np.maximum(F.blob(48, 1586, 17, 6, 24), .7 * F.blob(58, 1604, 7, 11)), "tears": lambda: step(-.05, -.35, F.n) * step(.4, 1.6, F.S) * np.maximum(step(7, 3.5, F.S), .8 * F.blob(33, 1572, 7, 17, 0)),
             "lips": lambda: step(-.2, .4, F.ls), "whole_face": lambda: .55 * F.skin, "nose_and_cheeks": lambda: np.maximum(F.blob(33, 1575, 17, 8), F.blob(0, 1577, 13, 6, both=False))}[place]()
        c = lin(m["glitter_color"])
        size = .30 * np.exp(1.0 * m["glitter_size"])
        C = cv.big(np.clip(z * (.8 + .4 * F.noise(5, 250)), 0, 1).astype(np.float32) * f)
        sparkle(cv, C * m["glitter"], c, .55, size, .45)
    _under_marks(F, m, cv)
    if m["wear"] > 0:
        cv.rough += .05 * m["wear"] * f
    return m
