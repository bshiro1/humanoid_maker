"""Whole machines: robots that keep the skeleton of a person and nothing of his skin.

    finish(ch, scene, tier, opts)     cyber.body = worker | scout | veteran: the body, eyes, mouth and hair are taken away and a machine is built in their place

Large calm plates (kit.Kit.shell) over a dark frame; detail only at the joints: drums, bellows, pistons, cables. Every plate, screw and drum hangs on one bone,
only bellows and hoses bend. The jaw turns about its hinge with the expression jawOpen. Plates that clothes cover are left out.
Head parts are drawn in the centimetres of the average head (eyes 160.4 high, x to the left, z to the front), the body around the joints of the person.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from .. import geom, model
from ..registry import linear
from ..scene import Material, Mesh
from .kit import Kit, ball, both, box, either, frame, limb, tube_net
from .panels import _round, _wear

GAP = .055  # half the gap between two plates, centimetres
SKINNY = ("body", "eye_l", "eye_r", "cornea_l", "cornea_r", "tear_l", "tear_r", "teeth", "gums", "tongue", "lashes", "hair_cards", "cap")
# main paint, second paint, stripe, wear 0..1, rust 0..1
PAINTS = {
    "worker": (("#a87a2c", "#3b3e40", "#c9c5b8"), ("#b5b1a4", "#34373a", "#a2562a"), ("#8f4526", "#303336", "#c4bfb0"), ("#5d6b5b", "#2f3331", "#b98f35")),
    "scout": (("#b9b9b4", "#26282b", "#8c3a24"), ("#6b7064", "#26282a", "#b8b3a4"), ("#4c5a66", "#23262a", "#c2bdae"), ("#a39a85", "#2a2a2a", "#4f6058")),
    "skeleton": (("#c4b08a", "#3a2a1c", "#c4b08a"),),  # bare bones: hm/fantasy/bones.py
    "veteran": (("#5c7369", "#4a4741", "#a9a08a"), ("#7d3b28", "#45423e", "#b3a88e"), ("#927331", "#43413c", "#5b6a67"), ("#8b8c84", "#4b4640", "#7a3a28")),
}
USE = {"skeleton": (.0, .0), "worker": (.40, .15), "scout": (.24, .0), "veteran": (.85, .9), "cyborg": (.40, .25)}


def limbs(ch):
    """Machine limbs of a person: [(what, side)]"""
    v, out = ch.values, []
    for what, c in (("arm", v["cyber.arms"]), ("leg", v["cyber.legs"])):
        for sd in ("left", "right"):
            if c in (sd, "both"):
                out.append((what, sd))
            elif c == "hands":
                out.append(("hand", sd))
    return out


def kind(ch):
    """What stands in the place of the person: a kind of robot, "skeleton" (hm/fantasy/bones.py) or "none" for people"""
    return "skeleton" if ch.values.get("fantasy.bones", "none") != "none" else ch.values.get("cyber.body", "none")


# ---------------------------------------------------------------- surfaces
def _srgb(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - .055)


def _put(scene, name, C, R, M, H, base, kind="machine", **kw):
    n8 = lambda x: np.uint8(np.clip(x, 0, 1) * 255 + .5)
    S = R.shape[0]
    gx, gy = np.roll(H, -1, 1) - np.roll(H, 1, 1), np.roll(H, -1, 0) - np.roll(H, 1, 0)
    q = np.stack([-gx * .5, gy * .5, np.ones_like(H)], -1)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    m = Material(name, kind, tuple(float(x) for x in base), float(R.mean()), float(M.mean() > .5), params={"tile": 1} | kw)
    m.maps.update(base_color=scene.add_texture(name + "_color", n8(_srgb(C))), orm=scene.add_texture(name + "_orm", np.stack([np.full((S, S), 255, np.uint8), n8(np.clip(R, .05, 1)), n8(M)], -1), "data"), normal=scene.add_texture(name + "_normal", n8(q * .5 + .5), "data"))
    scene.add_material(m)


def paints(scene, tier, colours, wear, rust, bare=0.0):
    """Painted plates and their rims, black anodised metal, steel, rubber. One picture covers 20 x 20 cm and repeats without a seam."""
    S = {1: 2048, 2: 1024, 3: 512, 4: 256}[tier]
    fine, long, blot, grain = _wear(S, 5)
    blot2 = np.roll(blot, (S // 3, S // 5), (0, 1))
    metal, old = np.array([.42, .41, .40], np.float32), np.array([.105, .042, .018], np.float32)
    dust = np.array([.17, .145, .11], np.float32)
    lay = lambda A, B, w: A * (1 - w[..., None]) + B * w[..., None]
    step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    mix = .62 * grain + .38 * blot2  # chips sit in groups
    down = np.fft.rfft(np.exp(-np.arange(S) / (.14 * S)) / (.02 * S))[:, None]
    comb = np.clip((np.roll(grain, S // 4, 1)[S // 2] - .35) * 2.2, 0, 1)[None]  # water runs in a few lines
    runs = lambda x: np.clip(np.fft.irfft(np.fft.rfft(x, axis=0) * down, S, axis=0), 0, 1).astype(np.float32) * comb

    def painted(name, c, at, k=1.0):
        c = np.asarray(c, np.float32)
        chip = step(at, at - .018, mix)  # paint is gone: a sharp edge
        halo = step(at + .10, at, mix) * (1 - chip)
        C = c[None, None] * (1 + .10 * (blot - .5) + .05 * (grain - .5) - .05 * fine)[..., None]
        C = lay(C, np.broadcast_to(dust, C.shape), .20 * wear * step(.45, .85, blot2))  # a film of dust
        C = lay(C, np.broadcast_to(c * .5 + .02, C.shape), .16 * wear * step(.5, .9, blot))
        scr = np.clip(long * 1.3 - .35, 0, 1) * wear
        C = lay(C, np.broadcast_to(c * .5 + .20, C.shape), scr * .8)
        C = lay(C, np.broadcast_to(old * 1.6, C.shape), halo * rust * .85)
        run = runs(np.maximum(chip, halo * .5)) * wear
        C = lay(C, np.broadcast_to(old * 1.3 * rust + (1 - rust) * (c * .35 + .01), C.shape), run * .75)
        R = .40 + .10 * (grain - .5) + .14 * wear * step(.45, .85, blot2) + .10 * fine + .10 * scr + .25 * halo * rust
        steel = lay(np.broadcast_to(metal, C.shape) * (1 + .3 * (grain - .5))[..., None], np.broadcast_to(old, C.shape) * (.6 + .9 * blot)[..., None], np.clip(rust * 1.1 * step(.25, .6, grain + .15), 0, 1))
        C = lay(C, steel, chip)
        R = R * (1 - chip) + (.36 + .4 * rust) * chip
        M = chip * (1 - .9 * rust)
        if bare > 0:  # no paint: polished metal with fine scratches, tarnished where nobody wipes it
            tarnish = np.clip(.55 * step(.50, .95, blot2) + .35 * step(.55, .9, blot), 0, 1) * (.25 + .75 * wear)
            G = c[None, None] * (1 + .05 * (grain - .5) - .10 * fine)[..., None]
            G = lay(G, np.broadcast_to(c * [.42, .34, .28], G.shape), .60 * tarnish)
            G = lay(G, np.broadcast_to(np.minimum(c * .8 + .16, 1), G.shape), scr * .35)
            C, M = C * (1 - bare) + G * bare, M * (1 - bare) + (1 - .35 * tarnish) * bare
            R = R * (1 - bare) + (.17 + .16 * tarnish + .10 * (grain - .5) + .10 * fine + .10 * scr) * bare
            chip, halo = chip * (1 - bare), halo * (1 - bare)
        _put(scene, name, C, R, M, -(.25 * fine + .8 * long * wear) + .10 * grain * 2 - 1.6 * chip + .8 * halo * rust * grain, c, normal_strength=.8 * k, coat=.0)

    for name, c in (("mech_main", colours[0]), ("mech_second", colours[1]), ("mech_stripe", colours[2])):
        c = np.array(linear(c))
        lo = np.quantile(mix, .001 + .022 * wear ** 2)
        painted(name, c, lo - .02 * (wear < .3))
        painted(name + "_edge", c, np.quantile(mix, .25 + .55 * wear))
    z = np.zeros((S, S), np.float32)
    c = np.array([.022, .023, .025], np.float32)
    C = np.broadcast_to(c, (S, S, 3)) * (1 + .3 * (blot - .5))[..., None]
    rub = np.quantile(mix, .05 + .22 * wear)
    e = step(rub, rub - .05, mix)
    _put(scene, "mech_dark", lay(C, np.broadcast_to(dust, C.shape), .10 * wear * step(.4, .8, blot2)), .36 + .16 * (grain - .5) + .1 * fine, z + .55, -.3 * fine + .2 * grain, c)
    _put(scene, "mech_dark_edge", lay(C, np.broadcast_to(metal * .7, C.shape), e), .34 + .1 * (grain - .5), .55 + .45 * e, -.3 * fine, c)
    st = np.broadcast_to(metal * .85, C.shape) * (1 + .22 * (grain - .5) - .18 * fine)[..., None]
    rs = np.clip(rust * step(.42, .62, blot * .6 + grain * .4), 0, 1)
    _put(scene, "mech_steel", lay(lay(st, np.broadcast_to(old, st.shape) * (.6 + grain)[..., None], rs), np.broadcast_to(dust * .5, st.shape), .25 * wear * step(.4, .8, blot2)), .28 + .18 * (grain - .5) + .14 * fine + .4 * rs, 1 - .9 * rs, -.5 * fine - .5 * long, metal)
    rb = np.array([.0135, .0135, .014], np.float32)
    _put(scene, "mech_rubber", lay(np.broadcast_to(rb, C.shape) * (1 + .5 * (grain - .5))[..., None], np.broadcast_to(dust * .55, C.shape), (.08 + .22 * wear) * step(.35, .8, blot)), .62 + .2 * (grain - .5), z, grain * 1.2, rb)
    scene.add_material(Material("mech_black", "plain", (.004, .004, .0045), .55))


MARKS = {"no": (0, .5, .5, 1), "bars": (.5, .75, 1, 1), "text": (.5, .5, 1, .75), "warn": (0, 0, .5, .5), "arrow": (.5, 0, .75, .25), "small": (.5, .25, 1, .5), "dots": (.75, 0, 1, .25)}


def marks(scene, tier, rng, colour, wear):
    """Stencilled numbers and one warning sign: one picture with holes"""
    from PIL import Image, ImageDraw, ImageFont

    S = {1: 1024, 2: 512, 3: 256, 4: 128}[tier]
    D = model.base().dir.parent / "prints" / "fonts"
    ink = tuple(int(x) for x in _srgb(np.array(linear(colour))) * 255)
    im = Image.new("RGBA", (S, S), (*ink, 0))
    d = ImageDraw.Draw(im)
    font = lambda n, k: ImageFont.truetype(str(D / n), int(k * S))
    no = f"{int(rng.integers(2, 98)):02d}"
    at = lambda b: ((b[0] + b[2]) / 2 * S, (1 - (b[1] + b[3]) / 2) * S)
    d.text(at(MARKS["no"]), no, (*ink, 255), font("army.ttf", .42), anchor="mm")
    for i in range(6):  # slanting bars
        x = (.5 + .09 * i) * S
        d.polygon([(x, .23 * S), (x + .045 * S, .23 * S), (x + .085 * S, .03 * S), (x + .04 * S, .03 * S)], (*ink, 255))
    d.text(at(MARKS["text"]), rng.choice(["UNIT", "SECTOR", "BAY", "CREW"]) + " " + str(int(rng.integers(3, 29))), (*ink, 255), font("army.ttf", .088), anchor="mm")
    x, y = .25 * S, .77 * S
    d.polygon([(x, y - .20 * S), (x + .22 * S, y + .17 * S), (x - .22 * S, y + .17 * S)], (196, 148, 36, 255))
    d.polygon([(x, y - .135 * S), (x + .165 * S, y + .137 * S), (x - .165 * S, y + .137 * S)], (22, 21, 20, 255))
    d.polygon([(x + .01 * S, y - .06 * S), (x - .055 * S, y + .045 * S), (x - .008 * S, y + .045 * S), (x - .02 * S, y + .115 * S), (x + .055 * S, y + .01 * S), (x + .008 * S, y + .01 * S)], (196, 148, 36, 255))
    d.polygon([(.56 * S, .80 * S), (.69 * S, .875 * S), (.56 * S, .95 * S)], (*ink, 255))
    for i, t in enumerate(("CHECK SEALS BEFORE USE", "MAX LOAD 140 KG", "SERVICE EVERY 900 H")):
        d.text((.515 * S, (.555 + .06 * i) * S), t, (*ink, 235), font("narrow.ttf", .040))
    for i in range(3):
        d.ellipse([(.79 + .07 * i) * S, .86 * S, (.825 + .07 * i) * S, .895 * S], (*ink, 255))
    a = np.asarray(im).copy()
    _, _, blot, grain = _wear(S, 5)
    q = np.quantile(grain, .03 + .22 * wear)
    al = a[..., 3] * np.clip((grain - q) * 14 + .5, 0, 1)
    scene.add_texture("mech_mark_color", a[..., :3])
    scene.add_texture("mech_mark_alpha", np.uint8(al)[..., None], "data")
    scene.add_material(Material("mech_mark", "plain", tuple(linear(colour)), .55, maps={"base_color": "mech_mark_color", "alpha": "mech_mark_alpha"}, params={"alpha_mode": "BLEND"}))


# ---------------------------------------------------------------- heads
def lens(k, c, d, r, bone, deep=1.0, main="mech_dark", glow="mech_light"):
    """A camera eye: bezel, stepped tube with fine threads, iris of blades, a small ring of light, glass"""
    c, d = np.asarray(c, float), geom.normalize(np.asarray(d, float))
    z = lambda *p: [(a * r, b * r * deep if b < 0 else b * r) for a, b in p]
    s = {3: 20, 4: 10}.get(k.tier)  # the eyes are what everybody looks at: round at every tier
    k.turned(c, d, z((1.34, -.9), (1.34, .16), (1.29, .26), (1.16, .26), (1.12, .20)), main, bone, seg=s)
    k.turned(c, d, z((1.12, .20), (1.11, .30), (1.03, .30), (.985, .24), (.985, -.05)), "mech_steel", bone, seg=s)
    inner = [(.985, -.05)]
    for i in range(9 if k.tier == 1 else 3):
        q = i / (9 if k.tier == 1 else 3)
        a = .95 - .22 * q
        inner += [(a, -.10 - .62 * q), (a, -.14 - .62 * q)]
    k.turned(c, d, z(*inner, (.70, -.82), (.70, -.98)), "mech_dark" if k.tier < 3 else "mech_black", bone, seg=s)
    if k.tier <= 2:
        # blades: each one a flat sheet, lying on the next
        n, u = 9, geom.normalize(np.cross(d, [0, 1, .1]))
        w = np.cross(d, u)
        V, N, F = [], [], []
        for i in range(n):
            a = 2 * np.pi * i / n
            q = [(.74, a - .1, 0.0), (.74, a + .45, .0), (.74, a + .95, .02), (.33, a + 1.35, .05), (.33, a + .65, .02)]
            P = np.array([c + r * (R * np.cos(b) * u + R * np.sin(b) * w) + d * r * deep * (-.90) + d * h * r for R, b, h in q])
            m = geom.normalize(np.cross(P[1] - P[0], P[3] - P[0]))
            m = m * np.sign(m @ d)
            m = geom.normalize(m + .16 * (np.cos(a) * u + np.sin(a) * w))
            j = len(V) * 5
            V.append(P), N.append(np.tile(m, (5, 1))), F.append([(j, j + 1, j + 2, j + 3), (j, j + 3, j + 4, j + 4)])
        k.put(np.concatenate(V), np.concatenate(N), np.concatenate(F), "mech_blade", bone)
        k.turned(c, d, z((.30, -.93), (.285, -.90), (.255, -.90), (.24, -.93)), glow, bone)
    k.turned(c, d, z((.74, -1.05), (.74, -1.02), (0, -1.02)), "mech_black", bone, seg={1: 40, 2: 16, 3: 20, 4: 10}[k.tier])
    if k.tier > 2:
        k.turned(c, d, z((.30, -.92), (0, -.90)), glow, bone, seg=8 if k.tier == 4 else 14)
    a = np.linspace(1, 0, {1: 12, 2: 6, 3: 3, 4: 2}[k.tier])
    k.turned(c, d, [(.985 * r * np.sin(x * 1.0) / np.sin(1.0), r * (.02 + .30 * (np.cos(x) - np.cos(1.0)))) for x in a], "mech_lens", bone, seg=s)


def _skull(style):
    """The solid the outer plates of a head lie on"""
    if style == "worker":
        def f(P):
            ax = np.abs(P[:, 0])
            a = ball(P, (0, 161.4, 1.2), (8.0, 9.8, 9.6))
            a = both(a, ax - 7.35, 2.4)
            b = box(P, (0, 155.6, 4.0), (6.7, 6.6, 7.4), 3.0)
            a = either(a, b, 4.0)
            front = P[:, 2] + .16 * (P[:, 1] - 160) + .055 * ax ** 2 - 11.4  # one calm curved front that leans back
            a = both(a, front, 1.6)
            return both(a, -7.6 - P[:, 2] + .10 * (160 - P[:, 1]), 3.0)
    elif style == "scout":
        def f(P):
            ax = np.abs(P[:, 0])
            a = ball(P, (0, 162.0, .6), (7.0, 8.6, 9.8))
            b = box(P, (0, 157.4, 4.2), (5.5, 6.2, 7.0), 2.4)
            a = either(a, b, 4.5)
            a = both(a, .82 * ax + .57 * (P[:, 2] - 4) - 8.3, 1.4)  # flat cheeks
            a = both(a, .94 * (P[:, 1] - 160) + .34 * (P[:, 2] - 2) - 9.6, 2.0)  # flat brow
            return both(a, P[:, 2] - 11.2 + .22 * np.maximum(P[:, 1] - 161, 0) - .10 * (P[:, 1] - 157), 1.0)
    else:
        def f(P):
            ax = np.abs(P[:, 0])
            a = ball(P, (0, 160.8, .8), (8.2, 9.6, 9.2))
            a = both(a, P[:, 1] - 168.7 + .02 * ax ** 2 + .016 * (P[:, 2] - 1) ** 2, 1.6)
            b = box(P, (0, 156.0, 3.2), (7.3, 7.0, 7.6), 2.0)
            a = either(a, b, 3.0)
            a = both(a, ax - 7.6, 1.2)
            return both(a, P[:, 2] - 10.6 + .05 * ax ** 2 + .05 * (P[:, 1] - 158), 1.4)
    return f


def _sub(f, d):
    return lambda P: f(P) + d


def head(k, style, rng):
    f = _skull(style)
    B = "head"
    C, R = (0, 159.5, 1.8), (8.6, 11.5, 10.6)
    sh = lambda field, mat="mech_main", bone=B, g=f, **o: k.shell(g, field, mat, bone, c=C, r=R, **o)
    y_, z_, x_ = (lambda P: P[:, 1]), (lambda P: P[:, 2]), (lambda P: np.abs(P[:, 0]))
    # the dark frame inside, open where the eyes look out
    hole = {"worker": lambda P: np.max([np.abs(P[:, 0]) - 6.4, np.abs(P[:, 1] - 160.8) - 2.7, 3 - P[:, 2]], 0), "scout": lambda P: np.maximum(np.hypot(np.abs(P[:, 0]) - 3.05, P[:, 1] - 160.4) - 2.35, 3 - P[:, 2]),
            "veteran": lambda P: np.maximum(np.minimum(np.hypot(P[:, 0] - 3.05, P[:, 1] - 160.6) - 3.1, np.hypot(P[:, 0] + 3.25, P[:, 1] - 160.5) - 2.1), 3 - P[:, 2])}[style]
    k.shell(_sub(f, .95), lambda P: np.minimum(P[:, 1] - 151.2, hole(P)), "mech_rubber", B, c=C, r=(7, 10, 9), thick=.05, bevel=.05, lip=.1, size=4, edge="mech_rubber")
    for s in (1, -1):  # ears: turned drums on the axis of the jaw
        o = {"worker": (7.0, 158.6, .4), "scout": (6.2, 159.2, .2), "veteran": (7.3, 158.4, .2)}[style]
        q = {"worker": 1.0, "scout": .74, "veteran": 1.08}[style]
        o = np.array([o[0] * s, o[1], o[2]])
        d = (s, .02, -.06)
        k.turned(o, d, [(3.05 * q, -.8), (3.05 * q, .62), (2.93 * q, .78), (2.35 * q, .78), (2.27 * q, .66)], "mech_second", B)
        k.turned(o, d, [(2.27 * q, .72), (2.20 * q, .42), (1.85 * q, .42), (1.80 * q, .95), (1.66 * q, 1.10), (.75 * q, 1.10), (.66 * q, .98), (.60 * q, .70), (0, .70)], "mech_dark", B)
        if k.tier <= 2:
            for i in range(6):
                a = 2 * np.pi * (i + .5) / 6
                p = o + geom.normalize(np.array(d)) * .78 + 2.63 * q * np.array([0, np.cos(a), np.sin(a)])
                k.turned(p, d, [(.17, -.05), (.17, .05), (.14, .09), (.08, .09), (.07, .01), (0, .01)], "mech_steel", B, seg={1: 14, 2: 6}[k.tier])
    if style == "worker":
        eyeband = lambda P: _round([y_(P) - 157.5 - .12 * x_(P), 163.9 - .05 * x_(P) - y_(P), z_(P) - 2.2], 1.2)
        out = lambda P, g=GAP: -eyeband(P) - 2 * g - .16
        cap = lambda P: _round([y_(P) - 157.4, out(P), np.maximum(1.9 - z_(P), y_(P) - 160.5)], .5)
        sh(lambda P: np.minimum(np.minimum(cap(P), x_(P) - 1.75), _round([np.hypot(P[:, 1] - 158.6, P[:, 2] - .4) - 3.15 + 20 * (x_(P) < 4), z_(P) + 20], .1)))
        sh(lambda P: np.minimum(cap(P), 1.75 - 2 * GAP - x_(P)), "mech_stripe", thick=.33)
        sh(lambda P: _round([np.maximum(157.4 - 2 * GAP - y_(P), np.minimum(z_(P) - 2.1, 160.4 - y_(P))), y_(P) - 153.4 - .30 * np.maximum(3 - z_(P), 0) * (z_(P) > -9), z_(P) - .6, out(P)] + [np.hypot(P[:, 1] - 158.6, P[:, 2] - .4) - 3.15], .35))
        back = lambda P: _round([157.4 - 2 * GAP - y_(P), y_(P) - 151.6, .6 - 2 * GAP - z_(P), np.hypot(P[:, 1] - 158.6, P[:, 2] - .4) - 3.15 + 20 * (x_(P) < 4)], .35)
        slots = lambda P: np.maximum(np.min([np.maximum(np.abs(y_(P) - 153.4 - .85 * i) - .19, np.abs(P[:, 0]) - 2.6) for i in range(4)], 0), z_(P))
        sh(lambda P: np.minimum(back(P), slots(P)) if k.tier < 3 else back(P), "mech_second")
        # behind the glass: a dark board with two soft lamps
        k.shell(lambda P: ball(P, (0, 160.6, -1.2), (7.75, 21.0, 12.3)), lambda P: eyeband(P) + .22, "mech_visor", B, c=C, r=R, thick=.02, bevel=.02, lip=.02, edge="mech_visor", size=.40)
        k.shell(_sub(f, 1.9), lambda P: np.minimum(eyeband(P) + .5, np.hypot(np.abs(P[:, 0]) - 3.05, P[:, 1] - 160.9) - 1.5), "mech_black", B, c=C, r=(7, 9, 9), thick=.05, bevel=.05, edge="mech_black", size=2.2)
        for s in (1, -1):
            lens(k, (3.05 * s, 160.9, 8.75), (.18 * s, 0, 1), 1.25, B, deep=.7)
        if k.tier < 3:
            for i in range(5):
                k.block((-.9 + .45 * i, 159.6, 9.35), np.eye(3), (.13, .13, .1), .04, "mech_steel" if i % 2 else "mech_dark", B)
        for p in ((5.4, 155.4, 6.0), (-5.4, 155.4, 6.0), (4.9, 166.6, 5.0), (-4.9, 166.6, 5.0), (6, 161, -5.5), (-6, 161, -5.5)):
            k.stud(f, p, .20, B)
        k.decal(f, (7.2, 164.2, -1.4), (0, 1, 0), 3.0, 3.0, MARKS["no"], B)
        k.decal(f, (-7.0, 165.3, -1.0), (0, 1, 0), 3.4, 1.7, MARKS["text"], B)
        jawline = 153.4
    elif style == "scout":
        eyes = [(3.05, 160.4, 1.72), (-3.05, 160.4, 1.72)]
        port = lambda P: np.min([np.hypot(np.abs(P[:, 0]) - 3.05, P[:, 1] - 160.4) - 2.42, 99 + 0 * P[:, 0]], 0) + 40 * (z_(P) < 3)
        mask = lambda P: _round([5.75 + .12 * (P[:, 1] - 160) - x_(P), P[:, 1] - 156.2 - .28 * x_(P), 163.3 + .10 * x_(P) - P[:, 1], z_(P) - 4], .9)
        out = lambda P: -mask(P) - 2 * GAP
        ear = lambda P: np.hypot(P[:, 1] - 159.2, P[:, 2] - .2) - 2.35 + 20 * (x_(P) < 4)
        sh(lambda P: _round([y_(P) - 161.4 + .12 * z_(P), out(P), ear(P)], .5))
        sh(lambda P: _round([161.4 - .12 * z_(P) - 2 * GAP - y_(P), y_(P) - 153.4 - .28 * np.maximum(4 - z_(P), 0), out(P), z_(P) - 1.0, ear(P)], .5))
        fins = lambda P: np.maximum(np.min([np.maximum(np.abs(P[:, 0] - 1.15 * i) - .20, np.abs(y_(P) - 157.2) - 2.3) for i in range(-3, 4)], 0), z_(P))
        sh(lambda P: np.minimum(_round([161.4 - .12 * z_(P) - 2 * GAP - y_(P), y_(P) - 151.6, 1.0 - 2 * GAP - z_(P), ear(P)], .5), fins(P) if k.tier < 3 else 9), "mech_second")
        g = _sub(f, .42)
        k.shell(g, lambda P: np.minimum(mask(P) + .10, port(P) + .25), "mech_dark", B, c=C, r=R, thick=.18)
        for x, y, r in eyes:
            lens(k, (x, y, 9.75), (.10 * np.sign(x), 0, 1), r, B, deep=1.35)
        lens(k, (0, 162.35, 10.35), (0, .15, 1), .42, B, glow="mech_status")
        k.turned((0, 158.2, 10.35), (0, -.05, 1), [(.30, -.2), (.30, .22), (.24, .28), (.18, .28), (.16, .1), (0, .1)], "mech_steel", B, tiers=2)
        for p in ((5.0, 156.2, 6.8), (-5.0, 156.2, 6.8), (4.6, 166.0, 4.6), (-4.6, 166.0, 4.6)):
            k.stud(f, p, .17, B)
        k.decal(f, (6.6, 163.4, 0.2), (0, 1, 0), 2.6, 2.6, MARKS["no"], B)
        # an aerial at the left ear
        k.turned((6.9, 160.4, -1.2), (.06, 1, -.30), [(.34, -1.0), (.34, 1.8), (.28, 2.0), (.13, 2.1), (.11, 8.6), (.16, 8.7), (.16, 9.1), (0, 9.2)], "mech_dark", B, seg={1: 14, 2: 8, 3: 5, 4: 3}[k.tier])
        jawline = 153.4
    else:
        ear = lambda P: np.hypot(P[:, 1] - 158.4, P[:, 2] - .2) - 3.38 + 20 * (x_(P) < 4)
        big, small = (3.05, 160.6, 2.25), (-3.25, 160.5, 1.5)
        port = lambda P: np.minimum(np.hypot(P[:, 0] - big[0], P[:, 1] - big[1]) - 1.40 * big[2], np.hypot(P[:, 0] - small[0], P[:, 1] - small[1]) - 1.42 * small[2]) + 40 * (z_(P) < 3)
        brow = lambda P: y_(P) - 164.1 - .02 * x_(P) ** 2
        sh(lambda P: np.minimum(_round([brow(P), z_(P) - 1.5], .4), ear(P)), thick=.55, bevel=.2)
        sh(lambda P: _round([y_(P) - 157.0, 1.5 - 2 * GAP - z_(P), ear(P)], .4))
        sh(lambda P: np.minimum(_round([-brow(P) - 2 * GAP, y_(P) - 154.0 - .34 * np.maximum(3.0 - z_(P), 0), z_(P) - 1.5, ear(P)], .4), port(P)))
        sl = lambda P: np.maximum(np.min([np.maximum(np.abs(P[:, 0] - 1.1 * i) - .22, np.abs(y_(P) - 154.3) - 1.6) for i in range(-3, 4)], 0), z_(P))
        sh(lambda P: np.minimum(_round([157.0 - 2 * GAP - y_(P), y_(P) - 151.6, 1.5 - 2 * GAP - z_(P), ear(P)], .4), sl(P) if k.tier < 3 else 9), "mech_second")
        lens(k, (big[0], big[1], 9.9), (.08, 0, 1), big[2], B, deep=1.0, main="mech_steel")
        lens(k, (small[0], small[1], 9.8), (-.08, 0, 1), small[2], B, deep=1.2)
        for i in range(9):  # rivets along the brow
            x = -6.0 + 1.5 * i
            k.stud(lambda P: f(P) - .30, (x, 165.0 + .02 * x * x, 8.6), .20, B)
        for p in ((6.0, 156.0, 6.0), (-6.0, 156.0, 6.0), (0, 157.2, 10)):
            k.stud(f, p, .24, B)
        k.decal(f, (7.3, 163.8, -2.4), (0, 1, 0), 3.2, 3.2, MARKS["no"], B)
        jawline = 154.0
    jaw(k, style, f, jawline, C, R)
    neck(k, style)


def jaw(k, style, f, top, C, R):
    """A bow that hangs on the ear drums, bound to the jaw: turns about the hinge when the mouth opens"""
    k.tag = "jaw"
    x_ = lambda P: np.abs(P[:, 0])
    g = {"worker": lambda P: both(both(f(P) - .02, 149.1 - P[:, 1] + .10 * (6 - P[:, 2]), 1.4), P[:, 2] - 10.9 + .30 * np.maximum(153 - P[:, 1], 0) * .4, 1.2),
         "scout": lambda P: both(f(P) + .02, 149.9 - P[:, 1] + .16 * (6 - P[:, 2]), 1.0),
         "veteran": lambda P: both(f(P) - .10, 149.0 - P[:, 1], .8)}[style]
    cut = lambda P: _round([top - .20 - P[:, 1] + .34 * np.maximum(3.0 - P[:, 2], 0) * (style != "scout") + .28 * np.maximum(4 - P[:, 2], 0) * (style == "scout"), P[:, 2] + .2, P[:, 1] - 149.45], .45)
    mat = {"worker": "mech_second", "scout": "mech_main", "veteran": "mech_main"}[style]
    if style == "veteran":  # a grille where a mouth would be
        slot = lambda P: np.maximum(np.min([np.maximum(np.abs(P[:, 0] - 1.15 * i) - .24, np.abs(P[:, 1] - 151.8) - .95) for i in range(-3, 4)], 0), 5 - P[:, 2])
        k.shell(g, lambda P: np.minimum(cut(P), slot(P) if k.tier < 4 else 9), mat, "head", c=(0, 153, 3), r=(9, 7, 9.5))
    else:
        k.shell(g, cut, mat, "head", c=(0, 153, 3), r=(9, 7, 9.5))
    k.shell(_sub(g, .8), lambda P: _round([153.0 - P[:, 1], P[:, 1] - 149.6, P[:, 2] + 1], .2), "mech_rubber", "head", c=(0, 153, 3), r=(8, 6, 8.5), thick=.05, bevel=.05, edge="mech_rubber", size=2.2)
    for s in (1, -1):  # arms to the hinge, and a small piston
        a, b = np.array([5.6 * s, 157.6, 1.2]), np.array([5.2 * s, 152.0, 4.2])
        k.pod(a, b, (1, 0, 0), (.35, .8), (.35, .6), "mech_steel", "head", tiers=3)
        k.stud(g, (4.6 * s, 151.6, 6.5), .19, "head")
    k.tag = ""


def neck(k, style):
    """In the space of the head: the upper ends"""
    k.turned((0, 149.6, 1.0), (0, 1, .10), [(4.9, 0), (5.1, .25), (5.1, 1.3), (4.9, 1.5), (4.4, 1.5), (4.4, 3.5)], "mech_dark", "head")


# ---------------------------------------------------------------- body
def body(k, style, J, rng):
    """J: name -> joint in centimetres"""
    s = float(J["head"][1] - J["hips"][1]) / 65.3
    G = GAP * 1.2
    N, H = J["neck"], J["hips"]
    wide = float(J["left_arm"][0]) / 18.0
    old = style == "veteran"
    k.tag = "torso"
    # ---- chest
    lo, hi = J["spine_2"][1] - 1.5 * s, N[1] - 1.2 * s
    L = hi - lo
    a = np.array([0, lo, .4])
    A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]])
    q = {"worker": 1.0, "scout": .92, "veteran": 1.03}[style] * wide
    chest0 = limb(a, A, [(0, 11.0 * q, 8.6 * s), (.30 * L, 13.0 * q, 10.0 * s), (.62 * L, 16.6 * q, 11.4 * s), (.86 * L, 16.8 * q, 10.4 * s), (L, 13.5 * q, 8.2 * s)], 3.0)
    chest = lambda P: both(both(chest0(P), P[:, 2] - 11.3 * s + .20 * np.maximum(P[:, 1] - lo - .60 * L, 0), 1.8), P[:, 1] - hi + .16 * np.abs(P[:, 0]), 2.2)
    Ja = [J["left_arm"], J["right_arm"]]
    arm = lambda P: np.min([np.linalg.norm((P - j) * [1, 1, .92], axis=1) for j in Ja], 0) - 7.5 * s
    collar = lambda P: np.hypot(P[:, 0], (P[:, 2] - N[2] - .4) * .95) - 7.0 * s + 40 * (P[:, 1] < hi - 9 * s)
    net = lambda size: tube_net(a, A, .5, L - .5, 13 * s, {1: 2.2, 2: 4, 3: 6, 4: 9}[k.tier])

    def capped(m):  # the net of a hull, closed above and below
        V, T = m
        n = int(np.sum(np.abs((V - a) @ A[0] - ((V - a) @ A[0]).min()) < 1e-6))
        c0, c1 = len(V), len(V) + 1
        i = np.arange(n)
        t0, t1 = np.stack([np.full(n, c0), i, (i + 1) % n], 1), np.stack([np.full(n, c1), len(V) - n + (i + 1) % n, len(V) - n + i], 1)
        V2 = np.concatenate([V, [V[:n].mean(0) - A[0] * .4, V[-n:].mean(0) + A[0] * .4]])
        for t, u in ((t0, -1), (t1, 1)):
            z = np.cross(V2[t[0, 1]] - V2[t[0, 0]], V2[t[0, 2]] - V2[t[0, 0]]) @ A[0] * u
            T = np.concatenate([T, t if z > 0 else t[:, ::-1]])
        return V2, T

    C = lambda field, mat="mech_main", f=chest, **o: k.shell(f, field, mat, "spine_3", net=capped(net(1)), **({"thick": .34, "bevel": .18, "lip": .7, "size": 2.4} | o))
    y0 = lo + .42 * L
    x, y, z = (lambda P: np.abs(P[:, 0])), (lambda P: P[:, 1]), (lambda P: P[:, 2])
    side = lambda P: z(P) - .5 * s
    if style == "scout":
        plate = lambda P: _round([side(P), y(P) - y0 + .30 * x(P) - 3.0, arm(P), collar(P)], .9)
        C(lambda P: np.minimum(plate(P), x(P) - G))
    else:
        plate = lambda P: _round([side(P), y(P) - y0 + .12 * x(P), arm(P), collar(P)], .9)
        C(lambda P: np.minimum(plate(P), 40 - x(P)))
    C(lambda P: np.minimum(_round([side(P), -(y(P) - y0 + (.30 if style == "scout" else .12) * x(P) - (3.0 if style == "scout" else 0)) - 2 * G, y(P) - lo - 1.4], .7), x(P) - (3.2 * s)), "mech_second")
    C(lambda P: np.minimum(_round([side(P), -(y(P) - y0 + (.30 if style == "scout" else .12) * x(P) - (3.0 if style == "scout" else 0)) - 2 * G, y(P) - lo - 1.4], .7), 3.2 * s - 2 * G - x(P)), "mech_dark")
    vent = lambda P: np.min([np.maximum(np.abs(y(P) - lo - (.50 + .055 * i) * L) - .32, np.abs(x(P) - 7.6 * s) - 3.0 * s) for i in range(5)], 0)
    C(lambda P: np.minimum(np.minimum(_round([-z(P) - .5 * s - 2 * G, y(P) - lo - 2.0, arm(P), collar(P)], .9), x(P) - 2.3 * s), vent(P) if k.tier < 3 else 9))
    C(lambda P: _round([-z(P) - 2, y(P) - lo - 2.0, 2.3 * s - 2 * G - x(P), collar(P)], .4), "mech_stripe" if style == "worker" else "mech_dark", thick=.5)
    k.shell(lambda P: chest(P) + 1.3, lambda P: 0 * P[:, 0] + 5, "mech_rubber", "spine_3", net=capped(net(1)), thick=.02, bevel=.02, size=5, edge="mech_rubber")
    # marks, a service port with the one light of the machine, screws
    f = chest
    front = hi - .33 * L
    k.decal(f, (-8.6 * q, front, 11), (0, 1, 0), 6.4 * s, 6.4 * s, MARKS["no"], "spine_3", thick=.34)
    k.decal(f, (8.8 * q, front - 5.2 * s, 11), (0, 1, 0), 5.4 * s, 2.7 * s, MARKS["small"], "spine_3", thick=.34)
    k.decal(f, (-7.4 * q, hi - .30 * L, -11), (0, 1, 0), 5.0 * s, 5.0 * s, MARKS["warn"], "spine_3", thick=.34)
    P0 = np.array([[8.8 * q, front + 1.2, 11.0]])
    from .kit import onto, slope

    P0 = onto(f, P0, 9)
    n = geom.normalize(slope(f, P0))[0]
    r = 1.9 * s
    k.turned(P0[0] + n * .34, n, [(r, -.3), (r, .16), (r * .94, .26), (r * .74, .26), (r * .70, .12), (r * .70, -.15), (r * .30, -.15), (r * .28, .10), (r * .2, .16)], "mech_dark", "spine_3", tiers=3)
    k.turned(P0[0] + n * .34, n, [(r * .2, .14), (r * .17, .20), (0, .23)], "mech_status", "spine_3", tiers=3)
    for sx in (1, -1):
        for p in ((4.0, y0 + 2.2, 11), (12.6 * q, y0 + 1.4, 8), (5.4, lo + 3.2, 10), (6.2, hi - 3.0, 8), (5.0, lo + 4, -10), (12.0, y0 + 3, -8)):
            k.stud(f, (p[0] * sx, p[1], p[2]), .30 * s, "spine_3", thick=.34)
    # ---- neck: collar, bellows, two pistons, cables
    k.tag = "neck"
    base = np.array([0, hi + .5 * s, N[2] + .6])
    k.turned(base, (0, 1, .06), [(7.4 * s, -3.4), (7.4 * s, -1.2), (6.9 * s, -.6), (6.9 * s, .9), (6.65 * s, 1.15), (5.6 * s, 1.15), (5.3 * s, .9), (5.3 * s, -.5)], "mech_dark", "spine_3")
    top = k.head(np.array([[0, 151.6, 1.4]]))[0]
    mid = .5 * (base + top) + [0, 0, -.5]
    k.hose([base - [0, .5, 0], mid, top], [5.0 * s, 4.7 * s, 4.7 * s], "mech_rubber", [("spine_3", [1, 0, 0]), ("neck", [0, 1, .15]), ("head", [0, 0, .85])], rib=.55, pitch=1.15 * s)
    for sx in (1, -1):
        p, q2 = base + np.array([5.6 * sx * s, .7, 2.6 * s]), k.head(np.array([[4.6 * sx, 151.2, 5.4]]))[0]
        d = q2 - p
        m = np.linalg.norm(d)
        k.turned(p, d, [(.95 * s, -.3), (.95 * s, .5), (.72 * s, .7), (.72 * s, m * .56), (.80 * s, m * .57), (.80 * s, m * .66), (.62 * s, m * .68), (.40 * s, m * .68)], "mech_dark", "neck", seg={1: 24, 2: 10, 3: 6, 4: 4}[k.tier])
        k.turned(p, d, [(.38 * s, m * .5), (.38 * s, m * 1.02), (0, m * 1.02)], "mech_steel", "head", seg={1: 18, 2: 8, 3: 5, 4: 3}[k.tier], tiers=3)
        for i, (r, back) in enumerate(((.42, 0), (.34, .9), (.34, 1.7))):
            t0 = base + np.array([(4.4 - .9 * i) * sx * s, .4, -(2.8 + .7 * i) * s])
            t1 = k.head(np.array([[(3.9 - .9 * i) * sx, 152.2, -2.4 - .5 * i]]))[0]
            m_ = .5 * (t0 + t1) + np.array([1.5 * sx, 0, -1.3]) * s
            k.hose([t0, m_, t1], r * s, "mech_rubber" if i else "mech_stripe", [("spine_3", [1, 0, 0]), ("neck", [0, 1, 0]), ("head", [0, 0, 1])], tiers=3 if i == 0 else 2, seg={1: 14, 2: 7, 3: 5, 4: 3}[k.tier])
    # ---- waist
    k.tag = "torso"
    p0, p1 = np.array([0, H[1] + 4.0 * s, .9]), np.array([0, lo + 2.6 * s, .8])
    m_ = .5 * (p0 + p1)
    k.hose([p0, m_ - [0, 2.6 * s, 0], m_ + [0, 2.6 * s, 0], p1], [7.4 * s, 7.1 * s, 7.2 * s, 7.8 * s], "mech_rubber", [("hips", [1, .4, 0, 0]), ("spine_1", [0, .6, .5, 0]), ("spine_2", [0, 0, .5, 1])], rib=.8, pitch=2.0 * s, side=(1, 0, 0), wide=1.36, seg={1: 72, 2: 32, 3: 14, 4: 8}[k.tier])
    for sx in (1, -1):
        p, q2 = np.array([7.6 * sx * s, H[1] + 4.2 * s, 5.0 * s]), np.array([7.0 * sx * s, lo + 2.4 * s, 6.4 * s])
        d = q2 - p
        m = np.linalg.norm(d)
        k.turned(p, d, [(1.0 * s, -.4), (1.0 * s, m * .5), (1.12 * s, m * .52), (1.12 * s, m * .60), (.9 * s, m * .62), (.5, m * .62)], "mech_dark", "hips", seg={1: 24, 2: 10, 3: 6, 4: 4}[k.tier])
        k.turned(p, d, [(.5 * s, m * .5), (.5 * s, m * 1.05), (0, m * 1.05)], "mech_steel", "spine_2", seg={1: 18, 2: 8, 3: 5, 4: 3}[k.tier], tiers=3)
        for i in range(2):
            k.hose([[(2.2 + 1.5 * i) * sx * s, H[1] + 4 * s, 8.2 * s], [(2.9 + 1.7 * i) * sx * s, m_[1], 9.6 * s], [(1.8 + 1.4 * i) * sx * s, lo + 2.6 * s, 8.4 * s]], .5 * s, "mech_rubber" if i else "mech_dark", [("hips", [1, .3, 0]), ("spine_1", [0, .7, 0]), ("spine_2", [0, 0, 1])], tiers=2, seg={1: 14, 2: 7}.get(k.tier))
    # ---- hips
    k.tag = "hips"
    hip = box
    c = H + np.array([0, .6 * s, -.2 * s])
    hw = float(J["left_leg"][0])
    pel = lambda P: both(both(box(P, c, (hw + 4.2 * s, 6.4 * s, 8.6 * s), 3.6 * s), .72 * np.abs(P[:, 0]) - .70 * (P[:, 1] - H[1]) - (3.2 * s + .30 * hw), 1.6), .70 * np.abs(P[:, 0]) + .72 * (P[:, 1] - H[1]) - (4.0 * s + .72 * hw), 1.4)
    joint = lambda P: np.min([np.linalg.norm((P - J[n]) * [1, 1, 1], axis=1) for n in ("left_leg", "right_leg")], 0) - 5.2 * s
    PE = lambda field, mat="mech_main", f=pel, **o: k.shell(f, field, mat, "hips", c=c, r=(hw + 6 * s, 9 * s, 10 * s), **({"thick": .34, "bevel": .18, "lip": .7, "size": 2.4} | o))
    PE(lambda P: _round([P[:, 2] - .4, H[1] + 6.0 * s - P[:, 1], 99 + 0 * P[:, 1]], .8))
    PE(lambda P: _round([-P[:, 2] + .4 - 2 * G, H[1] + 6.0 * s - P[:, 1]], .8), "mech_second")
    k.shell(lambda P: pel(P) + .9, lambda P: 0 * P[:, 0] + 5, "mech_rubber", "hips", c=c, r=(hw + 5 * s, 8 * s, 9 * s), thick=.02, bevel=.02, size=5, edge="mech_rubber")
    k.hose([H + [0, 4.2 * s, .2], H + [0, 5.6 * s, .1], H + [0, 6.6 * s, 0]], [8.2 * s, 8.4 * s, 7.6 * s], "mech_dark", [("hips", [1, 1, 1])], side=(1, 0, 0), wide=1.3, seg={1: 72, 2: 32, 3: 14, 4: 8}[k.tier])
    k.decal(pel, (0, H[1] + 2.0 * s, 9), (0, 1, 0), 4.4 * s, 2.2 * s, MARKS["bars"], "hips", thick=.34)
    for sx in (1, -1):
        k.stud(pel, (5.5 * sx * s, H[1] + 3.5 * s, 9), .3 * s, "hips", thick=.34)
    for sd in ("left", "right"):
        limb_arm(k, style, J, sd, s)
        limb_leg(k, style, J, sd, s)


def _cap_net(k, a, A, lo, hi, r):
    return tube_net(a, A, lo, hi, r, {1: 1.6, 2: 3.0, 3: 5.0, 4: 7.0}[k.tier])


def limb_arm(k, style, J, sd, s, q=None):
    sx = 1 if sd == "left" else -1
    g = GAP * 1.2
    a, e, w = J[sd + "_arm"], J[sd + "_elbow"], J[sd + "_hand"]
    U, Lu = frame(a, e, (0, 0, 1))  # side = forward, front = outwards or inwards
    if U[2] @ np.array([sx, 1, 0]) < 0:
        U[1:] = -U[1:]  # 'front' looks away from the body
    seg = {1: 24, 2: 10, 3: 6, 4: 4}[k.tier]
    q = q or {"worker": 1.0, "scout": .88, "veteran": 1.06}[style] * s
    if True:
        k.tag = sd + "_shoulder"
        k.turned(a - np.array([5.2 * sx * s, 1.2, 0]), (sx, .16, 0), [(4.2 * s, 0), (4.6 * s, .4), (4.6 * s, 2.4 * s), (4.3 * s, 2.8 * s), (3.4 * s, 2.8 * s), (3.4 * s, 5 * s)], "mech_dark", sd + "_shoulder")
        t = np.linspace(-1.35, 1.57, {1: 26, 2: 12, 3: 6, 4: 4}[k.tier])
        k.turned(a, (sx * .8, .6, 0), [(5.0 * s * np.cos(x), 5.0 * s * np.sin(x)) for x in t], "mech_steel" if style == "veteran" else "mech_dark", sd + "_arm")
        d = geom.normalize(np.array([sx, .52, 0]))
        c = a + np.array([.4 * sx, .1, .2]) * s
        cap = lambda P: both(ball(P, c, np.array([7.6, 7.5, 8.0]) * q), np.abs(P[:, 2] - c[2]) - 6.9 * q, 1.6)
        k.shell(cap, lambda P: _round([(P - c) @ d + .6 * s, 6.8 * q - np.abs(P[:, 2] - c[2]) + 9, P[:, 1] - a[1] + 5.6 * s], .9), "mech_main", sd + "_arm", c=c, r=(9 * q,) * 3, thick=.38, bevel=.2, lip=.8, size=1.4)
        k.decal(cap, c + d * 8, (0, 1, 0), 3.6 * s, 3.6 * s, MARKS["arrow"] if sx < 0 else MARKS["dots"], sd + "_arm", thick=.38)
        k.stud(cap, c + d * 4 + [0, 0, 6 * s], .28 * s, sd + "_arm", thick=.38)
        k.stud(cap, c + d * 4 - [0, 0, 6 * s], .28 * s, sd + "_arm", thick=.38)
        # upper arm
        k.tag = sd + "_upper"
        t0 = 6.4 * s if style != "cyborg" else 7.6 * s
        f = limb(a, U, [(3 * s, 4.7 * q, 4.8 * q), (Lu * .45, 4.75 * q, 4.7 * q), (Lu * .80, 4.0 * q, 4.1 * q)], 2.7)
        al = lambda P: (P - a) @ U[0]
        fr = lambda P: (P - a) @ U[2]
        net = _cap_net(k, a, U, 4 * s, Lu * .78, 5 * q)
        k.shell(f, lambda P: _round([al(P) - t0, Lu * .735 - al(P), fr(P) + 1.2 * s], .6), "mech_main", sd + "_arm", net=net, thick=.3, bevel=.16, lip=.5, size=1.3)
        k.shell(f, lambda P: _round([al(P) - t0, Lu * .70 - al(P), -fr(P) - 1.2 * s - 2 * g], .6), "mech_second", sd + "_arm", net=net, thick=.3, bevel=.16, lip=.5, size=1.3)
        k.stud(f, a + U[0] * Lu * .65 + U[2] * 5, .26 * s, sd + "_arm", thick=.3)
        k.hose([a + U[0] * 4 * s, a + U[0] * Lu * .55, a + U[0] * Lu * .74], [3.6 * q, 3.5 * q, 3.2 * q], "mech_rubber", [(sd + "_arm", [1, 1, 1])], tiers=4)
    # elbow: a drum on the hinge, folds in front and behind
    k.tag = sd + "_elbow"
    F, Lf = frame(e, w, (0, 0, 1))
    if F[2] @ np.array([sx, 1, 0]) < 0:
        F[1:] = -F[1:]
    hinge = geom.normalize(np.cross(.5 * (U[0] + F[0]), (0, 0, 1)))
    if True:
        r = 3.15 * q
        k.turned(e - hinge * 4.3 * q, hinge, [(0, -.1), (r * .5, -.1), (r * .52, .15), (r * .62, .15), (r * .66, 0), (r * .92, 0), (r, .25), (r, 1.7 * q), (r * .86, 1.9 * q), (r * .86, 6.7 * q), (r, 6.9 * q), (r, 8.35 * q), (r * .92, 8.6 * q), (r * .66, 8.6 * q), (r * .62, 8.45 * q), (r * .52, 8.45 * q), (r * .5, 8.7 * q), (0, 8.7 * q)], "mech_dark", sd + "_elbow")
        k.hose([a + U[0] * Lu * .72, e - U[0] * 2.4 * s, e + F[0] * 2.4 * s, e + F[0] * 5.2 * s], [3.1 * q, 2.9 * q, 2.9 * q, 3.3 * q], "mech_rubber", [(sd + "_arm", [1, .75, .25, 0]), (sd + "_elbow", [0, .25, .75, 1])], rib=.42, pitch=1.1 * s)
    # forearm
    k.tag = sd + "_fore"
    f = limb(e, F, [(3 * s, 4.2 * q, 4.5 * q), (Lf * .32, 4.6 * q, 4.9 * q), (Lf * .60, 3.9 * q, 4.2 * q), (Lf * .92, 3.0 * q, 3.2 * q)], 2.8)
    al = lambda P: (P - e) @ F[0]
    fr = lambda P: (P - e) @ F[2]
    sdw = lambda P: (P - e) @ F[1]
    net = _cap_net(k, e, F, 3.4 * s, Lf * .90, 4.4 * q)
    win = lambda P: -_round([al(P) - Lf * .40, Lf * .72 - al(P), 1.25 * s - np.abs(sdw(P)), fr(P)], .35)  # an open service window on the back
    o = dict(net=net, thick=.32, bevel=.17, lip=.55, size=1.3)
    k.shell(f, lambda P: np.minimum(_round([al(P) - 4.6 * s, Lf * .86 - al(P), fr(P) + 1.0 * s], .7), win(P) if sx > 0 else 9), "mech_main", sd + "_elbow", **o)
    k.shell(f, lambda P: _round([al(P) - 5.2 * s, Lf * .84 - al(P), -fr(P) - 1.0 * s - 2 * g], .7), "mech_second", sd + "_elbow", **o)
    k.hose([e + F[0] * 4 * s, e + F[0] * Lf * .55, e + F[0] * Lf * .87], [3.2 * q, 3.2 * q, 2.4 * q], "mech_rubber", [(sd + "_elbow", [1, 1, 1])])
    if sx > 0 and k.tier <= 2:  # what the window shows: two rods, a cable, a valve
        for i, (v, m) in enumerate(((-.62, "mech_steel"), (.62, "mech_steel"), (0, "mech_stripe"))):
            p = e + F[1] * v * s + F[2] * (3.55 if i < 2 else 3.35) * q
            k.hose([p + F[0] * Lf * .36, p + F[0] * Lf * .56, p + F[0] * Lf * .76 - F[2] * .3], .27 * s, m, [(sd + "_elbow", [1, 1, 1])], seg={1: 12, 2: 6}[k.tier])
        k.block(e + F[0] * Lf * .50 + F[2] * 3.7 * q, F, (.55 * s, 1.0 * s, .35 * s), .1, "mech_dark", sd + "_elbow")
    k.decal(f, e + F[0] * Lf * .56 + F[2] * 5 + F[1] * (0 if sx < 0 else 2.6 * s), F[1] if sx < 0 else F[1], 5.6 * s, 2.8 * s, MARKS["text"], sd + "_elbow", thick=.32)
    k.stud(f, e + F[0] * Lf * .26 + F[2] * 5, .26 * s, sd + "_elbow", thick=.32)
    k.stud(f, e + F[0] * Lf * .79 + F[2] * 5, .22 * s, sd + "_elbow", thick=.32)
    # wrist
    k.tag = sd + "_hand"
    k.turned(e + F[0] * Lf * .855, F[0], [(2.75 * q, 0), (2.85 * q, .15), (2.85 * q, 1.0), (2.65 * q, 1.2), (2.2 * q, 1.2)], "mech_steel", sd + "_elbow")
    hand(k, J, sd, s, F, q / s, e, Lf)


def hand(k, J, sd, s, F, q=1.0, e=None, Lf=26.0):
    sx = 1 if sd == "left" else -1
    n = sd + "_hand"
    w = J[n]
    kn = [J[f"{n}_{f}_1"] for f in ("index", "middle", "ring", "pinky")]
    mid = np.mean(kn, 0)
    d = geom.normalize(mid - w)
    ac = kn[0] - kn[3]
    ac = geom.normalize(ac - d * (ac @ d))
    up = np.cross(d, ac)
    if up @ np.array([sx, 1, 0]) < 0:
        up = -up
    L = np.linalg.norm(mid - w)
    if e is not None:
        k.hose([e + F[0] * Lf * .89, w - d * .2 * s, w + d * 1.6 * s], [2.2 * s, 2.0 * s, 2.0 * s], "mech_rubber", [(sd + "_elbow", [1, .5, 0]), (n, [0, .5, 1])], rib=.35, pitch=.75 * s, side=ac, wide=1.12)
    wd = np.linalg.norm(kn[0] - kn[3]) / 2 + 1.0 * s
    c = w + d * (L * .56)
    A = np.stack([d, ac, up])
    palm = lambda P: both(box(P, c, (L * .43, wd, 1.35 * s), .8 * s, A), np.abs((P - c) @ ac) - wd * (.90 + .10 * ((P - c) @ d) / (L * .45)), .6)
    k.block(c - up * .35 * s, A, (L * .42, wd * .92, 1.0 * s), .5 * s, "mech_rubber", n)
    k.shell(palm, lambda P: _round([(P - c) @ up - .15 * s, L * .40 - (P - c) @ d, (P - c) @ d + L * .40], .5), "mech_second", n, c=c, r=(5 * s,) * 3, thick=.18, bevel=.10, lip=.3, size=.9, edge="mech_second_edge")
    if k.tier <= 2:
        for i, z in enumerate(kn):  # tendons
            p = c + up * 1.42 * s + ac * ((z - c) @ ac) * .72
            k.pod(p - d * L * .22, z + up * .95 * s - d * .8 * s, ac, (.16 * s, .12 * s), (.16 * s, .12 * s), "mech_steel", n, power=2, end=.1)
    for i, fg in enumerate(("index", "middle", "ring", "pinky", "thumb")):
        P = [J[f"{n}_{fg}_{j}"] for j in range(1, 5)]
        r = {"thumb": 1.08, "pinky": .88, "ring": .97}.get(fg, 1.0) * s * (.6 + .4 * q)
        sidef = ac if fg != "thumb" else np.cross(geom.normalize(P[2] - P[0]), geom.normalize(np.cross(geom.normalize(P[2] - P[0]), up + ac)))
        for j in range(3):
            a, b = P[j], P[j + 1]
            dd = geom.normalize(b - a)
            L2 = np.linalg.norm(b - a)
            B = f"{n}_{fg}_{j + 1}"
            h = geom.normalize(sidef - dd * (sidef @ dd))
            r0 = r * (1 - .09 * j)
            k.turned(a - h * r0 * .92, h, [(0, 0), (r0 * .58, 0), (r0 * .70, .08), (r0 * .70, r0 * 1.76), (r0 * .58, r0 * 1.84), (0, r0 * 1.84)], "mech_steel", B, seg={1: 18, 2: 8}.get(k.tier), tiers=2)
            tip = j == 2
            o = r0 * (.62 if k.tier <= 2 else .1)
            z = geom.normalize(np.cross(h, dd))
            z = z * np.sign(z @ up + 1e-6) if fg != "thumb" else z
            k.pod(a + dd * o, b - dd * (o * .95 if not tip else -.25 * s), h, (r0 * .90, r0 * .86), (r0 * .82, r0 * .78), "mech_dark" if not tip else "mech_rubber", B, power=3.2, end=.25 * s)
            if j < 2 and k.tier <= 2:
                k.pod(a + dd * (o + .12) + z * r0 * .42, b - dd * (o + .12) + z * r0 * .38, h, (r0 * .80, r0 * .58), (r0 * .72, r0 * .54), "mech_second", B, power=4, end=.16 * s)
        if fg == "thumb":
            k.pod(w + d * .9 * s + ac * wd * .40, P[0] + geom.normalize(P[0] - w) * .2, up, (1.0 * s, 1.1 * s), (.9 * s, .9 * s), "mech_dark", n, end=.4 * s)


def limb_leg(k, style, J, sd, s, first=0.0, q=None):
    sx = 1 if sd == "left" else -1
    g = GAP * 1.2
    a, e, w, t = J[sd + "_leg"], J[sd + "_knee"], J[sd + "_foot"], J[sd + "_toe_base"]
    q = q or {"worker": 1.0, "scout": .90, "veteran": 1.05}[style] * s
    U, Lu = frame(a, e, (sx, 0, 0))
    if U[2][2] < 0:
        U[2] = -U[2]
    al, si, fr = (lambda P: (P - a) @ U[0]), (lambda P: (P - a) @ U[1]), (lambda P: (P - a) @ U[2])
    o = dict(thick=.36, bevel=.19, lip=.7, size=2.2)
    if first < .1:
        k.tag = sd + "_hip"
        ang = np.linspace(-1.57, 1.57, {1: 30, 2: 14, 3: 7, 4: 4}[k.tier])
        k.turned(a, (sx, 0, 0), [(5.0 * s * np.cos(x), 5.0 * s * np.sin(x)) for x in ang], "mech_dark", sd + "_leg")
        k.turned(a + np.array([4.2 * sx * s, 0, 0]), (sx, .10, 0), [(3.9 * s, -.5), (3.9 * s, 1.0 * s), (3.7 * s, 1.25 * s), (2.6 * s, 1.25 * s), (2.5 * s, 1.0 * s), (1.6 * s, 1.0 * s), (1.5 * s, 1.35 * s), (0, 1.35 * s)], "mech_second", sd + "_leg")
    # thigh
    k.tag = sd + "_thigh"
    f = limb(a, U, [(0, 6.6 * q, 7.2 * q), (Lu * .30, 7.0 * q, 7.6 * q), (Lu * .62, 6.0 * q, 6.6 * q), (Lu * .90, 5.2 * q, 5.6 * q)], 2.8, shift=[(0, .5), (Lu * .5, .6), (Lu * .9, 0)])
    net = _cap_net(k, a, U, 1.5 * s, Lu * .88, 7 * q)
    top = (lambda P: al(P) - 5.0 * s - .34 * (6 * s - si(P))) if first < .1 else (lambda P: al(P) - first * Lu)
    k.shell(f, lambda P: _round([top(P), Lu * .83 - al(P) + .10 * fr(P), fr(P) + 1.2 * s], .9), "mech_main", sd + "_leg", net=net, **o)
    k.shell(f, lambda P: _round([top(P), Lu * .76 - al(P) + .16 * fr(P), -fr(P) - 1.2 * s - 2 * g], .9), "mech_second", sd + "_leg", net=net, **o)
    k.hose([a + U[0] * max(3 * s, first * Lu + .3), a + U[0] * Lu * .5, a + U[0] * Lu * .82], [5.0 * q, 4.9 * q, 4.2 * q], "mech_rubber", [(sd + "_leg", [1, 1, 1])])
    for p in ((.24 + first * .8, 4.0), (.72, 3.0)):
        k.stud(f, a + U[0] * Lu * p[0] + U[1] * 7 + U[2] * p[1], .32 * s, sd + "_leg", thick=.36)
    if sx < 0:
        k.decal(f, a + U[0] * Lu * .52 + U[2] * 9 + U[1] * 2.0 * s, -U[0], 5.0 * s, 5.0 * s, MARKS["no"], sd + "_leg", thick=.36)
    # knee
    k.tag = sd + "_knee"
    S, Ls = frame(e, w, (sx, 0, 0))
    if S[2][2] < 0:
        S[2] = -S[2]
    h = geom.normalize(np.cross(U[0], (0, 0, 1)))
    r = 4.0 * q
    k.turned(e - h * 5.2 * q, h, [(0, -.1), (r * .45, -.1), (r * .48, .2), (r * .62, .2), (r * .66, 0), (r * .92, 0), (r, .3), (r, 2.0 * q), (r * .84, 2.2 * q), (r * .84, 8.2 * q), (r, 8.4 * q), (r, 10.1 * q), (r * .92, 10.4 * q), (r * .66, 10.4 * q), (r * .62, 10.2 * q), (r * .48, 10.2 * q), (r * .45, 10.5 * q), (0, 10.5 * q)], "mech_dark", sd + "_knee")
    k.hose([a + U[0] * Lu * .80, e - U[0] * 3.0 * s, e + S[0] * 3.0 * s, e + S[0] * 7 * s], [4.2 * q, 3.7 * q, 3.7 * q, 4.2 * q], "mech_rubber", [(sd + "_leg", [1, .75, .25, 0]), (sd + "_knee", [0, .25, .75, 1])], rib=.5, pitch=1.4 * s)
    c = e + np.array([0, .3, 1.6]) * s
    cap = lambda P: both(ball(P, c, np.array([4.9, 5.6, 5.4]) * q), (P - c)[:, 2] - 4.5 * q + .10 * np.abs((P - c)[:, 1]), 1.4)
    k.shell(cap, lambda P: _round([(P - c)[:, 2] - 1.6 * q, 4.6 * q - np.abs((P - c)[:, 1])], .8), "mech_stripe" if style == "worker" else "mech_second", sd + "_knee", c=c, r=(6 * q,) * 3, thick=.34, bevel=.18, lip=.6, size=1.2)
    # shin
    k.tag = sd + "_shin"
    f = limb(e, S, [(3 * s, 5.2 * q, 5.4 * q), (Ls * .28, 5.5 * q, 6.2 * q), (Ls * .62, 4.3 * q, 4.7 * q), (Ls * .92, 3.6 * q, 3.9 * q)], 2.7, shift=[(0, -.2), (Ls * .28, -1.1), (Ls * .9, .2)])
    al2, fr2 = (lambda P: (P - e) @ S[0]), (lambda P: (P - e) @ S[2])
    net = _cap_net(k, e, S, 3.4 * s, Ls * .90, 5 * q)
    k.shell(f, lambda P: _round([al2(P) - 5.4 * s - .10 * fr2(P), Ls * .87 - al2(P), fr2(P) - .2 * s], .8), "mech_main", sd + "_knee", net=net, **o)
    k.shell(f, lambda P: _round([al2(P) - 6.4 * s, Ls * .60 - al2(P) - .25 * fr2(P), -fr2(P) + .2 * s - 2 * g], .9), "mech_second", sd + "_knee", net=net, **o)
    k.hose([e + S[0] * 5 * s, e + S[0] * Ls * .5, e + S[0] * Ls * .88], [3.6 * q, 3.0 * q, 2.5 * q], "mech_rubber", [(sd + "_knee", [1, 1, 1])])
    p, z = e + S[0] * Ls * .52 - S[2] * 3.0 * q, w + np.array([0, 1.0 * s, -3.4 * s])
    m = np.linalg.norm(z - p)
    k.turned(p, z - p, [(1.15 * s, 0), (1.15 * s, m * .52), (1.28 * s, m * .54), (1.28 * s, m * .60), (.9 * s, m * .62), (.5 * s, m * .62)], "mech_dark", sd + "_knee", seg={1: 24, 2: 10, 3: 6, 4: 4}[k.tier])
    k.turned(p, z - p, [(.55 * s, m * .5), (.55 * s, m), (0, m)], "mech_steel", sd + "_foot", seg={1: 18, 2: 8, 3: 5, 4: 3}[k.tier])
    k.stud(f, e + S[0] * Ls * .24 + S[2] * 6 + S[1] * 3 * sx, .3 * s, sd + "_knee", thick=.36)
    k.stud(f, e + S[0] * Ls * .78 + S[2] * 6, .3 * s, sd + "_knee", thick=.36)
    # foot
    k.tag = sd + "_foot"
    d = geom.normalize((t - w) * [1, 0, 1])
    A = np.stack([d, np.array([0, 1.0, 0]), np.cross(d, (0, 1.0, 0))])
    k.turned(w - A[2] * 3.5 * s, A[2], [(0, 0), (2.2 * s, 0), (2.5 * s, .3), (2.5 * s, 6.7 * s), (2.2 * s, 7.0 * s), (0, 7.0 * s)], "mech_dark", sd + "_foot")
    k.hose([e + S[0] * Ls * .86, w - S[0] * 1.5 * s, w + [0, -2 * s, 0]], [2.7 * q, 2.6 * q, 2.8 * q], "mech_rubber", [(sd + "_knee", [1, .5, 0]), (sd + "_foot", [0, .5, 1])], rib=.35, pitch=.95 * s)
    fl = float(np.linalg.norm((t - w) * [1, 0, 1]))
    c = w * [1, 0, 1] + d * (fl * .5 - 2.3 * s) + np.array([0, 4.2 * s, 0])
    pr = lambda P: (P - c) @ d
    foot = lambda P: both(box(P, c, (fl * .5 + 2.6 * s, 4.0 * s, 4.3 * s), 1.6 * s, A), .42 * (pr(P) - 0 * s) + .90 * (P[:, 1] - 4.6 * s) - 1.4 * s, 1.6)
    k.shell(foot, lambda P: _round([P[:, 1] - 1.9 * s, fl * .5 + 2.0 * s - pr(P), np.hypot((P - w) @ d, (P - w) @ A[2]) - 3.4 * s + 40 * (P[:, 1] < 5.4 * s)], .5), "mech_main", sd + "_foot", c=c, r=(8 * s, 6 * s, 9 * s), thick=.26, bevel=.15, lip=.6, size=1.4)
    k.block(c * [1, 0, 1] + [0, 1.15 * s, 0], A, (fl * .5 + 2.5 * s, 1.15 * s, 4.5 * s), .45 * s, "mech_rubber", sd + "_foot")
    k.block(c * [1, 0, 1] + [0, 3.2 * s, 0], A, (fl * .5 + 1.6 * s, 1.6 * s, 3.6 * s), .5 * s, "mech_dark", sd + "_foot")
    tl = 7.4 * s
    ct = t * [1, 0, 1] + d * (tl * .5 + .35 * s)
    toe = lambda P: both(box(P, ct + [0, 2.2 * s, 0], (tl * .5, 2.1 * s, 4.4 * s), 1.3 * s, A), .30 * ((P - ct) @ d) + .95 * (P[:, 1] - 3.3 * s) - .2, 1.0)
    k.shell(toe, lambda P: _round([P[:, 1] - 1.8 * s, 99 + 0 * P[:, 1]], .4), "mech_second", sd + "_toe_base", c=ct + [0, 2.2 * s, 0], r=(6 * s, 4 * s, 6 * s), thick=.24, bevel=.14, lip=.4, size=1.3)
    k.block(ct + [0, 1.0 * s, 0], A, (tl * .5 + .15 * s, 1.0 * s, 4.5 * s), .4 * s, "mech_rubber", sd + "_toe_base")


# ---------------------------------------------------------------- together
@functools.lru_cache(maxsize=1)
def _head_ids():
    b = model.base()
    return np.unique(b.F[b.faces_of("head")])


def _hinge(k, V):
    """How the jaw moves: (n, 3) metres for the shapes it takes part in. V in metres; the axis runs through the ears"""
    s, o = k.headxf
    c = np.array([0, 158.0, 1.0]) * s + o if getattr(k, "hinge", None) is None else k.hinge
    p = V - c
    a = np.radians(15)
    y = p[:, 1] * np.cos(a) - p[:, 2] * np.sin(a)
    z = p[:, 1] * np.sin(a) + p[:, 2] * np.cos(a)
    op = np.stack([0 * y, y - p[:, 1], z - p[:, 2]], 1)
    move = lambda x, z: np.tile(np.array([x, 0, z], float), (len(V), 1))
    return {"jawOpen": op, "jawLeft": move(.004, 0), "jawRight": move(-.004, 0), "jawForward": move(0, .005)}


def _covered(ch, scene, bits, part=.8):
    """Pieces that clothes hide: their middle lies inside a garment"""
    from scipy.spatial import cKDTree

    V = [np.asarray(m.V, float) for m in scene.meshes if m.role == "garment" and len(m.F)]
    if not V:
        return set()
    X = np.concatenate(V)
    N = np.concatenate([geom.vertex_normals(np.asarray(m.V, float), m.F) for m in scene.meshes if m.role == "garment" and len(m.F)])
    tree = cKDTree(X)
    out = set()
    for i, b in enumerate(bits):
        if b["mat"] is None:
            continue
        P = b["V"][np.linspace(0, len(b["V"]) - 1, min(60, len(b["V"]))).astype(int)]
        d, j = tree.query(P)
        inside = ((X[j] - P) * N[j]).sum(1) > -.02
        if b["tag"] not in ("", "jaw", "neck") and not b["tag"].endswith("_hand") and (inside & (d < .06)).mean() > part:
            out.add(i)
    gone = {bits[i]["own"] for i in out}
    return out | {i for i, b in enumerate(bits) if b["host"] in gone}


def _mesh(ch, k, name, role, bits, order):
    b = model.base()
    V, N, F, uv, uvF, fm, W, n, u = [], [], [], [], [], [], [], 0, 0
    jaws = []
    for q in bits:
        F_ = q["F"]
        mat = np.broadcast_to(np.asarray(q["mat"]), (len(F_),))
        V.append(q["V"]), N.append(q["N"]), F.append(F_ + n)
        fm.append(np.array([order.index(x) for x in mat]))
        if q["uv"] is None:  # laid on from the side a face looks to, 20 centimetres a picture
            side = np.argmax(np.abs(q["N"][F_].sum(1)) * [1.0, .9, 1.0], 1)
            ax = np.array([[2, 1], [0, 2], [0, 1]])[side]
            X = q["V"][F_]
            r = np.arange(len(F_))[:, None]
            t = np.stack([X[r, np.arange(4)[None], ax[:, :1]], X[r, np.arange(4)[None], ax[:, 1:]]], -1) / .20 + (q["own"] * .37 % 1)
            uv.append(t.reshape(-1, 2)), uvF.append(np.arange(len(F_) * 4).reshape(-1, 4) + u)
            tri = F_[:, 2] == F_[:, 3]
            uvF[-1][tri, 3] = uvF[-1][tri, 2]
            u += len(F_) * 4
        else:
            uv.append(q["uv"]), uvF.append(F_ + u)
            u += len(q["uv"])
        m = len(q["V"])
        w = np.stack([np.asarray(x, float) for _, x in q["W"]], 1)
        w = w / w.sum(1, keepdims=True)
        w[w < .004] = 0
        w = w / w.sum(1, keepdims=True)
        ids = [b.deform_names.index(z) for z, _ in q["W"]]
        r, c = np.nonzero(w)
        W.append(sp.csr_matrix((w[r, c].astype(np.float32), (r, np.array(ids)[c])), shape=(m, len(b.deform_names))))
        if q["tag"] == "jaw":
            jaws.append(np.arange(n, n + m))
        n += m
    V = np.concatenate(V).astype(np.float32)
    morphs = {}
    if jaws:
        j = np.concatenate(jaws)
        morphs = {s: (j.astype(np.int32), d.astype(np.float32)) for s, d in _hinge(k, V[j].astype(float)).items()}
    fm = np.concatenate(fm)
    use, fm = np.unique(fm, return_inverse=True)
    out = Mesh(name, role, V, np.concatenate(F).astype(np.int32), np.concatenate(uv).astype(np.float32), np.concatenate(uvF).astype(np.int32), [order[i] for i in use], sp.vstack(W).tocsr(), morphs, N=np.concatenate(N).astype(np.float32), fmat=fm.ravel().astype(np.int32), meta={"part": "machine"})
    if role == "body":
        out.meta["machine"] = True
    return out


def _coarser(bits, tier):
    """At the low tiers nobody sees the difference between a rim and its plate: one material less"""
    if tier < 3:
        return
    for q in bits:
        q["mat"] = np.char.replace(np.asarray(q["mat"]).astype(str), "_edge", "")


def start(ch, tier):
    """An empty Kit that knows the head of this person (k.headxf, k.head)"""
    b, sh = model.base(), ch.shape
    k = Kit(tier, b.deform_names)
    i = _head_ids()
    X, Y = b.V[i].astype(float) * 100, sh.V[i].astype(float)
    mx, my = X.mean(0), Y.mean(0)
    s = float(np.sqrt(((Y - my) ** 2).sum() / ((X - mx) ** 2).sum()))
    s = float(np.clip(s, .0090, .0115))
    mx[0] = my[0] = 0
    eye = .5 * (np.asarray(sh.eye["l"][0], float) + np.asarray(sh.eye["r"][0], float))
    k.headxf = (s, eye * [0, 1, 1] - np.array([0, 160.4, 11.3]) * s)
    k.head = lambda P: (np.asarray(P, float) * k.headxf[0] + k.headxf[1]) * 100
    return k


def build(ch, tier):
    """The pieces of the whole machine: a Kit"""
    b, sh, style = model.base(), ch.shape, kind(ch)
    if style == "skeleton":
        from . import bones

        return bones.build(ch, tier)
    k = start(ch, tier)
    rng = ch.rng("machine", style)
    k.xf = k.headxf
    head(k, style, rng)
    k.xf = (.01, np.zeros(3))
    J = {n: sh.J[j].astype(float) * 100 for j, n in enumerate(b.joint_names)}
    body(k, style, J, rng)
    return k


# ---------------------------------------------------------------- machine limbs of a person
def _cuff(k, V, o, d, bone, deep=1.0, up=.55):
    """A steel band where the living part ends: follows the outline of the limb there. V: skin points (cm), o a point on the axis d"""
    q = V - o
    t = q @ d
    q = q[np.abs(t) < 1.0] - np.outer(t[np.abs(t) < 1.0], d)
    if len(q) < 8:
        return
    c = q.mean(0)
    u = geom.normalize(np.cross(d, (0, .3, 1.0)))
    w = np.cross(d, u)
    a, r = np.arctan2((q - c) @ w, (q - c) @ u), np.linalg.norm(q - c, axis=1)
    m = {1: 64, 2: 28, 3: 14, 4: 8}[k.tier]
    g = np.arange(m) * 2 * np.pi / m
    R = np.array([r[np.argsort(np.abs((a - x + np.pi) % (2 * np.pi) - np.pi))[:5]].max() for x in g])
    for _ in range(max(m // 8, 1)):
        R = .25 * np.roll(R, 1) + .5 * R + .25 * np.roll(R, -1)
    out = [(-deep, -.10), (-deep, up * .7), (-deep + .16, up), (deep - .16, up), (deep, up * .7), (deep, -1.6)] if k.tier < 3 else [(-deep, -.1), (-deep, up), (deep, up), (deep, -1.6)]
    P = np.array([[o + c + d * h + (np.cos(x) * u + np.sin(x) * w) * (y + e) for x, y in zip(g, R)] for h, e in out])
    n = len(out)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    F = np.stack([i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j], -1).reshape(-1, 4)
    X = P.reshape(-1, 3)
    k.put(X, geom.vertex_normals(X, F), F, "mech_steel", bone)


def _drop(m, bad):
    """Take away the faces whose points are all bad"""
    f = ~bad[m.F].all(1)
    if not f.all():
        m.F, m.uvF = m.F[f], m.uvF[f]
        if m.fmat is not None:
            m.fmat = m.fmat[f]


OPEN = dict(c=(156.5, 8.1), half=(2.75, 1.45), r=.85, lean=.24)  # the service opening in the cheek of an android: height and depth of its middle, half sizes, how far it leans


def opening(P):
    """Centimetres outside the edge of the opening (negative in it), for points of the average head"""
    o = OPEN
    e = np.array([1.0, -o["lean"]]) / np.hypot(1, o["lean"])
    a, b = P[:, 1] - o["c"][0], P[:, 2] - o["c"][1]
    u, w = a * e[0] + b * e[1], -a * e[1] + b * e[0]
    q = np.abs(np.stack([u, w], 1)) - (np.array(o["half"]) - o["r"])
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - o["r"] + 30 * np.maximum(4.0 - P[:, 0], 0)


def works(ch, scene, tier):
    """What can be seen through the opening: a lined box, the actuator of the jaw, a bundle of cables, a small board, one light"""
    b, V = model.base(), ch.shape.V.astype(float) * 100
    head_ = np.zeros(b.nv, bool)
    head_[_head_ids()] = True
    d = np.where(head_, opening(b.V.astype(float) * 100), 99)
    gone = d < .32
    lining = np.zeros(b.nv, bool)
    lining[np.unique(b.F[b.faces_of("mouth")])] = True
    X = b.V.astype(float) * 100
    gone |= lining & (X[:, 0] > 3.0) & (opening(X * [0, 1, 1] + [7, 0, 0]) < .9)  # the cheek pocket would stand in the box
    scene.hidden = gone if scene.hidden is None else scene.hidden | gone
    low = -model.vertex_normals(ch.shape.V, b).astype(float) * (.011 * np.clip((.14 - d) / .10, 0, 1))[:, None]  # what is left at the edge bends inwards, below the frame
    scene.sink = low.astype(np.float32) if scene.sink is None else scene.sink + low.astype(np.float32)
    k = Kit(tier, b.deform_names)
    k.xf = (.01, np.zeros(3))
    near = d < .2
    c = V[near].mean(0)
    n = geom.normalize(model.vertex_normals(ch.shape.V, b)[near].astype(float).mean(0))
    up = np.array([0, 1.0, -OPEN["lean"]])
    up = geom.normalize(up - n * (up @ n))
    w = np.cross(n, up)  # to the back of the head or to the front, no matter
    w = w * np.sign(w[2])
    A = np.stack([up, w, n])
    s = float(np.linalg.norm(V[head_].max(0) - V[head_].min(0)) / np.linalg.norm((b.V[head_].max(0) - b.V[head_].min(0)) * 100))
    at = lambda u, v, h: c + (up * u + w * v + n * h * .9) * s
    H = "head"
    # the walls follow the edge of the opening on this face
    m = {1: 64, 2: 32, 3: 16, 4: 10}[tier]
    a = np.arange(m) * 2 * np.pi / m
    h0, h1, r0 = OPEN["half"][0] - OPEN["r"], OPEN["half"][1] - OPEN["r"], OPEN["r"] + .10
    u_, v_ = np.sign(np.cos(a)) * h0 * (np.abs(np.cos(a)) > .02) + r0 * np.cos(a), np.sign(np.sin(a)) * h1 * (np.abs(np.sin(a)) > .02) + r0 * np.sin(a)
    e = np.array([1.0, -OPEN["lean"]]) / np.hypot(1, OPEN["lean"])
    Q = np.stack([OPEN["c"][0] + u_ * e[0] - v_ * e[1], OPEN["c"][1] + u_ * e[1] + v_ * e[0]], 1)
    X = b.V.astype(float) * 100
    ids = np.nonzero(head_ & (X[:, 0] > 4))[0]
    D2 = ((X[ids][None, :, 1:] - Q[:, None]) ** 2).sum(2)
    best = np.argsort(D2, 1)[:, :6]
    g_ = 1 / (np.take_along_axis(D2, best, 1) + .01)
    J_ = X[ids][best]
    # a plane through the six nearest skin points gives the place on the average face, the same shares the place on this one
    off = Q - (J_[..., 1:] * (g_ / g_.sum(1, keepdims=True))[..., None]).sum(1)
    edge = (V[ids][best] * (g_ / g_.sum(1, keepdims=True))[..., None]).sum(1) + off @ np.array([[0, 1, 0], [0, 0, 1.0]]) * s
    rows = [edge - n * z * s for z in (.02, 2.1)]
    N_ = geom.normalize(edge.mean(0) - edge - np.outer((edge.mean(0) - edge) @ n, n))
    j = np.arange(m)
    F_ = np.stack([j, (j + 1) % m, m + (j + 1) % m, m + j], 1)
    z = np.cross(rows[0][1] - rows[0][0], rows[1][0] - rows[0][0]) @ N_[0]
    k.put(np.concatenate(rows), np.concatenate([N_, N_]), F_ if z > 0 else F_[:, ::-1], "mech_dark", H)
    k.block(at(0, 0, -2.25), A, ((OPEN["half"][0] + .25) * s, (OPEN["half"][1] + .25) * s, .10 * s), .04, "mech_dark", H)
    turn = lambda p, q, prof, mat, **o: k.turned(at(*p), at(*q) - at(*p), [(r * s, h * s) for r, h in prof], mat, H, **o)
    sg = {1: 28, 2: 12, 3: 7, 4: 5}[tier]
    # the actuator that closes the jaw
    p, q = (2.7, -.30, -1.05), (-2.7, .50, -1.15)
    turn(p, q, [(.50, 0), (.50, .55), (.62, .60), (.62, 2.45), (.55, 2.55), (.55, 2.75), (.60, 2.80), (.60, 3.0), (.46, 3.1), (.24, 3.1)], "mech_steel", seg=sg)
    turn(p, q, [(.625, .92), (.65, .95), (.65, 1.12), (.625, 1.15)], "mech_stripe", seg=sg, tiers=2)
    turn(p, q, [(.23, 3.0), (.23, 5.3), (0, 5.3)], "mech_steel", seg=sg)
    turn((-2.05, .50, -1.15), (-2.7, .50, -1.15), [(.36, 0), (.42, .06), (.42, .40), (.36, .46), (0, .46)], "mech_dark", seg=sg, tiers=3)
    # a rail of steel along the front wall, with screws
    k.block(at(0, 1.12, -1.35), A, (2.7 * s, .14 * s, .55 * s), .05, "mech_steel", H, tiers=3)
    for u in (-1.9, -.4, 1.6):
        turn((u, 1.12, -.82), (u, 1.12, 0), [(.12, 0), (.12, .07), (.09, .10), (.05, .10), (.045, .02), (0, .02)], "mech_dark", seg={1: 14, 2: 6}.get(tier), tiers=2)
    # cables behind it
    for i, (v, r, m, h) in enumerate(((-1.38, .17, "mech_stripe", -1.05), (-.88, .13, "mech_rubber", -1.25), (-1.45, .12, "mech_second", -1.65), (-1.15, .15, "mech_main", -.85), (.25, .11, "mech_second", -1.95), (.05, .11, "mech_stripe", -1.9))):
        z = .22 * np.sin(i * 2.1)
        k.hose([at(2.95, v + z * .4, h), at(1.0, v + z, h + .12), at(-1.0, v - z * .8, h - .05), at(-2.95, v + .25 + z * .5, h)], r * s, m, [(H, [1, 1, 1, 1])], seg={1: 12, 2: 6, 3: 4}.get(tier), tiers=3 if i < 3 else 2)
    if tier <= 2:
        for u in (.75, -1.25):  # ties
            k.block(at(u, -1.20, -1.2), A, (.10 * s, .42 * s, .52 * s), .05, "mech_dark", H)
        # a small board low in front, and the light
        k.block(at(-1.75, .55, -1.95), A, (.75 * s, .62 * s, .06 * s), .02, "mech_second", H)
        for u, v, a_, b_ in ((-1.5, .40, .24, .20), (-2.05, .75, .16, .12), (-1.95, .30, .12, .10), (-1.45, .85, .10, .14)):
            k.block(at(u, v, -1.82), A, (a_ * s, b_ * s, .09 * s), .02, "mech_black" if a_ > .2 else "mech_steel", H)
    turn((2.15, .72, -1.5), (2.15, .72, 0), [(.20, 0), (.20, .62), (.16, .68), (.12, .68)], "mech_dark", seg=sg, tiers=3)
    turn((2.15, .72, -.84), (2.15, .72, 0), [(.12, 0), (.09, .05), (0, .07)], "mech_status", seg=sg, tiers=3)
    _add(ch, scene, k, k.bits, "machine_works")


def repaint(ch, scene, tier):
    """Face plates wear the same paint, edges and screws as machine limbs"""
    if "panel_shell" not in scene.materials:
        return
    v = ch.values
    clean = v["face_plate.style"] == "access"
    wear, rust = (.10, 0) if clean else USE["cyborg"]
    wear = float(np.clip(wear + float(v.get("cyber.wear", 0)) * .5, 0, 1))
    colour = v["face_plate.color"] or v["cyber.color"] or ("#7f8284" if clean else "#5b5e62")
    paints(scene, tier, (colour, "#2b2d30" if not clean else "#3a4a44", "#7a2f22" if not clean else "#a0702c"), wear, rust * wear, float(v["cyber.metal"]))
    scene.add_material(Material("mech_status", "plain", (.05, .5, .12), .4, params={"emission_color": (.10, 1.0, .30), "emission_strength": 2.5}))
    new = {"panel_shell": "mech_main", "panel_edge": "mech_main_edge" if tier < 3 else "mech_main", "panel_screw": "mech_steel", "panel_frame": "mech_rubber"}
    for m in scene.meshes:
        if isinstance(m.material, str):
            m.material = new.get(m.material, m.material)
        else:
            m.material = [new.get(x, x) for x in m.material]
    for n in new:
        for t in scene.materials.pop(n).maps.values() if n in scene.materials else ():
            scene.textures.pop(t, None)


def arms_and_legs(ch, tier):
    """The pieces of machine arms, hands and legs with the bands that close the stumps: (Kit, points of the skin they replace)"""
    b, sh, v = model.base(), ch.shape, ch.values
    want = limbs(ch)
    J = {n: sh.J[j].astype(float) * 100 for j, n in enumerate(b.joint_names)}
    V = sh.V.astype(float) * 100
    s = float(J["head"][1] - J["hips"][1]) / 65.3
    q = s * (.80 + .14 * ch.sex) * (1 + .10 * float(v.get("body.muscle", 0)))
    k = Kit(tier, b.deform_names)
    k.xf = (.01, np.zeros(3))
    gone = np.zeros(b.nv, bool)
    skin = np.zeros(b.nv, bool)
    skin[np.unique(b.F[b.faces_of("body")])] = True
    X = b.V * 100
    side = lambda sd: skin & (X[:, 0] > 0 if sd == "left" else X[:, 0] < 0)
    # along the arm of the average body, as skin.Place measures it
    p0, p1 = np.array([17.6, 137.1, -1.3]), np.array([53.2, 101.8, 3.5])
    ax = (p1 - p0) / np.linalg.norm(p1 - p0)
    t = (np.abs(X) * [1, 0, 0] + X * [0, 1, 1] - p0) @ ax
    off = np.linalg.norm(np.abs(X) * [1, 0, 0] + X * [0, 1, 1] - p0 - t[:, None] * ax, axis=1)
    arm = (off < 15) & (np.abs(X[:, 0]) > 17) & (X[:, 1] > 60)
    for what, sd in want:
        if what == "leg":
            a, e = J[sd + "_leg"], J[sd + "_knee"]
            cut = side(sd) & (X[:, 1] < 70.2) & ~arm
            first = .56
            gone |= cut
            U, Lu = frame(a, e, (1, 0, 0))
            m = side(sd) & ~arm & (np.abs(X[:, 1] - 70.2) < 1.4)
            o = a + U[0] * ((V[m].mean(0) - a) @ U[0])
            k.tag = sd + "_thigh"
            _cuff(k, V[side(sd) & ~arm], o, U[0], sd + "_leg", 1.3 * s)
            f0 = float((o - a) @ U[0] / Lu) + 2.2 * s / Lu
            limb_leg(k, "cyborg", J, sd, s, first=f0, q=q * 1.02)
        elif what == "arm":
            cut = side(sd) & arm & (t > 5.2)
            gone |= cut
            a, e = J[sd + "_arm"], J[sd + "_elbow"]
            U, Lu = frame(a, e, (0, 0, 1))
            m = side(sd) & arm & (np.abs(t - 5.4) < 1.2)
            o = a + U[0] * ((V[m].mean(0) - a) @ U[0])
            k.tag = sd + "_upper"
            _cuff(k, V[side(sd) & arm], o, U[0], sd + "_arm", 1.2 * s)
            n = len(k.bits)
            limb_arm(k, "cyborg", J, sd, s, q=q)
            for z in k.bits[n:]:  # the shoulder itself is still flesh
                if z["tag"] == sd + "_shoulder":
                    z["mat"] = None
            k.bits = [z for z in k.bits if z["mat"] is not None]
        else:
            cut = side(sd) & arm & (t > 46.9)
            gone |= cut
            e, w = J[sd + "_elbow"], J[sd + "_hand"]
            F, Lf = frame(e, w, (0, 0, 1))
            m = side(sd) & arm & (np.abs(t - 46.8) < 1.0)
            o = e + F[0] * ((V[m].mean(0) - e) @ F[0])
            k.tag = sd + "_fore"
            _cuff(k, V[side(sd) & arm], o, F[0], sd + "_elbow", .8 * s, up=.35)
            k.tag = sd + "_hand"
            hand(k, J, sd, s, F, .94, e, Lf)
    return k, gone


def attach(ch, scene, tier, opts):
    """Machine arms, hands and legs: the skin below them is taken away, steel bands close the stumps"""
    from scipy.spatial import cKDTree

    if not limbs(ch) or tier > 4 or not any(m.role == "body" and m.bind is not None for m in scene.meshes):
        return False
    k, gone = arms_and_legs(ch, tier)
    sh, v = ch.shape, ch.values
    rng = ch.rng("machine", "limbs")
    wear, rust = USE["cyborg"]
    wear = float(np.clip(wear + float(v.get("cyber.wear", 0)) * .5, 0, 1))
    colour = v["cyber.color"] or v["face_plate.color"] or "#5b5e62"
    if "mech_main" not in scene.materials:
        paints(scene, tier, (colour, "#2b2d30", "#7a2f22"), wear, rust * wear)
    marks(scene, tier, ch.rng("machine", "marks"), "#b9b5a8" if sum(linear(colour)) < .7 else "#2a2b2c", wear)
    scene.add_material(Material("mech_status", "plain", (.05, .5, .12), .4, params={"emission_color": (.10, 1.0, .30), "emission_strength": 2.5}))
    # the living parts below
    scene.hidden = gone if scene.hidden is None else scene.hidden | gone
    tree = cKDTree(sh.V)
    for m in list(scene.meshes):
        if not len(m.F) or m.role == "body" and m.bind is not None:
            continue
        slot = m.meta.get("slot")
        if slot in ("gloves", "nails") or m.name in ("nails", "claws", "toe_claws", "nail_gems") or slot in ("rings", "bracelet", "watch"):
            _drop(m, gone[tree.query(np.asarray(m.V, float))[1]])
    for z in list(scene.strands):
        keep = ~gone[tree.query(np.asarray(z.P[:, 0], float))[1]]
        if not keep.all():
            _thin_strands(z, keep)
    bits = k.bits
    hide = _covered(ch, scene, bits, .45)
    _add(ch, scene, k, [z for i, z in enumerate(bits) if i not in hide], "machine_limbs")
    return True


def _thin_strands(s, keep):
    n, k = s.P.shape[:2]
    s.P, s.radius = s.P[keep], s.radius[keep]
    if s.tint is not None:
        s.tint = s.tint[keep]
    if s.xform is not None:
        s.xform = s.xform[keep]
    if s.W is not None:
        s.W = s.W[np.repeat(keep, k) if s.W.shape[0] == n * k and k > 1 else keep]
    if s.surface is not None:
        s.surface = tuple(np.asarray(q)[keep] for q in s.surface)


def _add(ch, scene, k, bits, name):
    if not bits:
        return
    _coarser(bits, k.tier)
    order = sorted({str(x) for q in bits for x in np.unique(np.asarray(q["mat"]))})
    first = lambda q: str(np.asarray(q["mat"]).ravel()[0])
    m = [q for q in bits if first(q) == "mech_mark"]
    p = [q for q in bits if first(q) != "mech_mark"]
    if p:
        scene.add_mesh(_mesh(ch, k, name, "accessory", p, order))
    if m:
        scene.add_mesh(_mesh(ch, k, name + "_marks", "accessory", m, order))


def _tidy(scene):
    used = {n for m in scene.meshes for n in m.materials}
    for n in [n for n in scene.materials if n.startswith("mech_") and n not in used]:
        for t in scene.materials.pop(n).maps.values():
            if not any(t in m.maps.values() for m in scene.materials.values()):
                scene.textures.pop(t, None)


def finish(ch, scene, tier, opts):
    style = kind(ch)
    if style == "none" or tier > 4:
        if tier <= 4:
            repaint(ch, scene, tier)
            if ch.values["face_plate.style"] == "access":
                works(ch, scene, tier)
            attach(ch, scene, tier, opts)
            _tidy(scene)
        return False
    v = ch.values
    rng = ch.rng("machine", "paint")
    seedless = PAINTS[style][int(rng.integers(len(PAINTS[style])))]
    colours = (v["cyber.color"] or seedless[0], *seedless[1:])
    wear, rust = USE[style]
    wear = float(np.clip(wear + float(v.get("cyber.wear", 0)) * .5, 0, 1))
    gone = [m for m in scene.meshes if m.role in SKINNY or m.meta.get("slot") in ("underwear_bottom", "underwear_top") or m.role not in ("garment", "accessory")]
    scene.meshes = [m for m in scene.meshes if not any(m is g for g in gone)]
    scene.strands = []
    used = {n for m in scene.meshes for n in m.materials}
    old = {n: m for n, m in scene.materials.items() if n not in used}
    scene.materials = {n: m for n, m in scene.materials.items() if n in used}
    mine = {t for m in scene.materials.values() for t in [*m.maps.values(), *(x for x in m.params.values() if isinstance(x, str))]}
    for t in {t for m in old.values() for t in m.maps.values()} - mine:  # pictures of the skin; clothes find theirs by name
        scene.textures.pop(t, None)
    scene.hidden = scene.sink = None
    if style == "skeleton":
        from . import bones

        return bones.finish(ch, scene, tier, opts)
    k = build(ch, tier)
    paints(scene, tier, colours, wear, rust * wear, float(v["cyber.metal"]))
    marks(scene, tier, ch.rng("machine", "marks"), colours[2] if style != "scout" else "#c8c5ba" if sum(linear(colours[0])) < .7 else "#2a2b2c", wear)
    glow = {"worker": (1.0, .78, .48), "scout": (.80, .90, 1.0), "veteran": (1.0, .55, .22)}[style]
    lit = float(ch.values.get("eyes.glow") or 0)
    if lit > 0 and ch.values.get("eyes.glow_color"):
        glow = tuple(float(x) for x in linear(ch.values["eyes.glow_color"]))
    scene.add_material(Material("mech_light", "plain", glow, .5, params={"emission_color": glow, "emission_strength": (14.0 if style == "worker" else 5.0) * (max(1.0, lit) if lit > 0 else 1.0)}))
    scene.add_material(Material("mech_status", "plain", (.05, .5, .12), .4, params={"emission_color": (.10, 1.0, .30), "emission_strength": 2.5}))
    scene.add_material(Material("mech_blade", "metal", (.10, .10, .105), .38, .9))
    scene.add_material(Material("mech_lens", "visor", (.55, .62, .75), .03, 0, .25, params={"alpha_mode": "BLEND", "tint": (.80, .84, .92), "shine": (.62, .72, 1.0)}))
    scene.add_material(Material("mech_visor", "visor", (.012, .013, .015), .04, 0, .80, params={"alpha_mode": "BLEND", "tint": (.42, .43, .46), "shine": (1, 1, 1)}))
    bits = k.bits
    hide = _covered(ch, scene, bits)
    bits = [q for i, q in enumerate(bits) if i not in hide]
    _coarser(bits, tier)
    order = sorted({str(x) for q in bits for x in np.unique(np.asarray(q["mat"]))})
    kind_of = lambda q: str(np.asarray(q["mat"]).ravel()[0])
    clear = ("mech_visor", "mech_lens")
    inner = ("mech_rubber", "mech_black")
    groups = {"machine_frame": ([q for q in bits if kind_of(q) in inner], "body"), "machine_plates": ([q for q in bits if kind_of(q) not in inner + clear + ("mech_mark",)], "accessory"),
              "machine_glass": ([q for q in bits if kind_of(q) in clear], "accessory"), "machine_marks": ([q for q in bits if kind_of(q) == "mech_mark"], "accessory")}
    for n, (g, role) in groups.items():
        if g:
            scene.add_mesh(_mesh(ch, k, n, role, g, order))
    _tidy(scene)
    return True
