"""The shared picture of horns, ears, fins, tails, metal parts and crystals, and the fur cards of tails."""
from __future__ import annotations

import cv2
import numpy as np

from .. import noise
from ..registry import linear
from ..scene import Material
from .parts import CELLS


def _u8(x):
    x = np.clip(x, 0, 1)
    return np.uint8(np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055) * 255 + .5)


def _uv(h, w, pad=.012):
    """Coordinates of a cell that go on a little past its edges: u around (closed), v along; row 0 is the tip"""
    u = ((np.arange(w) + .5) / w - pad) / (1 - 2 * pad)
    v = (1 - (np.arange(h) + .5) / h - pad) / (1 - 2 * pad)
    return np.meshgrid(u.astype(np.float32), v.astype(np.float32))


def _around(U, V, r, L):
    """Points on a cylinder, so noise closes around a horn"""
    a = U * 2 * np.pi
    return np.stack([np.cos(a) * r, np.sin(a) * r, V * L], -1).astype(np.float32)


def fbm(P, f, seed, o=3):
    return noise.fbm(P, f, o, seed=seed).astype(np.float32)


def step(a, c, x):
    t = np.clip((x - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


def broken_horn(U, V, col, seed, *more):
    """The same, with the face of a break in the top tenth (parts._stump): a dark sheath around pale, porous bone"""
    y = np.clip((V - .012) / .976, 0, 1)
    C, ro, H, em = horn(U, np.clip(y / .90, 0, 1), col, seed, *more)
    out, face = np.clip((1 - y) / .075, 0, 1.3), step(.895, .910, y)
    grain, pore = fbm(_around(U, V, 2.0, 60.0), 3.0, seed + 9), fbm(_around(U, V, 2.0, 60.0), 8.0, seed + 10)
    core = step(.93, .80, out + .05 * grain)[..., None]
    bone = np.array([.55, .46, .34]) * (1 + .25 * grain + .55 * np.minimum(pore, 0) - .45 * step(.45, .05, out))[..., None]
    F = bone * core + (np.array(col) * 1.5 + .03) * (1 + .3 * grain)[..., None] * (1 - core)
    f = face[..., None]
    return C * (1 - f) + F * f, ro * (1 - face) + .9 * face, H * (1 - face) + face * (.00030 * grain + .00030 * np.minimum(pore, 0)), em


def horn(U, V, col, seed, bark=False, rings=20, L=26.0, r=1.5):
    P = _around(U, V, r, L)
    long = _around(U, V, r * 7, L * .55)  # stretched along the horn: fibres
    fib, big, fine = fbm(long, 1.0, seed), fbm(P, .45, seed + 1), fbm(P, 5.0, seed + 2)
    w = V * rings + .35 * big + .10 * np.sin(2 * np.pi * U)
    ring = 1 - np.abs(2 * (w % 1.0) - 1)
    old = np.clip(1 - V, 0, 1) ** .8  # rough at the root, polished by use at the tip
    if bark:
        C = np.array(col)[None, None] * (1 + 1.1 * fib + .7 * big)[..., None]
        crack = step(.12, .0, np.abs(fib + .1 * fine))
        return C * (1 - .7 * crack[..., None]), .86 + .1 * fine, .0009 * fib - .0011 * crack, None
    split = step(.06, .0, np.abs(fbm(_around(U, V, r * 3.2, L * .16), 1.0, seed + 5))) * step(.55, .15, V)
    k = (1 + .55 * fib + .30 * big + .12 * fine) * (.55 + .60 * step(.02, .30, V)) * (1 - .30 * old * (1 - ring) ** 2) * (1 - .55 * split)
    pale = np.array([.42, .33, .22])
    C = np.array(col)[None, None] * k[..., None]
    streak = step(.10, .42, fib + .3 * big) * .34 * (1 - .4 * V)
    C = C * (1 - streak[..., None]) + pale * (np.array(col) / max(col) * .5 + .5) * streak[..., None] * (max(col) * 2.0 + .10)
    flake = step(.14, .02, V) * step(-.15, .25, fine + big)
    C = C * (1 - .45 * flake[..., None]) + np.array([.16, .12, .085]) * .45 * flake[..., None]
    ro = .50 - .20 * V + .16 * old * (1 - ring) + .10 * fine + .22 * flake
    H = .00050 * np.clip(ring, 0, 1) ** .7 * old + .00022 * fib + .00007 * fine - .0006 * split - .00025 * flake * fine
    return C, ro, H, None


def skin(U, V, col, kind, seed, L=90.0, r=2.5, dark=None):
    """The skin of a tail, in the surface of its owner"""
    P = _around(U, V, r, L)
    if kind == "scales":  # rows of plates, broad ones below
        n, m = 26, 26 * L / (2 * np.pi * r) * .72
        y = V * m
        row = np.floor(y)
        x = U * n + .5 * (row % 2)
        fx, fy = (x % 1.0) - .5, (y % 1.0)
        id_ = np.sin(np.floor(x) % n * 12.9898 + row * 78.233) * 43758.5453
        rn = (id_ - np.floor(id_)).astype(np.float32)
        d = np.sqrt((fx * 2) ** 2 * .9 + ((fy - .42) * 1.55) ** 2)
        H = .0011 * np.sqrt(np.clip(1 - d ** 2, 0, 1)) + .0004 * (1 - fy)
        up = step(.2, .9, np.cos((U - .25) * 2 * np.pi))
        C = np.array(col)[None, None] * ((.62 + .5 * rn) * (1 - .55 * step(.78, 1.02, d)) * (1 + .5 * fbm(P, .4, seed)))[..., None]
        C = C * (1 - .55 * up[..., None] * step(-.1, .3, fbm(P, .22, seed + 4))[..., None])
        return C, .36 + .2 * step(.8, 1.0, d) + .1 * rn, H, None
    f, g = fbm(P, .8, seed), fbm(P, 6.0, seed + 1)
    wr = fbm(np.stack([P[..., 0] * .4, P[..., 1] * .4, P[..., 2] * 3.0], -1), 1.0, seed + 2)
    C = np.array(col)[None, None] * (1 + .35 * f + .16 * g - .25 * step(.1, .4, wr))[..., None]
    if dark is not None:
        t = step(.72, .98, V)[..., None]
        C = C * (1 - t) + np.array(dark) * t
    return C, .46 + .1 * g + .1 * f, .00022 * wr + .00006 * g, None


def fur_flat(U, V, col, seed, stripes=0.0, tip=None):
    """Short fur seen from outside, growing toward the tip"""
    x = np.stack([U * 9, V * 2.2, U * 0 + .5], -1).astype(np.float32)
    f = fbm(x + fbm(x, .6, seed + 1)[..., None] * .5, 4.2, seed) + .7 * fbm(np.stack([U * 60, V * 5, U * 0], -1).astype(np.float32), 1.0, seed + 2)
    C = np.array(col)[None, None] * (.86 + .75 * f)[..., None]
    if tip is not None:
        t = step(.62, 1.0, V + .25 * f)[..., None]
        C = C * (1 - t) + np.array(tip) * (.8 + .6 * f)[..., None] * t
    return C, .62 + .1 * f, .00035 * f, None


def ear_inside(U, V, col, skin_c, seed):
    """Bare pink skin with veins in the middle, long pale hairs from the rims"""
    f = fbm(np.stack([U * 5, V * 6, U * 0], -1).astype(np.float32), 1.0, seed)
    vein = step(.05, .0, np.abs(fbm(np.stack([U * 3.2 + 3, V * 1.6, U * 0], -1).astype(np.float32), 1.0, seed + 4))) * .4
    C = np.array(skin_c)[None, None] * (1 + .4 * f - .35 * vein)[..., None] * (.55 + .55 * step(.0, .5, V))[..., None]
    lean = U + (.5 - U) * .55 * V
    hair = fbm(np.stack([lean * 46, V * 3.0, U * 0], -1).astype(np.float32), 1.0, seed + 2)
    m = np.clip(step(.30, .02, np.minimum(U, 1 - U) + .16 * hair) * 1.0 + step(.16, .0, V + .1 * hair), 0, 1)[..., None]
    fur = np.array(col)[None, None] * 1.5 + .10
    C = C * (1 - m) + np.clip(fur * (.8 + 1.0 * hair[..., None]), 0, 1) * m
    return C, .5 + .15 * m[..., 0], .0003 * hair * m[..., 0], None


def fin(U, V, col, seed, rays=6):
    d = np.abs((U * rays + .5) % 1.0 - .5) * 2  # 0 on a ray
    ray = np.exp(-(d / .13) ** 2)
    P = np.stack([U * 8, V * 6, U * 0], -1).astype(np.float32)
    f = fbm(P, 1.0, seed)
    branch = step(.05, .0, np.abs(fbm(np.stack([U * 24, V * 3.5, U * 0], -1).astype(np.float32), 1.0, seed + 3))) * .5
    c = np.array(col)
    C = c[None, None] * (.75 + .35 * f + .55 * V)[..., None]
    warm = np.clip(np.array([c[0] * .9 + .20, c[1] * .55 + .04, c[2] * .6 + .07]), 0, 1)
    t = (step(.55, 1.0, V + .3 * f))[..., None]
    C = C * (1 - .7 * t) + warm * .7 * t
    C = C * (1 - .45 * ray[..., None]) * (1 - .4 * branch[..., None])
    return C, .30 + .15 * f + .1 * ray, .0008 * ray + .00025 * branch, None


def metal(U, V, col, seed):
    P = np.stack([U * 7, V * 7, U * 0], -1).astype(np.float32)
    f, br = fbm(P, 1.0, seed), fbm(np.stack([U * 3, V * 120, U * 0], -1).astype(np.float32), 1.0, seed + 1)
    s = step(.012, .0, np.abs(fbm(P, 1.6, seed + 3))) * .5
    C = np.array(col)[None, None] * (1 + .18 * f + .10 * br + .5 * s)[..., None]
    return C, .28 + .16 * f + .06 * br + .1 * s, .00003 * br - .00008 * s, None


def crystal(U, V, col, seed, light):
    P = np.stack([U * 6, V * 3, U * 0], -1).astype(np.float32)
    f, g = fbm(P, 1.0, seed), step(.04, .0, np.abs(fbm(P, 2.2, seed + 1)))
    C = np.array(col)[None, None] * (.55 + .55 * f + .85 * V)[..., None] + .10 * g[..., None]
    return C, .08 + .10 * f + .15 * g, .0001 * f, np.array(light)[None, None] * (.35 + .65 * V + .3 * f)[..., None] if light is not None else None


def spike(U, V, col, seed):
    """A spine of a lizard: scaly skin at the foot, grooved horn above, worn pale at the tip"""
    P = _around(U, V, .6, 4)
    fib, g, big = fbm(_around(U, V, 5, 1.2), 1.0, seed), fbm(P, 5, seed + 1), fbm(P, 1.2, seed + 2)
    ring = np.abs(np.sin(np.pi * (V * 9 + .5 * big))) ** .6 * (1 - V)
    foot, top = step(.12, .45, V + .14 * big)[..., None], step(.60, 1.0, V + .12 * big)[..., None]
    C = np.array(col) * .75 * (1 - foot) + np.array([.105, .078, .050]) * foot
    C = C * (1 - top) + np.array([.30, .235, .155]) * top
    C = C * (1 + .60 * fib + .20 * g - .18 * (1 - ring))[..., None]
    return C, .60 - .14 * V + .12 * g + .12 * fib, .00035 * fib + .00030 * ring, None


# ---------------------------------------------------------------- colours that follow the person
def _hair(ch):
    """The colour the hair of this person shows, linear"""
    try:
        from ..hair import color as C

        for n in ("tones", "tone", "roots"):
            f = getattr(C, n, None)
            if f:
                t = f(ch)
                s = t["scalp"]["sigma"] if isinstance(t, dict) and "scalp" in t else t["sigma"]
                return tuple(float(x) for x in C.seen(np.asarray(s, float)))
    except Exception:
        pass
    return NAMED.get(ch.values.get("hair.color"), (.050, .030, .018))


NAMED = {"black": (.010, .009, .009), "soft_black": (.018, .014, .013), "dark_brown": (.035, .020, .013), "brown": (.070, .038, .021), "chestnut": (.095, .042, .021), "light_brown": (.15, .085, .045), "ash_brown": (.10, .075, .055), "auburn": (.12, .032, .014), "red": (.20, .045, .015),
         "ginger": (.32, .10, .03), "strawberry": (.40, .20, .09), "dark_blond": (.24, .15, .08), "honey": (.36, .21, .09), "blond": (.46, .32, .17), "ash_blond": (.42, .34, .23), "light_blond": (.60, .47, .29), "platinum": (.70, .63, .50), "grey": (.30, .30, .30), "silver": (.52, .53, .55),
         "white": (.75, .74, .72), "copper": (.28, .085, .028), "pastel_pink": (.70, .33, .40), "teal": (.03, .25, .25), "blue": (.03, .08, .35), "green": (.04, .22, .06)}


def coat(ch):
    """The colour of the fur: the surface colour of furred people, else the hair"""
    v = ch.values
    if v["fantasy.skin"] == "fur":
        from .skin import colours

        return colours(ch, "fur")[0]
    return _hair(ch)


def tones(ch):
    from .skin import colours

    v = ch.values
    skin_c = colours(ch, "none")[0]
    surface = colours(ch, v["fantasy.skin"])[0] if v["fantasy.skin"] in ("scales", "fine_scales", "stone", "crystal", "bark", "metal") else tuple(linear(v["fantasy.skin_color"])) if v["fantasy.skin_color"] else skin_c
    pick = lambda k, d: tuple(linear(v[k])) if v[k] else tuple(float(x) for x in d)
    fur = coat(ch)
    return dict(horn=pick("horns.color", (.040, .029, .022)), skin=pick("tail.color", surface if v["tail.style"] in ("lizard", "dragon", "devil") else fur), ear=pick("animal_ears.color", fur), inner=tuple(min(x * 1.05 + .05, .8) for x in (np.array(skin_c) * [1.15, .85, .85] if v["fantasy.skin"] != "fur" else (.36, .19, .16))),
                fin=pick("crest.color" if v["crest.style"] == "fin" else "animal_ears.color", tuple(x * .9 for x in surface)), rim=tuple(min(x * .95 + .01, .6) * q for x, q in zip(skin_c, (1.0, .90, .82))), metal=pick("cyber.color", (.38, .39, .41)), crystal=pick("crest.color", (.45, .72, .95) if v["crest.style"] == "crystals" else (1.0, .82, .45)), spike=pick("crest.color", tuple(x * .55 for x in surface)),
                fur=pick("tail.color", fur))


def material(ch, scene, used, size, tier):
    v, t = ch.values, tones(ch)
    w, h = size // 4, size // 2
    C, O = np.full((size, size, 3), 128, np.uint8), np.full((size, size, 3), (255, 128, 0), np.uint8)
    N, E = np.full((size, size, 3), (128, 128, 255), np.uint8), np.zeros((size, size, 3), np.uint8)
    seed = int(ch.rng("fantasy paint").integers(1, 999))
    kind = "scales" if v["fantasy.skin"] in ("scales", "fine_scales") or v["tail.style"] in ("lizard", "dragon") else "plain"
    hs = v["horns.style"]
    halo = v["halo.style"] != "none"
    glow = tuple(linear(v["halo.color"])) if halo else t["crystal"] if v["crest.glow"] > 0 or v["antenna.style"] == "lures" else None
    U, V = _uv(h, w)
    from .parts import HORNS, TAILS

    tl = TAILS.get(v["tail.style"], TAILS["cat"])
    fur_tail = tl["fur"] > 0
    from . import water

    make = {"horn": lambda: (*(horn if v.get("horns.broken", "none") == "none" else broken_horn)(U, V, t["horn"], seed, bool(HORNS.get(hs, {}).get("bark")), HORNS.get(hs, {}).get("rings", 10) or 3, HORNS.get(hs, {}).get("L", 20), HORNS.get(hs, {}).get("r", 1.5)), (6.28 * HORNS.get(hs, {}).get("r", 1.5) * .6, HORNS.get(hs, {}).get("L", 20))),
            "skin": lambda: (*(fur_flat(U, V, t["fur"], seed) if fur_tail else skin(U, V, t["skin"], kind, seed, tl["L"], tl["r"] * .7)), (tl["r"] * 4.5, tl["L"])),
            "ear_out": lambda: (*fur_flat(U, V, t["ear"], seed + 1, tip=tuple(x * .35 for x in t["ear"]) if v["animal_ears.style"] in ("fox", "wolf") else None), (7, 9)), "ear_in": lambda: (*ear_inside(U, V, t["ear"], t["inner"], seed + 2), (7, 9)),
            "fin": lambda: (*water.fin_picture(U, V, t["fin"], t["rim"], seed + 3), (18, 7)), "metal": lambda: (*metal(U, V, t["metal"], seed + 4), (6, 6)), "crystal": lambda: (*crystal(U, V, t["crystal"] if not halo else glow, seed + 5, glow), (4, 5)), "spike": lambda: (*spike(U, V, t["spike"], seed + 6), (4, 4))}
    from . import fur

    if "ear_out" in used and (v["animal_ears.style"] in fur.KINDS or v["animal_ears.style"] == "rhino" and not fur.kind(ch)):
        drawn = fur.ear_pictures(ch, w, h, tier == 1)
        for n in ("ear_out", "ear_in"):
            make[n] = lambda q=drawn[n]: (q[0], np.full((h, w), .68, np.float32), q[1], None, (7, 9))
    if "skin" in used and fur_tail and v["tail.style"] != "none":
        make["skin"] = lambda: (*(lambda q: (q[0], np.full((h, w), .68, np.float32), q[1]))(fur.tail_picture(ch, w, h)), None, (tl["r"] * 4.5, tl["L"]))
    for n in used:
        c, ro, H, em, (cu, cv) = make[n]()
        x, y = CELLS[n] % 4, CELLS[n] // 4
        s = slice(size - (y + 1) * h, size - y * h), slice(x * w, (x + 1) * w)
        C[s] = _u8(c)
        O[s] = np.stack([np.full((h, w), 255.0), np.clip(ro, .04, 1) * 255, np.full((h, w), 255.0 if n == "metal" else 0)], -1).astype(np.uint8)
        gx, gy = np.gradient(cv2.GaussianBlur(np.float32(H), (0, 0), .8), axis=1) * w / (cu * .01), -np.gradient(cv2.GaussianBlur(np.float32(H), (0, 0), .8), axis=0) * h / (cv * .01)
        k = 1 / np.sqrt(gx * gx + gy * gy + 1)
        N[s] = np.uint8(np.stack([-gx * k, -gy * k, k], -1) * 127.5 + 127.5)
        if em is not None:
            E[s] = _u8(em)
    m = Material("fantasy_parts", "horn", (.3, .25, .2), .5)
    if set(used) == {"fin"}:  # thin wet skin: light comes through
        m.params.update(sss_weight=.6, sss_radius=(2.2, 1.6, 1.2), coat=.30, coat_roughness=.18)
    m.maps.update(base_color=scene.add_texture("fantasy_parts_color", C), orm=scene.add_texture("fantasy_parts_orm", O, "data"), normal=scene.add_texture("fantasy_parts_normal", N, "data"))
    if E.any():
        m.maps["emission"] = scene.add_texture("fantasy_parts_emission", E)
        m.params.update(emission_color=(1.0, 1.0, 1.0), emission_strength=float(5.0 if halo else 2.5 * max(v["crest.glow"], .6)))
    scene.add_material(m)


def ivory(ch, scene, tier):
    """Tusks: yellowed at the root, worn and streaked"""
    S = {1: 1024, 2: 512, 3: 128, 4: 64}[tier]
    U, V = _uv(S, S)
    old = float(np.clip(ch.values.get("teeth.yellowing", .4) + .3 * ch.values.get("teeth.staining", .3), 0, 1))
    P, long = _around(U, V, .5, 3.0), _around(U, V, 3.5, 1.1)
    f, g, z = fbm(long, 1.0, 5), fbm(P, 2.2, 6), fbm(P, 9.0, 7)
    c = np.array([.70, .62, .47]) * (1 - old) + np.array([.52, .38, .19]) * old
    root = step(.55, .12, V + .25 * g)[..., None]
    crack = step(.035, .0, np.abs(fbm(_around(U, V, 2.2, .7), 1.0, 8)))[..., None] * .55
    C = c * (1 + .30 * f + .16 * g + .08 * z)[..., None]
    C = C * (1 - .72 * root) + np.array([.17, .095, .045]) * .72 * root
    C = C * (1 - .6 * crack)
    H = .00012 * f + .00004 * z - .00010 * crack[..., 0]
    snapped = ch.values.get("fantasy.broken_tusk", "none") != "none"
    if snapped:  # the face of the break, see parts._stump: pale and chalky, dark where the pulp was
        y = np.clip((V - .012) / .976, 0, 1)
        fresh, pulp = step(.893, .908, y + .006 * z)[..., None], step(.955, .992, y + .010 * g)[..., None]
        grain = fbm(_around(U, V, 2.0, 60.0), 3.0, 9)
        C = C * (1 - fresh) + np.array([.80, .75, .64]) * (1 + .16 * grain + .10 * z)[..., None] * fresh
        C = C * (1 - .78 * pulp * fresh) + np.array([.20, .115, .070]) * .78 * pulp * fresh
        H = H * (1 - fresh[..., 0]) + fresh[..., 0] * (.00020 * grain + .00016 * z)
    gx, gy = np.gradient(H, axis=1) * S / .022, -np.gradient(H, axis=0) * S / .03
    k = 1 / np.sqrt(gx * gx + gy * gy + 1)
    R = .30 + .12 * f + .22 * root[..., 0] + .2 * crack[..., 0]
    if snapped:
        R = R * (1 - fresh[..., 0]) + .88 * fresh[..., 0]
    O = np.stack([np.full((S, S), 255.0), np.clip(R, .1, 1) * 255, np.zeros((S, S))], -1).astype(np.uint8)
    m = Material("fantasy_tusks", "horn", tuple(float(x) for x in c), .35, params={"sss_weight": .55, "sss_radius": (1.6, 1.1, .7), "coat": .10 if snapped else .35, "coat_roughness": .12})
    m.maps.update(base_color=scene.add_texture("fantasy_tusks_color", _u8(C)), orm=scene.add_texture("fantasy_tusks_orm", O, "data"), normal=scene.add_texture("fantasy_tusks_normal", np.uint8(np.stack([-gx * k, -gy * k, k], -1) * 127.5 + 127.5), "data"))
    scene.add_material(m)


def fur_material(ch, scene, tier):
    """Four locks side by side; lower half the body colour, upper half the tip of the tail"""
    S = {1: 1024, 2: 512, 3: 256, 4: 128}[tier]
    v, t = ch.values, tones(ch)
    rng = np.random.default_rng(9)
    z = 2
    A, K = np.zeros((S * z // 2, S * z), np.uint8), np.zeros((S * z // 2, S * z), np.uint8)
    h, w = A.shape
    n = {1: 90, 2: 60, 3: 30, 4: 14}[tier]
    for lock in range(4):
        x0 = (lock + .5) * w / 4
        for _ in range(n):
            a = rng.normal() * .30
            L = rng.uniform(.55, .99)
            q = np.linspace(0, 1, 14)
            x = x0 + (a * (1 - .15 * q) + rng.normal() * .10 * q ** 2 + rng.normal() * .03 * np.sin(q * 5)) * w / 4 * .9
            x = np.clip(x, lock * w / 4 + 3, (lock + 1) * w / 4 - 3)
            y = h - 1 - q * L * h
            P = np.stack([x, y], 1)
            tone = int(rng.integers(90, 255))
            for i in range(13):
                th = max(int(round((1 - q[i] * .8) * w / 4 / 26)), 1)
                cv2.line(A, tuple(P[i].astype(int).tolist()), tuple(P[i + 1].astype(int).tolist()), 255, th, cv2.LINE_AA)
                cv2.line(K, tuple(P[i].astype(int).tolist()), tuple(P[i + 1].astype(int).tolist()), tone, th, cv2.LINE_AA)
    A, K = (cv2.resize(a, (S, S // 2), interpolation=cv2.INTER_AREA) for a in (A, K))
    shade = .52 + .75 * K.astype(np.float32) / 255
    q = np.linspace(1, 0, S // 2)[:, None]
    shade = shade * (.55 + .55 * q)
    body = np.array(t["fur"])
    end = np.array((.72, .68, .60)) if v["tail.style"] == "fox" else body * .35
    C = np.zeros((S, S, 3), np.uint8)
    C[S // 2:] = _u8(body[None, None] * shade[..., None])
    C[:S // 2] = _u8(end[None, None] * shade[..., None])
    al = np.concatenate([A, A])
    m = Material("fantasy_fur", "hair_cards", tuple(float(x) for x in body), .6, params={"alpha_cutoff": .4, "anisotropic": .3, "specular": .25})
    m.maps["base_color"] = scene.add_texture("fantasy_fur_color", C)
    m.maps["alpha"] = scene.add_texture("fantasy_fur_alpha", al, "data")
    scene.add_material(m)
