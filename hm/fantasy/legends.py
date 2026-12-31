"""Faces and skin of the legends: elves, angels and the people of the forest (fairies).

Tables of movements in centimetres as in folk.py (PLACES), bent through the average face by creature._bend. The idea of each people:
elf      long planes: the cheekbones sit high and far out, below them the face runs in to a narrow chin; a long straight nose, brows that climb outwards, eyes set back
high_elf the same bones after a thousand years: longer, a high forehead, a proud arched nose, hollow below the cheekbones
angel    a statue: forehead and nose in one line, a level brow that shades the eyes, a broad jaw with a strong chin
fairy    a small alert being of the forest: wide head, eyes far apart, a short fine nose, a wide mouth that turns up at the ends, a small chin
apply()  fantasy.bloom: the colours of petals where blood is near (lids, nose, ears, lips, knuckles) and of leaves where it is far away (temples, hollows, neck)
"""
from __future__ import annotations

import functools

import numpy as np

ELF = {
    "top": (0, .5, -.2), "forehead": (0, .30, -.10), "forehead_side": (-.15, .30, -.10), "temple": (-.25, .1, -.15), "glabella": (0, .05, .25), "brow_in": (-.05, .05, .35), "brow_mid": (.05, .25, .42), "brow_out": (.20, .50, .35), "brow_end": (.10, .45, .15),
    "root": (0, .10, .28), "bridge": (0, .0, .42), "bridge_side": (-.18, 0, .28), "ridge": (0, -.10, .45), "ridge_side": (-.25, -.05, .25), "nose_cheek": (-.10, 0, .05),
    "tip_top": (0, -.25, .35), "tip": (0, -.40, .35), "tip_low": (0, -.45, .20), "nose_base": (0, -.35, .0), "septum": (-.03, -.38, .10), "tip_side": (-.25, -.28, .15), "tip_edge": (-.28, -.38, .15), "wing": (-.30, -.30, .05), "wing_top": (-.28, -.25, .05), "wing_low": (-.25, -.33, .0),
    "crease": (-.25, -.25, -.02), "hole_front": (-.12, -.40, .12), "hole_back": (-.15, -.35, .05), "philtrum": (0, -.38, .0), "lip_up": (0, -.38, .02), "seam": (0, -.40, .0), "lip_low": (0, -.42, .02), "lip_up_side": (-.08, -.38, 0), "lip_low_side": (-.08, -.42, 0), "lip_up_out": (-.18, -.36, .0),
    "lip_low_out": (-.18, -.40, .0), "corner": (-.20, -.34, .05), "lip_cheek": (-.15, -.25, -.05), "fold": (-.10, -.05, .10), "cheek": (.30, .35, .40), "cheekbone": (.50, .50, .55), "cheek_side": (.35, .35, .30), "cheek_low": (-.35, -.10, -.40), "mouth_side": (-.35, -.35, -.10),
    "under_lip": (0, -.50, .0), "under_lip_side": (-.12, -.50, -.05), "chin": (0, -.65, .28), "chin_low": (0, -.80, .25), "chin_side": (-.22, -.70, .08), "under_chin": (0, -.45, .1), "jaw_front": (-.35, -.45, -.05), "jaw_side": (-.48, -.20, -.08), "jaw_back": (-.45, .0, -.05), "jaw_angle": (-.50, .15, -.05)}
HIGH = {
    "top": (0, 1.0, -.5), "forehead": (0, .65, -.15), "forehead_side": (-.20, .60, -.15), "temple": (-.30, .2, -.20), "glabella": (0, .10, .40), "brow_in": (-.05, .10, .50), "brow_mid": (.05, .30, .60), "brow_out": (.22, .50, .50), "brow_end": (.10, .45, .20),
    "root": (0, .10, .50), "bridge": (0, .05, .85), "bridge_side": (-.15, 0, .50), "ridge": (0, -.05, .85), "ridge_side": (-.25, -.10, .45), "nose_cheek": (-.12, -.05, .05),
    "tip_top": (0, -.45, .62), "tip": (0, -.75, .55), "tip_low": (0, -.85, .30), "nose_base": (0, -.62, .05), "septum": (-.03, -.70, .18), "tip_side": (-.25, -.50, .35), "tip_edge": (-.28, -.65, .30), "wing": (-.28, -.45, .15), "wing_top": (-.28, -.35, .15), "wing_low": (-.25, -.50, .10),
    "crease": (-.25, -.40, .0), "hole_front": (-.12, -.70, .22), "hole_back": (-.14, -.58, .10), "philtrum": (0, -.65, .0), "lip_up": (0, -.68, .0), "seam": (0, -.68, -.02), "lip_low": (0, -.70, .0), "lip_up_side": (-.08, -.68, 0), "lip_low_side": (-.08, -.70, 0), "lip_up_out": (-.18, -.66, .0),
    "lip_low_out": (-.18, -.68, .0), "corner": (-.20, -.70, .02), "lip_cheek": (-.20, -.45, -.15), "fold": (-.12, -.15, .02), "cheek": (.28, .35, .38), "cheekbone": (.44, .52, .50), "cheek_side": (.35, .38, .32), "cheek_low": (-.50, -.20, -.62), "mouth_side": (-.45, -.65, -.25),
    "under_lip": (0, -.85, -.05), "under_lip_side": (-.12, -.85, -.10), "chin": (0, -1.15, .40), "chin_low": (0, -1.35, .38), "chin_side": (-.15, -1.20, .18), "under_chin": (0, -.75, .1), "jaw_front": (-.38, -.85, -.10), "jaw_side": (-.62, -.50, -.15), "jaw_back": (-.50, -.10, -.05), "jaw_angle": (-.50, -.05, -.05)}
ANGEL = {
    "top": (0, .3, .1), "forehead": (0, .15, .20), "forehead_side": (.05, .10, .15), "temple": (-.15, 0, -.10), "glabella": (0, -.10, .55), "brow_in": (.0, -.22, .72), "brow_mid": (.10, -.15, .72), "brow_out": (.28, .0, .55), "brow_end": (.25, .05, .30),
    "root": (0, .0, .80), "bridge": (0, .0, .80), "bridge_side": (.02, 0, .60), "ridge": (0, -.10, .62), "ridge_side": (-.08, -.10, .40), "nose_cheek": (.0, -.05, .12),
    "tip_top": (0, -.35, .38), "tip": (0, -.50, .32), "tip_low": (0, -.55, .20), "nose_base": (0, -.42, .05), "septum": (0, -.45, .12), "tip_side": (-.12, -.35, .25), "tip_edge": (-.10, -.45, .22), "wing": (-.08, -.36, .12), "wing_top": (-.08, -.30, .12), "wing_low": (-.06, -.40, .08),
    "crease": (-.06, -.32, .02), "hole_front": (-.03, -.47, .15), "hole_back": (-.03, -.42, .06), "philtrum": (0, -.38, .05), "lip_up": (0, -.35, .10), "seam": (0, -.36, .05), "lip_low": (0, -.38, .10), "lip_up_side": (0, -.35, .08), "lip_low_side": (0, -.38, .08), "lip_up_out": (-.05, -.36, .05),
    "lip_low_out": (-.05, -.40, .05), "corner": (-.05, -.44, .05), "lip_cheek": (-.05, -.30, .02), "fold": (0, -.10, .08), "cheek": (.18, .10, .25), "cheekbone": (.38, .20, .42), "cheek_side": (.30, .10, .25), "cheek_low": (-.15, -.15, -.28), "mouth_side": (.05, -.35, .05),
    "under_lip": (0, -.50, .10), "under_lip_side": (.05, -.50, .08), "chin": (0, -.70, .62), "chin_low": (0, -.92, .60), "chin_side": (.28, -.85, .50), "under_chin": (0, -.55, .2), "jaw_front": (.25, -.65, .25), "jaw_side": (.28, -.40, .15), "jaw_back": (.22, -.10, .10), "jaw_angle": (.30, -.30, .05)}
FAIRY = {
    "top": (0, .2, .2), "forehead": (0, .10, .35), "forehead_side": (.30, .10, .30), "temple": (.35, 0, .15), "glabella": (0, .05, .05), "brow_in": (.20, .15, .10), "brow_mid": (.25, .40, .25), "brow_out": (.38, .55, .30), "brow_end": (.45, .60, .25),
    "root": (0, -.05, -.18), "bridge": (0, .0, -.12), "bridge_side": (-.05, 0, -.04), "ridge": (0, .0, .10), "ridge_side": (-.10, .0, .07), "nose_cheek": (-.05, .05, .05),
    "tip_top": (0, .16, .30), "tip": (0, .16, .42), "tip_low": (0, .18, .28), "nose_base": (0, .25, .0), "septum": (-.04, .18, .15), "tip_side": (-.20, .16, .16), "tip_edge": (-.24, .14, .16), "wing": (-.30, .25, .0), "wing_top": (-.27, .22, .0), "wing_low": (-.28, .25, -.02),
    "crease": (-.32, .22, -.05), "hole_front": (-.15, .12, .18), "hole_back": (-.18, .22, .02), "philtrum": (0, .05, -.05), "lip_up": (0, .02, .0), "seam": (0, .0, -.02), "lip_low": (0, .0, .0), "lip_up_side": (.04, .02, -.02), "lip_low_side": (.04, .02, -.03), "lip_up_out": (.12, .06, -.04),
    "lip_low_out": (.12, .10, -.05), "corner": (.24, .20, -.04), "lip_cheek": (.03, .10, -.02), "fold": (.05, .15, .12), "cheek": (.30, .36, .36), "cheekbone": (.55, .45, .45), "cheek_side": (.55, .30, .35), "cheek_low": (-.22, .05, -.15), "mouth_side": (-.12, .12, -.08),
    "under_lip": (0, .12, -.10), "under_lip_side": (-.10, .12, -.14), "chin": (0, .20, .25), "chin_low": (0, .30, .20), "chin_side": (-.30, .32, .05), "under_chin": (0, .15, -.1), "jaw_front": (-.50, .35, -.22), "jaw_side": (-.70, .30, -.25), "jaw_back": (-.40, .15, -.05), "jaw_angle": (-.45, .35, -.05)}

# The same peoples as women. What tells the people stays (cheekbones, long planes, the line from the forehead into the nose); what makes a head read as a man's goes:
# the shelf of the brow, the long nose, wide corners of the jaw, a square chin, corners of the mouth that hang.
ANGEL_F = ANGEL | {
    "glabella": (0, .10, .16), "brow_in": (.05, .15, .06), "brow_mid": (.15, .32, .04), "brow_out": (.25, .42, .04), "brow_end": (.20, .36, .02), "root": (0, .05, .34), "bridge": (0, .05, .36), "bridge_side": (-.10, 0, .24), "ridge": (0, 0, .28), "ridge_side": (-.20, .0, .12), "nose_cheek": (-.05, 0, .05),
    "tip_top": (0, .02, .16), "tip": (0, .04, .18), "tip_low": (0, .06, .12), "nose_base": (0, .08, .0), "septum": (-.02, .05, .05), "tip_side": (-.18, .02, .08), "tip_edge": (-.20, .03, .06), "wing": (-.20, .08, .0), "wing_top": (-.18, .06, .0), "wing_low": (-.18, .07, .0), "crease": (-.18, .06, -.02),
    "hole_front": (-.08, .04, .07), "hole_back": (-.08, .07, .02), "philtrum": (0, .05, .05), "lip_up": (0, .0, 0.06), "seam": (0, -.05, 0.03), "lip_low": (0, -.12, 0.07), "lip_up_side": (0, .0, 0.06), "lip_low_side": (0, -.12, 0.06), "lip_up_out": (.02, .0, 0.03), "lip_low_out": (.02, -.07, 0.03),
    "corner": (.06, .10, .04), "lip_cheek": (.0, .04, .06), "fold": (.0, .06, .14), "cheek": (.22, .24, .38), "cheekbone": (.32, .30, .38), "cheek_side": (.20, .16, .22), "cheek_low": (-.16, .0, .0), "mouth_side": (-.20, .0, .02), "under_lip": (0, -.10, .02), "under_lip_side": (-.08, -.10, .0),
    "chin": (0, -.10, .16), "chin_low": (0, -.14, .12), "chin_side": (-.35, -.05, .0), "under_chin": (0, -.05, .05), "jaw_front": (-.50, .0, -.06), "jaw_side": (-.62, .12, -.12), "jaw_back": (-.40, .08, -.05), "jaw_angle": (-.60, .22, -.08)}
ELF_F = ELF | {
    "glabella": (0, .10, .06), "brow_in": (-.02, .18, .06), "brow_mid": (.08, .40, .08), "brow_out": (.24, .62, .08), "brow_end": (.14, .55, .04), "root": (0, .10, .10), "bridge": (0, .0, .18), "bridge_side": (-.20, 0, .12), "ridge": (0, -.04, .22), "ridge_side": (-.28, .0, .10), "nose_cheek": (-.10, 0, .05),
    "tip_top": (0, -.06, .22), "tip": (0, -.08, .26), "tip_low": (0, -.08, .16), "nose_base": (0, -.04, .0), "septum": (-.03, -.06, .06), "tip_side": (-.26, -.05, .08), "tip_edge": (-.29, -.06, .08), "wing": (-.32, .0, .0), "wing_top": (-.30, .0, .0), "wing_low": (-.27, -.02, .0), "crease": (-.27, .0, -.02),
    "hole_front": (-.13, -.06, .08), "hole_back": (-.16, -.02, .02), "philtrum": (0, -.04, .03), "lip_up": (0, -.08, 0.05), "seam": (0, -.11, 0.02), "lip_low": (0, -.17, 0.06), "lip_up_side": (-.04, -.08, 0.04), "lip_low_side": (-.04, -.17, 0.05), "lip_up_out": (-.08, -.07, 0.02), "lip_low_out": (-.08, -.12, 0.02),
    "corner": (-.04, .02, .04), "lip_cheek": (-.08, -.03, .03), "fold": (-.05, .05, .14), "cheek": (.30, .42, .44), "cheekbone": (.50, .52, .52), "cheek_side": (.33, .36, .30), "cheek_low": (-.30, .0, -.14), "mouth_side": (-.35, -.08, -.04), "under_lip": (0, -.20, .0), "under_lip_side": (-.16, -.20, -.05),
    "chin": (0, -.28, .14), "chin_low": (0, -.36, .10), "chin_side": (-.45, -.28, .0), "under_chin": (0, -.20, .05), "jaw_front": (-.62, -.12, -.10), "jaw_side": (-.78, .05, -.14), "jaw_back": (-.55, .10, -.05), "jaw_angle": (-.70, .25, -.06)}
HIGH_F = HIGH | {
    "glabella": (0, .12, .14), "brow_in": (-.02, .18, .14), "brow_mid": (.08, .42, .16), "brow_out": (.25, .62, .15), "brow_end": (.14, .55, .08), "root": (0, .10, .28), "bridge": (0, .05, .48), "bridge_side": (-.18, 0, .28), "ridge": (0, -.05, .52), "ridge_side": (-.28, -.05, .25), "nose_cheek": (-.12, -.02, .05),
    "tip_top": (0, -.18, .42), "tip": (0, -.30, .40), "tip_low": (0, -.34, .22), "nose_base": (0, -.24, .02), "septum": (-.03, -.28, .12), "tip_side": (-.26, -.20, .22), "tip_edge": (-.29, -.26, .18), "wing": (-.30, -.16, .06), "wing_top": (-.30, -.12, .06), "wing_low": (-.27, -.20, .04), "crease": (-.27, -.15, .0),
    "hole_front": (-.12, -.28, .14), "hole_back": (-.15, -.22, .05), "philtrum": (0, -.26, .02), "lip_up": (0, -.30, 0.04), "seam": (0, -.32, 0.01), "lip_low": (0, -.38, 0.05), "lip_up_side": (-.06, -.30, 0.03), "lip_low_side": (-.06, -.38, 0.04), "lip_up_out": (-.12, -.28, 0.02), "lip_low_out": (-.12, -.32, 0.02),
    "corner": (-.10, -.20, .04), "lip_cheek": (-.12, -.18, -.02), "fold": (-.08, -.02, .08), "cheek": (.28, .40, .42), "cheekbone": (.46, .52, .50), "cheek_side": (.34, .38, .30), "cheek_low": (-.40, -.08, -.30), "mouth_side": (-.40, -.28, -.12), "under_lip": (0, -.42, -.03), "under_lip_side": (-.14, -.42, -.08),
    "chin": (0, -.55, .20), "chin_low": (0, -.66, .18), "chin_side": (-.38, -.55, .06), "under_chin": (0, -.38, .08), "jaw_front": (-.58, -.35, -.10), "jaw_side": (-.76, -.12, -.14), "jaw_back": (-.55, .05, -.05), "jaw_angle": (-.66, .15, -.06)}


@functools.lru_cache(maxsize=8)
def _whole(kind):
    from .folk import _face, _skull

    table, skull = {"elf_f": (ELF_F, dict(side=-.18, high=.25, low=.1, back=.35)), "high_f": (HIGH_F, dict(side=-.25, high=.7, low=.35, back=.7)), "angel_f": (ANGEL_F, dict(high=.15, back=.25)), "elf": (ELF, dict(side=-.15, high=.35, low=.2, back=.35)), "high": (HIGH, dict(side=-.25, high=.9, low=.55, back=.7)), "angel": (ANGEL, dict(high=.25, back=.2)), "fairy": (FAIRY, dict(side=.30, high=.25, back=.15, crown=.45))}[kind]
    return _face(table) + _skull(**skull)


def elf_face():
    return _whole("elf")


def high_elf_face():
    return _whole("high")


def angel_face():
    return _whole("angel")


def fairy_face():
    return _whole("fairy")


def elf_face_f():
    return _whole("elf_f")


def high_elf_face_f():
    return _whole("high_f")


def angel_face_f():
    return _whole("angel_f")


# ---------------------------------------------------------------- petals and leaves
def apply(ch, scene, tier, opts):
    k = float(ch.values.get("fantasy.bloom", 0) or 0)
    if k > 0:
        for part in ("head", "body"):
            mat = scene.materials.get("skin_" + part)
            if mat is not None and "base_color" in mat.maps:
                _tint(ch, scene, mat, part, k)


def _tint(ch, scene, mat, part, k):
    from .kernels import LUT
    from .sculpt import step
    from .skin import _srgb, place, up

    t = scene.textures[mat.maps["base_color"]]
    rgb = np.array(t.data)
    size = rgb.shape[0]
    p = place(part, min(size, 1024))
    seed = int(ch.rng("bloom", 0).integers(1, 4000))
    y, z, ax = p.y, p.z, p.ax
    f1, f2, f3 = p.fbm(.5, seed), p.fbm(1.6, seed + 1), p.fbm(5.0, seed + 2)
    bell = lambda cx, cy, rx, ry, front=8.0: np.exp(-((ax - cx) / rx) ** 2 - ((y - cy) / ry) ** 2) * step(front - 2, front + 1, z)
    leaf = .48 + .45 * f1 + .32 * f2
    if part == "head":
        lip = step(-.6, 1.0, p.A["lip_s"])
        tip = step(7.6, 9.6, ax) * step(158, 164, y)  # the ends of the ears
        petal = .34 * bell(4.0, 161.4, 1.4, .6) + .42 * bell(3.0, 159.2, 1.5, .4) + .35 * bell(1.75, 160.0, .5, .6) + .50 * bell(0, 157.0, .95, .85, 13) + .30 * bell(4.7, 157.7, 1.5, 1.2) + .10 * lip + .75 * tip
        leaf = leaf + .48 * bell(4.9, 154.4, 1.6, 2.5, 6) + .75 * bell(6.4, 163.5, 1.7, 2.6, 3) + .35 * bell(0, 151.6, 1.4, .5, 10) + .5 * step(150, 146, y) + .40 * bell(3.0, 162.0, 1.9, .5) + .6 * step(168, 173, y)
    else:
        petal = (.75 * np.maximum(p.A["r_knuckle"], .45 * p.A["r_hand"]) if "r_knuckle" in p.A else 0 * y) + 0
        leaf = leaf + .30 * step(20, 60, p.t) * p.arm
    petal = np.clip(petal * (1 + .35 * f2 + .25 * f3), 0, 1.2) * k
    leaf = np.clip(leaf * (1 + .3 * f3), 0, 1.3) * k * (1 - np.clip(petal, 0, 1) * .8)
    P, L = [np.float32(up(np.float32(q), size))[..., None] for q in (petal, leaf)]
    c = LUT[rgb].astype(np.float32)
    Y = (c @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    c = Y + (c - Y) * (1 - .30 * L)
    c = c * np.exp(P * np.array([.02, -.34, -.05], np.float32) + L * np.array([-.30, .02, -.20], np.float32))
    t.data = np.uint8(_srgb(np.clip(c, 0, 1)) * 255 + .5)
