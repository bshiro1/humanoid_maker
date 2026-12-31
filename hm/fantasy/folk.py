"""Faces of the small and the big peoples: dwarves, gnomes, halflings, giants and the children of orcs.

A face is a table of movements (centimetres) of named places on the average face (PLACES); creature._bend draws the smoothest movement through them.
_skull() then changes the case of the skull with the ears on it, which _bend leaves alone. Everything is written for the left side and repeated on the right.
The base heads are average modern people: without a table a dwarf is a man with a beard.
"""
from __future__ import annotations

import functools

import numpy as np

from . import creature
from . import sculpt as S

PLACES = {
    "top": (0, 168.5, 11.3), "forehead": (0, 165.5, 13.0), "forehead_side": (3.2, 166.0, 11.9), "temple": (5.0, 165.5, 9.8), "glabella": (0, 162.3, 13.87), "brow_in": (1.5, 162.4, 13.84), "brow_mid": (3.3, 162.7, 13.3), "brow_out": (5.0, 162.0, 11.9), "brow_end": (5.6, 162.6, 11.2),
    "root": (0, 161.0, 13.74), "bridge": (0, 159.6, 14.4), "bridge_side": (1.1, 159.4, 13.6), "ridge": (0, 158.6, 15.1), "ridge_side": (1.3, 158.6, 14.0), "nose_cheek": (2.2, 158.6, 13.0),
    "tip_top": (0, 157.75, 15.75), "tip": (0, 157.0, 16.01), "tip_low": (0, 156.25, 15.85), "nose_base": (0, 155.6, 14.95), "septum": (.18, 155.9, 15.0), "tip_side": (.80, 157.6, 15.3), "tip_edge": (1.05, 156.85, 15.45),
    "wing": (1.66, 156.5, 14.54), "wing_top": (1.5, 157.1, 14.2), "wing_low": (1.40, 156.0, 14.5), "crease": (1.95, 156.4, 13.5), "hole_front": (.62, 156.2, 15.55), "hole_back": (.85, 155.95, 14.5),
    "philtrum": (0, 154.8, 14.7), "lip_up": (0, 154.05, 14.84), "seam": (0, 153.4, 14.5), "lip_low": (0, 152.75, 14.76), "lip_up_side": (1.1, 154.1, 14.6), "lip_low_side": (1.1, 152.8, 14.45), "lip_up_out": (2.0, 154.1, 14.15), "lip_low_out": (1.9, 152.7, 13.95), "corner": (2.45, 153.35, 13.2),
    "lip_cheek": (2.6, 155.0, 13.5), "fold": (3.3, 156.3, 13.35), "cheek": (4.6, 157.3, 12.6), "cheekbone": (5.6, 157.6, 11.4), "cheek_side": (6.3, 157.0, 10.6), "cheek_low": (4.3, 154.4, 12.2), "mouth_side": (3.4, 151.9, 12.7),
    "under_lip": (0, 151.4, 14.16), "under_lip_side": (1.6, 151.4, 13.87), "chin": (0, 150.2, 14.24), "chin_low": (0, 149.1, 13.5), "chin_side": (1.7, 149.7, 13.6), "under_chin": (0, 148.2, 11.4), "jaw_front": (3.0, 150.2, 12.5), "jaw_side": (4.6, 151.2, 11.0),
    "jaw_back": (6.2, 153.5, 9.6), "jaw_angle": (5.6, 151.0, 7.0)}
# places that keep still on every face: eyeballs and lids, the inside of the head, the neck, the back
_ANCHORS = [(3.1, 160.4, 12.9), (1.72, 160.25, 12.7), (4.7, 160.5, 12.1), (3.1, 159.0, 12.75), (3.1, 161.7, 13.35), (3.1, 160.4, 9.0), (4.5, 148.6, 5.5), (2.4, 147.3, 8.0), (0, 146.6, 8.6), (7.3, 164.0, 4.0), (0, 175.0, 1.0), (5.5, 171.5, 0.0),
            (0, 153.0, 5.5), (0, 157.5, 6.5), (2.2, 153.0, 6.0), (0, 150.0, 7.0), (0, 161.0, 8.0), (0, 143.0, 6.0), (6.0, 143.0, 0.0), (7.5, 155.0, 0.0), (0, 160.0, -8.0)]

DWARF = {  # a low broad head like a boulder: shelf of a brow, a nose like a fist, wide cheekbones, a jaw as wide as the skull
    "top": (0, -.5, .1), "forehead": (0, -.3, .5), "forehead_side": (.2, -.3, .5), "glabella": (0, -.25, .75), "brow_in": (.1, -.35, 1.05), "brow_mid": (.2, -.30, 1.05), "brow_out": (.45, -.2, .85), "brow_end": (.5, -.1, .7),
    "root": (0, -.1, .45), "bridge": (0, 0, 1.15), "bridge_side": (.50, 0, .95), "ridge": (0, .05, 1.35), "ridge_side": (.60, 0, 1.0), "nose_cheek": (.50, 0, .35),
    "tip_top": (0, -.05, 1.40), "tip": (0, -.40, 1.45), "tip_low": (0, -.65, 1.25), "nose_base": (0, -.30, .45), "septum": (.06, -.45, .65), "tip_side": (.45, -.10, 1.30), "tip_edge": (.60, -.35, 1.25), "wing": (.80, -.15, .75), "wing_top": (.70, .05, .70), "wing_low": (.65, -.30, .65),
    "crease": (.80, -.10, .25), "hole_front": (.32, -.45, 1.0), "hole_back": (.40, -.32, .5), "philtrum": (0, -.15, .25), "lip_up": (0, -.10, .2), "seam": (0, -.05, .15), "lip_low": (0, -.05, .2), "lip_up_side": (.15, -.08, .2), "lip_low_side": (.15, -.05, .2), "lip_up_out": (.3, -.05, .1),
    "lip_low_out": (.3, 0, .1), "corner": (.45, -.05, .05), "lip_cheek": (.4, 0, .35), "fold": (.4, 0, .5), "cheek": (.50, .10, .75), "cheekbone": (.85, .10, .75), "cheek_side": (1.0, 0, .5), "cheek_low": (.55, -.05, .3), "mouth_side": (.6, -.1, .3), "under_lip": (0, -.1, .3), "under_lip_side": (.3, -.1, .3),
    "chin": (0, -.25, .85), "chin_low": (0, -.55, .8), "chin_side": (.65, -.45, .7), "under_chin": (0, -.4, .3), "jaw_front": (.9, -.45, .55), "jaw_side": (1.1, -.3, .4), "jaw_back": (1.15, -.1, .3), "jaw_angle": (1.2, -.3, .2)}
GNOME = {  # a long soft nose with a round end, cheeks like apples high under the eyes, a wide thin mouth close under the nose, hardly any chin
    "top": (0, .5, .5), "forehead": (0, .3, .55), "forehead_side": (.2, .3, .45), "glabella": (0, .1, .1), "brow_in": (.05, .2, .15), "brow_mid": (.1, .25, .3), "brow_out": (.15, .1, .25),
    "root": (0, 0, .05), "bridge": (0, 0, .75), "bridge_side": (.10, 0, .5), "ridge": (0, .05, 1.55), "ridge_side": (.18, 0, .95), "nose_cheek": (.10, .1, .25),
    "tip_top": (0, .05, 2.40), "tip": (0, -.35, 3.05), "tip_low": (0, -.80, 2.55), "nose_base": (0, .05, .70), "septum": (.05, -.20, 1.05), "tip_side": (.60, .05, 2.35), "tip_edge": (.75, -.25, 2.45), "wing": (.45, .10, 1.10), "wing_top": (.45, .20, 1.10), "wing_low": (.32, .0, 1.10),
    "crease": (.35, .15, .25), "hole_front": (.25, -.25, 1.8), "hole_back": (.18, .0, .75), "philtrum": (0, .30, .05), "lip_up": (0, .42, -.10), "seam": (0, .45, -.10), "lip_low": (0, .52, -.10), "lip_up_side": (.25, .42, -.10), "lip_low_side": (.25, .50, -.10), "lip_up_out": (.70, .42, -.15),
    "lip_low_out": (.70, .55, -.15), "corner": (1.05, .62, -.15), "lip_cheek": (.6, .4, .45), "fold": (.45, .45, .95), "cheek": (.25, .55, 1.25), "cheekbone": (.40, .45, .85), "cheek_side": (.35, .2, .4), "cheek_low": (.40, .3, .25), "mouth_side": (.4, .4, -.2), "under_lip": (0, .45, -.25), "under_lip_side": (.1, .45, -.25),
    "chin": (0, .55, .35), "chin_low": (0, .70, .15), "chin_side": (-.25, .65, .0), "under_chin": (0, .4, -.1), "jaw_front": (-.2, .55, -.2), "jaw_side": (-.1, .35, -.2), "jaw_back": (.1, .1, 0), "jaw_angle": (0, .2, 0)}
HALFLING = {  # a short nose, cheeks like apples, a small round chin: a face that has laughed for forty years
    "forehead": (0, 0, .15), "forehead_side": (.1, 0, .15), "glabella": (0, 0, -.1), "brow_in": (.1, .1, 0), "brow_mid": (.15, .15, .1), "brow_out": (.25, 0, .15),
    "root": (0, -.05, -.25), "bridge": (0, 0, -.25), "bridge_side": (.15, 0, .05), "ridge": (0, .15, -.15), "ridge_side": (.20, .1, .1), "nose_cheek": (.20, .1, .2),
    "tip_top": (0, .30, .15), "tip": (0, .40, .30), "tip_low": (0, .35, .30), "nose_base": (0, .30, .10), "septum": (.04, .32, .15), "tip_side": (.25, .30, .20), "tip_edge": (.30, .32, .25), "wing": (.25, .30, .15), "wing_top": (.22, .28, .15), "wing_low": (.20, .28, .15),
    "crease": (.25, .25, .05), "hole_front": (.12, .35, .25), "hole_back": (.12, .28, .10), "philtrum": (0, .15, .05), "lip_up": (0, .10, 0), "seam": (0, .10, 0), "lip_low": (0, .12, 0), "lip_up_out": (.25, .12, 0), "lip_low_out": (.25, .15, 0), "corner": (.42, .20, .02),
    "lip_cheek": (.40, .1, .35), "fold": (.45, .1, .75), "cheek": (.45, .25, 1.05), "cheekbone": (.60, .15, .75), "cheek_side": (.65, 0, .4), "cheek_low": (.70, .1, .55), "mouth_side": (.5, .2, .2), "under_lip": (0, .2, -.1), "under_lip_side": (.1, .2, 0),
    "chin": (0, .45, .15), "chin_low": (0, .60, .05), "chin_side": (-.05, .5, .05), "under_chin": (0, .1, .3), "jaw_front": (.25, .35, .1), "jaw_side": (.5, .2, .1), "jaw_back": (.6, .05, .1), "jaw_angle": (.5, 0, .1)}
GIANT = {  # bones that never stopped growing: brow, nose, lips and chin are heavy and long under a small skull
    "top": (0, -.7, -.7), "forehead": (0, -.5, -.1), "forehead_side": (-.1, -.5, 0), "glabella": (0, -.3, .75), "brow_in": (.1, -.35, 1.10), "brow_mid": (.2, -.25, 1.15), "brow_out": (.4, -.15, .95), "brow_end": (.35, 0, .6),
    "root": (0, -.15, .30), "bridge": (0, -.1, .95), "bridge_side": (.35, -.1, .75), "ridge": (0, -.2, 1.15), "ridge_side": (.45, -.2, .85), "nose_cheek": (.35, -.1, .30),
    "tip_top": (0, -.45, 1.10), "tip": (0, -.85, 1.25), "tip_low": (0, -1.10, 1.05), "nose_base": (0, -.80, .45), "septum": (.08, -.90, .60), "tip_side": (.40, -.50, 1.05), "tip_edge": (.55, -.80, 1.05), "wing": (.70, -.65, .65), "wing_top": (.60, -.45, .60), "wing_low": (.60, -.80, .60),
    "crease": (.70, -.55, .25), "hole_front": (.30, -.92, .9), "hole_back": (.35, -.82, .5), "philtrum": (0, -1.05, .60), "lip_up": (0, -1.10, .65), "seam": (0, -1.10, .50), "lip_low": (0, -1.25, .85), "lip_up_side": (.2, -1.10, .60), "lip_low_side": (.2, -1.25, .75), "lip_up_out": (.45, -1.10, .45),
    "lip_low_out": (.45, -1.25, .50), "corner": (.65, -1.15, .25), "lip_cheek": (.5, -.7, .5), "fold": (.35, -.4, .45), "cheek": (.35, -.1, .55), "cheekbone": (.65, .05, .65), "cheek_side": (.55, -.1, .35), "cheek_low": (.15, -.6, .05), "mouth_side": (.5, -1.2, .4), "under_lip": (0, -1.5, .75), "under_lip_side": (.3, -1.5, .7),
    "chin": (0, -1.85, 1.35), "chin_low": (0, -2.25, 1.15), "chin_side": (.75, -2.05, 1.05), "under_chin": (0, -1.7, .4), "jaw_front": (.85, -1.7, .7), "jaw_side": (.90, -1.2, .4), "jaw_back": (.75, -.5, .2), "jaw_angle": (.85, -.9, .1)}
ORC = {  # a low broad nose, a lower jaw that stands in front of the upper one and is wide enough to carry tusks
    "top": (0, -.4, -.7), "forehead": (0, -.2, -.3), "forehead_side": (.1, -.2, -.2), "glabella": (0, -.25, .55), "brow_in": (.1, -.35, .90), "brow_mid": (.2, -.25, 1.0), "brow_out": (.45, -.15, .80), "brow_end": (.4, 0, .55),
    "root": (0, -.1, .10), "bridge": (0, 0, .20), "bridge_side": (.45, 0, .55), "ridge": (0, .05, .05), "ridge_side": (.65, .05, .60), "nose_cheek": (.55, 0, .35),
    "tip_top": (0, .05, .05), "tip": (0, .05, .15), "tip_low": (0, -.05, .25), "nose_base": (0, -.10, .40), "septum": (.12, -.05, .35), "tip_side": (.45, .05, .30), "tip_edge": (.60, .05, .40), "wing": (1.0, .15, .55), "wing_top": (.90, .35, .50), "wing_low": (.80, -.05, .55),
    "crease": (1.0, .05, .15), "hole_front": (.40, .05, .30), "hole_back": (.45, .0, .45), "philtrum": (0, -.20, .60), "lip_up": (0, -.30, .55), "seam": (0, -.30, .60), "lip_low": (0, -.25, 1.00), "lip_up_side": (.3, -.28, .55), "lip_low_side": (.3, -.22, 1.00), "lip_up_out": (.65, -.25, .55),
    "lip_low_out": (.65, -.20, .90), "corner": (.95, -.35, .35), "lip_cheek": (.7, -.1, .6), "fold": (.6, 0, .55), "cheek": (.5, .1, .65), "cheekbone": (.85, .15, .70), "cheek_side": (.9, 0, .4), "cheek_low": (.55, -.1, .25), "mouth_side": (.95, -.4, .75), "under_lip": (0, -.35, 1.15), "under_lip_side": (.55, -.35, 1.15),
    "chin": (0, -.55, 1.55), "chin_low": (0, -.95, 1.45), "chin_side": (1.0, -.8, 1.30), "under_chin": (0, -.7, .5), "jaw_front": (1.25, -.75, 1.0), "jaw_side": (1.35, -.5, .7), "jaw_back": (1.15, -.15, .35), "jaw_angle": (1.35, -.5, .3)}


def _face(table):
    P = [(PLACES[n], tuple(np.add(PLACES[n], d))) for n, d in table.items()]
    return creature._bend(P + [(q, q) for q in _ANCHORS])


def _skull(side=0.0, high=0.0, low=0.0, back=0.0, crown=0.0):
    """Centimetres: `side` the head grows wider with the ears on it, `high` the crown rises (or sinks), `low` the forehead runs back, `back` the back of the head grows, `crown` the upper half grows wider"""
    X, ears, inside, head = S._points()
    x, y, z = X.T
    ax, sgn = np.abs(x), np.sign(x)
    on = (head | ears) * S.step(145.5, 153.0, y) * S.step(-9.5, -4.5, z + 1.2 * np.maximum(y - 152, 0))
    d = np.zeros_like(X)
    face = S.step(4.9, 7.4, ax)  # nothing reaches the eyes
    over = S.step(163.0, 168.0, y)
    d[:, 0] = on * sgn * (side * ((1 - over) * face + over * np.minimum(ax / 7.4, 1)) + crown * over * ax / 7.0)
    t = S.step(163.0, 175.0, y)
    d[:, 1] = on * high * t
    d[:, 2] = on * (-low * t * S.step(-8, 6, z) - back * S.step(4, -7, z) * S.step(153.0, 160.0, y))
    d[inside] = 0
    return d


def _woman(table):
    """The same people as a woman: brow, corners of the jaw and chin keep a part of their weight, the mouth does not hang"""
    out = {}
    for n, (x, y, z) in table.items():
        if n == "glabella" or n.startswith("brow"):
            out[n] = (.6 * x, .3 * y + .12, .35 * z)
        elif n.startswith(("jaw", "chin", "under_chin")):
            out[n] = (.25 * x - (.18 if n in ("jaw_front", "jaw_side", "jaw_angle", "chin_side") else 0), .5 * y, .6 * z)
        elif n in ("mouth_side", "corner", "lip_cheek", "cheek_low"):
            out[n] = (.45 * x, .3 * y, .7 * z)
        elif n in ("root", "bridge", "ridge", "bridge_side", "ridge_side"):
            out[n] = (.6 * x, y, .6 * z)
        else:
            out[n] = (.8 * x, .8 * y, .85 * z)
    return out


@functools.lru_cache(maxsize=8)
def _whole(kind):
    m, line = S._move, S._line
    if kind == "dwarf_f":
        return _face(_woman(DWARF)) + _skull(.60, -.8, .1, .3)
    if kind == "giant_f":
        return _face(_woman(GIANT)) + _skull(.05, -1.1, .4, -.1) + line([(4.4, 157.5, 12.3), (5.9, 158.0, 10.3), (7.0, 159.2, 7.4)], .55, 1.2, .5)
    if kind == "orc_f":
        return _face(_woman(ORC)) + _skull(.35, -.7, .5, .2)
    if kind == "dwarf":
        return _face(DWARF) + _skull(.75, -.9, .1, .3)
    if kind == "gnome":  # the round end of the nose is a ball of its own, set off by a soft waist
        return _face(GNOME) + _skull(.35, .7, 0, .2, .35)
    if kind == "halfling":
        return _face(HALFLING) + _skull(.40, -.2, 0, .1)
    if kind == "giant":
        return _face(GIANT) + _skull(.10, -1.4, .7, -.2) + line([(4.4, 157.5, 12.3), (5.9, 158.0, 10.3), (7.0, 159.2, 7.4)], .55, 1.2, .5)
    return _face(ORC) + _skull(.65, -1.0, .9, .2)


_DARK = ("identity.african", "identity.asian", "identity.south_asian", "identity.middle_eastern", "identity.latin")
_HAIR = {"ginger": "dark_brown", "auburn": "dark_brown", "brown": "soft_black", "chestnut": "dark_brown", "ash_brown": "soft_black", "ash_blond": "dark_brown", "dark_brown": "soft_black", "soft_black": "black"}
_STYLE = {"long_men": "long_locs", "slick_back": "cornrows_long", "receding_long": "short_locs", "double_braids": "box_braids", "crown_braid": "cornrows_long", "single_braid": "cornrows_long", "messy_medium": "short_locs", "bedhead": "short_twists", "messy_bun": "afro_puff", "low_bun": "bantu_knots"}
_EYES = {"blue_grey": "dark_brown", "grey": "dark_brown", "grey_green": "brown", "hazel_green": "brown", "hazel": "brown", "light_brown": "brown", "brown": "dark_brown"}


def kin(race, values, out):
    """Hair and eyes that go with the ancestry somebody chose: a dwarf from the south is not a redhead with blue eyes. `out`: what the race asks for."""
    if race not in ("dwarf", "halfling", "gnome", "giant"):
        return out
    dark, fair = sum(float(values.get(k) or 0) for k in _DARK), float(values.get("identity.european") or 0)
    if dark <= fair:
        return out
    for k, m in (("hair.color", _HAIR), ("eyes.color", _EYES)):
        if out.get(k) in m:
            out[k] = m[out[k]]
    if float(values.get("identity.african") or 0) > .5 * dark:
        out["hair.texture"] = "coily" if race != "halfling" else "curly"
        if race != "halfling" and out.get("hair.style") in _STYLE:
            out["hair.style"] = _STYLE[out["hair.style"]]
        if "freckles.amount" in out:
            out["freckles.amount"] *= .3
    return out


def dwarf_face():
    """A broad low head: heavy brow, big fleshy nose, wide cheekbones and a massive jaw"""
    return _whole("dwarf").copy()


def gnome_face():
    """A long soft nose with a round end, apple cheeks high under the eyes, a wide thin mouth and a small chin"""
    return _whole("gnome").copy()


def halfling_face():
    """Round cheeks, a short nose, a small round chin"""
    return _whole("halfling").copy()


def giant_face():
    """Coarse bones: heavy brow, thick nose, a long upper lip and a long massive chin under a small skull"""
    return _whole("giant").copy()


def dwarf_face_f():
    return _whole("dwarf_f")


def giant_face_f():
    return _whole("giant_f")


def orc_face_f():
    return _whole("orc_f")


def orc_face():
    """A low skull, a broad flat nose and a heavy lower jaw in front of the upper one"""
    return _whole("orc").copy()
