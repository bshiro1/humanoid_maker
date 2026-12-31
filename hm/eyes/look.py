"""Turns the eye controls, the age and the ancestry into concrete numbers for the left and the right eye."""
from __future__ import annotations

import numpy as np

from .. import registry
from . import colour, iris, pupil, sclera

MAGNIFY = 1.13  # the cornea shows the pupil this much larger than it is
SCLERA = {"black": (.0045, .004, .0045), "blood": (.30, .012, .010), "yellow": (.62, .40, .03), "blue": (.05, .16, .55), "green": (.07, .32, .06), "violet": (.20, .06, .42), "grey": (.20, .205, .21), "porcelain": (.86, .86, .85)}


def step(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def arc(mm):
    """Distance from the eye axis -> length along the surface."""
    return float(np.arcsin(min(mm / sclera.BALL, .99)) * sclera.BALL)


def colour_id(ch, right=False):
    """The colour preset in use: a natural one from ancestry when the control says auto."""
    v = ch.values
    c = v["eyes.color"]
    if c == "auto":
        c = colour.natural(ch.ancestry, ch.rng("eyes", "colour"))
    if right and v["eyes.right_color"] != "same":
        c = "right_custom" if v["eyes.right_color"] == "custom" else v["eyes.right_color"]
    return c


def eye_palette(ch, right=False):
    v = ch.values
    c = colour_id(ch, right)
    if c == "custom":
        pal = colour.custom(v["eyes.color_outer"], v["eyes.color_inner"], v["eyes.color_ring"])
    elif c == "right_custom":
        x = v["eyes.right_custom"]
        L, a, b = (float(q) for q in colour.lin_to_lab(np.array(registry.linear(x))))
        pal = colour.custom(x, x, x)
        pal = colour.palette((L, a, b), (L * .92, a, b * 1.05), abl_d=pal["abl_d"], pig_d=.0, exact=True)
    else:
        pal = colour.PRESETS[c][1]
    if c not in ("custom", "right_custom"):  # nobody has exactly the chart colour
        r = ch.rng("eyes", "tone")
        pal = colour.adjust(pal, .10 * float(np.clip(r.normal(), -1.5, 1.5)), .08 * float(np.clip(r.normal(), -1.5, 1.5)))
    return colour.adjust(pal, v["eyes.brightness"] + .06 * ch.aging, v["eyes.saturation"] - .12 * ch.aging, v["eyes.iris_depth"])


def on(ch, side, key="eyes.special_side"):
    """Does a one-sided effect belong to this eye?"""
    w = ch.values[key]
    return w == "both" or (w == "left") == (side == "l")


def look(ch, side):
    """Everything about one eye as plain numbers and colours."""
    v, r = ch.values, ch.rng("eyes", "form")
    right = side == "r"
    lin = lambda k: np.array(registry.linear(v["eyes." + k]))
    old, sp = min(ch.aging, 1.0), on(ch, side)
    j = np.clip(r.standard_normal(6), -1.8, 1.8)
    size = v["eyes.iris_size"]
    wide = 11.72 + .20 * j[0] + 1.30 * size
    d = 3.75 - .85 * old + .25 * j[1]
    p = v["eyes.pupil_size"] + (.6 if right else -.6) * v["eyes.pupil_difference"]
    p = min(max(p, -1.0), 1.0)
    d = d + (7.9 - d) * p ** 1.0 if p > 0 else d + (1.5 - d) * -p
    d = min(d, wide - 2.0)
    q = {
        "palette": eye_palette(ch, right), "colour": colour_id(ch, right), "wide": wide, "rx": arc(wide / 2) + .05, "ry": arc(wide / 2 * (.952 + .008 * j[2])) + .02, "root": wide / 2 + .14, "pupil": d / 2, "shape": v["eyes.pupil_shape"] if sp else "round",
        "limbal": v["eyes.limbal_ring"] * (1 - .40 * old), "soft": 1.0 + .10 * j[3] + .25 * old, "central": v["eyes.central"], "central_colour": lin("central_color"),
        "sector": v["eyes.sector"] if on(ch, side, "eyes.sector_side") else 0.0, "sector_angle": v["eyes.sector_angle"], "sector_colour": lin("sector_color"), "freckles": v["eyes.freckles"],
        "pupil_colour": lin("pupil_color"), "contact": v["eyes.contact"] if sp else "none", "contact_colour": lin("contact_color"), "artificial": v["eyes.artificial"] if sp else "none", "artificial_colour": lin("artificial_color"),
        "cataract": v["eyes.cataract"] if sp else 0.0, "cloud": max(v["eyes.blind"], .22 * v["eyes.dull"]) if sp else 0.0, "glow": v["eyes.glow"] if sp else 0.0, "glow_colour": lin("glow_color") if v["eyes.glow_color"] else None, "glow_part": v["eyes.glow_part"],
        "arcus": min(v["eyes.arcus"] + .62 * step(56, 92, ch.age) * float(np.clip(.65 + .35 * j[4], .1, 1.2)), 1.0), "blood_spot": v["eyes.blood_spot"] if sp else 0.0, "dull": v["eyes.dull"] if sp else 0.0, "wet": v["eyes.wetness"],
    }
    if q["glow_colour"] is None:  # the colour of the iris, as light
        c = np.array(q["artificial_colour"] if q["artificial"] not in ("none", "glass") else colour.average(q["palette"], q["central"]), float)
        q["glow_colour"] = (c / max(c.max(), 1e-3)) ** 1.35
    dark = float(ch.ancestry[3] + .35 * ch.ancestry[0])
    q["white"] = dict(veins=v["eyes.veins"], redness=min(v["eyes.redness"] + .03 + .05 * old + .10 * v["eyes.tears"] + .12 * v["eyes.tear_tracks"], 1.0), yellowing=v["eyes.yellowing"] * .62 + .06 * dark, age=min(old + .10 * dark, 1.1),
                      spots=min(v["eyes.brown_patches"] + .26 * dark * float(np.clip(.6 + .5 * j[5], 0, 1.2)), 1.0))
    s = v["eyes.sclera"]
    q["sclera"] = None if s == "natural" else tuple(lin("sclera_color")) if s == "custom" else SCLERA[s]
    machine = q["artificial"] not in ("none", "glass") and v["eyes.artificial"] == "camera"
    if machine and s == "natural":  # round the lens lies a dark shell, not the white of an eye
        q["sclera"] = (.012, .0125, .0135)
    cold = v.get("fantasy.shading", 0) > .3 or v.get("fantasy.newt_face", 0) > .3 or v.get("fantasy.shell_face", 0) > .3  # no red corners on water people and aliens
    q["flesh"] = "none" if machine else "dark" if cold or v.get("fantasy.skin") in ("fur", "scales", "fine_scales") and v.get("fantasy.skin_area") in ("all", "face") and v.get("fantasy.skin_amount", 0) > .5 else "human"
    return q


def structure_args(ch, look):
    """Arguments for iris.structure that decide the pattern (not the colour)."""
    v, r = ch.values, ch.rng("eyes", "pattern")
    seed = int(v["eyes.pattern_seed"]) or int(r.integers(1, 2 ** 31))
    j = np.random.default_rng(seed).uniform(-1, 1, 5)
    c = lambda x: float(np.clip(x, 0, 1))
    return dict(seed=seed, crypts=c(v["eyes.crypts"] + .18 * j[0]), furrows=c(v["eyes.furrows"] + .25 * j[1]), wavy=c(v["eyes.waves"] + .20 * j[2]), detail=v["eyes.iris_detail"], cover=float(look["palette"]["abl_d"]), nodules=v["eyes.nodules"],
                collarette=float(.29 + .03 * j[3]), bundles=c(.5 + .35 * j[4]))


def mean_colour(ch, side="l"):
    """Average linear RGB of an iris, for flat colours in the low poly tier."""
    q = look(ch, side)
    if q["artificial"] not in ("none", "glass"):
        return tuple(float(x) for x in q["artificial_colour"])
    if q["contact"] in ("white_out", "mesh", "zombie"):
        return (.6, .6, .58)
    if q["contact"] == "black_out":
        return (.006, .005, .005)
    if q["contact"] not in ("none", "circle"):
        return tuple(float(x) for x in {"wolf": (.55, .30, .03), "reptile": (.30, .40, .03), "vampire": (.45, .015, .012), "flame": (.75, .20, .01)}.get(q["contact"], q["contact_colour"]))
    c = np.array(colour.average(q["palette"], q["central"]))
    if q["cloud"]:
        c = c + (np.array([.45, .49, .52]) - c) * .8 * q["cloud"]
    return tuple(float(x) for x in c)


__all__ = ["look", "structure_args", "mean_colour", "on", "MAGNIFY", "iris", "pupil"]
