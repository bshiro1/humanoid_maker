"""Original superhero and science fiction suits. Regions with "glow" are light strips (strength of the light)."""
from __future__ import annotations

from . import lines as ln
from .make import item
from .suit_kit import *


# ---------------------------------------------------------------- heroes
@item
def hero_suit_classic():
    """Petrol blue and marigold: a kite on the chest, pale flanks, pointed gauntlets and boots."""
    g = suit("hero_suit_classic", "Hero suit, classic", "stretch", "#164a5c", "#d99a2b", ("superhero", "comic", "costume", "action", "tight"), [("light", "stretch", "#ece6d8", 3)], neck_mm=16)
    panel(g, "flank", [("s", 1.245, .066), ("s", 1.10, .070), ("s", 1.03, .050), ("s", 1.03, -.018), ("s", 1.10, -.020), ("s", 1.245, -.030)], "light", inside=("s", 1.12, .02))
    panel(g, "kite", both([("f", 0, 1.375), ("f", .062, 1.335), ("f", .100, 1.300), ("f", .050, 1.240), ("f", 0, 1.165)]), "light", inside=("f", .02, 1.29), height=.0017, mirror=False, strokes=CORD)
    panel(g, "core", both([("f", 0, 1.350), ("f", .045, 1.318), ("f", .070, 1.296), ("f", .035, 1.248), ("f", 0, 1.200)]), "trim", inside=("f", .02, 1.29), height=.0024, mirror=False, strokes=CORD)
    panel(g, "yoke", both([("b", 0, 1.400), ("b", .070, 1.375), ("b", .120, 1.330), ("b", .055, 1.270), ("b", 0, 1.170)]), "light", inside=("b", .02, 1.33), mirror=False)
    belt(g)
    borders(g)
    return g


@item
def hero_suit_dark():
    """Charcoal with glossy muscle panels and one violet slash from the shoulder to the hip."""
    g = suit("hero_suit_dark", "Hero suit, dark", "neoprene", "#33363e", "#101115", ("superhero", "vigilante", "night", "costume", "action", "tight"), [("panel", "vinyl", "#101115", 2), ("slash", "vinyl", "#6d45b8", 3)], collar=(1.452, 1.478, 1.494), neck_mm=34, thick=.0016)
    bd = g.bd
    panel(g, "chest", [("f", .022, 1.345), ("f", .070, 1.362), ("f", .128, 1.330), ("f", .132, 1.275), ("f", .080, 1.236), ("f", .022, 1.246)], "panel", height=.0030)
    for i, (a, b, w) in enumerate(((1.212, 1.166, .058), (1.154, 1.108, .054), (1.096, 1.050, .050))):
        panel(g, f"abs{i}", [("f", .012, a), ("f", w, a + .006), ("f", w - .004, b + .006), ("f", .012, b)], "panel", height=.0026)
    panel(g, "side", [("s", 1.225, .040), ("s", 1.10, .052), ("s", 1.03, .040), ("s", 1.03, -.014), ("s", 1.10, -.016), ("s", 1.215, -.012)], "panel", inside=("s", 1.12, .02), height=.0024)
    panel(g, "blade", [("b", .024, 1.372), ("b", .098, 1.372), ("b", .112, 1.300), ("b", .050, 1.215), ("b", .024, 1.215)], "panel", height=.0026)
    panel(g, "thigh", [("leg", .735, -28), ("leg", .735, 55), ("leg", .575, 34), ("leg", .545, 0), ("leg", .575, -30)], "panel", inside=("leg", .64, 5), height=.0028)
    panel(g, "upperarm", [("arm", .18, -60), ("arm", .18, 60), ("arm", .72, 42), ("arm", .80, 0), ("arm", .72, -42)], "panel", inside=("arm", .45, 0), height=.0026)
    strip(g, "slash", poly(bd, [("f", -.095, 1.385), ("f", -.02, 1.235), ("f", .060, 1.040), ("f", .105, .955)], closed=False), 15, "slash", height=.0038, mirror=False)
    belt(g, "panel", height=.0042)
    borders(g, "panel", glove=(1.18, 1.36, 1.46, 1.36), boot=(.430, .345, .330, .345), height=.0030, strokes=TAPE)
    return g


@item
def hero_suit_light():
    """Ivory with coral sunrise panels and thin gold cords."""
    g = suit("hero_suit_light", "Hero suit, light", "stretch", "#e9e5da", "#c79a3c", ("superhero", "bright", "costume", "action", "tight"), [("panel", "stretch", "#d8573f", 3), ("gold", "satin", "#c79a3c", 2)], neck_mm=14, cut="any")
    bd = g.bd
    g.seam("sun", ln.sym(bd, [("f", 0, 1.262), ("f", .045, 1.285), ("f", .095, 1.330), ("f", .135, 1.392), ("t", .150, -.012), ("b", .125, 1.390), ("b", .080, 1.330), ("b", .040, 1.255), ("b", 0, 1.200)]), cut=False, strokes=CORD)
    g.fill([bd.spot("f", .03, 1.34), bd.spot("b", .03, 1.36), bd.spot("t", .10, -.014)], walls=["sun", "neck_band_in"], name="sun", region="panel")
    for i, (x0, y0, x1, y1) in enumerate(((0, 1.262, 0, 1.392), (.045, 1.285, .034, 1.400), (.095, 1.330, .060, 1.418))):
        if i:
            strip(g, f"ray{i}", poly(bd, [("f", x0, y0), ("f", x1, y1)], closed=False), 5, "gold", height=.0022, clean=False)
    panel(g, "side", [("s", 1.235, .040), ("s", 1.12, .050), ("s", 1.00, .052), ("s", .86, .030), ("s", .70, .002), ("s", .86, -.022), ("s", 1.00, -.020), ("s", 1.12, -.006), ("s", 1.235, -.004)], "panel", inside=("s", 1.0, .015), strokes=CORD)
    strip(g, "hip", bd.through([("f", 0, .925), ("f", .045, .945), ("f", .095, .985), ("s", 1.045, .055), ("s", 1.055, .01), ("s", 1.045, -.03), ("b", .080, 1.000), ("b", .035, .965), ("b", 0, .950)]), 13, "gold", height=.0030)
    borders(g, "panel", glove=(1.24, 1.44, 1.50, 1.44), boot=(.405, .325, .300, .325), height=.0022)
    return g


@item
def hero_suit_armored():
    """Dark ripstop under matt olive plates with burnt orange edges."""
    g = suit("hero_suit_armored", "Hero suit, armoured", "ripstop", "#26292d", "#1b1d20", ("superhero", "armour", "plates", "costume", "action", "soldier"), [("plate", "plastic", "#59624f", 2), ("accent", "plastic", "#c4622a", 3), ("flex", "rubber", "#17181a", 0)], collar=(1.452, 1.478, 1.494), neck_mm=30, thick=.0018, folds=1.0)
    bd = g.bd
    panel(g, "belly", both([("f", 0, 1.222), ("f", .080, 1.222), ("f", .092, 1.150), ("f", .078, 1.040), ("f", 0, 1.030)]), "flex", inside=("f", .02, 1.12), mirror=False, height=.0024, strokes=TAPE)
    plate(g, "breast", [("f", .010, 1.372), ("f", .060, 1.392), ("f", .120, 1.362), ("f", .140, 1.300), ("f", .108, 1.246), ("f", .040, 1.232), ("f", .010, 1.240)], height=.0085)
    plate(g, "mark", both([("f", 0, 1.345), ("f", .020, 1.318), ("f", 0, 1.268)]), "accent", inside=("f", 0, 1.315), height=.0105, mirror=False)
    for i, (a, b, w) in enumerate(((1.204, 1.164, .056), (1.152, 1.112, .052), (1.100, 1.062, .046))):
        plate(g, f"abs{i}", [("f", .007, a), ("f", w, a + .004), ("f", w - .006, b + .005), ("f", .007, b)], height=.0062)
    plate(g, "rib", [("s", 1.215, .060), ("s", 1.130, .072), ("s", 1.085, .055), ("s", 1.100, .005), ("s", 1.190, .008)], inside=("s", 1.15, .036), height=.0060)
    plate(g, "backplate", [("b", .016, 1.390), ("b", .090, 1.385), ("b", .122, 1.330), ("b", .086, 1.240), ("b", .016, 1.215)], height=.0080)
    for i, y in enumerate((1.190, 1.150, 1.110, 1.070)):
        plate(g, f"spine{i}", both([("b", 0, y), ("b", .026, y - .004), ("b", .020, y - .030), ("b", 0, y - .034)]), inside=("b", 0, y - .017), height=.0070, mirror=False)
    plate(g, "shoulder", [("arm", .02, -62), ("arm", -.02, 0), ("arm", .02, 62), ("arm", .34, 55), ("arm", .44, 0), ("arm", .34, -55)], inside=("arm", .2, 0), height=.0100)
    strip(g, "edge", poly(bd, [("arm", .385, -52), ("arm", .48, 0), ("arm", .385, 52)], closed=False), 7, "accent", height=.0072)
    plate(g, "forearm", [("arm", 1.20, -46), ("arm", 1.12, 0), ("arm", 1.20, 46), ("arm", 1.78, 40), ("arm", 1.84, 0), ("arm", 1.78, -40)], inside=("arm", 1.5, 0), height=.0085)
    plate(g, "thigh", [("leg", .745, -8), ("leg", .755, 62), ("leg", .600, 50), ("leg", .565, 15), ("leg", .600, -22)], inside=("leg", .66, 20), height=.0085)
    plate(g, "knee", [("leg", .520, -38), ("leg", .535, 0), ("leg", .520, 38), ("leg", .455, 34), ("leg", .430, 0), ("leg", .455, -34)], "accent", inside=("leg", .48, 0), height=.0095)
    plate(g, "shin", [("leg", .415, -42), ("leg", .405, 0), ("leg", .415, 42), ("leg", .200, 36), ("leg", .170, 0), ("leg", .200, -36)], inside=("leg", .30, 0), height=.0080)
    belt(g, "flex", height=.0060)
    plate(g, "buckle", both([("f", 0, 1.024), ("f", .030, 1.022), ("f", .024, .980), ("f", 0, .974)]), "accent", inside=("f", 0, 1.0), height=.0095, mirror=False)
    ribs(g, ["belly"], .012, .0014)
    return g


# ---------------------------------------------------------------- science fiction
@item
def scifi_suit_pilot():
    """Flight suit with harness, neck ring, knee pads and small lights."""
    g = suit("scifi_suit_pilot", "Star pilot suit", "twill", "#48525c", "#2a2e33", ("sci-fi", "space", "pilot", "astronaut", "flight suit"), [("panel", "ripstop", "#d8d3c6", 2), ("orange", "nylon", "#d2632a", 3), ("strap", "webbing", "#1f2226", 0), ("light", "gloss_plastic", "#8fe9ff", 0), ("pad", "rubber", "#23262a", 0)], collar=(1.440, 1.466, 1.482), neck_mm=20, thick=.0020, folds=1.7, strokes=PLAIN)
    g.regions[next(i for i, r in enumerate(g.regions) if r["name"] == "light")]["glow"] = 3.0
    bd = g.bd
    g.seam("yoke", ln.sym(bd, [("f", 0, 1.300), ("f", .070, 1.300), ("f", .140, 1.318), ("f", .172, 1.360), ("t", .182, -.012), ("b", .150, 1.350), ("b", .080, 1.325), ("b", 0, 1.325)]), cut=False, strokes=PLAIN)
    g.fill([bd.spot("f", .05, 1.36), bd.spot("b", .05, 1.38), bd.spot("t", .11, -.014)], walls=["yoke", "neck_band_in"], name="yoke", region="panel")
    strip(g, "stripe", poly(bd, [("arm", .10, 0), ("arm", .60, 0), ("arm", 1.00, 0), ("arm", 1.50, 0), ("arm", 1.80, 0)], closed=False), 26, "orange", height=.0021, clean=False, strokes=None)
    strip(g, "legstripe", bd.through([("s", y, z) for y, z in ((.90, .012), (.80, .004), (.60, -.004), (.40, -.022), (.25, -.040), (.14, -.046))]), 26, "orange", height=.0021, clean=False)
    strip(g, "harness", bd.through([("b", .040, 1.030), ("b", .050, 1.20), ("b", .072, 1.38), ("t", .092, -.012), ("f", .088, 1.39), ("f", .070, 1.27), ("f", .062, 1.15), ("f", .058, 1.03)]), 24, "strap", height=.0046, strokes=[dict(kind="run", d=9.5), dict(kind="run", d=-9.5)], clean=False)
    strip(g, "chest_strap", bd.through([("f", -.074, 1.235), ("f", 0, 1.232), ("f", .074, 1.235)]), 22, "strap", height=.0052, mirror=False, clean=False)
    plate(g, "box", both([("f", 0, 1.262), ("f", .034, 1.260), ("f", .034, 1.204), ("f", 0, 1.202)]), "pad", inside=("f", 0, 1.232), height=.0140, mirror=False)
    strip(g, "lamp", poly(bd, [("f", -.020, 1.246), ("f", .020, 1.246)], closed=False), 6, "light", height=.0152, mirror=False)
    strip(g, "arm_lamp", around(bd, "arm", (.52, 0), (.52, 90), (.52, 180), (.52, 270)), 9, "light", height=.0034)
    belt(g, "strap", height=.0056)
    panel(g, "knee", [("leg", .550, -40), ("leg", .558, 0), ("leg", .550, 40), ("leg", .420, 38), ("leg", .405, 0), ("leg", .420, -38)], "pad", inside=("leg", .48, 0), height=.0046, strokes=PLAIN)
    panel(g, "pocket", [("leg", .700, 52), ("leg", .700, 118), ("leg", .585, 118), ("leg", .585, 52)], 0, inside=("leg", .64, 85), height=.0042, strokes=PLAIN)
    ribs(g, ["knee"], .014, .0013)
    return g


@item
def scifi_suit_medic():
    """White and sea green with a line of light like a pulse."""
    g = suit("scifi_suit_medic", "Station medic suit", "stretch", "#e6e8e6", "#2f8f82", ("sci-fi", "space", "medic", "doctor", "nurse", "clean"), [("panel", "neoprene", "#2f8f82", 2), ("grey", "pique", "#8d969a", 3), ("light", "gloss_plastic", "#9dffd8", 0)], collar=(1.450, 1.476, 1.492), neck_mm=30, thick=.0016, folds=.8)
    g.regions[next(i for i, r in enumerate(g.regions) if r["name"] == "light")]["glow"] = 2.5
    bd = g.bd
    g.seam("yoke", ln.sym(bd, [("f", 0, 1.330), ("f", .060, 1.338), ("f", .125, 1.365), ("t", .172, .0), ("t", .176, -.022), ("b", .120, 1.372), ("b", .060, 1.355), ("b", 0, 1.345)]), cut=False, strokes=FLAT)
    g.fill([bd.spot("f", .05, 1.385), bd.spot("b", .05, 1.405), bd.spot("t", .11, -.014)], walls=["yoke", "neck_band_in"], name="yoke", region="panel", height=.0022)
    panel(g, "flank", [("s", 1.235, .052), ("s", 1.10, .062), ("s", .98, .060), ("s", .80, .030), ("s", .62, .010), ("s", .62, -.026), ("s", .80, -.026), ("s", .98, -.024), ("s", 1.10, -.012), ("s", 1.235, -.014)], "grey", inside=("s", 1.0, .02))
    strip(g, "pulse", poly(bd, [("f", -.120, 1.275), ("f", -.045, 1.275), ("f", -.028, 1.302), ("f", -.004, 1.235), ("f", .018, 1.312), ("f", .034, 1.275), ("f", .120, 1.275)], closed=False, corner=.003), 6, "light", height=.0030, mirror=False)
    strip(g, "arm_lamp", around(bd, "arm", (.56, 0), (.56, 90), (.56, 180), (.56, 270)), 8, "light", height=.0028)
    panel(g, "armband", [("arm", .66, -50), ("arm", .66, 50), ("arm", .92, 46), ("arm", .92, -46)], "panel", inside=("arm", .79, 0), height=.0026)
    belt(g, "panel", height=.0034)
    borders(g, "panel", glove=(1.50, 1.50, 1.50, 1.50), boot=(.290, .290, .290, .290), height=.0024, strokes=FLAT)
    return g


@item
def scifi_suit_stealth():
    """Matt black with ribbed joints and very thin dim lines."""
    g = suit("scifi_suit_stealth", "Stealth suit", "neoprene", "#23272c", "#131517", ("sci-fi", "spy", "stealth", "infiltrator", "cyberpunk", "ninja", "tight"), [("panel", "ripstop", "#3b434b", 2), ("flex", "rubber", "#121314", 0), ("light", "gloss_plastic", "#d8412f", 3)], collar=(1.464, 1.488, 1.504), neck_mm=42, thick=.0017, folds=.7, strokes=TAPE)
    g.regions[next(i for i, r in enumerate(g.regions) if r["name"] == "light")]["glow"] = 1.2
    bd = g.bd
    panel(g, "waist", both([("f", 0, 1.180), ("f", .070, 1.195), ("f", .098, 1.130), ("f", .076, 1.045), ("f", 0, 1.035)]), "flex", inside=("f", .02, 1.12), mirror=False, height=.0022, strokes=TAPE)
    panel(g, "loin", both([("b", 0, 1.190), ("b", .060, 1.170), ("b", .078, 1.110), ("b", .060, 1.050), ("b", 0, 1.040)]), "flex", inside=("b", .02, 1.12), mirror=False, height=.0022, strokes=TAPE)
    panel(g, "chest", [("f", .012, 1.372), ("f", .055, 1.385), ("f", .125, 1.350), ("f", .138, 1.290), ("f", .085, 1.222), ("f", .012, 1.205)], "panel", height=.0036, strokes=TAPE)
    panel(g, "blade", [("b", .016, 1.385), ("b", .090, 1.380), ("b", .118, 1.310), ("b", .070, 1.215), ("b", .016, 1.215)], "panel", height=.0036, strokes=TAPE)
    panel(g, "thigh", [("leg", .760, 20), ("leg", .740, 120), ("leg", .570, 100), ("leg", .555, 40)], "panel", inside=("leg", .65, 70), height=.0034, strokes=TAPE)
    panel(g, "knee", [("leg", .540, -55), ("leg", .540, 55), ("leg", .420, 50), ("leg", .420, -50)], "flex", inside=("leg", .48, 0), height=.0030, strokes=TAPE)
    panel(g, "elbow", [("arm", .82, 215), ("arm", .82, 325), ("arm", 1.20, 320), ("arm", 1.20, 220)], "flex", inside=("arm", 1.0, 270), height=.0030, strokes=TAPE)
    panel(g, "deltoid", [("arm", .06, -55), ("arm", .06, 55), ("arm", .50, 48), ("arm", .62, 0), ("arm", .50, -48)], "panel", inside=("arm", .3, 0), height=.0034, strokes=TAPE)
    panel(g, "shin", [("leg", .400, -40), ("leg", .400, 60), ("leg", .180, 50), ("leg", .180, -30)], "panel", inside=("leg", .29, 10), height=.0034, strokes=TAPE)
    strip(g, "line_leg", bd.through([("s", y, z) for y, z in ((1.02, .018), (.92, .006), (.80, -.006), (.66, -.012))]), 5, "light", height=.0030)
    strip(g, "line_chest", poly(bd, [("f", .030, 1.352), ("f", .062, 1.362), ("f", .108, 1.336)], closed=False), 5, "light", height=.0044)
    strip(g, "line_arm", poly(bd, [("arm", 1.28, 0), ("arm", 1.72, 0)], closed=False), 5, "light", height=.0030)
    ribs(g, ["waist", "loin", "knee"], .0105, .0014)
    ribs(g, ["elbow"], .0085, .0012, axis=0)
    belt(g, "panel", height=.0038)
    borders(g, "trim", glove=(1.76, 1.76, 1.76, 1.76), boot=(.150, .150, .150, .150), height=.0024, strokes=TAPE)
    return g


@item
def scifi_suit_exo():
    """Work suit with rails along the limbs, caps on the joints and strong light strips."""
    g = suit("scifi_suit_exo", "Exo suit", "cordura", "#3a3f45", "#1c1e21", ("sci-fi", "space", "exoskeleton", "engineer", "robot", "mech", "cyberpunk"), [("plate", "plastic", "#c9ccc8", 2), ("rail", "brushed_gold", "#7e858b", 0), ("light", "gloss_plastic", "#5fd0ff", 3), ("flex", "rubber", "#17181a", 0)], collar=(1.446, 1.472, 1.488), neck_mm=26, thick=.0020, folds=1.1)
    g.regions[next(i for i, r in enumerate(g.regions) if r["name"] == "light")]["glow"] = 4.0
    g.regions[next(i for i, r in enumerate(g.regions) if r["name"] == "rail")]["fabric"] = "polished_metal"
    bd = g.bd
    panel(g, "belly", both([("f", 0, 1.205), ("f", .085, 1.215), ("f", .098, 1.140), ("f", .080, 1.045), ("f", 0, 1.035)]), "flex", inside=("f", .02, 1.12), mirror=False, height=.0026, strokes=TAPE)
    plate(g, "breast", both([("f", 0, 1.345), ("f", .030, 1.385), ("f", .095, 1.385), ("f", .135, 1.320), ("f", .105, 1.240), ("f", .050, 1.215), ("f", 0, 1.215)]), inside=("f", .05, 1.30), height=.0095, mirror=False)
    strip(g, "heart", poly(bd, [("f", -.070, 1.312), ("f", -.022, 1.275), ("f", .022, 1.275), ("f", .070, 1.312)], closed=False), 9, "light", height=.0112, mirror=False)
    plate(g, "backplate", both([("b", 0, 1.400), ("b", .080, 1.390), ("b", .110, 1.320), ("b", .070, 1.215), ("b", 0, 1.205)]), inside=("b", .03, 1.31), height=.0120, mirror=False)
    strip(g, "spine", poly(bd, [("b", 0, 1.375), ("b", 0, 1.235)], closed=False), 10, "light", height=.0138, mirror=False)
    leg = bd.through([("s", y, z) for y, z in ((.98, .014), (.90, .006), (.80, .000), (.65, -.004), (.48, -.012), (.35, -.028), (.22, -.042), (.13, -.046))])
    strip(g, "leg_rail", leg, 24, "rail", height=.0100)
    strip(g, "leg_light", leg, 6, "light", height=.0112)
    arm = poly(bd, [("arm", .12, 0), ("arm", .55, 0), ("arm", 1.0, 0), ("arm", 1.45, 0), ("arm", 1.84, 0)], closed=False)
    strip(g, "arm_rail", arm, 20, "rail", height=.0090)
    strip(g, "arm_light", arm, 6, "light", height=.0102)
    disc(g, "hip", ("s", .955, .010), .036, height=.0150), disc(g, "knee", ("s", .475, -.012), .032, height=.0150)
    disc(g, "shoulder", ("arm", .10, 0), .034, height=.0140), disc(g, "elbow", ("arm", 1.0, 0), .026, height=.0130)
    for n, r in (("hip", .012), ("knee", .011), ("shoulder", .011), ("elbow", .009)):
        c = dict(hip=("s", .955, .010), knee=("s", .475, -.012), shoulder=("arm", .10, 0), elbow=("arm", 1.0, 0))[n]
        disc(g, n + "_bolt", c, r, "rail", height=.0170)
    for i, y in enumerate((.665, .300)):
        strip(g, f"cuff{i}", around(bd, "leg", (y, 0), (y, 90), (y, 180), (y, 270)), 34, "flex", height=.0060, clean=False)
    for i, u in enumerate((.55, 1.45)):
        strip(g, f"ring{i}", around(bd, "arm", (u, 0), (u, 90), (u, 180), (u, 270)), 26, "flex", height=.0050, clean=False)
    plate(g, "thigh", [("leg", .640, -30), ("leg", .640, 45), ("leg", .560, 36), ("leg", .545, 5), ("leg", .560, -26)], inside=("leg", .60, 5), height=.0080)
    plate(g, "shin", [("leg", .275, -40), ("leg", .275, 42), ("leg", .165, 34), ("leg", .150, 0), ("leg", .165, -34)], inside=("leg", .22, 0), height=.0080)
    belt(g, "flex", height=.0085)
    ribs(g, ["belly", "belt"], .012, .0014)
    return g
