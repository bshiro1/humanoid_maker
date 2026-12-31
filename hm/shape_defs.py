"""Definitions of every geometric slider.

Coordinates are template centimetres (Y up, +Z front, +X the character's left). Only the left side is written down;
`mirror=True` (the default) repeats an operation on the right. Movements are millimetres at slider value +1.
`S(id, label, ops, ...)`:
  plus   short description of +1        minus  short description of -1
  natural  0..1, how much of the edit is replaced by its closest match in the space of real scanned faces
"""
from __future__ import annotations

SLIDERS: list[dict] = []


def S(id, label, ops, plus="", minus="", lo=-1.0, hi=1.0, natural=0.5, space="head", aliases=(), tip="", neg=None, group=None, uneven=False):
    SLIDERS.append(dict(id=id, label=label, ops=ops, plus=plus, minus=minus, min=lo, max=hi, natural=natural, space=space,
                        aliases=list(aliases), tip=tip, neg=neg, group=group or id.split(".")[0], uneven=uneven))


MASTERS: dict[str, dict] = {}  # simple controls that move several fine ones: id -> {fine id: amount at +1}


def M(id, label, adds, plus="", minus="", lo=-1.0, hi=1.0, aliases=(), tip="", group=None, less=None):
    """A master slider. `less` gives other amounts for the minus direction (written for -1)."""
    MASTERS[id] = dict(label=label, adds=adds, less=less, plus=plus, minus=minus, min=lo, max=hi, aliases=list(aliases), tip=tip, group=group or id.split(".")[0])


# ---- operations
def move(at, r, d, **k):
    return dict(op="move", at=at, r=r, d=d, **k)


def scale(at, r, s, **k):
    return dict(op="scale", at=at, r=r, s=s, **k)


def rot(at, r, axis, deg, **k):
    return dict(op="rot", at=at, r=r, axis=axis, deg=deg, **k)


def puff(at, r, mm, **k):
    return dict(op="puff", at=at, r=r, mm=mm, **k)


def expr(w):
    return dict(op="expr", w=w)


def line(pts, r, mm, **k):
    """A ridge (mm > 0) or groove along a line of points on the skin; r = half width in cm."""
    return dict(op="line", pts=pts, r=(r, r, r), mm=mm, **k)


def bones(w):
    return dict(op="bones", w=w)


def girth(bone, t0, t1, amount, **k):
    return dict(op="girth", bone=bone, t0=t0, t1=t1, amount=amount, **k)


C = dict(mirror=False)  # central feature
EYE = (3.1, 160.4, 11.3)
NOSE = dict(only="nose")
LIPS = dict(only="lips")

# ================================================================= head and face as a whole
S("head.size", "Head size", [scale((0, 153, 3), (30, 24, 30), (.10, .10, .10), whole_head=True, **C)], "larger", "smaller", natural=0,
  tip="Scales the whole head, eyes and teeth included. Useful for stylised proportions.")
S("head.width", "Head width", [scale((0, 160, 4), (16, 17, 18), (.085, 0, 0), **C)], "wider", "narrower", aliases=["wide head", "narrow head"])
S("head.height", "Head height", [scale((0, 158, 4), (16, 17, 18), (0, .07, 0), above=158, **C)], "taller skull", "lower skull")
S("head.depth", "Head depth", [scale((0, 160, 4), (16, 17, 18), (0, 0, .08), behind=6, **C)], "deeper back of head", "flatter back of head",
  aliases=["back of head", "occiput"])
S("head.crown", "Crown shape", [move((0, 171, 1), (8, 7, 9), (0, 9, 0), **C)], "pointed crown", "flat crown")
S("face.length", "Face length", [scale((0, 160, 11), (13, 17, 12), (0, .10, 0), below=160.5, front=2, jaw=True, **C)], "longer", "shorter",
  aliases=["long face", "short face"])
S("face.width", "Face width", [scale((0, 156, 9), (12, 13, 11), (.085, 0, 0), front=1, **C)], "wider", "narrower",
  aliases=["wide face", "narrow face", "slim face"])
S("face.fullness", "Face fullness", [puff((5.2, 153.8, 9.8), (4.6, 5.2, 5.2), 5.2), puff((3.6, 149.6, 9.5), (4, 3.2, 5), 3.6), puff((4.3, 155.6, 12), (3, 3, 3), 2.2)],
  "chubby", "lean", aliases=["chubby", "face fat", "lean face", "baby face"])
S("face.gaunt", "Gauntness", [line([(6.4, 156.2, 8.4), (5.4, 154.6, 10.0), (4.4, 152.8, 11.2)], 3.7, -5.4), puff((6.8, 161.6, 8.6), (3.4, 4.2, 4.2), -3.4), move((3.0, 158.3, 13), (1.9, 1.1, 1.7), (0, 0, -1.8)), puff((5.8, 158.1, 11), (1.9, 1.4, 2.4), 1.4),
  puff((4.4, 148.6, 8.0), (3.4, 2.6, 3.6), -2.6)], "hollow and bony", "", lo=0, natural=0, aliases=["gaunt", "hollow", "skeletal", "starved", "bony"])
S("face.profile", "Profile depth", [move((0, 157, 14), (7, 9, 7), (0, 0, 7), **C)], "projecting mid-face", "flat mid-face", aliases=["flat face", "convex profile"])
S("face.heart", "Heart shape", [scale((0, 163, 9), (10, 7, 10), (.055, 0, 0), **C), scale((0, 150, 10), (9, 6.5, 9), (-.13, 0, 0), jaw=True, **C)],
  "wide brow, narrow chin", "narrow brow, wide jaw", aliases=["heart-shaped face", "triangular face", "pear face"])

# ================================================================= forehead and brow bone
S("forehead.height", "Forehead height", [move((0, 167, 10), (10, 6, 9), (0, 9, 0), **C)], "taller", "shorter")
S("forehead.width", "Forehead width", [scale((0, 165, 8), (11, 6, 9), (.09, 0, 0), **C)], "wider", "narrower")
S("forehead.slope", "Forehead slope", [move((0, 167.5, 11), (9, 5.6, 7), (0, 0, 9), **C)], "upright", "sloping back")
S("forehead.bulge", "Forehead bulge", [puff((0, 165.2, 13), (6.4, 4.0, 5.5), 3.6, **C)], "rounded", "flat")
S("brow_ridge.size", "Brow ridge", [move((2.6, 162.0, 13.4), (3.6, 2.1, 2.6), (0, -.5, 4.0)), move((0, 161.9, 13.8), (1.8, 1.9, 2), (0, 0, 2.0), **C)], "heavy brow bone", "smooth brow",
  aliases=["heavy brow", "neanderthal", "strong brow"])
S("brow_ridge.height", "Brow bone height", [move((3.2, 161.9, 13), (4.2, 1.9, 3), (0, 4.2, 0))], "higher", "lower", aliases=["low brow", "high brow"])
S("brow_ridge.inner", "Inner brow height", [expr({"browInnerUp": .55})], "raised, worried", "lowered, stern", neg=[expr({"browDownLeft": .5, "browDownRight": .5})],
  natural=0, aliases=["worried brow", "stern brow", "angry brow"])
S("brow_ridge.outer", "Outer brow height", [expr({"browOuterUpLeft": .6, "browOuterUpRight": .6})], "arched", "drooping",
  neg=[move((5.0, 161.7, 12), (2.2, 1.9, 2.2), (0, -3.6, -.4))], natural=0)
S("glabella.depth", "Between the brows", [move((0, 161.7, 13.8), (1.5, 1.7, 1.6), (0, 0, 3.0), **C)], "full", "hollow")
S("temples.fullness", "Temples", [puff((6.9, 162, 8.6), (3.6, 4.4, 4.6), 5.2)], "full", "hollow")

# ================================================================= eyes
S("eyes.size", "Eye size", [scale(EYE, (3.0, 2.3, 3.2), (.17, .17, .10), eye=True)], "larger", "smaller", aliases=["big eyes", "small eyes", "doe eyes"], natural=.25)
S("eyes.spacing", "Eye spacing", [move(EYE, (3.4, 2.8, 3.6), (3.4, 0, 0), eye=True, keep_mid=True)], "far apart", "close together",
  aliases=["wide-set eyes", "close-set eyes"], natural=.25)
S("eyes.height", "Eye height", [move(EYE, (3.8, 3.0, 4), (0, 4.6, 0), eye=True)], "higher", "lower", natural=.25)
S("eyes.depth", "Eye depth", [move((3.1, 160.4, 12.4), (3.2, 2.3, 3.2), (0, 0, 3.6), eye=True), move((3.1, 158.7, 12.2), (3.0, 1.9, 3.0), (0, 0, 1.7))], "prominent", "deep-set", aliases=["deep-set eyes", "bulging eyes", "sunken eyes"], natural=.25)
S("eyes.width", "Eye width", [scale((3.1, 160.1, 12.2), (2.6, 1.5, 2.4), (.20, 0, 0))], "longer opening", "shorter opening", natural=.2)
S("eyes.opening", "Eye opening", [expr({"eyeWideLeft": .75, "eyeWideRight": .75})], "wide open", "half closed", neg=[expr({"eyeBlinkLeft": .32, "eyeBlinkRight": .32})], natural=0,
  aliases=["sleepy eyes", "wide eyes", "bedroom eyes", "tired eyes"])
S("eyes.tilt", "Eye tilt", [rot((3.1, 160.15, 12.3), (2.9, 1.9, 2.8), (0, 0, 1), 11)], "outer corner up", "outer corner down", natural=.15,
  aliases=["cat eyes", "upturned eyes", "downturned eyes", "canthal tilt", "fox eyes"])
S("eyes.inner_corner", "Inner corner height", [move((1.85, 160.0, 12.5), (.95, .85, 1.1), (0, 2.4, 0))], "up", "down", natural=0)
S("eyes.outer_corner", "Outer corner height", [move((4.45, 160.15, 11.9), (1.7, 1.45, 1.8), (0, 3.0, 0))], "up", "down", natural=0)
S("eyes.inner_length", "Inner corner length", [move((1.8, 159.95, 12.5), (.8, .6, .9), (-1.3, -.35, .2))], "long, pointed", "short, round", natural=0)
S("eyelids.fold_height", "Eyelid fold height", [], "high crease, much lid shows", "low crease close to the lashes", natural=0, aliases=["double eyelid", "crease", "eyelid crease", "lid crease", "crease height"],
  tip="How far above the lashes the fold of the upper lid lies. 0 follows sex, ancestry and the face seed.")
S("eyelids.fold_depth", "Eyelid fold depth", [], "deep, sharp fold", "no fold at all (monolid)", natural=0, aliases=["monolid", "single eyelid", "crease depth", "smooth eyelid"])
S("eyelids.platform", "Eyelid platform", [], "flat, tight against the eye", "rounded, puffy", natural=0, aliases=["lid platform", "puffy eyelids", "swollen lids"], tip="The strip of lid between the lashes and the fold.")
S("eyelids.hollow", "Hollow above the fold", [], "hollow, sunken upper lid", "full, no hollow", natural=0, aliases=["upper lid hollow", "sulcus", "sunken eyelids", "full upper lids"])
S("eyelids.fold_taper", "Eyelid fold direction", [], "runs parallel to the lashes", "meets the lashes at the nose", natural=0, aliases=["parallel crease", "tapered crease"])
S("eyelids.hood", "Hooded lids", [], "skin hangs over the lid", "open, sculpted", natural=0, aliases=["hooded eyes", "heavy lids", "droopy eyelids"])
S("eyelids.outer_hood", "Outer hood", [], "outer lid falls over", "lifted", natural=0, aliases=["drooping outer lids"])
S("eyelids.epicanthic", "Epicanthic fold", [move((1.75, 160.25, 12.7), (.95, .95, 1.1), (1.9, -2.2, 1.5)), move((1.75, 161.0, 12.7), (1.0, .95, 1.1), (.7, -1.0, .8))], "covers inner corner", "none", natural=0, lo=0,
  aliases=["epicanthus", "east asian eyes", "inner eye fold", "mongolian fold"])
S("eyelids.upper_shape", "Upper lid curve", [move((3.9, 160.6, 12.6), (1.0, .7, 1.2), (0, 1.5, 0)), move((2.4, 160.6, 12.7), (.8, .7, 1), (0, -1.0, 0))], "peaks outward", "peaks inward", natural=0)
S("eyelids.lower_height", "Lower lid height", [expr({"eyeSquintLeft": .45, "eyeSquintRight": .45})], "raised", "drooping, more white", neg=[move((3.2, 159.7, 12.6), (1.6, .8, 1.3), (.1, -1.15, -.1))],
  natural=0, aliases=["sanpaku"])
S("eyelids.lower_fullness", "Lower lid roll", [move((3.1, 159.45, 12.9), (1.6, .42, 1.0), (0, .1, 1.35))], "puffy roll", "flat", natural=0, aliases=["aegyo sal"])
S("eyelids.thickness", "Lid thickness", [move((3.1, 160.75, 12.9), (1.9, .55, .9), (0, 0, 1.3)), move((3.1, 159.75, 12.9), (1.9, .4, .9), (0, 0, .8))], "thick", "thin", natural=0)
S("under_eyes.bags", "Eye bags", [move((3.1, 158.75, 13.0), (1.7, .72, 1.2), (0, -.35, 2.5)), move((3.0, 158.0, 13.1), (1.9, .5, 1.1), (0, 0, -.9))], "puffy", "smooth", neg=[move((3.0, 158.1, 13.1), (2.3, .9, 1.6), (0, 0, .9))],
  natural=0, aliases=["eye bags", "puffy eyes", "tired"])
S("under_eyes.trough", "Tear trough", [line([(1.85, 159.25, 12.9), (2.35, 158.55, 13.1), (3.2, 157.95, 13.1)], .62, -2.2)], "deep hollow", "filled", neg=[move((2.5, 158.4, 13.0), (1.9, 1.2, 1.6), (0, 0, 1.1))], natural=0, aliases=["tear trough", "sunken under-eyes"])
S("eyeballs.size", "Eyeball size", [scale(EYE, (1.9, 1.9, 1.9), (.10, .10, .10), eyeball=True)], "larger", "smaller", natural=0, tip="Real eyeballs barely vary. Use small values for realistic people.")

# ================================================================= nose
S("nose.size", "Nose size", [scale((0, 157.4, 13.2), (3.4, 4.0, 4.6), (.16, .10, .20), **NOSE, **C)], "larger", "smaller", aliases=["big nose", "small nose", "button nose"])
S("nose.width", "Nose width", [scale((0, 156.6, 13.6), (3.3, 3.2, 4), (.24, 0, 0), **NOSE, **C)], "wider", "narrower", aliases=["wide nose", "narrow nose"])
S("nose.length", "Nose length", [move((0, 156.2, 14.6), (3.0, 2.9, 4), (0, -4.4, 0), **C)], "longer", "shorter")
S("nose.projection", "Nose projection", [move((0, 157.0, 16), (2.4, 2.9, 3.4), (0, 0, 5.2), **C)], "sticks out", "flat", aliases=["flat nose", "long nose"])
S("nose.bridge_width", "Bridge width", [scale((0, 159.2, 13.9), (1.9, 2.2, 2.2), (.32, 0, 0), **C)], "wide", "thin")
S("nose.bridge_height", "Bridge height", [move((0, 159.6, 14.4), (1.5, 1.9, 1.9), (0, 0, 3.4), **C)], "high bridge", "low bridge", aliases=["low bridge", "high bridge"])
S("nose.bridge_curve", "Bridge curve", [move((0, 158.8, 15), (1.3, 1.25, 1.9), (0, 0, 2.6), **C)], "humped", "scooped", aliases=["hooked nose", "aquiline", "roman nose", "ski-slope nose", "hump"])
S("nose.root", "Nose root", [move((0, 160.7, 13.7), (1.6, 1.15, 1.6), (0, 0, 3.0), **C)], "shallow, greek", "deep notch", aliases=["greek nose", "nasion"])
S("nose.tip_size", "Tip size", [scale((0, 156.9, 15.2), (1.7, 1.45, 1.8), (.26, .20, .18), **C)], "bulbous", "fine", aliases=["bulbous nose"])
S("nose.tip_height", "Tip angle", [rot((0, 157.4, 14.2), (1.9, 1.9, 2.5), (1, 0, 0), -13, pivot=(0, 157.4, 13.4), **C)], "turned up", "drooping", aliases=["upturned nose", "droopy nose"])
S("nose.tip_projection", "Tip projection", [move((0, 156.9, 16), (1.25, 1.2, 1.7), (0, 0, 3.0), **C)], "pointed", "blunt", aliases=["pointy nose"])
S("nose.tip_cleft", "Tip cleft", [move((0, 156.8, 16.2), (.34, .9, 1.1), (0, 0, -2.0), **C)], "split tip", "", lo=0, natural=0)
S("nose.nostril_width", "Nostril flare", [move((1.75, 156.1, 14.1), (1.0, 1.05, 1.7), (2.6, 0, 0))], "flared", "pinched", aliases=["flared nostrils"])
S("nose.nostril_height", "Nostril height", [move((1.55, 155.95, 14.2), (1.0, .85, 1.5), (0, 2.3, 0))], "high", "low")
S("nose.nostril_size", "Nostril size", [scale((.85, 155.75, 14.6), (.75, .55, 1.1), (.30, .10, .30))], "large", "small", natural=0)
S("nose.septum", "Septum", [move((0, 155.75, 15), (.62, .75, 1.3), (0, -2.0, .3), **C)], "hangs low", "hidden", natural=0)
S("nose.base_height", "Nose height", [move((0, 157, 14.5), (3, 3.4, 4), (0, 3.4, 0), **C)], "higher", "lower")
S("nose.crooked", "Crooked nose", [move((0, 157.9, 15.2), (1.7, 1.7, 2.2), (5.0, 0, 0), **C)], "bends left", "bends right", natural=0, aliases=["broken nose", "bent nose"])
S("nose.broken", "Boxer's nose", [move((0, 158.7, 15), (1.4, 1.1, 1.8), (1.6, 0, -2.0), **C), scale((0, 158.6, 14.2), (1.7, 1.2, 2), (.24, 0, 0), **C), move((0, 156.6, 16), (1.6, 1.3, 2), (-1.1, -.6, -2.2), **C)],
  "flattened by old breaks", "", lo=0, natural=0, aliases=["boxer nose", "fighter"])

# ================================================================= cheeks
S("cheekbones.prominence", "Cheekbones", [move((5.7, 158.1, 11.6), (2.5, 1.7, 2.6), (1.7, .2, 3.0))], "prominent", "flat", aliases=["high cheekbones", "strong cheekbones"])
S("cheekbones.height", "Cheekbone height", [move((5.6, 158, 11.4), (2.9, 2.4, 3), (0, 4.2, 0))], "high", "low")
S("cheekbones.width", "Cheekbone width", [move((6.6, 158.2, 9.6), (2.6, 2.4, 3.2), (3.6, 0, 0))], "wide", "narrow")
S("cheeks.fullness", "Cheek fullness", [puff((4.7, 154.8, 11.2), (3.5, 3.6, 3.8), 4.4)], "full", "flat", aliases=["chubby cheeks", "round cheeks"])
S("cheeks.hollow", "Cheek hollows", [line([(6.4, 156.2, 8.6), (5.6, 154.9, 9.9), (4.7, 153.5, 11.1)], 3.1, -4.0)], "sunken", "", lo=0, natural=0, aliases=["sunken cheeks", "hollow cheeks", "model cheeks"])
S("cheeks.apple", "Apple cheeks", [move((3.7, 156.8, 13.2), (2.2, 1.8, 2.2), (.4, .3, 3.5))], "round apples", "flat")
S("cheeks.smile_line", "Smile lines", [line([(1.86, 157.0, 13.5), (2.28, 156.44, 13.4), (2.74, 155.6, 13.25), (3.10, 154.64, 13.1), (3.36, 153.7, 12.95), (3.46, 152.85, 12.7), (3.42, 152.2, 12.5)], .40, -1.05),  # a crease, and the cheek that hangs over it. As deep as the cheek is high it was a ditch with two banks
  line([(2.62, 157.2, 13.1), (3.10, 156.7, 13.0), (3.58, 155.85, 12.9), (3.98, 154.8, 12.6), (4.22, 153.8, 12.3), (4.28, 152.9, 12.0)], 1.0, 1.9)], "deep folds", "smooth", natural=0,
  aliases=["nasolabial folds", "laugh lines"])
S("cheeks.dimples", "Dimples", [move((3.95, 153.6, 12.5), (.5, .6, .9), (0, 0, -3.2))], "dimples", "", lo=0, natural=0)
S("cheeks.jowls", "Jowls", [move((4.4, 150.5, 10.4), (2.0, 1.7, 2.8), (.9, -4.0, .8))], "sagging", "tight", natural=.2, aliases=["jowls", "sagging jaw"])

# ================================================================= mouth
S("mouth.width", "Mouth width", [scale((0, 153.2, 13.6), (4.3, 2.2, 3.2), (.23, 0, 0), **C)], "wide", "narrow", aliases=["wide mouth", "small mouth"], natural=.3)
S("mouth.height", "Mouth height", [move((0, 153.3, 14), (4.2, 2.3, 4), (0, 3.4, 0), teeth=True, **C)], "higher", "lower", natural=.25)
S("mouth.protrusion", "Mouth protrusion", [move((0, 153.3, 14.2), (3.6, 2.4, 3.4), (0, 0, 4.4), teeth=True, **C)], "pushed forward", "set back", natural=.25)
S("mouth.corners", "Mouth corners", [expr({"mouthSmileLeft": .24, "mouthSmileRight": .24})], "gentle smile", "downturned", neg=[expr({"mouthFrownLeft": .38, "mouthFrownRight": .38})], natural=0,
  aliases=["smiling", "frowning", "resting face"])
S("mouth.corner_depth", "Corner depth", [move((2.55, 153.2, 13.3), (.9, .85, 1.2), (0, 0, -1.5))], "tucked in", "flat", neg=[move((2.55, 153.2, 13.3), (1.1, 1.0, 1.4), (0, 0, .7))], natural=0)
S("mouth.shift", "Mouth sideways", [move((0, 153.2, 14), (3.6, 2.2, 3.4), (2.6, 0, 0), **C)], "to the left", "to the right", natural=0)
S("lips.fullness", "Lip fullness", [dict(op="lips", upper=1.2, lower=1.2)], "full", "thin", aliases=["full lips", "thin lips", "plump lips"], natural=0)
S("lips.upper", "Upper lip thickness", [dict(op="lips", upper=1.35, lower=0)], "thick", "thin", natural=0)
S("lips.lower", "Lower lip thickness", [dict(op="lips", upper=0, lower=1.3)], "thick", "thin", natural=0)
S("lips.upper_projection", "Upper lip projection", [move((0, 153.8, 14.7), (2.2, .85, 1.5), (0, 0, 2.4), **C)], "forward", "back", natural=0)
S("lips.lower_projection", "Lower lip projection", [move((0, 152.8, 14.6), (2.1, .85, 1.5), (0, 0, 2.4), **C)], "forward, pouting", "back", natural=0, aliases=["pout"])
S("lips.cupids_bow", "Cupid's bow", [move((.85, 154.1, 14.7), (.66, .55, 1.1), (0, 1.45, .3)), move((0, 154.05, 14.8), (.48, .5, 1.1), (0, -1.15, 0), **C)], "sharp M shape", "flat", natural=0)
S("lips.center_fullness", "Lip centre", [move((0, 153.45, 14.8), (.85, .55, 1), (0, -.7, .9), **C), move((0, 152.85, 14.7), (1.1, .55, 1), (0, -.3, .9), **C)], "full centre", "flat centre", natural=0)
S("lips.corner_taper", "Lip corners", [scale((1.95, 153.2, 13.9), (.9, .85, 1.2), (0, .5, .10))], "full corners", "tapered corners", natural=0)
S("lips.edge", "Lip edge", [dict(op="lip_edge", mm=.9)], "crisp rim", "soft", natural=0, aliases=["defined lips"])
S("philtrum.length", "Philtrum length", [move((0, 154.0, 14.6), (2.6, 1.2, 2), (0, -2.0, 0), **C), move((0, 155.6, 14.5), (1.8, .9, 2), (0, .6, 0), **C)], "long", "short", natural=.2)
S("philtrum.depth", "Philtrum depth", [move((0, 154.8, 14.6), (.36, .8, 1), (0, 0, -1.0), **C), move((.55, 154.75, 14.6), (.32, .8, 1), (0, 0, .6))], "deep groove", "flat", natural=0)

# ================================================================= jaw and chin
S("jaw.width", "Jaw width", [scale((0, 152, 8.5), (10, 5.2, 8), (.115, 0, 0), **C)], "wide", "narrow", aliases=["wide jaw", "strong jaw", "slim jaw"])
S("jaw.angle", "Jaw corners", [move((6.0, 151.9, 6.9), (3.2, 3.1, 4.2), (3.4, -2.2, -.8))], "square", "soft", aliases=["square jaw", "soft jaw", "gonial"], natural=.3)
S("jaw.height", "Jaw angle height", [move((6.2, 152.0, 7), (3.0, 3.2, 4), (0, 7.0, 0))], "high, steep", "low, flat")
S("jaw.definition", "Jawline", [line([(1.4, 147.7, 11.4), (2.8, 147.9, 9.9), (4.0, 148.5, 8.2), (5.2, 149.8, 6.6), (6.1, 151.4, 5.2)], 2.5, -4.2), line([(1.9, 149.4, 13.0), (3.2, 149.8, 11.4), (4.5, 150.5, 9.5), (5.7, 151.7, 7.9), (6.5, 153.1, 6.6)], 1.3, 1.3)], "chiselled", "soft", natural=0,
  aliases=["chiselled jaw", "sharp jawline", "weak jaw", "jawline"])
S("jaw.projection", "Lower jaw position", [move((0, 151, 13), (6.5, 3.4, 6.5), (0, 0, 5.4), jaw=True, **C)], "underbite", "overbite", aliases=["underbite", "overbite", "receding jaw"])
S("chin.height", "Chin height", [move((0, 149.2, 13), (3.7, 2.3, 4), (0, -5.0, 0), **C)], "long", "short", aliases=["long chin", "short chin"])
S("chin.width", "Chin width", [scale((0, 149.7, 12.8), (3.7, 2.2, 3.2), (.24, 0, 0), **C)], "wide", "narrow")
S("chin.projection", "Chin projection", [move((0, 149.9, 13.8), (2.9, 1.9, 2.8), (0, 0, 5.2), **C)], "strong", "receding", aliases=["weak chin", "strong chin", "receding chin"])
S("chin.shape", "Chin shape", [move((1.55, 149.3, 13.2), (1.2, 1.3, 1.7), (1.9, -1.0, .5)), move((0, 149.1, 13.8), (.9, 1.1, 1.5), (0, .9, -.5), **C)], "square", "pointed", aliases=["square chin", "pointy chin"])
S("chin.cleft", "Chin cleft", [move((0, 149.9, 14.2), (.45, 1.0, 1.2), (0, 0, -2.6), **C)], "cleft", "", lo=0, natural=0, aliases=["butt chin", "dimpled chin"])
S("chin.crease", "Chin crease", [move((0, 151.35, 14.1), (1.9, .6, 1.3), (0, 0, -2.6), **C)], "deep", "smooth", natural=0)
S("chin.double", "Double chin", [move((0, 147.9, 9.6), (4.4, 2.5, 4.2), (0, -7.5, 1.6), **C)], "double chin", "tight", natural=.2, aliases=["double chin"])

# ================================================================= ears
EAR = dict(only="ears")
S("ears.size", "Ear size", [scale((7.5, 157.4, 3.4), (4, 5, 4), (.12, .20, .20), **EAR)], "large", "small", natural=0, aliases=["big ears", "small ears"])
S("ears.angle", "Ear angle", [rot((7.3, 157.4, 4.2), (4, 5, 4.5), (0, 1, 0), 20, pivot=(7.2, 157.4, 4.6), **EAR)], "stick out", "pinned back", natural=0, aliases=["jug ears", "protruding ears"])
S("ears.height", "Ear height", [move((7.6, 157.4, 3.4), (3, 5, 4.5), (0, 6, 0), **EAR)], "higher", "lower", natural=0)
S("ears.position", "Ear position", [move((7.6, 157.4, 3.4), (3, 5, 4.5), (0, 0, 6), **EAR)], "forward", "back", natural=0)
S("ears.tilt", "Ear tilt", [rot((7.6, 157.4, 3.4), (4, 5, 4.5), (1, 0, 0), 11, **EAR)], "tilted back", "upright", natural=0)
S("ears.lobe", "Ear lobe", [scale((7.6, 155.4, 3.6), (1.6, 1.7, 1.7), (.25, .45, .30), pivot=(7.6, 156.1, 3.8), **EAR)], "long lobe", "small lobe", natural=0)
S("ears.top_width", "Ear top width", [scale((8.3, 159.2, 2.9), (2, 1.8, 2.4), (.05, .05, .30), **EAR)], "broad", "narrow", natural=0)
S("ears.pointed", "Pointed ears", [dict(op="elf", length=16.0)], "elf tip", "", lo=0, hi=1.5, natural=0, group="fantasy", aliases=["elf ears", "vulcan", "elven"])
S("ears.elf_length", "Long elf ears", [dict(op="elf", length=62.0)], "long elf ears", "", lo=0, hi=1.5, natural=0, group="fantasy", aliases=["long elf ears", "anime elf"])

# ================================================================= neck
S("neck.thickness", "Neck thickness", [dict(op="ring", y=(146.5, 139.0), soft=4.5, s=(.16, .16), maxx=8.5)], "thick", "thin", space="body", natural=.3, aliases=["bull neck", "slender neck"])
S("neck.length", "Neck length", [bones({"skel_neck": .15, "skel_head": .09})], "long", "short", space="body", natural=0)
S("neck.adams_apple", "Adam's apple", [move((0, 145.4, 8.0), (1.25, 1.5, 3), (0, 0, 4.4), **C)], "prominent", "", lo=0, natural=0, aliases=["larynx"])
S("neck.muscles", "Neck muscles", [move((2.6, 144.0, 6.2), (1.1, 4.2, 2.6), (.5, 0, 2.2)), move((1.3, 141.2, 6.8), (.8, 2.2, 2), (0, 0, 1.6))], "corded", "", lo=0, natural=0)
S("neck.trapezius", "Trapezius", [move((7.2, 143.0, -.5), (6.2, 4.4, 5), (.8, 9.5, 0))], "massive", "flat", space="body", natural=.2, aliases=["traps"])

# ================================================================= torso
S("shoulders.width", "Shoulder width", [bones({"skel_left_arm": .14, "skel_right_arm": .14})], "broad", "narrow", space="body", natural=0, aliases=["broad shoulders", "narrow shoulders"])
S("shoulders.slope", "Shoulder slope", [move((13.5, 140, 0), (9, 6.5, 8), (0, 9, 0))], "square", "sloping", space="body", natural=.2)
S("shoulders.muscle", "Shoulder muscle", [puff((19.6, 136.0, -.6), (6.5, 8.5, 7.5), 11)], "capped deltoids", "bony", space="body", natural=.2, aliases=["delts", "deltoids"])
S("chest.width", "Ribcage width", [dict(op="ring", y=(131, 112), soft=8, s=(.095, .02), torso=True)], "wide", "narrow", space="body", natural=.35)
S("chest.depth", "Ribcage depth", [dict(op="ring", y=(131, 112), soft=8, s=(.01, .12), torso=True)], "barrel chest", "flat", space="body", natural=.35, aliases=["barrel chest"])
S("chest.pecs", "Chest muscle", [puff((7.8, 124.8, 9.5), (9.5, 11.2, 8), 13, dome=1.3, under=.58), line([(2.4, 117.0, 16.2), (5.4, 115.4, 15.4), (9.6, 116.0, 13.4), (13.4, 119.8, 9.5)], 1.7, -5.0), line([(0, 133, 12.6), (0, 125, 15.4), (0, 118.5, 16.2)], 1.5, -4.0, **C)], "muscular", "flat", space="body", natural=.15, aliases=["pecs", "pectorals"],
  neg=[puff((7.8, 124.6, 9.5), (10.5, 12, 8.5), -9)])
S("chest.bust", "Bust size", [dict(op="bust", size=1.0)], "larger", "smaller", hi=1.5, space="body", natural=0, tip="Clothing always covers the chest on feminine bodies.")
S("chest.bust_height", "Bust height", [move((8.4, 122.5, 11), (7.2, 7.4, 7), (0, 11, 0))], "higher", "lower", space="body", natural=.1)
S("chest.collarbones", "Collarbones", [line([(2.2, 138.0, 8.2), (6.0, 139.0, 7.4), (10.5, 140.6, 4.8), (15.0, 140.8, 1.6)], 1.25, 6.5), puff((6.8, 141.8, 4.2), (4.8, 2.1, 3.4), -8), puff((7.6, 135.6, 9.0), (5.6, 2.2, 3.4), -3)], "visible", "covered", space="body", natural=0, aliases=["clavicle"],
  neg=[puff((7.0, 140.4, 5.6), (8.0, 3.4, 4.4), 5.5)])
S("back.lats", "Back width", [puff((14.2, 124, -4.0), (4.6, 9.5, 7.5), 13)], "V-shaped", "narrow", space="body", natural=.15, aliases=["lats", "v-taper"])
S("back.arch", "Lower back arch", [move((0, 105, -7), (17, 11, 10), (0, 0, 15), **C), move((0, 86, -9), (17, 10, 10), (0, 0, -9), **C), move((0, 104, 14), (17, 12, 9), (0, 0, 6), **C)], "arched", "flat", space="body", natural=.2)
S("back.hunch", "Hunched back", [move((0, 134, -8), (14, 12, 12), (0, -4, -20), **C)], "hunched", "", lo=0, space="body", natural=0, aliases=["hunchback", "kyphosis"])
S("waist.width", "Waist width", [dict(op="ring", y=(110, 101), soft=7.5, s=(.13, .05), torso=True)], "wide", "narrow", space="body", natural=.35, aliases=["slim waist", "hourglass"])
S("waist.depth", "Waist depth", [dict(op="ring", y=(110, 101), soft=7.5, s=(0, .14), torso=True)], "thick", "flat", space="body", natural=.35)
S("belly.size", "Belly", [move((0, 98.5, 11), (22, 25, 20), (0, -7, 27), dome=1.15, under=.60, **C), puff((0, 98.5, 8), (24, 21, 22), 15, dome=1.2, under=.66, **C), dict(op="ring", y=(106, 95), soft=8, s=(.045, 0), torso=True)], "big belly", "sunken", space="body", natural=.5, aliases=["beer belly", "pot belly", "gut", "flat stomach"],
  neg=[move((0, 100.5, 11), (17, 19, 18), (0, 0, -17), **C), puff((0, 101, 11), (17, 15, 18), -7, **C)])
S("belly.sag", "Belly sag", [puff((0, 94.0, 14), (18, 9.5, 12), 17, dome=1.1, under=.60, **C), move((0, 96, 13), (18, 10, 11), (0, -13, 4), **C), line([(0, 86.4, 13.4), (6.5, 87.0, 12.4), (11.6, 89.6, 10.0), (15.6, 94.0, 5.5)], 1.9, -8)], "hangs over", "", lo=0, space="body", natural=.1, aliases=["belly apron", "hanging belly"])
S("belly.pregnant", "Pregnancy", [move((0, 101, 12), (19, 26, 20), (0, -8, 84), dome=1.35, under=.66, **C), puff((0, 101, 12), (22, 25, 22), 20, dome=1.5, under=.7, **C)], "full term", "", lo=0, space="body", natural=0, aliases=["pregnant"])
S("belly.abs", "Abdominal muscle", [dict(op="abs", mm=6.0), line([(0, 119, 16), (0, 110, 16.2), (0, 102.5, 16.2)], 1.05, -3.6, **C), line([(7.6, 118, 14.8), (8.6, 109, 14.4), (8.4, 100, 14.2), (6.6, 92, 13.8)], 1.5, -4.0)], "six-pack", "", lo=0, space="body", natural=0, aliases=["six pack", "abs"])
S("waist.handles", "Love handles", [puff((14.0, 100.4, .5), (8, 8.5, 11), 15, dome=1.2, under=.62), line([(15.8, 94.4, 5.0), (16.6, 93.6, -.5), (14.2, 94.6, -6.0)], 1.8, -4)], "soft rolls", "trim", space="body", natural=.15, aliases=["love handles", "muffin top"],
  neg=[puff((14.0, 101.5, .5), (8, 10.5, 11), -7)])
S("hips.width", "Hip width", [dict(op="ring", y=(92, 82), soft=9, s=(.105, .02), legs=True)], "wide", "narrow", space="body", natural=.35, aliases=["wide hips", "curvy"])
S("hips.dips", "Hip shape", [puff((17.2, 88.0, .5), (5.0, 6.5, 8), 14)], "rounded", "dipped", space="body", natural=.1, neg=[puff((17.2, 88.0, .5), (5.0, 5.2, 7), -10), puff((18.6, 78.5, 0), (4.6, 6, 7), 4)], aliases=["hip dips"])
S("glutes.size", "Glutes", [puff((8.4, 86.5, -8.5), (11.5, 15, 11), 21, dome=1.5, under=.72)], "full", "flat", space="body", natural=.2, aliases=["buttocks", "bum"])
S("glutes.height", "Glute height", [move((8.0, 85.5, -9), (9, 8, 8), (0, 13, 0))], "lifted", "low", space="body", natural=.1)
S("torso.length", "Torso length", [bones({"skel_spine_1": .10, "skel_spine_2": .10, "skel_spine_3": .10})], "long", "short", space="body", natural=0)

# ================================================================= arms and hands
S("arms.length", "Arm length", [bones({"skel_{s}_elbow": .11, "skel_{s}_hand": .11})], "long", "short", space="body", natural=0)
S("arms.upper_length", "Upper arm length", [bones({"skel_{s}_elbow": .13})], "long", "short", space="body", natural=0)
S("arms.forearm_length", "Forearm length", [bones({"skel_{s}_hand": .13})], "long", "short", space="body", natural=0)
S("arms.upper_size", "Upper arm size", [girth(("arm", "elbow"), .12, .92, .23)], "thick", "thin", space="body", natural=.3)
S("arms.biceps", "Biceps", [puff((28.6, 127.0, 1.4), (6.6, 6.6, 4.4), 15, dome=1.2), line([(28.8, 131.8, -1.9), (32.4, 128.0, -2.2), (35.0, 124.9, -2.4)], 1.4, -4.0), line([(33.2, 122.0, 2.6), (34.6, 122.4, .6)], 1.4, -3.0)], "bulging", "flat", space="body", natural=0, aliases=["biceps"], neg=[puff((28.6, 127.0, 1.4), (6.6, 6.6, 4.4), -8)])
S("arms.triceps", "Triceps", [puff((26.5, 126.0, -5.6), (7.0, 7.0, 4.4), 14, dome=1.2), line([(21.9, 126.5, -1.9), (26.2, 122.5, -2.2), (30.2, 118.8, -2.5)], 1.4, -3.6)], "bulging", "flat", space="body", natural=0, neg=[puff((26.5, 126.0, -5.6), (7.0, 7.0, 4.4), -8)])
S("arms.forearm_size", "Forearm size", [girth(("elbow", "hand"), .15, .50, .24)], "thick", "thin", space="body", natural=.2, aliases=["popeye arms"])
S("arms.wrist_size", "Wrist size", [girth(("elbow", "hand"), .78, 1.08, .17)], "thick", "thin", space="body", natural=.2)
S("hands.size", "Hand size", [dict(op="hand", s=.13)], "large", "small", space="body", natural=0)
S("hands.finger_length", "Finger length", [bones({"skel_{s}_hand_%s_%d" % (f, k): .15 for f in ("index", "middle", "ring", "pinky") for k in (2, 3, 4)} | {"skel_{s}_hand_thumb_3": .13, "skel_{s}_hand_thumb_4": .13})],
  "long", "short", space="body", natural=0)
S("hands.finger_thickness", "Finger thickness", [dict(op="fingers", s=.17)], "thick", "slender", space="body", natural=0)

# ================================================================= legs and feet
S("legs.length", "Leg length", [bones({"skel_{s}_knee": .10, "skel_{s}_foot": .10})], "long", "short", space="body", natural=0, aliases=["long legs", "short legs"])
S("legs.thigh_length", "Thigh length", [bones({"skel_{s}_knee": .12})], "long", "short", space="body", natural=0)
S("legs.shin_length", "Shin length", [bones({"skel_{s}_foot": .12})], "long", "short", space="body", natural=0)
S("legs.thigh_size", "Thigh size", [girth(("leg", "knee"), .06, .86, .18)], "thick", "slim", space="body", natural=.3, aliases=["thick thighs", "thigh gap"])
S("legs.quads", "Thigh muscle", [puff((12.4, 66.5, 9.0), (6.2, 13, 5.5), 13), puff((11.0, 53.5, 6.0), (3, 4.5, 4), 7)], "muscular", "flat", space="body", natural=0, aliases=["quads"])
S("legs.knee_size", "Knee size", [girth(("leg", "knee"), .88, 1.10, .12)], "large", "small", space="body", natural=.2)
S("legs.calf_size", "Calf size", [girth(("knee", "foot"), .04, .66, .19)], "thick", "thin", space="body", natural=.3)
S("legs.calf_muscle", "Calf muscle", [puff((14.6, 33.0, -7.0), (4.6, 8.2, 4.5), 9)], "muscular", "flat", space="body", natural=0)
S("legs.ankle_size", "Ankle size", [girth(("knee", "foot"), .80, 1.0, .14)], "thick", "thin", space="body", natural=.2)
S("legs.bow", "Leg bow", [move((13.5, 46, -.8), (13, 32, 14), (24, 0, 0)), dict(op="joints", w={"{s}_knee": (24, 0, 0)})], "bow-legged", "knock-kneed", space="body", natural=0, aliases=["knock knees", "bow legs"])
S("feet.size", "Foot size", [dict(op="foot", s=(.05, .02, .12))], "large", "small", space="body", natural=0)
S("feet.width", "Foot width", [dict(op="foot", s=(.17, 0, 0))], "wide", "narrow", space="body", natural=0)

# ================================================================= teeth
S("teeth.size", "Tooth size", [dict(op="teeth", kind="size", amount=.14)], "large", "small", natural=0)
S("teeth.projection", "Teeth projection", [dict(op="teeth", kind="forward", amount=2.6)], "protruding", "set back", natural=0, aliases=["buck teeth"])
S("teeth.gap", "Front gap", [dict(op="teeth", kind="gap", amount=3.0)], "gap", "", lo=0, natural=0, aliases=["diastema", "gap teeth"])
S("teeth.fangs", "Fangs", [dict(op="teeth", kind="fangs", amount=6.5)], "vampire fangs", "", lo=0, hi=1.5, natural=0, group="fantasy", aliases=["vampire", "fangs"])
S("teeth.tusks", "Tusks", [dict(op="teeth", kind="tusks", amount=17)], "orc tusks", "", lo=0, hi=1.5, natural=0, group="fantasy", aliases=["orc", "tusks"])


# ================================================================= more of the face
S("head.upper_width", "Skull width above the ears", [scale((0, 167.5, 0), (15, 9, 16), (.075, 0, 0), above=162, **C)], "wide crown", "narrow crown", aliases=["wide skull", "cranium width"])
S("head.back", "Back of the head", [move((0, 164.0, -9), (10, 10, 8), (0, 1, -8), **C)], "full, rounded", "flat", natural=.2, aliases=["occiput", "flat back of head", "back of skull"])
S("face.midface", "Middle of the face", [move((0, 153, 12), (11, 9.5, 11), (0, -5.0, 0), below=159.0, jaw=True, teeth=True, **C)], "long from eyes to mouth", "short from eyes to mouth", natural=.3, aliases=["midface length", "long midface", "short midface"])
S("face.lower_face", "Lower face length", [scale((0, 155.2, 10.5), (12, 11, 12), (0, .13, 0), below=155.5, jaw=True, pivot=(0, 155.4, 11), **C)], "long lower face", "short lower face", natural=.3, aliases=["lower third", "long jaw"])
S("face.definition", "Crisp features", [], "sharply drawn", "soft, blurred", natural=0, aliases=["defined features", "sharp features", "soft features", "definition"],
  tip="Sharpens or softens every edge of the face at once: lips, nose wings, eyelids, chin, ears.")
S("brow_ridge.spacing", "Space between the brows", [move((1.55, 161.9, 13.7), (1.7, 1.5, 2.2), (2.3, 0, 0))], "far apart", "close together", natural=0, aliases=["brow spacing"])
S("brow_ridge.arch", "Brow arch", [move((4.2, 162.3, 12.9), (1.6, 1.7, 2.2), (0, 3.4, .3))], "peaked", "straight", natural=0, aliases=["arched brows", "straight brows"])
S("brow_ridge.tilt", "Brow slant", [rot((3.4, 162.0, 13), (3.4, 2.1, 2.8), (0, 0, 1), 8)], "outer end up", "outer end down", natural=0, aliases=["slanted brows"])
S("brow_ridge.outer_depth", "Outer brow bone", [move((5.7, 161.5, 11.3), (1.9, 1.7, 2.2), (.7, -.2, 3.2))], "heavy at the side", "falls away", natural=.2, aliases=["orbital rim"])
S("brow_ridge.arch_position", "Peak of the brow", [move((5.0, 163.0, 10.4), (1.7, 1.2, 2.0), (0, 2.0, 0)), move((2.7, 163.2, 11.8), (1.6, 1.2, 2.0), (0, -1.7, 0))], "near the temple", "near the nose", natural=0, aliases=["arch position", "brow peak"])
S("eyes.roundness", "Eye roundness", [move((3.2, 160.8, 12.7), (1.25, .8, 1.3), (0, 1.5, 0)), move((3.1, 159.75, 12.7), (1.25, .75, 1.2), (0, -1.2, 0))], "round", "narrow, almond", natural=0, aliases=["round eyes", "almond eyes", "narrow eyes"])
S("eyes.socket", "Eye sockets", [move((3.3, 161.35, 12.6), (2.7, 1.1, 2.2), (0, 0, -2.6)), move((3.0, 158.8, 12.9), (2.5, 1.0, 1.7), (0, 0, -1.7)), move((1.75, 160.7, 12.8), (.9, 1.2, 1.4), (0, 0, -1.6))], "deep, hollow", "filled", natural=0,
  aliases=["hollow eyes", "deep sockets", "skull-like eyes"])
S("eyelids.lower_curve", "Lower lid curve", [move((3.9, 159.75, 12.5), (.95, .7, 1.2), (0, -1.3, 0)), move((2.35, 159.85, 12.7), (.8, .6, 1.1), (0, .6, 0))], "lowest at the outside", "lowest at the inside", natural=0)
S("eyelids.lower_fold", "Lower lid fold", [line([(2.1, 159.4, 12.9), (2.7, 159.18, 13.0), (3.5, 159.18, 12.8), (4.3, 159.5, 12.2)], .27, -1.1)], "clear fold under the lashes", "", lo=0, natural=0, aliases=["lower eyelid crease"])
S("under_eyes.festoons", "Cheek bags", [move((4.3, 158.0, 12.6), (1.6, .85, 1.5), (.1, -.6, 2.3)), move((4.1, 157.15, 12.9), (1.7, .5, 1.4), (0, 0, -1.0))], "loose mounds on the cheekbone", "", lo=0, natural=0, aliases=["festoons", "malar bags"])
S("nose.root_width", "Root width", [scale((0, 160.7, 13.3), (2.0, 1.35, 2.2), (.30, 0, 0), **C)], "broad between the eyes", "pinched", natural=.2)
S("nose.hump_position", "Bridge high point", [move((0, 159.5, 14.6), (1.1, .95, 1.7), (0, 0, 1.9), **C), move((0, 158.0, 15.3), (1.1, .9, 1.6), (0, 0, -1.4), **C)], "curve sits high", "curve sits low", natural=0)
S("nose.supratip", "Dip above the tip", [move((0, 157.95, 15.4), (.95, .75, 1.5), (0, 0, -1.7), **C)], "clear dip", "filled, parrot-like", natural=0, aliases=["supratip break", "parrot beak"])
S("nose.tip_width", "Tip width", [scale((0, 156.9, 15.0), (1.75, 1.3, 1.7), (.30, 0, 0), **C)], "broad tip", "narrow tip", natural=.2)
S("nose.tip_shape", "Tip shape", [move((.72, 156.95, 15.6), (.65, .8, 1.1), (.9, 0, .7)), move((0, 156.95, 16.1), (.45, .75, 1), (0, 0, -.7), **C)], "square, boxy", "round to pointed", natural=0, aliases=["boxy nose tip"])
S("nose.wing_crease", "Nose wing crease", [line([(1.12, 157.25, 14.75), (1.62, 157.0, 13.95), (1.93, 156.45, 13.35), (1.95, 155.9, 13.2)], .34, -1.5)], "deeply cut", "smooth", natural=0, aliases=["alar crease"])
S("nose.wing_size", "Nose wing size", [scale((1.5, 156.35, 14.0), (.95, 1.0, 1.5), (.26, .30, .24))], "large, round wings", "small, thin wings", natural=0, aliases=["alar size"])
S("nose.nostril_angle", "Nostril angle", [move((1.75, 156.0, 13.4), (1.0, .95, 1.3), (0, 2.3, 0)), move((.95, 155.6, 14.9), (.8, .8, .9), (0, -1.0, 0))], "wings pulled up at the back", "wings pulled down at the back", natural=0, aliases=["nostril tilt", "alar tilt"])
S("nose.septum_width", "Septum width", [scale((0, 155.75, 14.9), (.75, .8, 1.5), (.45, 0, 0), **C)], "broad", "thin", natural=0, aliases=["columella"])
S("nose.tip_shift", "Crooked tip", [move((0, 156.8, 15.9), (1.5, 1.6, 2.4), (3.0, 0, 0), **C)], "to the left", "to the right", natural=0)
S("ears.width", "Ear width", [scale((8.0, 157.4, 3.0), (3, 5, 4), (0, 0, .26), pivot=(7.4, 157.4, 4.4), **EAR)], "broad", "narrow", natural=0)
S("ears.rim", "Ear rim", [line([(7.5, 158.3, 4.2), (8.0, 159.8, 3.6), (8.8, 160.1, 2.6), (9.0, 158.9, 1.8), (8.5, 157.0, 1.9), (8.0, 155.7, 2.7)], .34, 1.5, **EAR)], "thick, rolled", "thin, flat", natural=0, aliases=["helix"])
S("ears.folds", "Inner ear folds", [line([(8.45, 159.0, 3.0), (8.3, 157.9, 2.7), (8.05, 156.6, 3.0)], .36, 1.9, **EAR)], "strong ridge", "flat", natural=0, aliases=["antihelix"])
S("ears.lobe_attached", "Ear lobe joins the cheek", [move((7.55, 154.8, 3.7), (1.1, 1.0, 1.3), (-1.6, 2.4, 1.6), **EAR)], "grown on", "hangs free", natural=0, aliases=["attached earlobes", "free earlobes"])
S("ears.top_angle", "Ear top angle", [rot((8.6, 159.7, 2.7), (3.2, 3.0, 3.8), (0, 1, 0), 15, pivot=(7.4, 159.2, 4.4), **EAR)], "top sticks out", "top lies flat", natural=0)
S("ears.battered", "Battered ear", [puff((8.6, 159.1, 2.6), (1.0, 1.1, 1.2), 4.6, **EAR), puff((8.25, 157.4, 2.7), (.9, 1.0, 1.0), 4.4, **EAR), puff((8.8, 158.1, 1.9), (.8, .8, .9), -2.2, **EAR), move((8.8, 159.8, 2.6), (1.2, 1.0, 1.3), (-.8, -2.6, .6), **EAR)], "swollen fighter's ear", "", lo=0, natural=0, aliases=["cauliflower ear", "boxer ear", "wrestler ear"])
S("cheeks.lower", "Lower cheeks", [puff((4.9, 152.4, 10.6), (3.3, 2.9, 3.6), 4.0)], "heavy beside the mouth", "lean", natural=.2, aliases=["buccal fat"])
S("mouth.corner_height", "Mouth corner position", [move((2.5, 153.2, 13.4), (1.6, 1.25, 1.8), (0, 2.3, 0))], "corners up", "corners down", natural=0)
S("mouth.tilt", "Mouth slant", [rot((0, 153.2, 14), (3.8, 2.2, 3.6), (0, 0, 1), 6, **C)], "left side higher", "right side higher", natural=0, aliases=["crooked mouth", "lopsided mouth"])
S("mouth.parted", "Parted lips", [expr({"jawOpen": .075, "mouthLowerDownLeft": .16, "mouthLowerDownRight": .16, "mouthUpperUpLeft": .10, "mouthUpperUpRight": .10})], "lips apart", "", lo=0, natural=0, aliases=["open lips", "open mouth"])
S("mouth.muzzle", "Fullness around the mouth", [puff((0, 154.6, 14.2), (3.6, 1.5, 3), 1.8, **C), puff((0, 151.9, 13.8), (3.4, 1.2, 3), 1.2, **C)], "full", "flat", natural=.3)
S("lips.bow_width", "Cupid's bow width", [move((.78, 154.1, 14.7), (.62, .55, 1), (1.0, 0, 0))], "wide", "narrow", natural=0)
S("lips.roll", "Lip roll", [puff((0, 153.95, 14.8), (2.0, .5, 1.1), .9, **C), puff((0, 152.7, 14.7), (1.9, .55, 1.1), 1.0, **C), move((0, 153.95, 14.8), (2.0, .5, 1.1), (0, .8, 0), **C), move((0, 152.65, 14.7), (1.9, .55, 1.1), (0, -.8, 0), **C)], "turned outward", "rolled in",
  neg=[expr({"mouthRollLower": .34, "mouthRollUpper": .34})], natural=0, aliases=["everted lips"])
S("lips.line", "Line between the lips", [move((0, 153.4, 14.8), (.6, .55, 1.2), (0, -1.3, 0), **C), move((1.15, 153.38, 14.4), (.7, .5, 1.1), (0, .8, 0))], "wavy", "straight", natural=0)
S("philtrum.width", "Philtrum width", [move((.52, 154.8, 14.6), (.42, .85, 1), (.8, 0, 0))], "wide", "narrow", natural=0)
S("jaw.muscle", "Jaw muscle", [puff((6.2, 152.9, 8.0), (2.4, 3.1, 3.3), 4.8)], "bulging", "slim", natural=0, aliases=["masseter"])
S("jaw.slope", "Jaw slope", [move((4.7, 150.2, 9.5), (2.8, 1.8, 3.6), (0, 3.4, 0))], "steep", "level", natural=.2)
S("jaw.length", "Jaw length", [move((6.4, 152.4, 6.3), (2.3, 2.9, 2.8), (.2, 0, -4.6))], "reaches far back", "short", natural=.2)
S("jaw.shift", "Jaw sideways", [move((0, 150.4, 12.4), (5.6, 3.4, 5.8), (3.4, 0, 0), jaw=True, **C)], "to the left", "to the right", natural=0, aliases=["crooked jaw", "crooked chin"])
S("chin.roundness", "Chin pad", [puff((0, 149.9, 13.9), (1.5, 1.3, 1.6), 2.5, **C)], "round and full", "flat", natural=0)

# ================================================================= left and right differ (plus = the character's left side is higher or larger)
U = dict(uneven=True, natural=0, group="uneven")
S("uneven.eye_height", "Eye height difference", [move(EYE, (3.4, 2.8, 4), (0, 5.0, 0), eye=True)], "left eye higher", "right eye higher", aliases=["uneven eyes", "asymmetrical eyes"], **U)
S("uneven.eye_size", "Eye size difference", [scale(EYE, (3.0, 2.3, 3.2), (.17, .17, .08), eye=True)], "left eye larger", "right eye larger", **U)
S("uneven.eye_opening", "Lid height difference", [expr({"eyeWideLeft": .6, "eyeWideRight": .6})], "right lid droops", "left lid droops", neg=[expr({"eyeWideLeft": -.6, "eyeWideRight": -.6})], aliases=["ptosis", "lazy eyelid", "droopy eyelid"], **U)
S("uneven.brow_height", "Brow height difference", [move((3.4, 162.1, 13), (3.4, 2.0, 3), (0, 6.0, 0))], "left brow higher", "right brow higher", aliases=["uneven brows"], **U)
S("uneven.cheek", "Cheek difference", [move((5.6, 157.6, 11.4), (2.7, 2.2, 2.8), (1.8, .4, 3.0)), puff((4.6, 154.6, 11.9), (2.7, 2.7, 2.7), 2.6)], "left cheek fuller", "right cheek fuller", **U)
S("uneven.nostril", "Nostril difference", [move((1.6, 156.05, 14.1), (1.0, 1.0, 1.6), (1.6, 2.4, 0))], "left nostril higher and wider", "right nostril higher and wider", **U)
S("uneven.mouth_corner", "Mouth corner difference", [move((2.3, 153.2, 13.4), (1.5, 1.1, 1.6), (0, 4.4, 0))], "left corner higher", "right corner higher", aliases=["crooked smile", "smirk", "half smile"], **U)
S("uneven.jaw", "Jaw difference", [move((5.9, 151.5, 7.6), (2.6, 2.6, 3.2), (4.6, -2.2, 0))], "left jaw stronger", "right jaw stronger", aliases=["uneven jaw"], **U)
S("uneven.ear_height", "Ear height difference", [move((7.6, 157.4, 3.4), (3, 5, 4.5), (0, 9, 0), **EAR)], "left ear higher", "right ear higher", **U)
S("uneven.ear_angle", "Ear angle difference", [rot((7.3, 157.4, 4.2), (4, 5, 4.5), (0, 1, 0), 24, pivot=(7.2, 157.4, 4.6), **EAR)], "left ear sticks out", "right ear sticks out", **U)
S("uneven.eyelid", "Eyelid fold difference", [], "left fold higher", "right fold higher", aliases=["uneven eyelids"], **U)

# ================================================================= more of the body
B_ = dict(space="body")
S("neck.depth", "Neck depth", [dict(op="ring", y=(146.5, 139.0), soft=4.5, s=(0, .17), maxx=8.5)], "deep from the side", "flat from the side", natural=.2, **B_)
S("neck.fullness", "Neck fullness", [puff((0, 145.0, 8.4), (9, 6.5, 9), 6.5, **C)], "soft, full", "lean", natural=0, aliases=["fat neck", "neck fat"], **B_)
S("neck.throat", "Throat line", [move((0, 146.9, 9.2), (4.2, 2.3, 3.8), (0, 4.6, -3.0), **C)], "clean corner under the chin", "slopes from chin to chest", natural=0, aliases=["chin neck angle", "submental"], **B_)
S("neck.nape", "Nape", [move((0, 146.0, -4.8), (5.5, 6.5, 4.5), (0, 0, -7), **C)], "thick, muscular", "hollow", natural=0, aliases=["back of the neck"], **B_)
S("shoulders.bones", "Shoulder bones", [puff((17.6, 140.2, -1.2), (3.0, 2.6, 3.4), 8.5), line([(11.5, 139.6, -7.0), (15.4, 140.6, -4.6), (18.0, 140.2, -1.4)], 1.3, 4.5), puff((20.4, 134.5, -.6), (5.0, 6.5, 7), -8), puff((13.2, 137.4, 3.6), (4.0, 3.0, 3.6), -5)], "bony points", "", lo=0, natural=0, aliases=["bony shoulders"], **B_)
S("chest.ribs", "Visible ribs", [line([(2.6, 121.0 - 4.1 * k, 15.6 - .1 * k), (7.0, 119.2 - 4.1 * k, 14.8 - .3 * k), (11.6, 118.6 - 4.1 * k, 11.0 - .2 * k), (14.6, 119.8 - 4.1 * k, 5.6)], 1.15, 4.0) for k in range(4)]
  + [line([(3.4, 119.0 - 4.1 * k, 15.6 - .1 * k), (7.2, 117.2 - 4.1 * k, 14.7 - .3 * k), (11.6, 116.6 - 4.1 * k, 10.8 - .2 * k), (14.5, 117.8 - 4.1 * k, 5.6)], 1.1, -3.4) for k in range(3)], "ribs show", "", lo=0, natural=0, aliases=["ribs", "rib cage visible"], **B_)
S("chest.sternum", "Groove of the breastbone", [line([(0, 134, 12), (0, 128, 14.8), (0, 121, 16), (0, 116, 16.6)], 1.9, -8.5, **C)], "deep", "flat", natural=0, aliases=["sternum", "cleavage line"], neg=[line([(0, 134, 12), (0, 128, 14.8), (0, 121, 16), (0, 116, 16.6)], 2.4, 5, **C)], **B_)
S("chest.bust_spacing", "Bust spacing", [move((8.4, 122.0, 11), (6.4, 7.4, 7), (9, 0, 0))], "far apart", "close together", natural=0, **B_)
S("chest.bust_projection", "Bust projection", [move((8.4, 121.6, 12), (6.4, 7.0, 6.5), (0, 0, 15))], "forward", "flat", natural=0, aliases=["perky"], **B_)
S("chest.bust_upper", "Upper bust fullness", [puff((8.0, 128.2, 11.4), (6.4, 5.2, 6), 9.5)], "full above", "sloping", natural=0, **B_)
S("chest.bust_sag", "Bust sag", [move((8.7, 119.6, 12.2), (6.2, 6.6, 7), (.8, -20, -2)), move((8.4, 127.5, 11), (6, 5, 6), (0, -3, -6))], "hangs low", "", lo=0, natural=0, aliases=["saggy"], **B_)
S("chest.bust_width", "Bust width", [scale((8.8, 121.8, 9), (6.8, 7.5, 8), (.20, 0, 0))], "wide base", "narrow base", natural=0, **B_)
S("back.spine_groove", "Spine groove", [line([(0, 136, -8.0), (0, 124, -9.2), (0, 113, -6.4), (0, 104, -6.8), (0, 94, -10.6)], 1.7, -6.5, fade=13, **C), puff((3.4, 108, -6.6), (2.6, 12, 3), 3)], "deep", "flat", natural=0, aliases=["spine"], **B_)
S("back.shoulder_blades", "Shoulder blades", [puff((8.8, 127.5, -10.0), (4.2, 6.5, 4), 7), line([(4.6, 133, -9.4), (5.4, 126, -9.8), (8.0, 119.5, -8.6)], 1.5, -4.5)], "stand out", "flat", natural=0, aliases=["scapula", "winged shoulder blades"], **B_)
S("back.lower_muscle", "Lower back muscle", [line([(3.2, 118, -7.2), (3.4, 108, -6.6), (3.2, 93.5, -10.6)], 2.4, 8.0, fade=11), line([(0, 118, -7), (0, 94, -10.4)], 1.4, -3, fade=10, **C)], "two strong columns", "flat", natural=0, aliases=["erector spinae"], **B_)
S("back.upper_muscle", "Upper back muscle", [puff((4.8, 131.5, -9.6), (5.4, 9.5, 5), 8), puff((11.8, 130.5, -9.4), (5.2, 5.6, 4.6), 7), line([(0, 135, -8.4), (0, 126, -9.0), (0, 117, -7.4)], 1.5, -4, **C)], "thick", "flat", natural=0, aliases=["rhomboids"], neg=[puff((6.5, 130.5, -9.6), (9, 10, 5.5), -5)], **B_)
S("back.fat", "Back rolls", [line([(4.0, 118.6, -8.4), (9.6, 118.0, -8.2), (15.6, 118.8, -2.6)], 3.6, 9), line([(3.8, 109.0, -6.4), (9.2, 108.2, -6.6), (14.8, 109.2, -1.8)], 3.4, 9), line([(5.0, 113.8, -7.0), (10.0, 113.0, -6.8), (15.2, 114.2, -2.2)], 1.5, -4.5), puff((9.5, 114, -6.5), (10, 13, 6), 7)], "soft rolls", "", lo=0, natural=0, aliases=["back fat"], **B_)
S("belly.upper", "Upper belly", [puff((0, 109.0, 15), (15, 11.5, 12), 19, **C)], "round under the ribs", "hollow", natural=0, neg=[puff((0, 109.0, 15), (13, 10, 11), -11, **C)], **B_)
S("belly.lower", "Lower belly", [puff((0, 94.0, 14.5), (13, 7.5, 10), 18, dome=1.3, **C)], "pouch below the navel", "flat", natural=0, aliases=["pouch", "lower abdomen"], **B_)
S("belly.navel_size", "Navel size", [scale((0, 100.6, 16.4), (2.2, 2.2, 2.5), (.75, .75, .35), **C)], "large", "small", natural=0, aliases=["belly button"], **B_)
S("belly.navel_height", "Navel height", [move((0, 100.6, 16.4), (3.2, 5.0, 4.0), (0, 11, 0), **C)], "high", "low", natural=0, aliases=["belly button height"], **B_)
S("belly.obliques", "Side muscles", [puff((13.2, 104.5, 5.5), (4.2, 6.5, 6.5), 9), line([(9.2, 113, 13.4), (10.0, 104, 13.4), (9.6, 97, 13.2)], 1.6, -4.5)], "muscular", "flat", natural=0, aliases=["obliques"], **B_)
S("belly.serratus", "Muscle fingers on the ribs", [line([(16.0, 125 - 3.9 * k, 1.5), (14.2, 123 - 3.9 * k, 7.0), (12.0, 121.2 - 3.9 * k, 10.6)], 1.25, 4.2) for k in range(4)] + [line([(15.8, 123.1 - 3.9 * k, 1.8), (13.9, 121.1 - 3.9 * k, 7.0), (11.9, 119.3 - 3.9 * k, 10.4)], 1.1, -3.4) for k in range(3)],
  "clear fingers", "", lo=0, natural=0, aliases=["serratus"], **B_)
S("belly.v_line", "V-lines", [line([(14.6, 97.8, 7.6), (11.6, 92.5, 11.0), (7.2, 86.0, 12.4), (3.8, 81.8, 11.8)], 1.5, -6.5), puff((13.4, 98.2, 8.4), (3.4, 3, 3.6), 4)], "deep V above the hips", "", lo=0, natural=0, aliases=["v cut", "adonis belt", "v-lines"], **B_)
S("waist.height", "Waist height", [dict(op="ring", y=(116, 111), soft=5, s=(-.06, -.02), torso=True), dict(op="ring", y=(102, 98), soft=5, s=(.05, .02), torso=True)], "high waist", "low waist", natural=0, aliases=["high-waisted", "short waist"], **B_)
S("hips.height", "Hip height", [puff((17.4, 93.5, 0), (4, 5.5, 8.5), 9), puff((18.6, 80.5, 0), (4, 5.5, 8.5), -8)], "widest high up", "widest at the thighs", natural=0, **B_)
S("hips.depth", "Hip depth", [dict(op="ring", y=(93, 83), soft=8, s=(0, .12), legs=True)], "deep from the side", "flat from the side", natural=.2, **B_)
S("hips.bones", "Hip bones", [puff((12.6, 96.6, 9.6), (2.9, 3.0, 3.4), 8.5), puff((7.5, 93.5, 13.5), (4.5, 5, 4), -4)], "bony points", "", lo=0, natural=0, aliases=["iliac crest", "bony hips"], **B_)
S("glutes.projection", "Glute projection", [move((7.8, 87.0, -11), (9.2, 9.5, 8), (0, 0, -18))], "sticks out", "flat", natural=0, aliases=["bubble butt"], **B_)
S("glutes.upper", "Upper glutes", [puff((8.2, 93.6, -9.4), (9.5, 8.0, 7.5), 11)], "full shelf", "hollow", natural=0, neg=[puff((8.6, 93.6, -9.0), (9.5, 8.5, 7.5), -7)], **B_)
S("glutes.lower", "Lower glutes", [puff((8.6, 80.8, -9.6), (7.5, 5.2, 6), 11)], "full, heart-shaped", "tight", natural=0, **B_)
S("glutes.fold", "Fold under the glutes", [line([(3.4, 77.8, -7.4), (8.4, 76.2, -10.2), (13.4, 77.4, -8.0)], 1.3, -8.5)], "crisp", "smooth", natural=0, aliases=["gluteal fold"], neg=[line([(2.6, 78.6, -7.0), (8.4, 76.4, -10.2), (13.8, 77.4, -8.0)], 1.9, 6)], **B_)
S("arms.elbow_size", "Elbow size", [girth(("arm", "elbow"), .90, 1.12, .15)], "bony, wide", "slim", natural=.1, **B_)
S("arms.forearm_muscle", "Forearm muscle", [puff((38.8, 117.4, .8), (5, 4.6, 3.6), 9), puff((40.0, 112.6, -2.4), (5, 4.6, 3.6), 6)], "strong", "flat", natural=0, **B_)
S("arms.shoulder_line", "Shoulder muscle edge", [line([(21.6, 130.6, 4.4), (23.4, 127.8, 2.2), (24.2, 126.4, -.6), (23.0, 128.0, -4.2), (21.0, 131.0, -6.4)], 1.6, -6.5)], "clear edge", "smooth", natural=0, aliases=["deltoid separation"], neg=[line([(21.6, 130.6, 4.4), (23.4, 127.8, 2.2), (24.2, 126.4, -.6), (23.0, 128.0, -4.2), (21.0, 131.0, -6.4)], 2.0, 3.5)], **B_)
S("arms.flab", "Loose upper arms", [move((27.0, 122.2, -3.0), (6.5, 5, 5.5), (-6.5, -9.5, -2))], "soft, hanging", "", lo=0, natural=0, aliases=["bingo wings", "arm fat"], **B_)
S("hands.width", "Hand width", [dict(op="handform", s=(.16, 0, 0))], "broad", "narrow", natural=0, aliases=["wide hands"], **B_)
S("hands.thickness", "Hand thickness", [dict(op="handform", s=(0, .22, 0))], "thick, meaty", "thin", natural=0, **B_)
S("hands.palm_length", "Palm length", [bones({"skel_{s}_hand_%s_1" % f: .11 for f in ("index", "middle", "ring", "pinky")})], "long", "short", natural=0, **B_)
S("hands.knuckles", "Knuckles", [dict(op="knuckles", mm=2.6)], "big, bony", "", lo=0, natural=0, aliases=["bony hands"], **B_)
S("hands.tendons", "Hand tendons", [dict(op="tendons", mm=2.2)], "show on the back of the hand", "", lo=0, natural=0, **B_)
S("hands.thumb_length", "Thumb length", [bones({"skel_{s}_hand_thumb_3": .18, "skel_{s}_hand_thumb_4": .18})], "long", "short", natural=0, **B_)
S("hands.finger_taper", "Finger tips", [dict(op="fingers", s=0, taper=.22)], "tapered, pointed", "blunt", natural=0, aliases=["tapered fingers", "pointed fingers", "blunt fingers"], **B_)
S("hands.index_length", "Index finger length", [bones({"skel_{s}_hand_index_%d" % k: .13 for k in (2, 3, 4)})], "longer than the ring finger", "shorter than the ring finger", natural=0, aliases=["index finger"], **B_)
S("hands.little_length", "Little finger length", [bones({"skel_{s}_hand_pinky_%d" % k: .16 for k in (2, 3, 4)})], "long", "short", natural=0, aliases=["pinky", "little finger"], **B_)
S("legs.thigh_gap", "Thigh gap", [puff((4.4, 73.5, 1.5), (4.5, 9.5, 7), -10)], "clear gap", "thighs touch", natural=0, aliases=["inner thighs"], **B_)
S("legs.outer_thigh", "Outer thighs", [puff((18.4, 76.5, -1), (4.6, 8.5, 8), 12)], "full (saddlebags)", "hollow", natural=0, aliases=["saddlebags"], **B_)
S("legs.hamstrings", "Back thigh muscle", [puff((11.8, 62, -7.2), (5.6, 13, 5), 12), line([(12.4, 70, -8), (12.8, 56, -6.8)], 1.3, -3.4)], "muscular", "flat", natural=0, aliases=["hamstrings"], **B_)
S("legs.adductors", "Inner thigh muscle", [puff((7.4, 72.5, 4.5), (4.4, 9.5, 6), 9)], "muscular", "flat", natural=0, **B_)
S("legs.knee_fat", "Soft knees", [puff((9.8, 51.0, 3.2), (4.4, 4.6, 5), 8), puff((14.5, 51.8, 5.0), (4, 3.4, 3.4), 5)], "padded", "lean", natural=0, aliases=["knee fat"], **B_)
S("legs.kneecap", "Kneecap", [puff((13.6, 47.4, 4.6), (2.3, 2.6, 2.4), 6), line([(11.0, 49.5, 4.0), (10.9, 45.6, 3.4)], 1.1, -3.2), line([(16.4, 49.5, 3.4), (16.5, 45.6, 2.8)], 1.1, -3.2)], "bony, clear", "hidden", natural=0, aliases=["patella", "bony knees"], **B_)
S("legs.calf_height", "Calf height", [puff((14.8, 38.0, -7.6), (4.6, 5.6, 4.6), 7), puff((15.6, 25.0, -7.2), (4.2, 6.2, 4.2), -6)], "high calves", "low calves", natural=0, **B_)
S("legs.shin", "Shin bone", [line([(14.0, 41.5, 3.0), (15.4, 28, .9), (16.6, 14, -1.4)], 1.2, 3.8)], "sharp edge", "rounded", natural=0, aliases=["tibia"], **B_)
S("feet.arch", "Foot arch", [move((15.0, 1.4, 1.0), (3.0, 2.4, 6), (.8, 10, 0))], "high arch", "flat foot", natural=0, aliases=["flat feet", "high arches"], **B_)
S("feet.instep", "Instep", [move((17.4, 6.0, 2.0), (3.8, 3.6, 6.0), (0, 8, 0))], "high", "low", natural=0, **B_)
S("feet.heel", "Heel", [puff((16.6, 3.0, -8.0), (3.6, 4.2, 3.6), 5.5)], "broad", "narrow", natural=0, **B_)
S("feet.toe_length", "Toe length", [scale((17, 1.6, 14.0), (9, 6, 8.5), (0, 0, .20), pivot=(17, 1.6, 8.6))], "long", "short", natural=0, aliases=["long toes"], **B_)
S("body.definition", "Muscle definition", [dict(op="cuts", mm=1.45)], "every muscle drawn", "", lo=0, natural=0, group="body", aliases=["cut", "shredded", "ripped", "muscle separation", "definition of muscles"],
  tip="Adds to what the muscle control shows by itself on a lean body.", **B_)

# ================================================================= master sliders
M("face.feature_size", "Size of the features", {"eyes.size": .55, "nose.size": .55, "mouth.width": .5, "lips.fullness": .35, "ears.size": .2}, "large eyes, nose and mouth", "small eyes, nose and mouth", aliases=["big features", "small features", "delicate features"])
M("face.feature_spread", "Spread of the features", {"eyes.height": .45, "eyes.spacing": .4, "mouth.height": -.55, "nose.base_height": -.15, "brow_ridge.height": .4, "face.midface": .25}, "spread over the face", "gathered in the middle")
M("face.bones", "Bone structure", {"cheekbones.prominence": .6, "cheeks.hollow": .30, "jaw.definition": .55, "jaw.angle": .2, "brow_ridge.size": .3, "face.fullness": -.35, "temples.fullness": -.2, "chin.projection": .2, "eyes.socket": .2, "nose.bridge_width": -.15}, "strong bones, chiselled", "soft and round",
  less={"cheekbones.prominence": -.5, "jaw.definition": -.4, "jaw.angle": -.35, "brow_ridge.size": -.4, "face.fullness": .45, "temples.fullness": .25, "chin.shape": -.15, "nose.bridge_height": -.15}, aliases=["chiselled", "chiseled", "bone structure", "angular face", "soft face"])
M("face.sag", "Sagging", {"cheeks.jowls": .7, "eyelids.outer_hood": .5, "eyelids.hood": .25, "cheeks.smile_line": .6, "under_eyes.bags": .45, "under_eyes.trough": .35, "mouth.corner_height": -.35, "chin.double": .35, "jaw.definition": -.35, "brow_ridge.outer": -.35, "neck.fullness": .2}, "loose, drooping", "lifted, tight",
  less={"cheeks.jowls": -.6, "eyelids.outer_hood": -.4, "eyelids.hood": -.3, "cheeks.smile_line": -.5, "under_eyes.bags": -.4, "mouth.corner_height": .25, "chin.double": -.4, "jaw.definition": .35, "brow_ridge.outer": .3}, aliases=["face lift", "saggy face", "droopy face"])
M("body.frame", "Frame", {"shoulders.width": .35, "arms.wrist_size": .9, "legs.ankle_size": .8, "arms.elbow_size": .8, "legs.knee_size": .7, "hands.size": .35, "hands.width": .35, "feet.size": .3, "feet.width": .3, "neck.thickness": .3, "chest.width": .35, "hips.width": .15, "jaw.width": .15}, "big-boned", "fine-boned", aliases=["bone size", "big boned", "petite", "delicate frame"])
M("body.fat_pattern", "Where fat sits", {"hips.width": .55, "legs.thigh_size": .5, "legs.outer_thigh": .6, "glutes.size": .5, "glutes.lower": .3, "belly.size": -.45, "waist.width": -.3, "chest.depth": -.15, "waist.handles": -.3}, "hips and thighs (pear)", "belly (apple)",
  less={"belly.size": .75, "waist.width": .4, "waist.depth": .35, "belly.upper": .25, "waist.handles": .35, "chest.depth": .2, "hips.width": -.35, "legs.thigh_size": -.45, "glutes.size": -.45, "arms.flab": .1}, aliases=["fat distribution", "apple", "pear"])
M("body.upper_size", "Upper body size", {"shoulders.width": .45, "chest.width": .55, "chest.depth": .4, "back.lats": .35, "arms.upper_size": .5, "arms.forearm_size": .3, "neck.thickness": .25}, "large", "small", aliases=["top heavy"])
M("body.lower_size", "Lower body size", {"hips.width": .6, "hips.depth": .3, "legs.thigh_size": .7, "legs.calf_size": .5, "glutes.size": .4, "legs.knee_size": .3}, "large", "small", aliases=["bottom heavy", "big legs"])
M("body.upper_muscle", "Upper body muscle", {"shoulders.muscle": .75, "chest.pecs": .7, "back.lats": .65, "arms.biceps": .75, "arms.triceps": .7, "arms.forearm_muscle": .6, "neck.trapezius": .4, "back.upper_muscle": .6, "belly.abs": .35, "arms.shoulder_line": .4, "belly.serratus": .2}, "trained", "none",
  less={"shoulders.muscle": -.7, "chest.pecs": -.6, "back.lats": -.6, "arms.biceps": -.6, "arms.triceps": -.6, "neck.trapezius": -.3, "arms.upper_size": -.3}, aliases=["gym body"])
M("body.lower_muscle", "Lower body muscle", {"legs.quads": .8, "legs.hamstrings": .7, "legs.calf_muscle": .8, "legs.adductors": .4, "glutes.projection": .3, "glutes.upper": .35, "legs.kneecap": .25}, "trained", "none",
  less={"legs.quads": -.7, "legs.hamstrings": -.6, "legs.calf_muscle": -.6, "legs.thigh_size": -.2, "glutes.size": -.35}, aliases=["leg day", "strong legs"])
M("body.leg_ratio", "Leg share of the height", {"legs.length": .9, "torso.length": -.85}, "long legs, short body", "short legs, long body", aliases=["leg to body ratio", "proportions"], tip="The height stays about the same.")
M("body.limb_length", "Limb length", {"arms.length": .8, "legs.length": .8, "hands.finger_length": .3}, "lanky", "compact", aliases=["lanky", "stocky limbs"])
M("body.limb_thickness", "Limb thickness", {"arms.upper_size": .8, "arms.forearm_size": .7, "arms.wrist_size": .35, "legs.thigh_size": .8, "legs.calf_size": .8, "legs.ankle_size": .35, "legs.knee_size": .4}, "thick", "thin", aliases=["thick limbs", "thin limbs"])
M("body.taper", "Shoulder to hip taper", {"shoulders.width": .7, "back.lats": .55, "chest.width": .3, "waist.width": -.5, "hips.width": -.55}, "V-shape", "A-shape", aliases=["v shape", "inverted triangle body"])
M("body.loose_skin", "Loose skin", {"arms.flab": .85, "belly.sag": .6, "belly.lower": .25, "glutes.fold": .5, "glutes.height": -.45, "chest.bust_sag": .4, "legs.knee_fat": .4, "neck.fullness": .3, "chin.double": .2}, "hangs, after weight loss or with age", "", lo=0, aliases=["sagging skin", "looseness", "saggy body"])
M("arms.size", "Arm size", {"arms.upper_size": .85, "arms.forearm_size": .75, "arms.wrist_size": .4, "arms.elbow_size": .3, "shoulders.muscle": .15}, "thick", "thin", aliases=["thick arms", "thin arms", "skinny arms"])
M("legs.size", "Leg size", {"legs.thigh_size": .85, "legs.calf_size": .8, "legs.ankle_size": .4, "legs.knee_size": .4}, "thick", "thin", aliases=["thick legs", "thin legs", "skinny legs"])
M("belly.height", "Where the belly is fullest", {"belly.upper": .75, "belly.lower": -.6}, "above the navel", "below the navel", aliases=["high belly", "low belly"])
