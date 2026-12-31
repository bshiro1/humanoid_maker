"""What the shape sliders add up to for one person.

A slider somebody moves is only one of the things that shape a face. `sliders(ch)` adds them all:
    the fine slider itself, the master sliders and the shape choices (face.shape, nose.shape, body.type ...),
    the face lottery: every face seed has its own nose, jaw, lips, lids ... (SPREAD, FACTORS), scaled by identity.distinct,
    what decades do (AGE_SHAPE in hm/character.py), what good looks are made of (identity.attractive, STAR), and small
    differences between left and right (identity.asymmetry).
`lids(ch)` turns the eyelid controls into millimetres for hm/sculpt.py.
"""
from __future__ import annotations

import functools

import numpy as np

from .shape_defs import MASTERS, SLIDERS

LIMITS = {s["id"]: (s["min"], s["max"]) for s in SLIDERS}

# ---------------------------------------------------------------- the face lottery: how much real people differ, in slider units (one standard deviation)
SPREAD = {
    "head.width": .22, "head.height": .22, "head.depth": .28, "head.crown": .22, "head.upper_width": .28, "face.length": .22, "face.width": .22, "face.profile": .22, "face.heart": .30, "face.midface": .24, "face.lower_face": .24, "face.fullness": .16,
    "forehead.height": .30, "forehead.width": .22, "forehead.slope": .34, "forehead.bulge": .34, "temples.fullness": .22,
    "brow_ridge.size": .30, "brow_ridge.height": .32, "brow_ridge.arch": .34, "brow_ridge.tilt": .30, "brow_ridge.spacing": .34, "brow_ridge.outer_depth": .28, "glabella.depth": .24,
    "eyes.size": .22, "eyes.spacing": .32, "eyes.height": .20, "eyes.depth": .26, "eyes.width": .24, "eyes.tilt": .36, "eyes.roundness": .34, "eyes.opening": .13, "eyes.inner_corner": .22, "eyes.outer_corner": .24, "eyes.inner_length": .30, "eyes.socket": .26,
    "eyelids.fold_height": .36, "eyelids.fold_depth": .26, "eyelids.hood": .26, "eyelids.hollow": .32, "eyelids.platform": .30, "eyelids.fold_taper": .5, "eyelids.lower_height": .14, "eyelids.lower_curve": .30, "eyelids.lower_fullness": .30, "eyelids.lower_fold": .26, "eyelids.upper_shape": .24,
    "under_eyes.trough": .20, "under_eyes.bags": .14,
    "nose.size": .24, "nose.width": .32, "nose.length": .30, "nose.projection": .32, "nose.bridge_width": .34, "nose.bridge_height": .32, "nose.bridge_curve": .42, "nose.root": .34, "nose.root_width": .26, "nose.tip_size": .32, "nose.tip_height": .36, "nose.tip_projection": .28,
    "nose.tip_width": .26, "nose.tip_shape": .38, "nose.nostril_width": .32, "nose.nostril_height": .30, "nose.nostril_size": .26, "nose.septum": .34, "nose.septum_width": .26, "nose.wing_size": .28, "nose.wing_crease": .30, "nose.supratip": .30, "nose.hump_position": .34, "nose.crooked": .10,
    "cheekbones.prominence": .32, "cheekbones.height": .32, "cheekbones.width": .26, "cheeks.fullness": .26, "cheeks.hollow": .20, "cheeks.apple": .28, "cheeks.lower": .24, "cheeks.smile_line": .14,
    "mouth.width": .32, "mouth.height": .16, "mouth.protrusion": .24, "mouth.corners": .14, "mouth.corner_depth": .26, "mouth.corner_height": .24, "mouth.muzzle": .28,
    "lips.upper": .36, "lips.lower": .34, "lips.upper_projection": .28, "lips.lower_projection": .28, "lips.cupids_bow": .42, "lips.bow_width": .36, "lips.center_fullness": .32, "lips.corner_taper": .30, "lips.line": .40, "philtrum.length": .32, "philtrum.depth": .38, "philtrum.width": .38,
    "jaw.width": .26, "jaw.angle": .36, "jaw.height": .28, "jaw.definition": .24, "jaw.projection": .14, "jaw.slope": .32, "jaw.length": .26, "jaw.muscle": .18,
    "chin.height": .30, "chin.width": .34, "chin.projection": .32, "chin.shape": .44, "chin.crease": .34, "chin.roundness": .40, "chin.cleft": .34,
    "ears.size": .30, "ears.angle": .42, "ears.height": .26, "ears.position": .22, "ears.tilt": .34, "ears.lobe": .42, "ears.top_width": .34, "ears.width": .28, "ears.rim": .32, "ears.folds": .34, "ears.lobe_attached": .5, "ears.top_angle": .36,
    "neck.length": .22, "neck.adams_apple": .20, "cheeks.dimples": .30,
}
RARE = {"chin.cleft": .45, "cheeks.dimples": .50, "neck.adams_apple": .10, "cheeks.hollow": .10, "under_eyes.festoons": .9}  # only people beyond this get any
FACTORS = (  # features that go together
    {"face.length": .22, "nose.length": .16, "philtrum.length": .12, "chin.height": .16, "face.width": -.14, "nose.bridge_height": .10},
    {"brow_ridge.size": .20, "jaw.width": .14, "jaw.angle": .22, "chin.width": .16, "nose.size": .10, "neck.thickness": .16, "jaw.muscle": .12},
    {"cheeks.fullness": .22, "face.fullness": .18, "jaw.definition": -.18, "cheekbones.prominence": -.12, "nose.tip_size": .10, "cheeks.lower": .14, "eyelids.platform": -.12},
    {"nose.size": .16, "nose.bridge_curve": .18, "nose.projection": .16, "nose.root": .10, "nose.tip_height": -.12},
    {"eyes.size": .12, "eyes.roundness": .16, "eyes.depth": .12, "eyelids.fold_height": .10, "eyelids.hood": -.12},
    {"lips.upper": .20, "lips.lower": .20, "lips.edge": .12, "mouth.width": .08, "mouth.protrusion": .12},
    {"eyes.depth": -.16, "eyes.socket": .18, "eyelids.hollow": .18, "brow_ridge.outer_depth": .14, "cheeks.hollow": .10},
)
ORDER = list(SPREAD)  # the place of a feature in the draw. New features go to the end of SPREAD, or known faces change
UNEVEN = {"uneven.eye_height": .20, "uneven.eye_size": .16, "uneven.eye_opening": .18, "uneven.brow_height": .24, "uneven.cheek": .22, "uneven.nostril": .28, "uneven.mouth_corner": .22, "uneven.jaw": .22, "uneven.ear_height": .22, "uneven.ear_angle": .24, "uneven.eyelid": .22, "nose.crooked": .10, "nose.tip_shift": .16, "mouth.tilt": .10,
          "jaw.shift": .10}

# ---------------------------------------------------------------- what the averages of the scans get wrong
# head.size: the head of a woman measures 55 cm around, 3 % less than a man's, but the averages of the scans made it 52.4. With a head that small every woman had
# the shoulders and the neck of a man
# ears.lobe: the averages of the scans run out in a point, real lobes hang round
WOMEN = {"ears.lobe": .28, "head.size": .72, "neck.thickness": -.62, "jaw.definition": .25, "eyes.size": .42, "eyes.opening": .30, "eyes.roundness": .08, "eyes.spacing": .06, "brow_ridge.size": -.20, "brow_ridge.arch": .20, "brow_ridge.height": .40, "eyes.depth": -.75, "mouth.corner_height": .52, "chin.width": -.40, "chin.projection": .22, "chin.height": .18,
         "nose.tip_projection": .26, "nose.projection": .40, "nose.width": -.28, "nose.size": -.25, "nose.bridge_height": .20, "face.midface": -.35, "forehead.slope": .40, "jaw.width": -.42, "jaw.angle": -.22, "face.width": -.22, "cheekbones.width": -.15, "cheeks.fullness": .15, "under_eyes.trough": -.20, "under_eyes.bags": -.15, "eyelids.fold_height": .20}
# eyes.depth and the bridge: LEANS, the far side of the scans (Character._own_side) and this table together had pushed the eyes of women 3 mm too far forward (brow 1 mm in front of the lids, 6 in the scans): a flat face that
# (and those of men 3 mm too deep) a classifier and everybody else took for East Asian, whatever the ancestry. Measured with 8 women of each people against the averages of the scans
HER_BODY = {"shoulders.width": -.24, "arms.upper_size": -.16, "neck.trapezius": -.20, "waist.width": -.32, "hips.width": .16}  # the averages are those of soldiers
MORE = ({"shoulders.width": -.45, "arms.upper_size": -.30, "neck.thickness": -.35, "neck.trapezius": -.30, "waist.width": -.35, "hips.width": .30, "chest.bust": .25, "hands.size": -.20},  # body.masculine beyond the average woman and man
        {"shoulders.width": .45, "arms.upper_size": .30, "neck.thickness": .40, "neck.trapezius": .30, "chest.depth": .25, "back.lats": .30, "waist.width": -.10, "hands.size": .20})
# sliders with an own share that is large already (what the averages got wrong, what the years do) keep their room at the ends
ROOM = {"head.size": .85, "cheeks.smile_line": .90, "cheeks.jowls": .90, "under_eyes.bags": .70, "under_eyes.trough": .60, "eyelids.outer_hood": .70, "eyelids.hood": .50, "chin.double": .50}
# measured on 20 faces each against Farkas and Arnett: women's mouths stood 3 mm too far in front and showed 3 mm too much red, only the average black woman was right
# With hats on and hair hidden most of them still looked like young men. What tells the sexes apart then: brows, the red of the lips, the opening of the eyes, the width of the lower face
WOMEN_MOUTH = {"lips.upper": .25, "lips.center_fullness": -.10, "lips.lower_projection": -.06, "mouth.protrusion": -.32}
# mouth.corner_height: the corners of a closed mouth hung 2.4 mm below its middle, 1.6 in the scans: everybody looked sad or cross without a reason
MEN = {"ears.lobe": .28, "mouth.corner_height": .34, "neck.thickness": -.25, "face.fullness": -.22, "cheeks.lower": -.25, "jaw.definition": .25, "chin.double": -.25, "neck.fullness": -.2,
       "eyes.size": .32, "eyes.opening": .24, "eyes.depth": .45, "forehead.slope": .35, "nose.projection": .32, "face.midface": -.40, "chin.height": .28, "lips.upper": .28, "lips.lower": .28}  # like the women, 14 of each people were measured: eyes 3 mm too short, nose 3 mm too flat, middle face 3 mm too long, lips too thin
DEEP = {"eyes.depth": -.20, "eyes.tilt": -.15, "eyes.spacing": -.05}  # everybody but East Asian people: the averages set the eyes too far forward and slanted, and a classifier took women from India to Mexico for Chinese

# which way a feature leans: above 0 it belongs rather to men, below 0 rather to women. By chance alone every third woman got the brow, jaw and nose of a man
LEANS = {"brow_ridge.size": 1, "brow_ridge.height": -1, "brow_ridge.arch": -1, "forehead.slope": 1, "forehead.bulge": -1, "glabella.depth": 1, "eyes.size": -1, "eyes.opening": -1, "eyes.roundness": -1, "eyes.depth": -1, "eyes.socket": 1, "eyelids.hood": 1, "eyelids.platform": -1,
         "nose.size": 1, "nose.width": 1, "nose.length": 1, "nose.bridge_width": 1, "nose.bridge_curve": 1, "nose.tip_size": 1, "nose.wing_size": 1, "nose.nostril_size": 1, "nose.tip_height": -1, "cheeks.hollow": 1, "cheeks.apple": -1, "lips.upper": -1, "lips.lower": -1, "philtrum.length": 1,
         "jaw.width": 1, "jaw.angle": 1, "jaw.height": 1, "jaw.muscle": 1, "jaw.projection": 1, "chin.height": 1, "chin.width": 1, "chin.shape": 1, "chin.projection": 1, "chin.cleft": 1, "neck.adams_apple": 3, "neck.length": -1, "ears.size": 1, "face.length": 1, "face.heart": -1, "face.lower_face": 1}
_LEAN = np.array([LEANS.get(k, 0) for k in ORDER] + [0, 1, 0, .5, -.7, -.7, .5], float)  # the last seven belong to FACTORS

# ---------------------------------------------------------------- bodies: bones and tendons show on lean people, fat gathers in its own places, years pull everything down
def dry_bmi(ch) -> float:
    """Body mass index without the weight of trained muscle: what decides how much fat covers bones and muscles."""
    return ch.values["body.bmi"] - max(ch.values["body.muscle"], 0) * (2.5 + 2.5 * ch.body_sex)


SHOWN = {  # what everybody of normal weight shows: (women, men). Fades out toward a body mass index of 32
    "chest.collarbones": (.46, .40), "legs.kneecap": (.42, .52), "back.spine_groove": (.40, .42), "back.shoulder_blades": (.52, .58), "legs.shin": (.18, .34), "neck.muscles": (.14, .20), "body.definition": (.12, .30), "arms.shoulder_line": (.10, .26),
    "chest.sternum": (.06, .16), "back.lower_muscle": (.10, .14), "arms.elbow_size": (.0, .06), "legs.calf_muscle": (.12, .18), "legs.hamstrings": (.05, .10), "belly.abs": (.04, .10), "shoulders.bones": (.10, .08), "hips.bones": (.08, .04)}
LEAN = {"chest.collarbones": .55, "shoulders.bones": .28, "back.spine_groove": .35, "back.shoulder_blades": .35, "hips.bones": .25, "legs.kneecap": .40, "legs.shin": .35, "hands.knuckles": .35, "hands.tendons": .30, "neck.muscles": .22, "chest.sternum": .15, "arms.elbow_size": .10}
FAT = {"chest.collarbones": -.45, "waist.handles": .30, "legs.knee_fat": .45, "back.fat": .30, "neck.fullness": .25, "arms.flab": .20, "hands.finger_thickness": .30, "hands.thickness": .25, "legs.kneecap": -.4, "legs.shin": -.4, "back.spine_groove": .1}  # per 6 points of body mass index above 26
OLD = {"back.hunch": .35, "glutes.height": -.45, "glutes.size": -.25, "arms.flab": .45, "belly.lower": .30, "legs.knee_fat": .20, "hands.knuckles": .55, "hands.tendons": .55, "chest.collarbones": .20, "neck.muscles": .30, "glutes.fold": .3, "shoulders.width": -.10, "belly.sag": .10}
BUILT = {  # training changes the outline, whatever the weight: (women, men) at full muscle. The muscle maps of the base model alone only thicken a body
    "shoulders.width": (.30, .60), "back.lats": (.30, .60), "shoulders.muscle": (.35, .60), "waist.width": (-.22, -.42), "waist.handles": (-.45, -.70), "belly.size": (-.30, -.55), "back.fat": (-.2, -.4), "chest.pecs": (.10, .60), "neck.trapezius": (.15, .45), "neck.thickness": (.08, .35),
    "arms.upper_size": (.22, .42), "arms.biceps": (.35, .60), "arms.triceps": (.30, .55), "arms.forearm_muscle": (.20, .45), "legs.quads": (.45, .55), "legs.hamstrings": (.35, .45), "legs.calf_muscle": (.40, .55), "legs.knee_fat": (-.3, -.4), "glutes.size": (.25, .10), "glutes.height": (.35, .25), "back.upper_muscle": (.15, .45)}
TRAINED = {"body.definition": .95, "belly.abs": .40, "belly.obliques": .25, "chest.sternum": .30, "back.shoulder_blades": .15, "legs.shin": .15, "back.lower_muscle": .30, "back.spine_groove": .35, "arms.shoulder_line": .35, "legs.kneecap": .20, "belly.serratus": .25, "belly.v_line": .25}  # at full muscle on a lean body

# ---------------------------------------------------------------- good looks: what film stars share, and the ways in which they differ
STAR = {
    "f": ({"eyes.size": .26, "nose.nostril_size": -.20, "nose.nostril_width": -.15, "brow_ridge.height": .14, "nose.septum_width": -.15, "eyes.roundness": .10, "eyes.opening": .10, "eyes.tilt": .22, "eyelids.fold_height": .10, "eyelids.hollow": .12, "eyelids.lower_fullness": .10, "brow_ridge.size": -.44, "brow_ridge.arch": .22, "brow_ridge.outer": .10,
           "cheekbones.prominence": .38, "cheekbones.height": .30, "face.fullness": -.18, "cheeks.lower": -.40, "jaw.width": -.22, "jaw.definition": .38, "chin.width": -.12, "chin.shape": -.12, "chin.double": -.35, "nose.size": -.30, "nose.width": -.34, "nose.tip_size": -.34, "nose.bridge_width": -.28,
           "nose.tip_height": .14, "nose.wing_size": -.20, "lips.upper": .10, "lips.lower": .10, "lips.cupids_bow": .28, "lips.edge": .30, "philtrum.length": -.30, "philtrum.depth": .15, "mouth.corner_height": .10, "under_eyes.trough": -.35, "under_eyes.bags": -.25, "cheeks.smile_line": -.35, "neck.thickness": -.30,
           "neck.length": .15, "neck.throat": .30, "forehead.bulge": .12, "ears.angle": -.20, "ears.size": -.15},
          ({"eyes.size": .30, "eyes.roundness": .40, "nose.size": -.25, "lips.center_fullness": .45, "mouth.width": -.22, "chin.height": -.25, "cheeks.apple": .35, "face.lower_face": -.20, "nose.tip_height": .20},
           {"eyes.tilt": .50, "eyes.width": .30, "eyes.roundness": -.25, "cheekbones.prominence": .30, "cheeks.hollow": .30, "jaw.angle": .25, "brow_ridge.tilt": .30, "chin.shape": -.25, "lips.lower": .15},
           {"nose.bridge_height": .22, "nose.length": .12, "face.length": .18, "eyelids.fold_height": .30, "eyelids.hollow": .35, "eyes.depth": -.15, "chin.projection": .15, "neck.length": .20},
           {"cheeks.apple": .30, "mouth.width": .34, "nose.tip_height": .22, "lips.upper": -.15, "cheeks.dimples": .45, "face.fullness": .12, "eyes.opening": .05, "mouth.corners": .10},
           {"mouth.width": .22, "lips.upper": .22, "lips.lower": .22, "jaw.angle": .38, "eyes.spacing": .32, "cheeks.hollow": .34, "brow_ridge.size": .20, "nose.width": .12, "face.length": .12, "eyelids.hood": .15})),
    "m": ({"jaw.definition": .50, "jaw.angle": .34, "jaw.width": .02, "chin.projection": .30, "chin.width": .16, "chin.height": .10, "chin.double": -.45, "cheekbones.prominence": .30, "cheekbones.height": .12, "cheeks.hollow": .24, "face.fullness": -.42, "cheeks.lower": -.45, "cheeks.jowls": -.40,
           "neck.fullness": -.40, "neck.throat": .35, "brow_ridge.size": .10, "eyes.size": .14, "eyes.depth": -.10, "eyes.tilt": .10, "eyes.opening": .05, "eyelids.hollow": .12, "nose.width": -.26, "nose.size": -.10, "nose.tip_size": -.28, "nose.bridge_height": .18, "nose.wing_size": -.12, "nose.bridge_width": -.10,
           "lips.upper": .16, "lips.lower": .12, "lips.edge": .24, "philtrum.length": -.22, "under_eyes.trough": -.30, "under_eyes.bags": -.30, "cheeks.smile_line": -.25, "ears.angle": -.25, "ears.size": -.12, "mouth.corner_height": .06, "temples.fullness": .08},
          ({"brow_ridge.size": .30, "jaw.width": .25, "chin.cleft": .45, "eyelids.hood": .28, "eyes.roundness": -.25, "nose.bridge_curve": .22, "lips.upper": -.22, "chin.width": .15},
           {"eyes.size": .22, "lips.upper": .30, "lips.lower": .30, "jaw.width": -.22, "jaw.angle": -.12, "nose.size": -.20, "brow_ridge.size": -.22, "eyelids.fold_height": .15, "chin.width": -.10},
           {"face.length": .15, "chin.height": .15, "eyelids.hollow": .22, "nose.length": .10, "nose.root": .15, "jaw.slope": .12, "cheeks.hollow": .10},
           {"jaw.muscle": .35, "neck.thickness": .30, "cheekbones.width": .20, "face.lower_face": -.10, "chin.shape": .30, "mouth.width": .15},
           {"cheeks.hollow": .34, "cheekbones.height": .30, "face.width": -.20, "eyes.depth": -.20, "eyes.socket": .25, "chin.shape": -.20, "nose.bridge_width": -.15})),
}

# ---------------------------------------------------------------- simple choices
CHOICES = {
    "face.shape": {
        "natural": {}, "oval": {"face.length": .10, "jaw.width": -.25, "jaw.angle": -.30, "face.heart": .10, "forehead.width": .05, "chin.shape": -.10, "cheeks.lower": -.15},
        "round": {"face.length": -.55, "face.width": .45, "face.fullness": .50, "cheeks.fullness": .30, "jaw.angle": -.55, "chin.height": -.40, "chin.shape": -.10, "jaw.definition": -.30, "face.lower_face": -.20},
        "square": {"jaw.width": .70, "jaw.angle": .90, "chin.width": .55, "chin.shape": .60, "forehead.width": .30, "face.length": -.20, "chin.height": -.15, "jaw.slope": -.40, "jaw.definition": .35},
        "rectangular": {"face.length": .50, "jaw.width": .45, "jaw.angle": .75, "chin.width": .40, "chin.shape": .45, "forehead.width": .20, "face.width": -.15, "forehead.height": .30, "jaw.slope": -.20},
        "long": {"face.length": .85, "face.width": -.40, "chin.height": .40, "forehead.height": .30, "nose.length": .25, "face.midface": .30, "cheekbones.width": -.20},
        "heart": {"face.heart": .95, "forehead.width": .40, "jaw.width": -.60, "chin.width": -.50, "chin.shape": -.55, "cheekbones.width": .25, "jaw.angle": -.35},
        "diamond": {"cheekbones.width": .85, "cheekbones.prominence": .40, "forehead.width": -.50, "jaw.width": -.50, "chin.width": -.40, "chin.shape": -.40, "temples.fullness": -.40, "cheeks.hollow": .30},
        "triangle": {"face.heart": -.90, "forehead.width": -.45, "jaw.width": .65, "jaw.angle": .55, "chin.width": .35, "temples.fullness": -.25, "cheeks.lower": .30},
    },
    "nose.shape": {
        "natural": {}, "straight": {"nose.bridge_curve": -.05, "nose.bridge_height": .25, "nose.root": .10, "nose.tip_height": .0, "nose.crooked": 0, "nose.supratip": 0},
        "aquiline": {"nose.bridge_curve": .85, "nose.bridge_height": .40, "nose.tip_height": -.45, "nose.projection": .30, "nose.hump_position": .20, "nose.length": .25, "nose.supratip": -.10, "nose.bridge_width": -.20},
        "roman": {"nose.bridge_curve": .60, "nose.bridge_height": .75, "nose.root": .50, "nose.hump_position": .60, "nose.size": .30, "nose.length": .30, "nose.bridge_width": .25, "nose.tip_height": -.15},
        "greek": {"nose.root": .95, "nose.bridge_height": .55, "nose.bridge_curve": .05, "nose.tip_height": .0, "nose.supratip": -.15, "nose.length": .10},
        "button": {"nose.size": -.45, "nose.length": -.45, "nose.tip_height": .45, "nose.tip_size": .35, "nose.bridge_curve": -.35, "nose.projection": -.25, "nose.width": -.15, "nose.supratip": .25},
        "snub": {"nose.tip_height": .90, "nose.length": -.60, "nose.bridge_curve": -.55, "nose.nostril_height": .20, "nose.tip_size": .20, "nose.bridge_height": -.25},
        "ski_slope": {"nose.bridge_curve": -.85, "nose.tip_height": .50, "nose.supratip": .30, "nose.width": -.30, "nose.tip_size": -.20, "nose.tip_projection": .25},
        "broad": {"nose.width": .85, "nose.nostril_width": .60, "nose.tip_size": .50, "nose.bridge_width": .55, "nose.bridge_height": -.45, "nose.wing_size": .45, "nose.projection": -.20},
        "narrow": {"nose.width": -.80, "nose.bridge_width": -.70, "nose.tip_size": -.45, "nose.nostril_width": -.50, "nose.bridge_height": .30, "nose.wing_size": -.30},
        "flat": {"nose.bridge_height": -.90, "nose.projection": -.70, "nose.root": -.40, "nose.width": .45, "nose.tip_projection": -.40, "nose.bridge_width": .40},
        "hawk": {"nose.bridge_curve": 1.0, "nose.tip_height": -.85, "nose.size": .35, "nose.projection": .55, "nose.septum": .40, "nose.bridge_width": -.35, "nose.width": -.25},
        "bulbous": {"nose.tip_size": 1.0, "nose.tip_width": .60, "nose.wing_size": .60, "nose.width": .35, "nose.supratip": .35, "nose.nostril_width": .30},
        "crooked": {"nose.crooked": .75, "nose.broken": .35, "nose.tip_shift": -.35, "nose.bridge_width": .20, "nose.bridge_curve": .20},
    },
    "eyes.shape": {
        "natural": {}, "almond": {"eyes.width": .35, "eyes.roundness": -.35, "eyes.tilt": .30, "eyelids.fold_depth": .10, "eyelids.hood": -.10, "eyes.inner_length": .20},
        "round": {"eyes.roundness": .95, "eyes.opening": .35, "eyes.width": -.25, "eyes.size": .20, "eyelids.fold_height": .15, "eyes.tilt": 0},
        "hooded": {"eyelids.hood": .95, "eyelids.outer_hood": .45, "eyelids.fold_depth": .10, "eyelids.hollow": -.25, "brow_ridge.height": -.30, "eyes.depth": -.10},
        "monolid": {"eyelids.fold_depth": -1.0, "eyelids.hollow": -.55, "eyelids.epicanthic": .55, "eyes.roundness": -.40, "eyes.width": .10, "eyes.tilt": .20, "eyes.depth": .20, "eyes.opening": -.05, "eyelids.platform": -.20},
        "upturned": {"eyes.tilt": .85, "eyes.outer_corner": .35, "eyes.width": .20, "brow_ridge.tilt": .35, "eyelids.outer_hood": -.30},
        "downturned": {"eyes.tilt": -.70, "eyes.outer_corner": -.45, "eyelids.outer_hood": .25, "brow_ridge.tilt": -.35, "eyes.roundness": .15},
        "deep_set": {"eyes.depth": -.80, "eyes.socket": .60, "eyelids.hollow": .65, "brow_ridge.size": .40, "eyelids.fold_height": .15},
        "protruding": {"eyes.depth": .85, "eyes.opening": .30, "eyelids.hollow": -.20, "eyes.size": .20, "eyelids.lower_fold": .20},
        "narrow": {"eyes.roundness": -.90, "eyes.opening": -.30, "eyes.width": .25, "eyelids.hood": .20},
        "wide_set": {"eyes.spacing": .85, "nose.root_width": .30, "brow_ridge.spacing": .40}, "close_set": {"eyes.spacing": -.80, "nose.root_width": -.30, "brow_ridge.spacing": -.40},
        "doe": {"eyes.size": .55, "eyes.roundness": .55, "eyes.opening": .15, "eyelids.fold_height": .25, "eyes.tilt": .05, "eyelids.lower_fullness": .25},
        "cat": {"eyes.tilt": .95, "eyes.width": .45, "eyes.roundness": -.25, "eyes.inner_length": .45, "eyelids.outer_hood": -.35, "brow_ridge.tilt": .50, "eyes.inner_corner": -.25},
    },
    "lips.shape": {
        "natural": {}, "full": {"lips.upper": .75, "lips.lower": .75, "lips.edge": .30, "lips.center_fullness": .20}, "thin": {"lips.upper": -.75, "lips.lower": -.70, "lips.edge": -.20, "lips.roll": -.25},
        "heart": {"lips.cupids_bow": .95, "lips.center_fullness": .65, "lips.upper": .40, "lips.lower": .30, "mouth.width": -.25, "lips.corner_taper": -.40, "lips.bow_width": .20}, "bow": {"lips.cupids_bow": 1.0, "lips.upper": .30, "lips.lower": .10, "mouth.corner_height": .30, "lips.line": .45},
        "round": {"mouth.width": -.50, "lips.upper": .55, "lips.lower": .60, "lips.cupids_bow": -.45, "lips.center_fullness": .50}, "wide": {"mouth.width": .85, "lips.upper": .05, "lips.lower": .15, "lips.corner_taper": .20}, "small": {"mouth.width": -.80, "lips.upper": -.05, "lips.lower": .0},
        "heavy_lower": {"lips.lower": .85, "lips.upper": -.25, "lips.lower_projection": .35}, "heavy_upper": {"lips.upper": .85, "lips.lower": -.20, "lips.upper_projection": .40},
        "downturned": {"mouth.corner_height": -.80, "mouth.corners": -.35, "lips.line": -.10}, "upturned": {"mouth.corner_height": .80, "mouth.corners": .30, "lips.line": .15}, "pouting": {"lips.lower_projection": .70, "lips.roll": .60, "lips.lower": .45, "lips.upper": .35, "mouth.width": -.15, "chin.crease": .40},
    },
    "jaw.shape": {
        "natural": {}, "round": {"jaw.angle": -.70, "chin.shape": -.05, "jaw.definition": -.20, "chin.width": .10, "cheeks.lower": .20, "jaw.muscle": -.30}, "square": {"jaw.angle": .95, "jaw.width": .45, "chin.shape": .65, "chin.width": .40, "jaw.slope": -.35, "jaw.definition": .35},
        "pointed": {"chin.shape": -.90, "chin.width": -.60, "jaw.width": -.40, "jaw.angle": -.25, "chin.height": .20}, "wide": {"jaw.width": .90, "jaw.muscle": .40, "jaw.angle": .30}, "narrow": {"jaw.width": -.90, "jaw.muscle": -.40, "chin.width": -.30},
        "strong": {"chin.projection": .55, "jaw.definition": .65, "jaw.angle": .55, "chin.height": .30, "jaw.length": .35, "chin.width": .25, "chin.double": -.40}, "weak": {"chin.projection": -.75, "jaw.projection": -.25, "jaw.definition": -.40, "chin.height": -.30, "chin.double": .25},
        "long": {"chin.height": .75, "face.lower_face": .60, "jaw.slope": .30},
    },
    "body.type": {
        "natural": {}, "average": {}, "slim": {"body.limb_thickness": -.35, "waist.width": -.25, "belly.size": -.25, "neck.thickness": -.20, "arms.upper_size": -.10, "chest.depth": -.15},
        "athletic": {"shoulders.width": .30, "body.taper": .30, "shoulders.muscle": .30, "back.lats": .25, "belly.size": -.25, "belly.abs": .35, "legs.quads": .25, "legs.calf_muscle": .25, "glutes.projection": .15, "body.definition": .25},
        "muscular": {"shoulders.width": .45, "body.taper": .30, "body.upper_muscle": .45, "body.lower_muscle": .40, "neck.trapezius": .25, "belly.abs": .55, "body.definition": .55, "belly.size": -.20},
        "bodybuilder": {"shoulders.width": .60, "body.taper": .50, "body.upper_muscle": .95, "body.lower_muscle": .85, "neck.trapezius": .60, "neck.thickness": .30, "belly.abs": .85, "body.definition": .95, "belly.serratus": .40, "belly.v_line": .30, "belly.size": -.25},
        "swimmer": {"shoulders.width": .55, "back.lats": .60, "body.taper": .45, "torso.length": .30, "arms.length": .25, "legs.length": -.10, "shoulders.muscle": .25, "belly.abs": .35, "body.definition": .20},
        "runner": {"body.limb_thickness": -.25, "legs.calf_muscle": .35, "legs.length": .20, "belly.size": -.30, "chest.depth": -.15, "body.definition": .35, "legs.kneecap": .30, "waist.width": -.15},
        "dancer": {"body.leg_ratio": .30, "neck.length": .30, "legs.calf_muscle": .30, "glutes.height": .35, "belly.size": -.25, "back.arch": .15, "body.definition": .25, "feet.arch": .40, "shoulders.slope": -.10},
        "stocky": {"body.limb_length": -.45, "body.frame": .55, "chest.depth": .35, "chest.width": .30, "neck.thickness": .40, "neck.length": -.30, "waist.width": .20, "body.limb_thickness": .25, "torso.length": .10},
        "lanky": {"body.limb_length": .60, "body.limb_thickness": -.45, "body.frame": -.25, "neck.length": .30, "shoulders.width": -.10, "torso.length": .10, "chest.width": -.20},
        "curvy": {"hips.width": .45, "waist.width": -.45, "glutes.size": .50, "legs.thigh_size": .35, "chest.bust": .45, "hips.dips": .30, "waist.depth": -.20},
        "hourglass": {"hips.width": .50, "waist.width": -.65, "waist.depth": -.30, "chest.bust": .40, "glutes.size": .30, "hips.dips": .35, "shoulders.width": .10, "waist.handles": -.40},
        "pear": {"body.fat_pattern": .75, "shoulders.width": -.25, "chest.bust": -.25, "waist.width": -.15}, "apple": {"body.fat_pattern": -.80, "legs.length": .05, "chest.bust": .15}, "rectangle": {"waist.width": .35, "hips.width": -.35, "hips.dips": -.25, "chest.bust": -.20, "glutes.size": -.20},
        "inverted_triangle": {"shoulders.width": .60, "chest.width": .35, "hips.width": -.45, "legs.thigh_size": -.25, "back.lats": .25}, "petite": {"body.frame": -.60, "body.limb_thickness": -.20, "hands.size": -.25, "feet.size": -.25, "shoulders.width": -.30, "head.size": .10},
        "heavyset": {"body.frame": .40, "belly.size": .45, "chest.depth": .30, "neck.thickness": .35, "body.limb_thickness": .30, "face.fullness": .30, "chin.double": .30, "waist.handles": .30},
    },
}
LABELS = {"ski_slope": "Ski slope", "deep_set": "Deep set", "wide_set": "Wide set", "close_set": "Close set", "heavy_lower": "Heavy lower lip", "heavy_upper": "Heavy upper lip", "inverted_triangle": "Inverted triangle", "natural": "As the face seed says", "average": "Average", "doe": "Doe eyes", "cat": "Cat eyes", "bow": "Cupid's bow", "hawk": "Hawk, hooked"}


SLIM_NOSE = np.array([[1.3, .4, 2.0, -.1], [1.8, 1.2, 2.4, .1]])  # mm too much on each side of the nose in the averages of the scans: (women, men) x ancestry


def slim_nose(ch):
    s = min(max(ch.face_sex, 0), 1)
    return float(((1 - s) * SLIM_NOSE[0] + s * SLIM_NOSE[1]) @ ch.ancestry)


def expand(add, k=1.0, out=None):
    """Replace master sliders by the fine ones they move. {id: amount} -> {fine id: amount}"""
    out = {} if out is None else out
    for i, x in add.items():
        x = x * k
        if not x:
            continue
        if i in MASTERS:
            m = MASTERS[i]
            expand(m["less"] if x < 0 and m["less"] else m["adds"], abs(x) if x < 0 and m["less"] else x, out)
        else:
            out[i] = out.get(i, 0.0) + x
    return out


@functools.lru_cache(maxsize=1)
def _spread():
    """(features x normals) matrix of the lottery: own deviation on the diagonal, common factors behind it."""
    n = len(ORDER)
    ids = ORDER + sorted({k for f in FACTORS for k in f} - set(ORDER))
    A = np.zeros((len(ids), n + len(FACTORS)))
    A[np.arange(n), np.arange(n)] = [SPREAD[k] for k in ORDER]
    for j, f in enumerate(FACTORS):
        for k, w in f.items():
            A[ids.index(k), n + j] = w
    return ids, A


def draws(ch):
    """Normal numbers behind the features of this face, mixed from its parents: (features, uneven, star types)."""
    from .character import rng

    ids, A = _spread()
    src = ch.face_sources
    n = np.sqrt(sum(q * q for _, q in src))
    z, u, t, e = np.zeros(A.shape[1]), np.zeros(len(UNEVEN)), np.zeros(5), np.zeros(6)
    for seed, q in src:
        r = rng(seed, "features")
        f = r.standard_normal(len(FACTORS))
        t += q / n * r.standard_normal(5)
        e += q / n * r.standard_normal(6)
        u += q / n * rng(seed, "left and right").standard_normal(len(u))
        z += q / n * np.r_[r.standard_normal(len(ORDER)), f]
    z = np.clip(z, -2.2, 2.2)
    m = 1 - 2 * min(max(ch.face_sex, 0), 1)  # 1 woman .. -1 man: a third stays of what leans to the other side; people in between keep everything
    side, sure = np.sign(_LEAN) * np.sign(m), np.minimum(np.abs(_LEAN), 1) * abs(m)
    z = z - side * sure * (.65 * np.maximum(z * side, 0) + .15)
    return z, np.clip(u, -2, 2), t, e


def sliders(ch) -> dict:
    """{slider id: amount} of everything together."""
    keys = [k for k in ch.values if k in LIMITS or k in MASTERS or k in CHOICES or k.endswith((".shape_amount", ".type_amount")) or k.startswith(("identity.", "face.age", "face.masc", "body."))]
    return ch.cached("traits", lambda: _sliders(ch), ch.seed, [ch.values[k] for k in keys])


def _sliders(ch):
    from .character import age_shape

    v = ch.values
    s = ch.face_sex
    x = {}
    # what the user asked for
    for i in LIMITS:
        if v.get(i):
            x[i] = float(v[i])
    for i in MASTERS:
        if v.get(i):
            expand({i: 1.0}, float(v[i]), x)
    calm = {}
    for i, table in CHOICES.items():
        w = table.get(v.get(i), {})
        k = float(v.get(i + "_amount", 1.0))
        if w and k:
            add = expand(w, k)
            for j, a in add.items():
                x[j] = x.get(j, 0) + a
                calm[j] = max(1 - .75 * min(k, 1), 0)  # a chosen shape must not depend on the luck of the seed
            for j in w:
                calm.setdefault(j, .25)
    # the lottery
    ids, A = _spread()
    z, u, t, _ = draws(ch)
    k = 1.3 * v["identity.distinct"]
    a = v["identity.attractive"]
    f = A @ z
    for i, q in zip(ids, f):
        q = q - np.sign(q) * RARE[i] * SPREAD.get(i, .3) if i in RARE else q
        top = (2.6 - 1.3 * a) * (SPREAD.get(i, .2) + .06)  # good looks have no outliers
        q = top * np.tanh(q / top) * (1 - .28 * a)
        if LIMITS[i][0] == 0:
            q = max(q, 0)
        x[i] = x.get(i, 0) + float(q) * k * calm.get(i, 1.0)
    for (i, sd), q in zip(UNEVEN.items(), u):
        x[i] = x.get(i, 0) + float(q) * sd * v["identity.asymmetry"] * (1 - .5 * a)
    she, he, far = min(max(1 - s, 0), 1), min(max(s, 0), 1), max(-s, 0)
    for w, table in ((she, WOMEN), (she * (1 - .85 * float(ch.ancestry[3]) - .35 * float(ch.ancestry[1])), WOMEN_MOUTH), (he, MEN), (1 - float(ch.ancestry[1]), DEEP), (1 - ch.body_sex, HER_BODY), (max(-ch.body_beyond, 0), MORE[0]), (max(ch.body_beyond, 0), MORE[1])):
        for i, q in table.items():
            x[i] = x.get(i, 0) + w * q
    if far:  # face.masculine below the average woman: the bones go further by themselves (Character.head_coefficients), the size of the head stays
        for i, q in (("head.size", .45), ("brow_ridge.size", -.35), ("eyes.size", .25), ("lips.upper", .2), ("lips.lower", .2), ("jaw.width", -.2), ("nose.size", -.15)):
            x[i] = x.get(i, 0) + far * q
    # good looks
    if a > 0:
        p = np.exp(1.1 * t)
        p = p / p.sum() * 1.55
        for w, key in ((she, "f"), (he, "m")):
            if w < 1e-3:
                continue
            core, kinds = STAR[key]
            for i, q in core.items():
                x[i] = x.get(i, 0) + a * w * q * calm.get(i, 1.0)
            for c, kind in zip(p, kinds):
                for i, q in kind.items():
                    x[i] = x.get(i, 0) + a * w * float(c) * q * calm.get(i, 1.0)
    # what the body shows
    bmi, m, bs, t0 = v["body.bmi"], v["body.muscle"], ch.body_sex, ch.aging * v["body.age_effect"]
    dry = dry_bmi(ch)
    lean = float(np.clip((22.6 + 1.6 * bs - bmi) / 4.5, 0, 1.5)) + .35 * max(m, 0) * float(np.clip((29 - dry) / 5, 0, 1))
    for table, q in ((LEAN, min(lean, 1.6)), (FAT, float(np.clip((dry - 26) / 6, 0, 2.2))), (OLD, t0), (TRAINED, max(m, 0) ** 1.3 * float(np.clip((27.5 + bs - dry) / 5, 0, 1)))):
        if q > 1e-3:
            for i, w in table.items():
                x[i] = x.get(i, 0) + q * w
    seen = float(np.clip((32 - dry) / 9, 0, 1)) * (1 + .35 * min(m, 0))
    if seen > 1e-3:
        for i, (w0, w1) in SHOWN.items():
            x[i] = x.get(i, 0) + seen * ((1 - bs) * w0 + bs * w1)
    if m > 0:
        for i, (w0, w1) in BUILT.items():
            x.setdefault(i, 0)
            x[i] += m ** 1.2 * ((1 - bs) * w0 + bs * w1)
    if lean > 1.05:
        x["chest.ribs"] = x.get("chest.ribs", 0) + 1.1 * (lean - 1.05)
    if t0 > 0 and bs < 1:
        x["chest.bust_sag"] = x.get("chest.bust_sag", 0) + .6 * t0 * (1 - bs)
    # a person stays a person: natural faces reach a sum of 3.2. With dozens of face controls at their ends at once all of them give way a little. The years come on top
    x = {i: _within(i, q) for i, q in x.items()}
    total = sum(q * q for i, q in x.items() if i.split(".")[0] not in APART) ** .5
    if total > 4.2:
        give = (4.2 / total) ** .7
        x = {i: q if i.split(".")[0] in APART else q * give for i, q in x.items()}
    for i, q in age_shape(ch.aging * v["face.age_effect"]).items():
        x[i] = x.get(i, 0) + q
    x = {i: _within(i, q) for i, q in x.items()}
    return {i: q for i, q in x.items() if abs(q) > 1e-4}


def _within(i, q):
    lo, hi = LIMITS[i]
    return float(np.clip(q, lo - (.25 if lo < 0 else 0), hi + ROOM.get(i, .25)))


APART = set("ears uneven teeth hands feet eyeballs body shoulders back chest waist belly hips glutes arms legs torso".split())  # not part of that sum


# ---------------------------------------------------------------- eyelids
#         middle eastern, east asian, european, african
LID = {"height": (3.9, 2.3, 3.8, 3.3), "depth": (2.7, 1.45, 2.6, 2.2), "hollow": (1.0, -.20, .95, .35), "over": (.60, .55, .50, .45), "outer": (.05, .10, .08, .02), "inner": (.50, .22, .48, .42), "full": (.05, .30, .0, .20)}


def lids(ch) -> dict:
    """The fold of the upper eyelids in millimetres, for hm/sculpt.py."""
    x = sliders(ch)
    g = lambda k: x.get("eyelids." + k, 0.0)
    w, s = ch.ancestry, min(max(ch.face_sex, -.3), 1.3)
    p = {k: float(np.dot(w, q)) for k, q in LID.items()}
    old = ch.aging * ch.values["face.age_effect"]
    p["height"] *= 1.04 - .20 * s
    p["over"] += .30 * s
    p["hollow"] += .30 * s + .55 * old
    h = g("fold_height")
    p["height"] = float(np.clip(p["height"] + (2.6 if h > 0 else 1.7) * h, 1.1, 7.5))
    d = g("fold_depth")
    luck = draws(ch)[3][0]  # about half of East Asian people have no fold at all
    p["depth"] *= 1 - w[1] * .85 / (1 + np.exp((luck + .1) * 5))
    p["depth"] = float(np.clip(p["depth"] * (1 + .95 * min(d, 0)) + 1.1 * max(d, 0), .04, 4.2))
    b = g("hood")
    p["over"] += (.72 * p["height"] if b > 0 else .7) * b
    p["hollow"] += -.5 * max(b, 0) + .6 * max(-b, 0) + (1.9 if g("hollow") > 0 else 1.5) * g("hollow")
    p["outer"] += 1.35 * g("outer_hood")
    q = g("platform")
    p["full"] += -.9 * q
    p["over"] -= .62 * q
    p["height"] += .55 * q
    p["inner"] = float(np.clip(p["inner"] + .5 * g("fold_taper") - .25 * max(x.get("eyelids.epicanthic", 0), 0), .05, .95))
    weak = float(np.clip(p["depth"] / 1.6, 0, 1))  # without a fold there is nothing to hang over
    p["over"] *= weak
    p["outer"] *= .35 + .65 * weak
    e = x.get("uneven.eyelid", 0.0)
    if e:
        p["l"], p["r"] = ({"height": float(np.clip(p["height"] + k * e, 1, 8)), "over": p["over"] - .6 * k * e} for k in (.75, -.75))
    return p
