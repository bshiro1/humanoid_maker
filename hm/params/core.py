"""Who the person is: identity, body, face shape, expression and pose. The geometric sliders come from hm/shape_defs.py."""
from .. import poses
from ..registry import choice, integer, slider, text, toggle
from ..shape_defs import MASTERS, SLIDERS
from ..traits import CHOICES, LABELS

I, B, F, P = "Identity", "Body", "Face", "Pose"
ALL = ("shape", "skin", "hair", "outfit", "eyes")

PARAMS = [
    slider("identity.sex", "Femininity to masculinity", I, "Basics", 0.0, 0, 1, "male", "female", "0 is female, 1 is male, anything between is a natural blend.", ("gender", "masculinity", "sex"), ALL),
    slider("identity.age", "Age", I, "Basics", 28, 18, 95, "very old", "young adult", "Characters are always adults. Changes face and body shape, wrinkles, spots, skin tone and greying together.", ("years", "years old", "body age", "old", "how old"), ALL, "years"),
    slider("identity.african", "African ancestry", I, "Ancestry", 0, 0, 1, tip="Ancestry weights are mixed and normalised: 1 and 1 gives half and half. They set the average face shape and the starting skin tone.", aliases=("black",), affects=ALL),
    slider("identity.asian", "East Asian ancestry", I, "Ancestry", 0, 0, 1, aliases=("east asian", "asian"), affects=ALL),
    slider("identity.european", "European ancestry", I, "Ancestry", 0, 0, 1, aliases=("white", "caucasian"), affects=ALL),
    slider("identity.middle_eastern", "Middle Eastern ancestry", I, "Ancestry", 0, 0, 1, aliases=("arab", "persian"), affects=ALL),
    slider("identity.south_asian", "South Asian ancestry", I, "Ancestry", 0, 0, 1, tip="Face shape is a blend, because the scans have no separate South Asian group.", aliases=("indian", "desi"), affects=ALL),
    slider("identity.latin", "Latin American ancestry", I, "Ancestry", 0, 0, 1, tip="Face shape is a blend of the scanned groups.", aliases=("latino", "latina", "hispanic"), affects=ALL),
    integer("identity.face_seed", "Face seed", I, "Face lottery", 0, 0, 2**31 - 1, "Every number is a different person. 0 uses the character's own seed.", ("random face",), ALL),
    text("identity.face_mix", "Mixed faces", I, "Face lottery", "", "Faces this person takes after: face seeds with weights, for example 812:0.6, 45:0.4. Written by the mix and family tools; empty uses the face seed alone.", ("parents", "blend of faces"), ALL),
    slider("identity.distinct", "Distinctiveness", I, "Face lottery", 0.8, 0, 1.6, "striking, unusual features", "average, generic face", "How far the face is from the average of its group: its own nose, jaw, lips, eyes, ears. 0.8 is as different as real people are.", ("variation", "uniqueness", "variety"), ALL),
    slider("identity.asymmetry", "Asymmetry", I, "Face lottery", 1.0, 0, 2.5, "clearly lopsided", "perfectly mirrored", "Real faces are never symmetrical. 1 is natural.", ("symmetry",), ALL),
    slider("identity.attractive", "Good looks", I, "Face lottery", 0.5, 0, 1, "film star", "as real people are", "Moves the face toward what film stars share (clear jaw and cheekbones, balanced nose, bright eyes, defined lips), in a way that differs from face to face.", ("beauty", "handsome", "pretty", "attractive", "beautiful", "good looking", "refinement"), ALL),
    slider("face.masculine", "Feminine to masculine face", F, "Face", 0, -1, 1, "masculine face", "feminine face", "Changes only the face, on top of the overall setting.", ("feminine face", "masculine face", "face gender"), ALL),
    slider("body.masculine", "Feminine to masculine body", B, "Overall", 0, -1, 1, "masculine body", "feminine body", "Changes only the body, on top of the overall setting.", ("feminine body", "masculine body", "body gender"), ("shape", "outfit")),
    slider("body.height", "Height", B, "Size", 0, 0, 215, tip="0 picks the average for the sex. Otherwise 140 to 215 cm.", aliases=("tall", "short", "height_cm"), unit="cm"),
    slider("body.bmi", "Weight for height", B, "Size", 23, 15.5, 45, "very heavy", "underweight", "Body mass index. 18.5 to 25 is average, 30 and up is obese. Fat goes where it goes on real people of that size.", ("weight", "fat", "bmi", "overweight", "skinny", "thin", "heavy"), unit="kg/m²"),
    slider("body.muscle", "Muscle", B, "Size", 0.0, -1, 1.5, "bodybuilder", "no muscle tone", "Changes composition at the same weight: more muscle means less fat.", ("muscular", "strong", "buff", "athletic", "ripped", "jacked")),
    slider("body.age_effect", "Age on the body", B, "Size", 1.0, 0, 1.5, tip="How strongly age shows on the body.", aliases=("ageing of the body",)),
    slider("face.age_effect", "Age on the face", F, "Face", 1.0, 0, 1.5, "ages badly", "ages well", "How strongly age shows on the face.", ("aged face",), ("shape", "skin")),
    choice("pose.name", "Pose", P, "Pose", "relaxed", poses.table(),
           "Only for pictures. Exported characters are always rigged in the A-pose.", ("stance",), ("pose",)),
    slider("pose.head_turn", "Head turn", P, "Head", 0, -1, 1, "to the character's left", "to the right", affects=("pose",)),
    slider("pose.head_nod", "Head nod", P, "Head", 0, -1, 1, "looking down", "looking up", affects=("pose",)),
    slider("pose.head_tilt", "Head tilt", P, "Head", 0, -1, 1, "toward the left shoulder", "toward the right shoulder", affects=("pose",)),
    slider("pose.look_x", "Look sideways", P, "Eyes", 0, -1, 1, "to the character's left", "to the right", aliases=("gaze",), affects=("pose",)),
    slider("pose.look_y", "Look up or down", P, "Eyes", 0, -1, 1, "up", "down", affects=("pose",)),
    slider("pose.slouch", "Slouch", P, "Posture", 0, -1, 1, "slumped", "very upright", aliases=("posture",), affects=("pose",)),
    choice("expression.mood", "Mood", P, "Expression", "neutral", poses.moods(),
           "A ready-made facial expression.", ("emotion", "facial expression", "smile"), ("pose",)),
    slider("expression.strength", "Mood strength", P, "Expression", 1.0, 0, 1.5, affects=("pose",)),
]

_EXPR = {  # ARKit names in plain words
    "browDown": ("Brows down", "Brows"), "browInnerUp": ("Inner brows up", "Brows"), "browOuterUp": ("Outer brows up", "Brows"), "cheekPuff": ("Puffed cheeks", "Cheeks"), "cheekSquint": ("Cheeks raised", "Cheeks"),
    "cheekSuck": ("Cheeks sucked in", "Cheeks"), "eyeBlink": ("Eyes closed", "Eyelids"), "eyeSquint": ("Squint", "Eyelids"), "eyeWide": ("Eyes wide", "Eyelids"), "jawOpen": ("Mouth open", "Jaw"), "jawForward": ("Jaw forward", "Jaw"),
    "jawLeft": ("Jaw left", "Jaw"), "jawRight": ("Jaw right", "Jaw"), "mouthClose": ("Lips closed over open jaw", "Mouth"), "mouthDimple": ("Dimples pulled in", "Mouth"), "mouthFrown": ("Mouth corners down", "Mouth"),
    "mouthFunnel": ("Lips funnel", "Mouth"), "mouthLeft": ("Mouth left", "Mouth"), "mouthRight": ("Mouth right", "Mouth"), "mouthLowerDown": ("Lower lip down", "Mouth"), "mouthPress": ("Lips pressed", "Mouth"),
    "mouthPucker": ("Pucker", "Mouth"), "mouthRollLower": ("Lower lip rolled in", "Mouth"), "mouthRollUpper": ("Upper lip rolled in", "Mouth"), "mouthShrugLower": ("Lower lip shrug", "Mouth"), "mouthShrugUpper": ("Upper lip shrug", "Mouth"),
    "mouthSmile": ("Smile", "Mouth"), "mouthStretch": ("Mouth stretched", "Mouth"), "mouthUpperUp": ("Upper lip raised", "Mouth"), "noseSneer": ("Sneer", "Nose"), "tongueOut": ("Tongue out", "Tongue"), "lipTightener": ("Lips tight", "Mouth"),
}
SIDED = {"browDown", "browOuterUp", "cheekSquint", "cheekSuck", "eyeBlink", "eyeSquint", "eyeWide", "mouthDimple", "mouthFrown", "mouthLowerDown", "mouthPress", "mouthSmile", "mouthStretch", "mouthUpperUp", "noseSneer", "lipTightener"}
for _k, (_l, _g) in _EXPR.items():
    for _s in (("Left", "Right") if _k in SIDED else ("",)):
        PARAMS.append(slider(f"expression.{_k}{_s}", _l + (f" ({_s.lower()})" if _s else ""), P, f"Expression: {_g}", 0, 0, 1, tip=f"ARKit blendshape {_k}{_s}.", affects=("pose",)))

_GROUP = {"head": "Head", "face": "Face", "forehead": "Forehead", "brow_ridge": "Brow bone", "glabella": "Brow bone", "temples": "Forehead", "eyes": "Eyes", "eyelids": "Eyelids", "under_eyes": "Under the eyes", "eyeballs": "Eyes", "nose": "Nose",
          "cheekbones": "Cheekbones", "cheeks": "Cheeks", "mouth": "Mouth", "lips": "Lips", "philtrum": "Lips", "jaw": "Jaw", "chin": "Chin", "ears": "Ears", "neck": "Neck", "shoulders": "Shoulders", "chest": "Chest", "back": "Back", "waist": "Waist and belly",
          "belly": "Waist and belly", "hips": "Hips", "glutes": "Hips", "torso": "Proportions", "arms": "Arms", "hands": "Hands", "legs": "Legs", "feet": "Feet", "teeth": "Teeth", "fantasy": "Fantasy shapes", "uneven": "Left and right", "body": "Overall"}
_BODY = {"body", "neck", "shoulders", "chest", "back", "waist", "belly", "hips", "glutes", "torso", "arms", "hands", "legs", "feet"}
_CHOICE = {  # label, section, group, tip, aliases
    "face.shape": ("Face shape", F, "Face", "A quick way to set the outline of the face. The fine sliders still work on top.", ("shape of the face", "face type")),
    "nose.shape": ("Nose type", F, "Nose", "A quick way to set the whole nose. The fine sliders still work on top.", ("shape of the nose", "nose style", "type of nose")),
    "eyes.shape": ("Eye shape", F, "Eyes", "A quick way to set eyes and eyelids. The fine sliders still work on top.", ("shape of the eyes", "eye type")),
    "lips.shape": ("Lip shape", F, "Lips", "A quick way to set the mouth. The fine sliders still work on top.", ("mouth shape", "shape of the mouth", "lip type")),
    "jaw.shape": ("Jaw type", F, "Jaw", "A quick way to set jaw and chin. The fine sliders still work on top.", ("shape of the jaw", "jawline type")),
    "body.type": ("Body type", B, "Overall", "Build and proportions, on top of height, weight and muscle.", ("build", "body shape", "physique", "figure", "somatotype")),
}
for _id, (_l, _sec, _g, _t, _al) in _CHOICE.items():
    PARAMS.append(choice(_id, _l, _sec, _g, "natural", [(k, LABELS.get(k, k.replace("_", " ").capitalize()) if k != "natural" or _id != "body.type" else "Natural") for k in CHOICES[_id]], _t, _al, ALL if _id in ("eyes.shape", "lips.shape") else ("shape",)))
    PARAMS.append(slider(_id + "_amount", _l + " strength", _sec, _g, 1.0, 0, 1.4, "exaggerated", "none", f"How strongly the choice {_id} shows.", affects=("shape",)))
for _id, _s in MASTERS.items():
    g = _s["group"]
    PARAMS.append(slider(_id, _s["label"], B if g in _BODY else F, _GROUP.get(g, g.replace("_", " ").capitalize()), 0, _s["min"], _s["max"], _s["plus"], _s["minus"], _s["tip"], _s["aliases"]))
for _s in SLIDERS:
    g = _s["group"]
    PARAMS.append(slider(_s["id"], _s["label"], "Fantasy" if g == "fantasy" else B if g in _BODY else F, _GROUP.get(g, g.replace("_", " ").capitalize()), 0, _s["min"], _s["max"], _s["plus"], _s["minus"], _s["tip"], _s["aliases"]))
