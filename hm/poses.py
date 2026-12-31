"""Poses, hand shapes, moods, lip-sync shapes and gaze.

    rot = pose(values, J, V)     joint name -> 3x3 matrix or axis-angle (radians) about the world axes of the rest pose, relative to the parent
    rot.root                     how far the hips travel (metres), so that feet, knees or seat rest on the ground
    rot.seat                     what the person sits on: {"top", "centre", "size"} or None

A pose is a small function that says where feet, hips, hands and face go; the limbs are solved for the body at hand. With `V` (the unposed
skin) hands find the skin of thin, heavy and muscular people alike, and arms move out of the way of a belly. Feet always end flat on the floor.
Joint names, angles in degrees, `x` outward from the middle of the body, `y` up, `z` to the front: see `Rig`. New pose: one more `@_pose(...)`.
"""
from __future__ import annotations

import functools
import math

import numpy as np

# ---------------------------------------------------------------- moods: ARKit shapes; a name without Left or Right means both sides
MOODS = {
    "neutral": {},
    "content": {"mouthSmile": .22, "cheekSquint": .12, "eyeSquint": .08},
    "happy": {"mouthSmile": .78, "cheekSquint": .50, "eyeSquint": .35, "mouthUpperUp": .46, "mouthLowerDown": .10, "mouthDimple": .12, "jawOpen": .03},
    "laughing": {"mouthSmile": .85, "cheekSquint": .9, "eyeSquint": .85, "eyeBlink": .08, "jawOpen": .34, "mouthUpperUp": .42, "mouthLowerDown": .22, "browDown": .08, "noseSneer": .12},
    "sad": {"mouthFrown": .42, "browInnerUp": .72, "eyeBlink": .14, "mouthShrugLower": .32, "browDown": .10, "mouthPress": .1},
    "crying": {"mouthFrown": .6, "browInnerUp": .85, "eyeSquint": .6, "eyeBlink": .22, "mouthStretch": .42, "mouthShrugLower": .45, "cheekSquint": .4, "jawOpen": .08, "browDown": .25, "noseSneer": .18},
    "angry": {"browDown": 1.0, "eyeSquint": .42, "noseSneer": .42, "mouthPress": .5, "mouthFrown": .34, "jawForward": .2, "lipTightener": .5, "browOuterUp": .12},
    "furious": {"browDown": 1.0, "eyeWide": .28, "noseSneer": .8, "mouthUpperUp": .55, "mouthLowerDown": .55, "jawOpen": .24, "mouthStretch": .35, "cheekSquint": .4},
    "afraid": {"browInnerUp": .9, "browOuterUp": .5, "eyeWide": .75, "mouthStretch": .55, "jawOpen": .13, "mouthLowerDown": .15, "browDown": .1},
    "surprised": {"browInnerUp": .8, "browOuterUp": .85, "eyeWide": .7, "jawOpen": .36, "mouthFunnel": .22},
    "disgusted": {"noseSneer": .85, "mouthUpperUp": .42, "browDown": .5, "eyeSquint": .35, "mouthFrown": .25, "mouthShrugLower": .35, "cheekSquint": .3},
    "contempt": {"mouthSmileLeft": .4, "mouthDimpleLeft": .4, "cheekSquintLeft": .2, "eyeSquint": .16, "browOuterUpRight": .3, "mouthPressRight": .2},
    "pain": {"browDown": .7, "eyeSquint": .8, "eyeBlink": .35, "mouthStretch": .55, "mouthUpperUp": .32, "noseSneer": .45, "cheekSquint": .65, "jawOpen": .08, "browInnerUp": .35},
    "tired": {"eyeBlink": .34, "browInnerUp": .16, "mouthFrown": .12, "jawOpen": .02},
    "suspicious": {"browDownLeft": .55, "browDownRight": .35, "eyeSquint": .48, "mouthPress": .22, "mouthLeft": .12, "browOuterUpRight": .18},
    "confident": {"mouthSmileLeft": .28, "mouthSmileRight": .16, "eyeSquint": .18, "browDown": .12, "cheekSquint": .1},
    "flirty": {"mouthSmileLeft": .5, "mouthSmileRight": .32, "eyeBlink": .2, "eyeSquint": .22, "browOuterUpLeft": .5, "mouthPucker": .06, "mouthDimpleLeft": .2, "cheekSquint": .18},
    "worried": {"browInnerUp": .7, "browDown": .2, "mouthFrown": .2, "mouthPress": .25, "mouthRollLower": .2, "eyeWide": .1},
    "focused": {"browDown": .35, "eyeSquint": .3, "mouthPress": .16, "lipTightener": .2},
    "shouting": {"jawOpen": .72, "mouthStretch": .4, "mouthUpperUp": .5, "mouthLowerDown": .5, "browDown": .7, "noseSneer": .5, "eyeSquint": .35, "cheekSquint": .35},
    "friendly": {"mouthSmileLeft": .40, "mouthSmileRight": .36, "cheekSquint": .24, "eyeSquint": .16, "browInnerUp": .08, "mouthDimple": .06},
    "grinning": {"mouthSmile": .78, "cheekSquint": .6, "eyeSquint": .45, "mouthUpperUp": .34, "mouthLowerDown": .14, "jawOpen": .05, "mouthDimple": .2},
    "smug": {"mouthSmileLeft": .48, "mouthSmileRight": .14, "eyeBlink": .24, "eyeSquint": .2, "browOuterUp": .4, "browInnerUp": .14, "mouthPress": .18, "cheekSquintLeft": .24, "mouthDimpleLeft": .25},
    "proud": {"mouthSmile": .2, "eyeBlink": .1, "eyeSquint": .12, "mouthPress": .18, "browOuterUp": .1, "jawForward": .06},
    "determined": {"browDown": .78, "eyeSquint": .34, "mouthPress": .42, "lipTightener": .45, "jawForward": .24, "noseSneer": .1},
    "stern": {"browDown": .55, "eyeSquint": .16, "mouthPress": .28, "mouthFrown": .24, "lipTightener": .2, "browOuterUp": .06},
    "bored": {"eyeBlink": .30, "mouthLeft": .16, "mouthFrown": .12, "browInnerUp": .06, "browOuterUp": .12, "mouthPress": .14},
    "confused": {"browDownLeft": .5, "browOuterUpRight": .5, "browInnerUp": .3, "eyeSquintLeft": .3, "mouthFrownLeft": .16, "mouthPucker": .14, "mouthRight": .12, "jawOpen": .02},
    "annoyed": {"browDown": .4, "eyeBlink": .22, "eyeSquint": .2, "mouthLeft": .22, "mouthPress": .3, "mouthDimpleLeft": .25, "noseSneerLeft": .12},
    "sleepy": {"eyeBlink": .56, "browInnerUp": .24, "browOuterUp": .16, "jawOpen": .05, "mouthFrown": .06},
    "yawning": {"jawOpen": .80, "mouthFunnel": .18, "mouthStretch": .18, "eyeBlink": .72, "eyeSquint": .55, "browInnerUp": .55, "browOuterUp": .20, "noseSneer": .18, "cheekSquint": .30, "mouthUpperUp": .12},
    "sleeping": {"eyeBlink": 1.0, "jawOpen": .035, "mouthFrown": .05},
    "relieved": {"eyeBlink": .5, "browInnerUp": .4, "mouthSmile": .26, "mouthFunnel": .12, "jawOpen": .05, "cheekSquint": .12},
    "wink": {"eyeBlinkLeft": 1.0, "eyeSquintLeft": .5, "cheekSquintLeft": .5, "mouthSmileLeft": .56, "mouthSmileRight": .36, "browDownLeft": .15, "browOuterUpRight": .25},
    "kiss": {"mouthPucker": .85, "mouthFunnel": .15, "eyeBlink": .35, "browInnerUp": .15, "cheekSuck": .1},
    "shy": {"mouthSmile": .22, "mouthPress": .25, "mouthRollLower": .25, "browInnerUp": .35, "eyeBlink": .12, "cheekSquint": .12},
    "thoughtful": {"browDownLeft": .16, "browInnerUp": .22, "eyeSquint": .16, "mouthPucker": .12, "mouthPress": .16, "mouthLeft": .08},
    "pleading": {"browInnerUp": .95, "eyeWide": .22, "mouthFrown": .3, "mouthShrugLower": .3, "jawOpen": .03},
    "awe": {"browInnerUp": .55, "browOuterUp": .4, "eyeWide": .45, "jawOpen": .17, "mouthSmile": .08},
    "screaming": {"jawOpen": .95, "mouthStretch": .5, "mouthLowerDown": .4, "mouthUpperUp": .3, "browInnerUp": .7, "browDown": .3, "eyeSquint": .45, "eyeBlink": .15, "cheekSquint": .3, "noseSneer": .3},
    "effort": {"browDown": .75, "eyeSquint": .75, "eyeBlink": .25, "mouthStretch": .5, "mouthUpperUp": .4, "mouthLowerDown": .4, "cheekSquint": .5, "noseSneer": .4, "jawForward": .1},
    "crazy": {"eyeWide": .85, "mouthSmile": .8, "browInnerUp": .5, "browOuterUp": .35, "mouthUpperUp": .5, "mouthLowerDown": .35, "jawOpen": .12, "browDownLeft": .3},
    "evil": {"browDown": .95, "browOuterUp": .42, "eyeSquint": .34, "mouthSmileLeft": .68, "mouthSmileRight": .44, "noseSneerLeft": .35, "noseSneerRight": .18, "cheekSquintLeft": .4, "cheekSquintRight": .2, "mouthDimpleLeft": .3, "mouthUpperUpLeft": .16},
    "drunk": {"eyeBlinkLeft": .5, "eyeBlinkRight": .38, "mouthSmileLeft": .35, "mouthSmileRight": .15, "browInnerUp": .3, "jawOpen": .07, "mouthLowerDown": .1},
    "whispering": {"jawOpen": .07, "mouthFunnel": .32, "mouthPucker": .18, "browInnerUp": .15, "eyeSquint": .12},
    "talking": {"jawOpen": .15, "mouthUpperUp": .12, "mouthLowerDown": .24, "mouthStretch": .1, "browInnerUp": .12},
    "singing": {"jawOpen": .46, "mouthFunnel": .28, "browInnerUp": .45, "eyeBlink": .45, "mouthUpperUp": .1},
    "chewing": {"jawOpen": .06, "jawLeft": .3, "mouthPress": .3, "cheekPuff": .16, "mouthClose": .05},
    "blowing": {"cheekPuff": .7, "mouthPucker": .55, "mouthFunnel": .1, "browInnerUp": .1},
    "dead": {"eyeBlink": .42, "jawOpen": .13, "mouthFrown": .1, "mouthLowerDown": .05},
}
MOOD_WORDS = {  # what people may type for the moods that hm/lexicon.py does not know
    "friendly": "warm welcoming smile kind approachable", "grinning": "grin toothy smile big smile", "smug": "smirk self satisfied arrogant", "proud": "pride dignified noble", "determined": "resolute brave fierce resolve",
    "stern": "strict severe grim serious", "bored": "boredom indifferent unimpressed", "confused": "puzzled perplexed baffled", "annoyed": "irritated fed up eye roll", "sleepy": "drowsy half asleep", "yawning": "yawn gaping", "sleeping": "asleep eyes closed unconscious",
    "relieved": "relief phew sigh", "wink": "winking", "kiss": "kissing pout duck face", "shy": "embarrassed bashful", "thoughtful": "thinking pensive pondering", "pleading": "begging puppy eyes", "awe": "amazed wonder", "screaming": "scream terror yell",
    "effort": "straining lifting exertion gritted teeth", "crazy": "insane mad manic maniac", "evil": "villain sinister wicked grin malicious", "drunk": "tipsy intoxicated", "whispering": "whisper", "talking": "speaking speech", "singing": "song", "chewing": "eating",
    "blowing": "blow whistle puffed cheeks", "dead": "corpse lifeless",
}
VISEMES = {  # the fifteen lip-sync shapes that speech tools send (Oculus / VRM order): sound -> shapes
    "sil": {}, "PP": {"mouthPress": .5, "mouthRollLower": .32, "mouthRollUpper": .28, "mouthClose": .03, "jawOpen": .02}, "FF": {"mouthRollLower": .62, "mouthUpperUp": .28, "jawOpen": .05, "mouthShrugLower": .15, "mouthStretch": .1},
    "TH": {"jawOpen": .13, "tongueOut": .34, "mouthUpperUp": .16, "mouthLowerDown": .22}, "DD": {"jawOpen": .11, "tongueUp": .5, "mouthUpperUp": .16, "mouthLowerDown": .26, "mouthStretch": .14}, "kk": {"jawOpen": .18, "mouthUpperUp": .14, "mouthLowerDown": .22, "mouthStretch": .12},
    "CH": {"jawOpen": .08, "mouthFunnel": .58, "mouthPucker": .22, "mouthUpperUp": .2, "mouthLowerDown": .2}, "SS": {"jawOpen": .035, "mouthStretch": .42, "mouthSmile": .18, "mouthUpperUp": .22, "mouthLowerDown": .3}, "nn": {"jawOpen": .1, "tongueUp": .7, "mouthUpperUp": .1, "mouthLowerDown": .18},
    "RR": {"jawOpen": .12, "mouthFunnel": .34, "mouthPucker": .26, "tongueUp": .4}, "aa": {"jawOpen": .56, "mouthLowerDown": .26, "mouthUpperUp": .14, "mouthStretch": .1}, "E": {"jawOpen": .27, "mouthStretch": .36, "mouthSmile": .22, "mouthLowerDown": .3, "mouthUpperUp": .16},
    "I": {"jawOpen": .13, "mouthSmile": .42, "mouthStretch": .36, "mouthLowerDown": .28, "mouthUpperUp": .16}, "O": {"jawOpen": .34, "mouthFunnel": .6, "mouthPucker": .28}, "U": {"jawOpen": .12, "mouthPucker": .78, "mouthFunnel": .34},
}
_SOUNDS = {"sil": "silence", "PP": "p, b, m", "FF": "f, v", "TH": "th", "DD": "t, d", "kk": "k, g", "CH": "ch, sh, j", "SS": "s, z", "nn": "n, l", "RR": "r", "aa": "ah", "E": "eh", "I": "ee", "O": "oh", "U": "oo"}
for _k, _d in VISEMES.items():
    if _k != "sil":
        MOODS["say_" + _k.lower()] = _d


def _expand(shapes, strength):
    from . import model

    names, out = set(model.base().expr_names), {}
    for k, w in shapes.items():
        for n in ([k] if k in names else [k + "Left", k + "Right"]):
            if n in names:
                out[n] = max(out.get(n, 0), float(np.clip(w * strength, 0, 1)))
    return out


def mood(name, strength=1.0):
    """Expression weights of a mood or a lip-sync shape ("say_aa")."""
    return _expand(MOODS.get(name, {}), strength)


def viseme(name, strength=1.0):
    """Expression weights of one of the fifteen speech sounds: sil PP FF TH DD kk CH SS nn RR aa E I O U"""
    return _expand(VISEMES.get(name, {}), strength)


GAZE_X, GAZE_Y = 0.61, 0.44  # radians at slider value 1


def gaze_lids(x, y):
    """Eyelids follow the eyeball."""
    out = {}
    if x:
        a, c = ("eyeLookOutLeft", "eyeLookInRight") if x > 0 else ("eyeLookInLeft", "eyeLookOutRight")
        out[a] = out[c] = abs(x)
    if y:
        k = "Up" if y > 0 else "Down"
        out[f"eyeLook{k}Left"] = out[f"eyeLook{k}Right"] = abs(y)
    return out


# ---------------------------------------------------------------- hands: degrees per joint (knuckle, middle, tip) for index, middle, ring, little finger; spread; thumb (toward the palm, toward the fingers, bend, bend)
HANDS = {
    "relaxed": ("Relaxed", "natural loose", ((16, 24, 12), (22, 30, 15), (27, 33, 17), (31, 32, 17)), -.22, (18, 36, 8, 12)),
    "flat": ("Flat, fingers together", "straight karate salute", ((1, 3, 2), (1, 3, 2), (2, 3, 2), (3, 4, 2)), -.55, (6, 34, 6, 2)),
    "open": ("Open, fingers spread", "splayed wide stop five", ((-4, 5, 3), (-3, 6, 3), (-3, 7, 4), (-3, 8, 4)), .75, (-6, -4, 2, 0)),
    "fist": ("Fist", "clenched punch closed", ((78, 98, 52), (82, 100, 55), (85, 100, 55), (86, 98, 52)), -.3, (-1, 33, 37, 64)),
    "loose_fist": ("Loose fist", "half closed carrying", ((48, 62, 30), (54, 66, 32), (58, 68, 32), (60, 66, 32)), -.3, (30, 46, 0, 8)),
    "grip": ("Holding a handle", "grip sword hilt stick rail grab", ((58, 78, 34), (64, 80, 36), (68, 80, 36), (70, 78, 34)), -.3, (28, 48, 0, 46)),
    "grip_thick": ("Holding a bottle", "cup glass can bottle mug", ((38, 46, 26), (42, 50, 28), (46, 52, 28), (48, 52, 28)), -.12, (50, 4, 12, 20)),
    "trigger": ("Finger on the trigger", "gun pistol rifle shoot", ((26, 44, 22), (66, 80, 36), (70, 80, 36), (72, 78, 34)), -.3, (16, 41, 17, 39)),
    "point": ("Pointing", "index finger pointing", ((2, 6, 3), (72, 92, 48), (78, 94, 50), (80, 92, 48)), -.2, (1, 33, 37, 49)),
    "thumbs_up": ("Thumb up", "like good ok approve", ((80, 98, 52), (83, 100, 55), (85, 100, 55), (86, 98, 52)), -.3, (-14, -22, -8, -14)),
    "peace": ("Peace sign", "victory two v sign", ((0, 4, 2), (0, 4, 2), (78, 96, 50), (80, 94, 48)), .9, (12, 48, 52, 43)),
    "ok": ("OK sign", "perfect ring gesture", ((46, 58, 26), (8, 14, 8), (3, 10, 6), (-3, 8, 5)), .5, (-14, 9, 22, 56)),
    "pinch": ("Pinching something small", "pen key needle paint brush tweezers", ((48, 52, 20), (54, 56, 24), (58, 62, 30), (60, 62, 30)), -.3, (-3, 19, 42, 44)),
    "phone": ("Holding a phone", "flat thing card book tablet", ((26, 40, 26), (30, 42, 28), (34, 44, 28), (38, 44, 28)), .0, (26, -2, 6, 10)),
    "typing": ("Typing", "keyboard piano", ((20, 32, 16), (18, 36, 18), (22, 34, 17), (26, 30, 15)), .12, (20, 10, 10, 12)),
    "cup": ("Cupped", "bowl scoop begging water", ((20, 22, 14), (24, 24, 14), (27, 24, 14), (30, 24, 14)), -.55, (26, 26, 8, 10)),
    "claw": ("Claw", "monster grab zombie", ((-6, 58, 36), (-4, 60, 38), (-4, 60, 38), (-4, 58, 36)), .7, (14, -12, 12, 44)),
    "rock": ("Rock horns", "metal horns devil", ((0, 5, 3), (78, 96, 50), (80, 96, 50), (0, 6, 4)), .3, (11, 48, 52, 38)),
    "call": ("Call me", "telephone shaka surf", ((78, 96, 50), (82, 98, 52), (82, 96, 50), (-4, 6, 4)), .4, (-14, -24, -6, -10)),
    "press": ("Resting on something", "lean table knee", ((4, 16, 8), (5, 18, 9), (7, 19, 9), (9, 20, 10)), .16, (-9, 8, 4, 4)),
    "limp": ("Limp", "dead asleep unconscious", ((24, 34, 18), (30, 40, 20), (34, 42, 22), (38, 42, 22)), .06, (20, 14, 10, 14)),
}
_FINGERS = ("index", "middle", "ring", "pinky")


def _aa(v):
    """Axis-angle -> 3x3"""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    a = math.sqrt(x * x + y * y + z * z)
    if a < 1e-9:
        return np.eye(3)
    x, y, z = x / a, y / a, z / a
    c, s = math.cos(a), math.sin(a)
    t = 1 - c
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y], [t * x * y + s * z, t * y * y + c, t * y * z - s * x], [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def _log(R):
    """3x3 -> axis-angle"""
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    a = math.acos(c)
    if a < 1e-7:
        return np.zeros(3)
    if math.pi - a < 1e-4:
        w = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        return a * w / max(np.linalg.norm(w), 1e-9)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _turn(pitch=0.0, yaw=0.0, roll=0.0):
    """Degrees. Positive pitch leans or nods forward, yaw turns to the person's left, roll leans to the person's right (the left side goes up)."""
    return _aa((0, math.radians(yaw), 0)) @ _aa((math.radians(pitch), 0, 0)) @ _aa((0, 0, math.radians(roll)))


def _n(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _frame(d, h):
    x = _n(d)
    h = np.asarray(h, float)
    y = h - x * (h @ x)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(x, [0.31, 0.77, 0.55])
    y = _n(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def _within(R, limit):
    """The same rotation, at most `limit` degrees."""
    w = _log(R)
    a = np.linalg.norm(w)
    m = math.radians(limit)
    return R if a <= m else _aa(w * (m / a))


@functools.lru_cache(maxsize=1)
def _names():
    from . import model

    b = model.base()
    return {n: i for i, n in enumerate(b.joint_names)}, [int(p) for p in b.joint_parents]


SPOTS = {  # places on the skin a hand can find: from a point inside (joint a to joint b) toward a direction
    "hip": ("hips", "spine_1", .35, (1, 0, .12)), "waist": ("spine_1", "spine_2", .3, (1, 0, 0)), "belly": ("spine_1", "spine_2", .2, (0, 0, 1)), "belly_low": ("hips", "spine_1", .1, (0, -.05, 1)), "chest": ("spine_3", "neck", .25, (0, 0, 1)),
    "heart": ("spine_3", "neck", .35, (.32, 0, 1)), "back_low": ("hips", "spine_1", .75, (0, 0, -1)), "pocket": ("leg", "knee", .02, (1, 0, .75)), "thigh": ("leg", "knee", .55, (0, .1, 1)), "thigh_far": ("leg", "knee", .8, (0, .1, 1)), "thigh_side": ("leg", "knee", .3, (1, 0, 0)),
    "knee": ("knee", "knee", 0, (0, 0, 1)), "shin": ("knee", "foot", .45, (0, 0, 1)), "chin": ("neck", "head", .72, (0, -.12, 1)), "ear": ("head", "head", 0, (1, .12, -.05)), "temple": ("head", "head", 0, (.8, .62, .72)), "forehead": ("head", "head", 0, (0, .85, .9)),
    "mouth": ("head", "head", 0, (0, .02, 1)), "cheek": ("head", "head", 0, (.62, .06, .8)), "head_back": ("head", "head", 0, (.3, .5, -1)), "nape": ("neck", "head", .55, (.1, .1, -1)), "upper_arm": ("arm", "elbow", .7, (1, .3, .8)),
}


@functools.lru_cache(maxsize=1)
def _skin():
    """Template facts used to keep hands on the skin and arms out of the body: sample points, whose joint moves them, and the spots."""
    from . import model

    b = model.base()
    at, _ = _names()
    V = b.V.astype(np.float64)
    ids = np.unique(b.F[b.faces_of("head", "body")])
    W = np.asarray(b.weights[ids].todense())
    ctrl = b.deform_control
    main = ctrl[W.argmax(1)]
    names = np.array(b.joint_names)
    arm = {s: np.isin(main, [at[n] for n in at if n.startswith((s + "_arm", s + "_elbow", s + "_hand"))]) for s in ("left", "right")}
    # one point per 1.8 cm of skin
    cell = np.floor(V[ids] / .018).astype(np.int64)
    _, first = np.unique(cell @ [73856093, 19349663, 83492791], return_index=True)
    keep = np.zeros(len(ids), bool)
    keep[first] = True
    arms = arm["left"] | arm["right"]
    share = np.zeros(len(ids))
    for d, n in enumerate(b.deform_names):
        if any(k in n for k in ("_arm", "_elbow", "_hand")):
            share += W[:, d]
    body = ids[keep & (share < .02)]
    limb = {}
    for s in ("left", "right"):
        m = keep & arm[s]
        a, e = b.joints[at[s + "_arm"]], b.joints[at[s + "_elbow"]]
        along = (V[ids] - a) @ (e - a) / ((e - a) @ (e - a))
        limb[s] = ids[m & ((main != at[s + "_arm"]) | (along > .45))]
    spots = {}
    J = {n: b.joints[i].astype(np.float64) for n, i in at.items()}
    pick = {i: k for k, i in enumerate(ids)}
    for n, (p, q, t, d) in SPOTS.items():
        for s, k in (("left", 1), ("right", -1)):
            side = lambda x: x if x in J else f"{s}_{x}"
            o = J[side(p)] * (1 - t) + J[side(q)] * t
            dd = _n((d[0] * k, d[1], d[2]))
            r = V[ids] - o
            dist = np.linalg.norm(r, axis=1)
            region = arm[s] if n == "upper_arm" else (dist < (.24 if p in ("head", "neck") else .32)) & ~arms
            c = np.where(region, (r @ dd) / np.maximum(dist, 1e-6), -1)
            best = c > c.max() - .0015
            i = ids[best][np.argmax(dist[best])]
            spots[n, s] = (int(i), dd)
    leg = {}
    for s, k in (("left", 1), ("right", -1)):  # inner side of the thigh, to keep heavy legs apart
        m = np.isin(main, [at[s + "_leg"], at[s + "_knee"]])
        leg[s] = ids[m & keep]
    return dict(body=body, limb=limb, limb_joint={s: main[[pick[i] for i in limb[s]]] for s in limb}, spots=spots, leg=leg, names=names)


class Pose(dict):
    """Joint rotations, plus where the hips go and what the person sits on."""

    root = (0.0, 0.0, 0.0)
    seat = None


class Rig:
    """A body that is being posed. Positions are metres for a man of 1.765 m and scale with the person. `side` is "left" or "right".
    Vectors given with a side count x outward: (1, 0, 0) is away from the middle on both sides."""

    def __init__(self, J, V=None, luck=0.0, seed=0):
        from . import model

        self.b, self.J, self.V = model.base(), np.asarray(J, np.float64), None if V is None else np.asarray(V, np.float64)
        self.at, self.up = _names()
        self.rot, self.root, self.seat = {}, np.zeros(3), None
        j = lambda n: self.J[self.at[n]]
        self.leg_len = np.linalg.norm(j("left_knee") - j("left_leg")) + np.linalg.norm(j("left_foot") - j("left_knee"))
        self.arm_len = np.linalg.norm(j("left_elbow") - j("left_arm")) + np.linalg.norm(j("left_hand") - j("left_elbow"))
        self.u, self.ua = self.leg_len / .8415, self.arm_len / .5282
        self.luck, self._draw = luck, np.random.default_rng([int(seed) & 0xFFFFFFFF, 7])
        self._D = self._G = self._sk = self._bend = None
        self._arm, self._shrug = {}, {}
        self._blocks = None
        self.ground = False  # True: arms do not go through the floor
        self.sole = 0.0 if self.V is None else float(self.V[_skin()["body"], 1].min())  # height of the bare soles in the rest pose
        self.hand_shape, self.hold = {}, {}
        for s in ("left", "right"):
            self.rot[s + "_shoulder"] = _turn(0, 0, -5 * self.k(s))
            self.hand(s, "relaxed")

    # ---- small helpers
    @staticmethod
    def k(side):
        return 1.0 if side == "left" else -1.0

    def o(self, side, v):
        """Outward vector -> world vector"""
        return np.array([v[0] * self.k(side), v[1], v[2]], float)

    def j(self, name):
        return self.J[self.at[name]]

    def noise(self, size):
        """Nobody stands exactly like the next person: a small number that depends on the face seed."""
        return float(np.clip(self._draw.standard_normal(), -2, 2)) * size * self.luck

    def set(self, name, R):
        self.rot[name] = R
        self._D = self._G = None
        if not name.startswith(("left_arm", "right_arm", "left_elbow", "right_elbow", "left_hand", "right_hand")):
            self._blocks = None

    def world(self, joint):
        """(3x3, position) of a joint in the pose so far"""
        chain, i = [], self.at[joint]
        while i >= 0:
            chain.append(i)
            i = self.up[i]
        R, p = np.eye(3), self.root.copy()
        for i in reversed(chain):
            q = self.up[i]
            p = p + R @ (self.J[i] - (self.J[q] if q >= 0 else 0))
            r = self.rot.get(self.b.joint_names[i])
            if r is not None:
                r = np.asarray(r, float)
                R = R @ (r if r.shape == (3, 3) else _aa(r))
        return R, p

    def matrices(self):
        from . import model

        if self._D is None:
            self._D = model.pose_transforms(self.J, self.rot, self.b, self.root)[1]
        return self._D

    def skin(self, ids):
        """Posed points of the given base vertices as the pictures show them (hm/flesh.py), and how the skin is turned there"""
        from . import flesh, model

        D = self.matrices()
        if self._bend is None or self._bend[0] is not D:
            if self._sk is None:
                self._sk = model.skeleton(self.J)
            self._bend = D, flesh.Bend(D, self._sk)
        b, W = self._bend[1], self.b.weights[ids]
        R, t = b.turns(W)
        return b.press(np.einsum("nij,nj->ni", R, self.V[ids]) + t, W), R

    def spot(self, name, side="left"):
        """(point, direction away from the skin) of a named place. Without the skin it is estimated from the template."""
        i, d = _skin()["spots"][name, side]
        if self.V is None:
            V, self.V = self.V, self.b.V.astype(np.float64) + 0
            p, q, t, _ = SPOTS[name]
            side_ = lambda x: x if x in self.at else f"{side}_{x}"
            a = self.j(side_(p)) * (1 - t) + self.j(side_(q)) * t
            b0 = self.b.joints[self.at[side_(p)]] * (1 - t) + self.b.joints[self.at[side_(q)]] * t
            self.V[i] += (a - b0)
            P, A = self.skin(np.array([i]))
            self.V = V
        else:
            P, A = self.skin(np.array([i]))
        return P[0], _n(A[0] @ d)

    # ---- trunk and head
    def hips(self, pitch=0, yaw=0, roll=0, dx=0, dz=0):
        self.set("hips", _turn(pitch + self.noise(.6), yaw + self.noise(2.2), roll + self.noise(.7)))
        self.root[0], self.root[2] = dx * self.u, dz * self.u

    def spine(self, pitch=0, yaw=0, roll=0, low=.3):
        """Bends the back; `low` = share of the lower back"""
        pitch, yaw, roll = pitch + self.noise(.8), yaw + self.noise(1.6), roll + self.noise(.7)
        for n, a, b, c in (("spine_1", low, .20, .35), ("spine_2", .4, .35, .35), ("spine_3", .6 - low, .45, .30)):
            self.set(n, _turn(pitch * a, yaw * b, roll * c))

    def face(self, yaw=0, pitch=0, roll=0, limit=78):
        """Turns neck and head until the face looks along a direction of the stage: 0, 0 is straight at the camera, whatever the trunk does."""
        R = self.world("spine_3")[0]
        w = _log(_within(R.T @ _turn(pitch + self.noise(1.2), yaw + self.noise(2.6), roll + self.noise(1.6)), limit))
        self.set("neck", _aa(w * .42))
        self.set("head", _aa(w * .58))

    def nod(self, pitch=0, yaw=0, roll=0):
        """Turns neck and head relative to the chest"""
        w = _log(_turn(pitch, yaw, roll))
        self.set("neck", _aa(w * .42))
        self.set("head", _aa(w * .58))

    # ---- legs
    def _leg(self, side, thigh, shin, foot=None, rel=(0, 0, 0), knee=(0, 0, 1)):
        """Directions of thigh and shin; `foot` = world rotation of the foot, or `rel` = (point toes, turn in, lean) relative to the shin"""
        H, K, A = self.j(side + "_leg"), self.j(side + "_knee"), self.j(side + "_foot")
        d1, d2 = _n(K - H), _n(A - K)
        x = np.array([1.0, 0, 0])
        thigh, shin = _n(thigh), _n(shin)
        h = np.cross(thigh, shin)  # a bent knee says itself where its front is, whatever way the thigh points; a straight leg has to be told
        g = np.cross(np.asarray(knee, float), thigh)
        if np.linalg.norm(g) < .3:  # the thigh points where the knee should look: turn the front of a standing leg along with it
            g = np.array([1.0, 0, 0]) - (np.array([0, -1.0, 0]) + thigh) * thigh[0] / max(1 - thigh[1], 1e-3)
        n = np.linalg.norm(h)
        if n < .05 or n < .3 and h @ g < 0:
            h = g
        R0 = self.world("hips")[0]
        R1 = _frame(thigh, h) @ _frame(d1, x).T
        R2 = _frame(shin, h) @ _frame(d2, x).T
        self.set(side + "_leg", R0.T @ R1)
        self.set(side + "_knee", R1.T @ R2)
        self.set(side + "_foot", R2.T @ foot if foot is not None else _turn(rel[0], rel[1] * self.k(side), rel[2] * self.k(side)))

    def foot(self, side, x, z, out=9, heel=0, y=0, knee=None, toes=None):
        """Puts a foot on the floor: ankle over (x, z), toes turned `out`, `heel` degrees raised (negative: toes raised). Returns nothing; call after the hips are in place."""
        k = self.k(side)
        A, T = self.j(side + "_foot"), self.j(side + "_toe_base")
        fd = _n([T[0] - A[0], 0, T[2] - A[2]])
        yaw = k * math.radians(out) - math.atan2(fd[0], fd[2])
        Ry = _aa((0, yaw, 0))
        F = Ry @ _aa(np.cross([0, 1.0, 0], fd) * math.radians(heel))
        P = np.array([k * x * self.u, A[1] + y * self.u, z * self.u])
        if heel > 0:  # the ball of the foot stays where it is
            P = P + Ry @ (T - A) - F @ (T - A)
        elif heel < 0:
            h = np.array([-.055 * self.u * fd[0], -A[1], -.055 * self.u * fd[2]])
            P = P + Ry @ h - F @ h
        self.set(side + "_toe_base", _aa(np.cross([0, 1.0, 0], fd) * -math.radians(heel if toes is None else toes)) if heel > 0 or toes else np.eye(3))
        H = self.world(side + "_leg")[1]
        l1, l2 = np.linalg.norm(self.j(side + "_knee") - self.j(side + "_leg")), np.linalg.norm(A - self.j(side + "_knee"))
        a = math.radians(out) * .75 * k
        pole = np.array([math.sin(a), 0, math.cos(a)]) if knee is None else self.o(side, knee)
        u, f = _two(H, P, l1, l2, pole)
        self._leg(side, u, f, foot=F, knee=pole)

    def stand(self, left=(.10, .02, 10), right=(.10, -.02, 9), straight=.9985):
        """Feet (x, z, toes out, heel raised) on the floor and the hips as high as the straighter leg allows."""
        left, right = [tuple(p) + (10, 0)[len(p) - 2:] if len(p) < 4 else tuple(p) for p in (left, right)]
        w = max(0.0, self.stance() - (left[0] + right[0]) / 2) if abs(left[1] - right[1]) < .12 and left[0] + right[0] > .06 else 0.0
        feet = [(s, p[0] + w + self.noise(.008), p[1] + self.noise(.012), p[2] + self.noise(2.5), p[3]) for s, p in (("left", left), ("right", right))]
        self.root[1] = 0
        ys = []
        for s, x, z, out, heel in feet:
            A, T = self.j(s + "_foot"), self.j(s + "_toe_base")
            P = np.array([self.k(s) * x * self.u, A[1], z * self.u])
            if heel > 0:
                P = P + (T - A) - _aa((math.radians(heel), 0, 0)) @ (T - A)
            H = self.world(s + "_leg")[1]
            d = math.hypot(H[0] - P[0], H[2] - P[2])
            ys.append(P[1] + math.sqrt(max((self.leg_len * straight) ** 2 - d * d, .01)) - H[1])
        self.root[1] = min(ys)
        self._D = None
        self._blocks = None
        for s, x, z, out, heel in feet:
            self.foot(s, x, z, out, heel)

    def stance(self):
        """How far the ankles must be apart (half of it) so that heavy thighs do not run into each other"""
        if self.V is None:
            return 0.0
        out = 0.0
        H, A = self.j("left_leg"), self.j("left_foot")
        P = self.V[_skin()["leg"]["left"]]
        t = (P - H) @ (A - H) / ((A - H) @ (A - H))
        axis = H + t[:, None] * (A - H)
        r = axis[:, 0] - P[:, 0]
        for a in (.22, .32, .42, .52, .62, .72):
            m = np.abs(t - a) < .06
            if m.any():
                out = max(out, (np.percentile(r[m], 97) * .95 - H[0] * (1 - a)) / a)
        return out / self.u

    def lowest(self, *parts):
        """Height of the lowest posed skin of the given joints (all without)"""
        ids = _skin()["body"]
        if self.V is None:
            return min(self.world(n)[1][1] for n in self.at if n.startswith(tuple(parts) or ("",))) - .07 * self.u
        P, _ = self.skin(ids)
        if parts:
            W = self.b.weights[ids]
            w = np.asarray(W[:, [i for i, n in enumerate(self.b.deform_names) if n.startswith(tuple(parts))]].sum(1)).ravel()
            P = P[w > .5]
        return float(P[:, 1].min())

    def settle(self, height=0.0, *parts):
        """Lets the person down until the given parts rest at a height"""
        self.root[1] += self.sole + height * self.u - self.lowest(*parts)
        self._D = self._blocks = None

    # ---- arms
    def _place_arm(self, side, W, pole, fingers, palm, flex=72):
        S0 = self.j(side + "_arm")
        Rc = self.world("spine_3")[0]
        a, e, h = S0, self.j(side + "_elbow"), self.j(side + "_hand")
        l1, l2 = np.linalg.norm(e - a), np.linalg.norm(h - e)
        k = self.k(side)
        self.rot[side + "_shoulder"] = _turn(0, 0, -5 * k)
        for _ in range(2):  # the shoulder blade follows a raised arm
            Rs, Ps = self.world(side + "_arm")
            Rs = self.world(side + "_shoulder")[0]
            u, f = _two(Ps, W, l1, l2, pole)
            v = Rc.T @ u
            up = math.degrees(math.acos(max(-1, min(1, -v[1]))))
            lift = min(max(up - 40, 0) * .28, 34) + self._shrug.get(side, 0)
            self.rot[side + "_shoulder"] = _turn(0, -k * v[2] * 13, k * (lift - 5))
        Rs, Ps = self.world(side + "_shoulder")[0], self.world(side + "_arm")[1]
        u, f = _two(Ps, W, l1, l2, pole)
        d1, d2 = _n(e - a), _n(h - e)
        h0 = np.cross(d1, d2)
        hinge = np.cross(u, f)
        if np.linalg.norm(hinge) < .06:
            t = _n(W - Ps)
            hinge = np.cross(np.asarray(pole, float), t)
        R1 = _frame(u, hinge) @ _frame(d1, h0).T
        R2 = _frame(f, hinge) @ _frame(d2, h0).T
        self.rot[side + "_arm"] = Rs.T @ R1
        self.rot[side + "_elbow"] = R1.T @ R2
        if fingers is not None:
            K, N, _ = self.hand_axes(side)
            R3 = _frame(fingers, palm) @ _frame(K, N).T
            L = R2.T @ R3
            # a wrist turns with the forearm but bends only so far
            ax = d2
            tw = _twist(L, ax)
            swing = L @ _aa(-ax * tw)
            tw = max(-1.75, min(1.75, tw))
            self.rot[side + "_hand"] = _within(swing, flex) @ _aa(ax * tw)
        else:
            self.rot[side + "_hand"] = np.eye(3)
        self._D = None
        return Ps + u * l1

    def hand_axes(self, side):
        """Rest pose: along the fingers, out of the palm, toward the index finger"""
        W, M, I, P = (self.j(f"{side}_hand{n}") for n in ("", "_middle_1", "_index_1", "_pinky_1"))
        d, a = _n(M - W), _n(I - P)
        return d, _n(np.cross(d, a)) * self.k(side), a

    def _blocked(self):
        """Posed skin of trunk, head and legs with normals, as a search tree"""
        if self._blocks is None:
            from scipy.spatial import cKDTree

            from . import model

            ids = _skin()["body"]
            P, A = self.skin(ids)
            if not hasattr(self, "_normals"):
                self._normals = model.vertex_normals(self.V.astype(np.float32), self.b)[ids].astype(np.float64)
            N = np.einsum("nij,nj->ni", A, self._normals)
            N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
            self._blocks = (cKDTree(P), P, N)
        return self._blocks

    def _arm_points(self, side):
        q = _skin()
        ids, main = q["limb"][side], q["limb_joint"][side]
        G = {}
        n0 = self.at[side + "_arm"]
        out = np.zeros((len(ids), 3))
        for i in range(n0, n0 + 23):
            name = self.b.joint_names[i]
            p = self.up[i]
            if i == n0:
                R, x = self.world(name)
            else:
                Rp, xp = G[p]
                r = self.rot.get(name)
                x = xp + Rp @ (self.J[i] - self.J[p])
                R = Rp if r is None else Rp @ (np.asarray(r) if np.shape(r) == (3, 3) else _aa(r))
            G[i] = (R, x)
            m = main == i
            if m.any():
                out[m] = (self.V[ids[m]] - self.J[i]) @ R.T + x
        part = np.where(main == n0, 0, np.where(main == n0 + 1, 1, 2))
        return out, part

    def arm(self, side, W, pole, fingers=None, palm=None, gap=.008, free=False, over=None, soft=.012):
        """Puts the wrist at a world point with the elbow toward `pole`, then moves the arm out of the body. `over`: the other arm that lies below this one.
        `free`: do not look for collisions (a hand in a pocket)."""
        W, pole = np.asarray(W, float).copy(), _n(pole)
        E = self._place_arm(side, W, pole, fingers, palm)
        if self.V is not None and not free:
            from scipy.spatial import cKDTree

            tree, Q, N = self._blocked()
            if over:
                P2, _ = self._arm_points(over)
                c = self.world(over + "_elbow")[1]
                c2 = self.world(over + "_hand")[1]
                t = np.clip((P2 - c) @ (c2 - c) / ((c2 - c) @ (c2 - c)), -1, 1)
                N2 = P2 - (c + t[:, None] * (c2 - c))
                N2 /= np.maximum(np.linalg.norm(N2, axis=1), 1e-9)[:, None]
                Q, N = np.concatenate([Q, P2]), np.concatenate([N, N2])
                tree = cKDTree(Q)
            for _ in range(9):
                P, part = self._arm_points(side)
                d, i = tree.query(P)
                s = np.einsum("nd,nd->n", P - Q[i], N[i])
                bad = np.where(part == 0, -soft, gap) - s
                bad[(d > .09) & (s < 0)] = 0  # the nearest skin is far away: outside, seen from behind an edge
                away = N[i]
                if self.ground:
                    low = self.sole + .001 - P[:, 1]
                    deep = low > np.maximum(bad, 0)
                    bad, away = np.where(deep, low, bad), np.where(deep[:, None], (0.0, 1.0, 0.0), away)
                worst = bad.max()
                if worst < .0015:
                    break
                S = self.world(side + "_arm")[1]
                w = np.maximum(bad, 0) ** 2
                push = (w[:, None] * away).sum(0) / w.sum()
                push = _n(push) * min(worst, .05) * 1.05
                far = np.linalg.norm(P - S, axis=1)
                t = float((w * np.where(part == 2, 1.0, np.clip((far - .55 * np.linalg.norm(E - S)) / max(self.arm_len * .5, .1), 0, 1))).sum() / w.sum())
                W = W + push * min(t * 1.3, 1)
                E = E + push * min((1 - t) * 1.6 + .25, 1.2)
                v = E - S
                ax = _n(W - S)
                pole = _n(v - ax * (v @ ax)) if np.linalg.norm(v - ax * (v @ ax)) > .015 else pole
                E = self._place_arm(side, W, pole, fingers, palm)
        self._arm[side] = (W, pole)

    def frame(self, of):
        """(axes, origin) of chest, hips, head or stage (world axes at the chest)"""
        if of == "stage":
            return np.eye(3), self.world("spine_3")[1]
        if of == "floor":
            return np.eye(3), np.zeros(3)
        return self.world({"chest": "spine_3"}.get(of, of))

    def reach(self, side, at, pole=(.5, -1, -.3), fingers=None, palm=None, of="chest", **kw):
        """Wrist at a point relative to chest, hips, head or stage. All vectors count x outward."""
        R, p = self.frame(of)
        v = lambda x: None if x is None else R @ self.o(side, x)
        self.arm(side, p + v(at) * self.u, v(pole), v(fingers), v(palm), **kw)

    def touch(self, side, spot, fingers, pole, lift=.012, shift=(0, 0, 0), of="chest", part=.42, spot_side=None, palm=None, **kw):
        """Lays the palm (part 0 wrist .. 1 fingertips) on a spot of the skin."""
        P, N = self.spot(spot, spot_side or side)
        R, _ = self.frame(of)
        f = _n(R @ self.o(side, fingers))
        n = -N if palm is None else R @ self.o(side, palm)
        n = _n(n - f * (n @ f))
        P = P + R @ self.o(side, shift) * self.u + N * lift
        self.arm(side, P - f * .18 * self.ua * part - n * .016 * self.ua, R @ self.o(side, pole), f, n, **kw)

    def grip(self, side, at, axis, knuckles, pole, of="stage", shape="grip", **kw):
        """Closes a hand around a stick: `at` = middle of the fist, `axis` = the way the thumb points along the stick, `knuckles` = from wrist to knuckles."""
        R, p = self.frame(of)
        a, k = _n(R @ self.o(side, axis)), R @ self.o(side, knuckles)
        k = _n(k - a * (k @ a))
        n = np.cross(k, a) * self.k(side)
        self.hand(side, shape)
        P = p + R @ self.o(side, at) * self.u
        self.arm(side, P - (k * .078 + n * .030) * self.ua, R @ self.o(side, pole), k, n, **kw)

    def hang(self, side, out=7, front=3, bend=15, turn=24, hand="relaxed", **kw):
        """An arm that hangs by its weight, next to the body however wide that is. `turn`: how far the palm faces back."""
        out, front, bend = out + self.noise(1.2), front + self.noise(2.2), bend + self.noise(3)
        S = self.world(side + "_arm")[1]
        a, f = math.radians(out), math.radians(front)
        u = _n((math.sin(a), -math.cos(a) * math.cos(f), math.sin(f)))
        g = np.array([-.30, 0, .95])
        g = _n(g - u * (g @ u))
        b = math.radians(bend)
        w = math.cos(b) * u + math.sin(b) * g
        l1, l2 = np.linalg.norm(self.j(side + "_elbow") - self.j(side + "_arm")), np.linalg.norm(self.j(side + "_hand") - self.j(side + "_elbow"))
        t = math.radians(turn)
        self.hand(side, hand)
        self.arm(side, S + self.o(side, u * l1 + w * l2), self.o(side, -g), self.o(side, _n(w + np.array([-.06, -.35, .05]))), self.o(side, (-math.cos(t), 0, -math.sin(t))), gap=kw.pop("gap", .016), **kw)

    # ---- fingers
    def hand(self, side, shape="relaxed", amount=1.0, spread=None):
        _, _, F, sp, th = HANDS.get(shape, HANDS["relaxed"])
        self.hand_shape[side] = shape
        d, n, a = self.hand_axes(side)
        k = self.k(side)
        lazy = 1 + .10 * k * (shape in ("relaxed", "limp"))  # the two hands of a person are never curled the same
        for i, f in enumerate(_FINGERS):
            for q in (1, 2, 3):
                e = _n(self.j(f"{side}_hand_{f}_{q + 1}") - self.j(f"{side}_hand_{f}_{q}"))
                ax = _n(np.cross(e, _n(n - e * (n @ e))))
                R = _aa(ax * math.radians(F[i][q - 1] * amount * lazy))
                if q == 1:
                    R = R @ _aa(n * math.radians(9.0 * (sp if spread is None else spread) * (1.3 - i)) * k)
                self.rot[f"{side}_hand_{f}_{q}"] = R
        t = _n(self.j(f"{side}_hand_thumb_3") - self.j(f"{side}_hand_thumb_2"))
        self.rot[f"{side}_hand_thumb_1"] = _aa(_n(np.cross(t, n)) * math.radians(th[0] * amount)) @ _aa(_n(np.cross(t, d)) * math.radians(th[1] * amount))
        ax = _n(np.cross(t, _n(.75 * n - .65 * a)))
        self.rot[f"{side}_hand_thumb_2"], self.rot[f"{side}_hand_thumb_3"] = _aa(ax * math.radians(th[2] * amount)), _aa(ax * math.radians(th[3] * amount))
        self._D = None


def _two(S, T, l1, l2, pole):
    """Directions of the two bones of a limb from S to T with the joint in between toward `pole`"""
    t = np.asarray(T, float) - S
    d = float(np.clip(np.linalg.norm(t), abs(l1 - l2) + .08 * l1, (l1 + l2) * .9995))
    t = _n(t)
    q = np.asarray(pole, float)
    q = q - t * (q @ t)
    if np.linalg.norm(q) < 1e-5:
        q = np.cross(t, [.3, .1, .9])
    q = _n(q)
    ca = (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)
    u = t * ca + q * math.sqrt(max(1 - ca * ca, 0))
    return u, _n(t * d - u * l1)


def _twist(R, axis):
    q = np.array([1 + np.trace(R), R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    m = np.linalg.norm(q)
    return 0.0 if m < 1e-9 else 2 * math.atan2(q[1:] @ axis / m, q[0] / m) if q[0] >= 0 else 0.0


# ---------------------------------------------------------------- the poses
POSES = {}


def _pose(id, label, group, words="", about="", **more):
    def keep(fn):
        POSES[id] = dict(label=label, group=group, words=words, about=about, fn=fn, **more)
        return fn

    return keep


SIDES = ("left", "right")


@_pose("relaxed", "Relaxed stand", "standing", "standing stand idle natural default normal casual rest resting arms down", "How people stand when nobody looks: weight a little on one leg, arms hanging loosely.")
def _(r):
    r.hips(1, -3, -1.2, dx=-.014)
    r.stand((.106, .035, 15), (.088, -.02, 9), .9988)
    r.spine(2.2, 2.5, 1.4)
    r.face(1.5, 1.5, .8)
    r.hang("left", 6, 5, 20, 30)
    r.hang("right", 6, 1, 14, 22)


@_pose("a_pose", "A-pose (rigging)", "reference", "a pose apose rigging bind pose")
def _(r):
    r.rot.clear()


@_pose("t_pose", "T-pose", "reference", "t pose tpose arms out")
def _(r):
    r.rot.clear()
    for s in SIDES:
        r.rot[s + "_arm"] = _aa((0, 0, .785 * r.k(s)))


@_pose("contrapposto", "Weight on one leg", "standing", "contrapposto fashion model modeling hip statue")
def _(r):
    r.hips(1, -5, -6.5, dx=-.042)
    r.stand((.135, .075, 24), (.058, -.01, 8), .999)
    r.spine(-1, 6, 9.5)
    r.face(3, 1, 3)
    r.hang("left", 6, 7, 24, 34)
    r.hang("right", 9, -3, 13, 20)


@_pose("hands_on_hips", "Hands on hips", "standing", "akimbo sassy impatient")
def _(r):
    r.hips(-1, -3, -2.5, dx=-.018)
    r.stand((.155, .035, 17), (.115, -.02, 12), .9988)
    r.spine(-3, 3, 3)
    r.face(2, 1, 1)
    for s in SIDES:
        r.hand(s, "press", 1.2)
        r.touch(s, "hip", (-.42, -.42, .80), (1, -.05, -.42), of="hips", part=.40, shift=(0, .02, .02), gap=.004)


@_pose("one_hand_on_hip", "One hand on the hip", "standing", "hand on hip fashion casual confident")
def _(r):
    r.hips(0, 6, 6, dx=.034)
    r.stand((.062, -.01, 9), (.14, .07, 22), .999)
    r.spine(-2, -5, -8)
    r.face(-2, 1, -3)
    r.hand("left", "press", 1.2)
    r.touch("left", "hip", (-.42, -.42, .80), (1, -.05, -.42), of="hips", part=.40, shift=(0, .02, .02), gap=.004)
    r.hang("right", 6, 5, 18, 28)


@_pose("arms_crossed", "Arms crossed", "standing", "crossed arms folded arms arms folded cross arms")
def _(r):
    r.hips(-1.5, -4, -2, dx=-.016)
    r.stand((.14, .04, 17), (.10, -.02, 11), .9988)
    r.spine(-1.5, 4, 2)
    r.face(2, 2, 1)
    r.hand("right", "flat", 1)
    r.reach("right", (-.06, -.05, .115), (1, -1, -.05), (-1, .06, -.35), (0, -.15, -1), gap=.004)  # this hand goes in under the other arm
    r.hand("left", "press", 2.0)
    r.touch("left", "upper_arm", (-1, .12, -.45), (.5, -1, -.05), lift=.008, shift=(0, -.05, 0), spot_side="right", part=.62, gap=.004, over="right")  # this one lies on the other upper arm


@_pose("lean_wall", "Leaning against a wall", "standing", "lean leaning against wall door post pillar car counter bored waiting", "The back rests on something behind and the feet stand in front of it: put a wall right behind the shoulders.")
def _(r):
    r.hips(-3, -3, -2)
    r.stand((.13, .27, 15), (.085, .19, 8), .999)
    r.spine(-2, 3, 2)
    r.face(2, 2, 1)
    r.hand("right", "flat", 1)
    r.reach("right", (-.06, -.05, .115), (1, -1, -.05), (-1, .06, -.35), (0, -.15, -1), gap=.004)
    r.hand("left", "press", 2.0)
    r.touch("left", "upper_arm", (-1, .12, -.45), (.5, -1, -.05), lift=.008, shift=(0, -.05, 0), spot_side="right", part=.62, gap=.004, over="right")


@_pose("hands_in_pockets", "Hands in the pockets", "standing", "pocket casual cool", "Looks right with trousers: the hands disappear in them.", needs="trousers")
def _(r):
    r.hips(0, 4, 2, dx=.016)
    r.stand((.085, -.015, 10), (.115, .045, 16), .9988)
    r.spine(4, -3, -2.5)
    r.face(-2, 1, -1)
    for s in SIDES:
        r._shrug = {**r._shrug, s: 2.5}
        r.hand(s, "flat", 1)
        r.touch(s, "pocket", (-.16, -.97, .20), (1, 0, -.9), of="hips", part=.62, lift=-.026, free=True)


@_pose("hands_behind_back", "Hands behind the back", "standing", "at ease parade rest guard waiter patient")
def _(r):
    r.hips(-1, 0, 0)
    r.stand((.15, 0, 14), (.15, 0, 14), .9992)
    r.spine(-3, 0, 0)
    r.face(0, 0, 0)
    r.hand("right", "loose_fist", .9)
    r.touch("right", "back_low", (-.86, -.50, -.05), (1, .0, -.75), of="hips", part=.35, palm=(0, 0, -1), lift=.030, gap=.004)
    r.hand("left", "grip_thick", 1)
    r.touch("left", "back_low", (-.90, -.42, -.05), (1, .0, -.75), of="hips", part=.35, palm=(0, .1, 1), lift=.060, shift=(-.02, -.02, 0), gap=.004, over="right")


@_pose("hands_clasped", "Hands clasped in front", "standing", "polite waiting shy folded hands bouncer usher")
def _(r):
    r.hips(0, 0, 1, dx=.008)
    r.stand((.095, 0, 12), (.105, .015, 13), .9988)
    r.spine(1.5, 0, -1)
    r.face(0, 1.5, 0)
    r.hand("left", "loose_fist", .75)
    r.touch("left", "belly_low", (-.86, -.48, .10), (1, -.2, -.35), of="hips", part=.42, shift=(.015, .022, 0), lift=.018, gap=.004)
    r.hand("right", "grip_thick", .95)
    r.touch("right", "belly_low", (-.90, -.40, .02), (1, -.2, -.35), of="hips", part=.40, shift=(.025, .030, 0), lift=.050, gap=.004, over="left")


@_pose("hero", "Hero stance", "standing", "heroic power superhero powerful standing proud proud chest out fists")
def _(r):
    r.hips(-2, 4, 0)
    r.stand((.20, .02, 20), (.20, -.02, 20), .9992)
    r.spine(-6, 2, 0, low=.2)
    r.face(-14, -4, 0)
    for s in SIDES:
        r.hang(s, 21, 2, 24, 42, hand="fist")


@_pose("attention", "Standing at attention", "standing", "military soldier parade straight upright formal")
def _(r):
    r.luck *= .3
    r.hips(0, 0, 0)
    r.stand((.050, 0, 21), (.050, 0, 21), .9995)
    r.spine(-4, 0, 0)
    r.face(0, -1, 0)
    for s in SIDES:
        r.hang(s, 3, 0, 9, 6, hand="loose_fist", soft=.022, gap=.010)


@_pose("salute", "Saluting", "gestures", "military greeting soldier officer")
def _(r):
    r.luck *= .3
    r.hips(0, 0, 0)
    r.stand((.050, 0, 21), (.050, 0, 21), .9995)
    r.spine(-4, 0, 0)
    r.face(0, -1, 0)
    r.hang("left", 3, 0, 9, 6, hand="loose_fist", soft=.022, gap=.010)
    r.hand("right", "flat")
    r.touch("right", "temple", (-.72, .66, -.02), (1, -.30, .22), of="head", part=1.0, palm=(-.40, -.62, .62), lift=.006, shift=(-.004, .002, .022), gap=.002)


@_pose("thinking", "Hand on the chin", "gestures", "thoughtful pondering pensive chin think")
def _(r):
    r.hips(0, -5, -2.5, dx=-.02)
    r.stand((.12, .05, 18), (.08, -.02, 9), .9988)
    r.spine(3, 3, 2)
    r.face(3, 6, 5)
    r.hand("right", "loose_fist", 1.15)
    r.touch("right", "chin", (-.50, .80, -.10), (.45, -1, .25), of="head", part=.50, palm=(-.25, .1, -1), lift=.006, shift=(.012, -.036, -.006), gap=.0)
    E = r.world("right_elbow")[1]
    R, p = r.frame("chest")
    q = R.T @ (E - p) / r.u
    r.hand("left", "grip_thick", .8)
    r.reach("left", (-.045, q[1] - .028, max(q[2] - .035, .13)), (1, -.8, -.2), (-1, .05, .05), (0, .75, -.6), gap=.004)


@_pose("phone_call", "On the phone", "gestures", "calling telephone phone call mobile talking listening", needs="phone")
def _(r):
    r.hips(0, 5, 2.5, dx=.02)
    r.stand((.075, -.01, 9), (.12, .05, 18), .9988)
    r.spine(2, -3, -2)
    r.face(-4, 3, -6)
    r.hand("right", "phone", 1.1)
    r.touch("right", "ear", (-.10, .86, -.32), (.75, -1, .30), of="head", part=.50, palm=(-1, 0, .1), lift=.034, shift=(0, -.030, .028), gap=.002)
    r.hang("left", 6, 4, 20, 28)


@_pose("texting", "Looking at the phone", "gestures", "phone typing message smartphone reading scrolling", needs="phone")
def _(r):
    r.hips(1, -3, -2, dx=-.016)
    r.stand((.11, .035, 16), (.085, -.02, 9), .9988)
    r.spine(8, 2, 1.5, low=.15)
    r.nod(23, 1, 1)
    r.hand("right", "phone")
    r.reach("right", (.045, -.015, .27), (.8, -1, -.2), (-.55, .55, .62), (-.45, .55, -.70))
    r.hang("left", 6, 4, 19, 28)


@_pose("wave", "Waving", "gestures", "waving hello greeting hi goodbye bye")
def _(r):
    r.hips(0, 3, 1.5, dx=.012)
    r.stand((.09, -.01, 10), (.10, .025, 14), .9988)
    r.spine(-1, -2, -2.5)
    r.face(-2, 0, -4)
    r.hand("right", "open", .8, spread=.35)
    r.reach("right", (.345, .345, .17), (.75, -1, -.25), (.10, 1, .04), (-.12, 0, 1), of="chest")
    r.hang("left", 6, 3, 17, 26)


@_pose("point", "Pointing ahead", "gestures", "pointing accuse there direction command")
def _(r):
    r.hips(0, 14, 1, dx=.004, dz=.0)
    r.stand((.09, -.07, 22), (.09, .09, 6), .9985)
    r.spine(1, 10, 0)
    r.face(-6, 1, -1)
    r.hand("right", "point")
    r.reach("right", (.06, .185, .53), (.7, -1, -.1), (-.02, .02, 1), (-.35, -1, 0), of="stage")
    r.hang("left", 8, -5, 24, 26, hand="loose_fist")


@_pose("present", "Showing something", "gestures", "presenting offer introduce palm up guide waiter host")
def _(r):
    r.hips(0, 5, 2, dx=.016)
    r.stand((.078, -.01, 10), (.115, .045, 17), .9988)
    r.spine(-1, -7, -2)
    r.face(3, 0, -2)
    r.hand("right", "cup", .55)
    r.reach("right", (.42, -.055, .23), (.15, -1, -.4), (.86, .12, .45), (0, 1, .18), of="chest")
    r.hang("left", 6, 3, 18, 26)


@_pose("shrug", "Shrugging", "gestures", "dont know whatever no idea shoulders up")
def _(r):
    r.hips(0, -2, 0)
    r.stand((.11, .015, 14), (.10, -.01, 13), .9988)
    r.spine(1, 1, 0)
    r.face(3, -1, 9)
    r._shrug = {"left": 13, "right": 12}
    for s in SIDES:
        r.hand(s, "cup", .4, spread=.2)
        r.reach(s, (.345, -.10, .195), (.25, -1, -.55), (.82, .05, .55), (0, 1, .12), of="chest")


@_pose("cheer", "Cheering", "gestures", "victory win hooray arms up celebrate champion joy")
def _(r):
    r.hips(-2, 0, 1)
    r.stand((.14, .03, 16), (.13, -.03, 15), .998)
    r.spine(-9, 0, 2)
    r.face(0, -9, 3)
    for s, d in (("left", 0), ("right", .03)):
        r.hand(s, "fist")
        r.reach(s, (.33 + d, .60 - d, .06), (1, -.25, -.35), (.12, 1, .0), (-.45, 0, 1), of="chest")


@_pose("facepalm", "Hand over the face", "gestures", "embarrassed ashamed despair oh no headache")
def _(r):
    r.hips(1, 3, 1.5, dx=.012)
    r.stand((.085, -.01, 10), (.105, .03, 14), .9988)
    r.spine(7, -2, -1, low=.15)
    r.nod(20, -4, -3)
    r.hand("right", "press", .8, spread=-.1)
    r.touch("right", "forehead", (-.62, .78, -.05), (.75, -1, .25), of="head", part=.62, palm=(-.12, -.1, -1), lift=.010, shift=(.0, -.026, .0), gap=.001)
    r.hang("left", 6, 5, 18, 28)


@_pose("arms_open", "Open arms", "gestures", "welcome hug embrace come here")
def _(r):
    r.hips(-1, 0, 0)
    r.stand((.12, .045, 14), (.11, -.03, 13), .9988)
    r.spine(-4, 0, 0)
    r.face(0, 0, 2)
    for s, d in (("left", .0), ("right", .02)):
        r.hand(s, "cup", .45, spread=.15)
        r.reach(s, (.50, .02 - d, .24), (.3, -1, -.5), (.72, .10, .66), (-.42, .55, .62), of="chest")


@_pose("thumbs_up", "Thumb up", "gestures", "like good job approve ok great")
def _(r):
    r.hips(0, 3, 1.5, dx=.012)
    r.stand((.09, -.01, 10), (.105, .03, 14), .9988)
    r.spine(-1, -3, -1)
    r.face(-1, 1, -3)
    r.hand("right", "thumbs_up")
    r.reach("right", (.075, .03, .32), (.55, -1, -.15), (-.28, .10, 1), (-1, 0, -.2), of="chest")
    r.hang("left", 6, 3, 17, 26)


@_pose("prayer", "Palms together", "gestures", "namaste praying pray thanks begging meditation monk")
def _(r):
    r.hips(0, 0, 0)
    r.stand((.085, 0, 11), (.085, 0, 11), .9992)
    r.spine(3, 0, 0, low=.15)
    r.nod(9, 0, 0)
    for s in SIDES:
        r.hand(s, "flat", .8)
        r.reach(s, (.020, .005, .195), (1, -.55, -.1), (0, 1, .10), (-1, 0, 0), of="chest", gap=.0)


@_pose("bow", "Bowing", "gestures", "bow greeting curtsy respect butler japanese")
def _(r):
    r.hips(27, 0, 0, dz=-.11)
    r.stand((.070, 0, 10), (.070, 0, 10), .9992)
    r.spine(16, 0, 0)
    r.nod(9, 0, 0)
    for s in SIDES:
        r.hang(s, 4, 14, 9, 4, hand="flat")


@_pose("heart_hand", "Hand on the heart", "gestures", "sincere oath pledge thankful touched promise")
def _(r):
    r.hips(0, 3, 1.5, dx=.012)
    r.stand((.09, -.01, 10), (.10, .025, 14), .9988)
    r.spine(1, -2, -1)
    r.face(-1, 2, -3)
    r.hand("right", "press", .9)
    r.touch("right", "heart", (-.86, .34, -.12), (1, -.75, .0), of="chest", part=.60, spot_side="left", shift=(.045, .0, 0), gap=.002)
    r.hang("left", 6, 3, 17, 26)


@_pose("stop", "Stop!", "gestures", "halt hand up no refuse warning traffic police")
def _(r):
    r.hips(0, 10, 1)
    r.stand((.10, -.06, 19), (.095, .075, 8), .9985)
    r.spine(-1, 8, 0)
    r.face(0, 0, 0)
    r.hand("right", "flat", .7, spread=.05)
    r.reach("right", (.045, .175, .47), (.7, -1, -.1), (0, 1, .12), (0, -.12, 1), of="stage")
    r.hang("left", 8, 0, 22, 28)


@_pose("hand_in_hair", "Hand in the hair", "model", "model fashion glamour hair pose attractive")
def _(r):
    r.hips(0, -8, -6, dx=-.036)
    r.stand((.13, .08, 24), (.056, -.01, 6), .999)
    r.spine(-4, 4, 9)
    r.face(6, -2, 7)
    r.hand("left", "relaxed", 1.1)
    r.touch("left", "head_back", (-.72, .45, -.42), (1, .55, .25), of="head", part=.60, lift=.022, shift=(.02, .02, .02), gap=.004)
    r.hand("right", "press", 1.2)
    r.touch("right", "hip", (-.42, -.42, .80), (1, -.05, -.42), of="hips", part=.40, shift=(0, .02, .02), gap=.004)


@_pose("look_back", "Looking over the shoulder", "model", "over the shoulder turned back view behind")
def _(r):
    r.hips(0, 118, -3, dx=0)
    c, s_ = math.cos(math.radians(118)), math.sin(math.radians(118))
    w = max(r.stance(), .085)
    r.root[1] = 0
    r.root[1] = r.leg_len * .996 + r.j("left_foot")[1] - r.world("left_leg")[1][1]
    r._D = None
    r.foot("left", c * w + s_ * -.02, -s_ * w + c * -.02, 118 + 8, knee=(s_, 0, c))
    r.foot("right", -(-c * w + s_ * .06), s_ * w + c * .06, -(118 - 14), knee=(-s_, 0, c))
    r.spine(-2, -24, 0)
    r.face(20, 1, 3, limit=74)
    for s in SIDES:
        r.hang(s, 7, 2, 16, 24)


@_pose("runway", "Runway walk", "model", "catwalk fashion model walk strut")
def _(r):
    r.hips(-1, 9, 5, dx=.018)
    r.stand((.022, .17, 6), (.045, -.24, 8, 34), .996)
    r.spine(-3, -14, -6)
    r.face(0, 1, 0)
    r.hang("left", 6, -14, 12, 24)
    r.hang("right", 6, 14, 20, 24)


# ---- moving
@_pose("walk", "Walking", "moving", "walking stride striding step stroll")
def _(r):
    r.hips(2, 7, 1.5, dx=.012)
    r.stand((.060, .26, 5, -13), (.070, -.27, 9, 32), .9965)
    r.spine(2, -13, -1.5)
    r.face(0, 1, 0)
    r.hang("left", 6, -22, 14, 18)
    r.hang("right", 6, 17, 30, 18)


@_pose("run", "Running", "moving", "running sprint jog jogging race chase")
def _(r):
    r.hips(9, -8, 0)
    r.root[1] = -.055 * r.u
    r._leg("right", r.o("right", (.02, -.34, .94)), r.o("right", (0, -.93, -.36)), rel=(4, 0, 0))
    r.foot("left", .045, -.47, 6, 58)
    r.settle(0, "left_toe", "left_foot")
    r.spine(6, 20, 0)
    r.face(0, 3, 0)
    r.hand("left", "loose_fist")
    r.reach("left", (.055, .10, .31), (.35, -1, -.35), (-.30, .82, .48), (-.95, .0, .1), of="stage")
    r.hand("right", "loose_fist")
    r.reach("right", (.27, -.13, -.07), (.30, .25, -1), (-.10, -.12, .98), (-1, 0, 0), of="stage")


@_pose("sneak", "Sneaking", "moving", "stealth crouch walk thief ninja creep")
def _(r):
    r.hips(20, 8, 0, dz=-.05)
    r.stand((.09, .27, 8), (.09, -.21, 14, 28), .86)
    r.spine(16, -8, 0)
    r.face(6, 2, 0)
    r.hand("left", "relaxed", 1.3)
    r.reach("left", (.17, -.10, .30), (.9, -.9, -.3), (-.25, .10, 1), (-.4, -1, .1), of="chest")
    r.hand("right", "relaxed", 1.3)
    r.reach("right", (.24, -.17, .19), (.9, -.7, -.5), (-.15, .10, 1), (-.4, -1, .1), of="chest")


@_pose("jump", "Jumping", "moving", "jumping leap hop joy air", air=.22)
def _(r):
    r.hips(2, 4, 0)
    r._leg("left", r.o("left", (.12, -.80, .58)), r.o("left", (.02, -.62, -.78)), rel=(28, 0, 0))
    r._leg("right", r.o("right", (.12, -.98, -.10)), r.o("right", (.02, -.55, -.83)), rel=(32, 0, 0))
    r.settle(.22)
    r.spine(-6, -2, 0)
    r.face(0, -4, 0)
    r.hand("left", "open", .6)
    r.reach("left", (.40, .50, .10), (1, -.4, -.3), (.35, 1, .05), (-.3, 0, 1), of="chest")
    r.hand("right", "open", .6)
    r.reach("right", (.46, .36, .08), (1, -.5, -.3), (.55, .9, .05), (-.3, 0, 1), of="chest")


@_pose("dance", "Dancing", "moving", "dancing disco party club groove")
def _(r):
    r.hips(-2, 16, 8, dx=.050)
    r.stand((.10, -.02, 16), (.19, .06, 28, 26), .975)
    r.spine(-2, -14, -13)
    r.face(-8, 3, -8)
    r.hand("left", "relaxed", 1.2)
    r.reach("left", (.27, .46, .16), (1, -.55, -.2), (-.30, .95, .10), (-.55, .1, .8), of="chest")
    r.hand("right", "relaxed", 1.2)
    r.reach("right", (.26, -.12, .24), (1, -.6, -.4), (-.15, .25, 1), (-.7, -.6, 0), of="chest")


@_pose("carry_box", "Carrying a box", "working", "carrying lifting box crate worker delivery", needs="box")
def _(r):
    r.hips(-3, 0, 0, dz=.01)
    r.stand((.12, .06, 12), (.12, -.05, 12), .994)
    r.spine(-6, 0, 0)
    r.face(0, 2, 0)
    for s in SIDES:
        r.hand(s, "press", 1.6)
        r.reach(s, (.155, -.17, .285), (.6, -1, -.5), (-.10, .05, 1), (-.95, .45, .0), of="stage")


@_pose("push", "Pushing something heavy", "working", "pushing shove move effort")
def _(r):
    r.hips(28, 0, 0, dz=-.16)
    r.stand((.10, .12, 6), (.10, -.52, 8, 38), .97)
    r.spine(10, 0, 0)
    r.face(0, 6, 0)
    for s in SIDES:
        r.hand(s, "press", .8)
        r.reach(s, (.17, .14, .40), (1, -.6, -.2), (-.05, 1, .10), (0, .05, 1), of="stage")


@_pose("hammer", "Hammering", "working", "hammer craftsman blacksmith worker builder chop axe", needs="hammer")
def _(r):
    r.hips(8, 12, 0, dz=-.02)
    r.stand((.13, .13, 14), (.12, -.10, 18), .985)
    r.spine(12, 10, 2)
    r.face(6, 26, 0)
    r.grip("right", (.27, .30, .10), (-.25, .85, -.35), (-.35, .15, 1), (1, -.55, -.35), of="chest")
    r.hand("left", "pinch")
    r.reach("left", (.02, -.20, .33), (.9, -.9, -.2), (-.35, -.40, .85), (-.45, -.85, -.2), of="chest")


@_pose("read", "Reading a book", "working", "reading book tablet clipboard menu list", needs="book")
def _(r):
    r.hips(0, 3, 2, dx=.016)
    r.stand((.08, -.01, 10), (.11, .04, 16), .9988)
    r.spine(6, -2, -2, low=.15)
    r.nod(21, 0, 0)
    for s in SIDES:
        r.hand(s, "phone", .9)
        r.reach(s, (.105, -.045, .275), (.75, -1, -.2), (-.45, .42, .78), (-.45, .72, -.45), of="chest")


@_pose("drink", "Holding a cup", "working", "drinking coffee tea cup mug beer cheers glass", needs="cup")
def _(r):
    r.hips(0, 4, 2.5, dx=.02)
    r.stand((.075, -.01, 9), (.12, .045, 17), .9988)
    r.spine(1, -3, -2)
    r.face(-1, 2, -2)
    r.grip("right", (.045, .045, .275), (0, 1, -.05), (-.72, .10, .68), (.65, -1, -.2), of="chest", shape="grip_thick")
    r.hang("left", 6, 3, 17, 26)


@_pose("microphone", "Singing into a microphone", "working", "singer singing karaoke reporter speech presenter stage", needs="microphone")
def _(r):
    r.hips(0, 7, 3, dx=.02)
    r.stand((.085, -.03, 13), (.12, .07, 18), .997)
    r.spine(-2, -4, -3)
    r.face(-4, -3, -5)
    R, p = r.frame("head")
    P, N = r.spot("mouth")
    q = R.T @ (P + N * .055 * r.u - p) / r.u
    r.grip("right", (-q[0] + .012, q[1] - .085, q[2] + .035), (0, .93, -.36), (-.75, .30, .55), (.8, -1, -.05), of="head")
    r.hand("left", "open", .5, spread=.1)
    r.reach("left", (.34, .05, .26), (.5, -1, -.4), (.55, .45, .70), (-.35, .75, .4), of="chest")


# ---- fighting
@_pose("fists", "Fighting guard", "fighting", "fighting fight combat boxing guard battle fighting stance boxer action")
def _(r):
    r.hips(4, -32, 0, dz=.0)
    r.stand((.085, .19, -2), (.155, -.19, 38, 14), .962)
    r.spine(11, 4, 0)
    r.face(0, 7, 0)
    for s in SIDES:
        r.hand(s, "fist")
    r.reach("left", (.075, .235, .345), (.50, -1, -.05), (-.10, .92, .36), (-1, -.05, .25), of="stage")
    r.reach("right", (.085, .235, .175), (.55, -1, -.05), (-.10, .97, .18), (-1, -.05, .25), of="stage")


@_pose("punch", "Punching", "fighting", "punch hit strike boxer jab cross attack")
def _(r):
    r.hips(5, 22, 0, dz=.03)
    r.stand((.09, .25, 6), (.13, -.27, 6, 36), .955)
    r.spine(9, 26, 0)
    r.face(0, 6, 0)
    for s in SIDES:
        r.hand(s, "fist")
    r.reach("right", (-.02, .18, .60), (.8, -.7, -.1), (0, .0, 1), (-.10, -1, 0), of="stage")
    r.reach("left", (.10, .225, .13), (.65, -1, -.1), (-.10, .95, .25), (-1, -.05, .25), of="stage")


@_pose("kick", "High kick", "fighting", "kicking kick karate martial arts taekwondo", )
def _(r):
    r.hips(-14, 38, -14, dx=.03)
    r.root[1] = 0
    r._D = None
    A = r.j("left_foot")
    H = r.world("left_leg")[1]
    r.root[1] = A[1] + r.leg_len * .985 - H[1]
    r.foot("left", .10, -.03, 52)
    r._leg("right", (-.10, .16, .98), (.06, .34, .94), rel=(30, 0, 0), knee=(-.3, 1, 0))
    r.spine(6, -20, 6)
    r.face(0, 5, 0)
    for s in SIDES:
        r.hand(s, "fist")
    r.reach("left", (.12, .16, .24), (.55, -1, -.2), (-.25, .85, .40), (-1, -.05, .25), of="chest")
    r.reach("right", (.30, -.16, .10), (.8, -.5, -.6), (.1, -.35, .9), (-.9, -.4, 0), of="chest")


@_pose("block", "Defending", "fighting", "blocking defend protect parry shield cover")
def _(r):
    r.hips(8, -26, 0, dz=-.05)
    r.stand((.10, .19, 2), (.15, -.20, 34), .945)
    r.spine(12, 6, 0)
    r.face(0, 9, 0)
    r.hand("left", "fist")
    r.reach("left", (-.02, .32, .30), (1, -.45, -.05), (-.85, .45, .0), (.0, -.25, -1), of="stage")
    r.hand("right", "fist")
    r.reach("right", (.09, .20, .19), (.6, -1, -.05), (-.10, .95, .22), (-1, -.05, .2), of="stage")


@_pose("sword_guard", "Sword in both hands", "fighting", "sword katana longsword knight samurai two handed guard lightsaber bat", needs="sword")
def _(r):
    r.hips(3, 14, 0, dz=0)
    r.stand((.125, -.16, 26), (.095, .17, 4), .975)
    r.spine(3, -10, 0)
    r.face(0, 4, 0)
    axis, at = np.array([.02, .80, .60]), np.array([.0, -.165, .315])
    r.grip("right", (-at[0], at[1], at[2]), (-axis[0], axis[1], axis[2]), (-.62, -.10, .78), (.9, -.8, -.4), of="stage")
    q = at - _n(axis) * .125
    r.grip("left", tuple(q), tuple(axis), (-.62, -.10, .78), (.9, -.8, -.4), of="stage")


@_pose("sword_shield", "Sword and shield", "fighting", "sword shield knight gladiator viking one handed", needs="sword")
def _(r):
    r.hips(4, -30, 0)
    r.stand((.10, .19, 2), (.15, -.18, 38), .965)
    r.spine(5, 4, 0)
    r.face(0, 5, 0)
    r.hand("left", "fist")
    r.reach("left", (.02, .06, .33), (1, -.65, .0), (-.95, .12, .1), (.0, -.1, -1), of="stage")
    r.grip("right", (.27, -.06, .05), (-.18, .86, .46), (-.35, .0, 1), (.8, -.9, -.6), of="stage")


@_pose("sword_strike", "Sword raised to strike", "fighting", "sword attack overhead swing axe chop slash strike", needs="sword")
def _(r):
    r.hips(-4, -14, 0, dz=0)
    r.stand((.10, .22, 4), (.13, -.22, 28, 14), .972)
    r.spine(-8, -6, 0)
    r.face(0, 5, 0)
    axis, at = _n((.10, .42, -.90)), np.array([-.035, .52, .10])
    r.grip("right", (-at[0], at[1], at[2]), (-axis[0], axis[1], axis[2]), (-.10, .90, .42), (1, .15, .55), of="stage")
    q = at - axis * .125
    r.grip("left", tuple(q), tuple(axis), (-.10, .90, .42), (1, .15, .55), of="stage")


@_pose("archery", "Drawing a bow", "fighting", "archer bow and arrow shooting hunter elf aim", needs="bow")
def _(r):
    r.hips(-1, -24, 0)
    r.stand((.13, .11, 34), (.13, -.13, 42), .9988)
    r.spine(-3, -8, 0)
    aim = 56
    c, s_ = math.cos(math.radians(aim)), math.sin(math.radians(aim))
    r.face(aim, 1, 3, limit=80)
    r.grip("left", (.18 * 1 + s_ * .40, .175, c * .54), (0, 1, .02), (s_, 0, c), (.2, -.85, -.6), of="stage")
    P, N = r.spot("cheek", "right")
    p = r.frame("stage")[1]
    q = (P - p) / r.u
    r.hand("right", "loose_fist", .95)
    r.reach("right", (-q[0] - s_ * .02 + .03, q[1] - .065, q[2] - c * .05 + .015), (.9, .22, -.75), (-s_, .02, c), (-c, -.35, -s_), of="stage", gap=.004)


@_pose("pistol_aim", "Aiming a pistol", "fighting", "gun pistol aiming shooting police agent handgun", needs="pistol")
def _(r):
    r.hips(3, -6, 0)
    r.stand((.15, .05, 12), (.15, -.06, 18), .988)
    r.spine(4, 3, 0)
    r.face(0, 3, -4)
    r.grip("right", (.0, .205, .535), (0, 1, -.12), (-.16, .02, 1), (.8, -1, -.1), of="stage", shape="trigger")
    r.grip("left", (.012, .185, .548), (0, .92, .30), (-.52, .10, .85), (.8, -1, -.1), of="stage", shape="grip_thick")


@_pose("pistol_ready", "Pistol lowered", "fighting", "gun pistol low ready police agent waiting", needs="pistol")
def _(r):
    r.hips(1, -8, 0)
    r.stand((.14, .05, 13), (.14, -.05, 18), .993)
    r.spine(2, 4, 0)
    r.face(10, 2, 0)
    r.grip("right", (.0, -.24, .30), (0, .62, .78), (-.20, -.72, .66), (.9, -.6, -.6), of="stage", shape="trigger")
    r.grip("left", (.015, -.255, .315), (.1, .60, .80), (-.52, -.62, .60), (.9, -.6, -.6), of="stage", shape="grip_thick")


@_pose("rifle_aim", "Aiming a rifle", "fighting", "rifle shotgun gun soldier sniper aiming shooting shoulder", needs="rifle")
def _(r):
    r.hips(5, -30, 0)
    r.stand((.11, .17, 4), (.15, -.17, 34), .975)
    r.spine(7, -2, 0)
    r.face(0, 6, -11)
    r.grip("right", (.085, .155, .235), (0, .95, .22), (-.30, .10, .95), (1, -.55, -.10), of="stage", shape="trigger")
    r.hand("left", "grip_thick")
    r.reach("left", (-.060, .115, .455), (.35, -1, .05), (-.38, .15, .90), (-.30, .95, .0), of="stage")


@_pose("rifle_ready", "Rifle held low", "fighting", "rifle gun soldier patrol guard carry low ready", needs="rifle")
def _(r):
    r.hips(1, -12, 0)
    r.stand((.13, .06, 12), (.13, -.06, 20), .9975)
    r.spine(2, 5, 0)
    r.face(8, 1, 0)
    r.grip("right", (.115, -.045, .195), (.15, .85, .50), (-.45, -.25, .85), (1, -.7, -.35), of="stage", shape="trigger")
    r.hand("left", "grip_thick")
    r.reach("left", (.135, -.17, .315), (.75, -1, -.1), (-.62, .02, .78), (-.25, .92, -.30), of="stage")


@_pose("magic", "Casting a spell", "fighting", "spell magic wizard cast mage witch force energy")
def _(r):
    r.hips(3, -16, 0)
    r.stand((.11, .20, 6), (.15, -.18, 30), .965)
    r.spine(1, 4, 0)
    r.face(0, 3, 0)
    r.hand("left", "claw", .55, spread=.6)
    r.reach("left", (.10, .15, .47), (.7, -1, -.1), (.10, .85, .50), (-.1, -.35, 1), of="stage")
    r.hand("right", "claw", .6, spread=.6)
    r.reach("right", (.33, .33, .06), (1, -.55, -.35), (.10, .92, .30), (-.35, .0, 1), of="stage")


@_pose("draw_weapon", "Hand at the holster", "fighting", "holster gunslinger cowboy duel draw western ready", needs="pistol")
def _(r):
    r.hips(1, 5, 0)
    r.stand((.17, -.02, 18), (.17, .03, 16), .990)
    r.spine(4, -3, 0)
    r.face(-2, 5, 0)
    for s, b in (("right", 38), ("left", 30)):
        r.hang(s, 17, -8, b, 20, hand="relaxed")


# ---- sitting
def _sit(r, pitch=-6, yaw=0, height=None, dz=0.0):
    """Hips on a seat that fits the length of the legs. Feet come afterwards."""
    knee = r.j("left_knee")[1]
    r.hips(pitch, yaw, 0)
    for s in SIDES:
        r._leg(s, r.o(s, (.10, -.05, 1)), (0, -1, 0))
    top = (knee / r.u - .055) if height is None else height
    r.root[2] = dz * r.u
    r.settle(top - .012, "hips", "left_leg", "right_leg")
    c = r.world("hips")[1]
    wide = .46
    if r.V is not None:
        P, _ = r.skin(_skin()["body"])
        m = np.abs(P[:, 1] - top * r.u) < .12 * r.u
        m &= np.abs(P[:, 2] - c[2]) < .15 * r.u
        if m.any():
            wide = max(.46, float(np.abs(P[m, 0]).max()) * 2 / r.u + .04)
    r.seat = {"top": top * r.u, "centre": (0.0, float(c[2]) + .045 * r.u), "size": (wide * r.u, .44 * r.u)}


@_pose("sit", "Sitting", "sitting", "sitting seated sitting down on a chair chair stool", seat=True)
def _(r):
    _sit(r, -7)
    r.foot("left", .115, .42, 12)
    r.foot("right", .110, .36, 10)
    r.spine(9, 1, 0)
    r.face(0, 2, 0)
    for s in SIDES:
        d = _n(r.world(s + "_knee")[1] - r.world(s + "_leg")[1])
        r.hand(s, "press", 1.5)
        r.touch(s, "thigh", (-.12, d[1] - .20, d[2]), (.75, -.5, -.75), of="floor", part=.42, shift=(-.005, 0, .03), lift=.0, gap=.001)


@_pose("sit_crossed", "Sitting with crossed legs", "sitting", "legs crossed elegant interview talk show", seat=True)
def _(r):
    _sit(r, -9, -5)
    r.foot("left", .075, .40, 4)
    H = r.world("right_leg")[1]
    r._leg("right", (.30, .17, .94), (.20, -.95, .16), rel=(16, 0, 0))
    r.spine(9, 5, 0)
    r.face(3, 1, 2)
    r.hand("right", "press", 1.4)
    r.touch("right", "thigh", (-.72, -.05, .68), (.8, -.5, -.6), of="floor", part=.45, lift=.010, gap=.004)
    r.hand("left", "relaxed", 1.0)
    r.touch("left", "thigh", (-.80, .05, .55), (.9, -.5, -.6), of="floor", part=.36, spot_side="right", lift=.034, shift=(-.02, 0, -.045), gap=.004, over="right")


@_pose("sit_lean", "Leaning on the knees", "sitting", "elbows on knees bench locker room tired coach listening", seat=True)
def _(r):
    _sit(r, 14)
    r.foot("left", .165, .38, 15)
    r.foot("right", .165, .34, 14)
    r.spine(26, 0, 0)
    r.face(0, 8, 0)
    K = r.world("left_knee")[1]
    p = r.frame("stage")[1]
    for s, d in (("left", .0), ("right", .012)):
        k = r.world(s + "_knee")[1]
        r.hand(s, "loose_fist" if s == "left" else "grip_thick", .8)
        r.reach(s, (.045 - d, (k[1] - p[1]) / r.u + .115 - d, (k[2] - p[2]) / r.u + .115), (1, -1, -.6), (-.62, -.25, .74), (-.55, .1, -.55), of="stage", gap=.004, over=None if s == "left" else "left")


@_pose("sit_desk", "Working at a desk", "sitting", "desk office typing computer keyboard writing student gamer", seat=True, needs="desk")
def _(r):
    _sit(r, -2)
    r.foot("left", .11, .33, 9)
    r.foot("right", .11, .40, 9)
    r.spine(12, 0, 0)
    r.face(0, 11, 0)
    top = r.seat["top"] / r.u + .285
    y = top + .035 - r.frame("stage")[1][1] / r.u
    for s in SIDES:
        r.hand(s, "typing")
        r.reach(s, (.115, y, .335), (.8, -.7, -.6), (-.22, -.04, 1), (-.08, -1, 0), of="stage")


@_pose("drive", "Driving", "sitting", "driving car steering wheel truck pilot", seat=True, needs="wheel")
def _(r):
    _sit(r, -16, height=.30)
    r.foot("left", .13, .62, 8, -24)
    r.foot("right", .09, .66, 6, -26)
    r.spine(8, 0, 0)
    r.face(0, 1, 0)
    for s, y in (("left", .10), ("right", .06)):
        r.grip(s, (.165, y, .47), (-.25, .92, .22), (-.15, .10, 1), (.7, -1, -.2), of="stage")


@_pose("throne", "On a throne", "sitting", "king queen throne ruler boss armchair villain", seat=True, needs="armchair")
def _(r):
    _sit(r, -10, 4)
    r.foot("left", .20, .43, 18)
    r.foot("right", .17, .30, 16)
    r.spine(3, -2, 2)
    r.face(2, 3, -4)
    top = r.seat["top"] / r.u + .215 - r.frame("stage")[1][1] / r.u
    r.hand("left", "press", 1.6)
    r.reach("left", (.325, top + .03, .215), (.8, -.3, -.9), (.02, -.20, 1), (0, -1, -.1), of="stage")
    r.hand("right", "loose_fist", .8)
    r.reach("right", (.330, top + .03, .195), (.8, -.3, -.9), (.0, -.25, 1), (-.25, -1, -.1), of="stage")


# ---- on the ground
@_pose("sit_ground", "Cross-legged on the ground", "ground", "cross legged tailor lotus meditation yoga floor sitting on the ground campfire")
def _(r):
    r.hips(-14, 0, 0)
    for s, y, z in (("left", .075, .335), ("right", .060, .265)):
        r._leg(s, r.o(s, (.82, .02, .57)), r.o(s, (-.90, -.18, .20)), rel=(24, 0, -16))
    r.settle(0, "hips", "left_leg", "right_leg", "left_knee", "right_knee", "left_foot", "right_foot")
    r.spine(22, 0, 0)
    r.face(0, 4, 0)
    for s in SIDES:
        r.hand(s, "relaxed", .9)
        r.touch(s, "knee", (.42, -.48, .75), (.8, -.6, -.6), of="floor", part=.42, lift=.012, shift=(-.02, .0, -.03), palm=(0, -1, -.2), gap=.004)


@_pose("hug_knees", "Hugging the knees", "ground", "sad lonely floor knees up sitting on the ground scared")
def _(r):
    r.hips(-6, 0, 0)
    for s in SIDES:
        r._leg(s, r.o(s, (.03, .72, .69)), (0, -.86, .50))
    r.settle(0, "hips")
    for s, z in (("left", .385), ("right", .365)):
        r.foot(s, .085, z, 7, knee=(.02, 1, .25))
    r.spine(34, 0, 0)
    r.nod(2, 5, 4)
    k = .5 * (r.world("left_knee")[1] + r.world("right_knee")[1])
    a = .5 * (r.world("left_foot")[1] + r.world("right_foot")[1])
    c = (k * .62 + a * .38 - r.frame("stage")[1]) / r.u
    r.hand("left", "grip_thick", .9)
    r.reach("left", (.045, c[1], c[2] + .075), (1, -.1, .2), (-.94, -.25, .12), (0, 0, -1), of="stage", gap=.006)
    r.hand("right", "grip_thick", .9)
    r.reach("right", (.040, c[1] - .02, c[2] + .105), (1, -.1, .2), (-.94, -.18, .05), (0, 0, -1), of="stage", gap=.006, over="left")


@_pose("sit_floor_back", "Sitting back on the hands", "ground", "floor beach picnic relaxed leaning back sitting on the ground")
def _(r):
    r.hips(-26, 0, 0)
    r._leg("left", r.o("left", (.12, .50, .85)), (0, -.80, .60))
    r._leg("right", r.o("right", (.10, .02, 1)), (0, -.06, 1), rel=(12, 0, 0))
    r.settle(0, "hips", "left_leg", "right_leg")
    r.foot("left", .10, .50, 10, knee=(.08, 1, .1))
    r.spine(6, 0, 0)
    r.face(4, 0, 2)
    p = r.frame("stage")[1] / r.u
    for s, z in (("left", -.17), ("right", -.13)):
        r.hand(s, "press", .8)
        r.reach(s, (.27, .055 - p[1], z), (.3, .1, -1), (.55, -.02, -.85), (0, -1, 0), of="stage")


@_pose("kneel", "Kneeling on one knee", "ground", "kneeling one knee propose knight tie shoe")
def _(r):
    r.hips(2, 4, 0)
    rise = [.12, .30]  # the heel is up and the ball of the foot stands on the floor: how steep the shin is depends on the length of the foot
    high = []
    for t in (0, 1, 2):
        if t == 2:
            a, b = high
            rise.append(min(max(rise[0] - a * (rise[1] - rise[0]) / (b - a if abs(b - a) > 1e-4 else 1), 0), .5))
        r._leg("right", r.o("right", (.03, -1, .07)), r.o("right", (.0, rise[t], -1)), rel=(-16, 0, 0))
        r.set("right_toe_base", _turn(-52, 0, 0))
        r._D = r._blocks = None
        if r.V is None:
            break
        if t < 2:
            high.append(r.lowest("right_foot", "right_toe_base") - r.lowest("right_knee"))
    r.settle(0, "right_knee", "right_leg")
    H = r.world("left_leg")[1] / r.u
    r.foot("left", .125, H[2] + .43, 8)
    r.spine(5, -3, 0)
    r.face(0, 3, 0)
    d = _n(r.world("left_knee")[1] - r.world("left_leg")[1])  # the hand lies along the thigh, however it is inclined
    r.hand("left", "press", 1.5)
    r.touch("left", "thigh", (d[0] - .20, d[1] - .20, d[2]), (.8, -.4, -.7), of="floor", part=.42, lift=.0, gap=.001)
    r.hang("right", 7, 6, 18, 24)


@_pose("kneel_both", "Kneeling", "ground", "kneeling both knees seiza japanese prayer begging captive")
def _(r):
    r.hips(-6, 0, 0)
    slope, high = [.10, .30], []  # the seat rests on the heels: how steep the thighs are depends on how much of it there is
    for t in (0, 1, 2):
        if t == 2:
            a, b = high
            slope.append(float(np.clip(slope[0] + (.05 * r.u - a) * (slope[1] - slope[0]) / (b - a if abs(b - a) > 1e-4 else 1), .08, .42)))
        for s in SIDES:
            r._leg(s, r.o(s, (.13, -slope[t], 1)), r.o(s, (-.09, -.06, -1)), rel=(66, 0, 0))
        r._D = r._blocks = None
        if r.V is None:
            break
        if t < 2:
            high.append(r.lowest("hips") - r.lowest("left_knee", "left_foot"))
    r.settle(0, "left_knee", "right_knee", "left_foot", "right_foot")
    r.spine(9, 0, 0)
    r.face(0, 3, 0)
    for s in SIDES:
        d = _n(r.world(s + "_knee")[1] - r.world(s + "_leg")[1])
        r.hand(s, "press", 1.5)
        r.touch(s, "thigh", (-.30, d[1] - .20, d[2]), (.8, -.5, -.7), of="floor", part=.42, lift=.0, gap=.001)


@_pose("crouch", "Squatting", "ground", "crouching crouch squat squatting low examine")
def _(r):
    r.hips(18, 0, 0, dz=-.03)
    for s in SIDES:
        r._leg(s, r.o(s, (.38, .10, .92)), r.o(s, (-.12, -.88, -.45)))
    r.root[1] = 0
    H = r.world("left_leg")[1]
    r.root[1] = .335 * r.u - H[1]
    r._D = r._blocks = None
    r.foot("left", .150, .20, 20, 12, knee=(.42, 0, 1))
    r.foot("right", .150, .13, 20, 34, knee=(.42, 0, 1))
    r.spine(24, 0, 0)
    r.face(0, 4, 0)
    for s, w in (("left", .0), ("right", .02)):
        k = (r.world(s + "_knee")[1] - r.frame("stage")[1]) / r.u
        r.hand(s, "relaxed", 1.1)
        r.reach(s, (.075 + w, k[1] + .035, k[2] + .135), (1, .2, -.3), (-.45, -.55, .70), (-.55, -.45, -.5), of="stage", gap=.004)


def _lie(r, pitch, yaw=90, roll=0):
    r.rot["hips"] = _aa((0, math.radians(yaw), 0)) @ _aa((math.radians(pitch), 0, 0)) @ _aa((0, math.radians(roll), 0))
    r._D = r._blocks = None


@_pose("lie_back", "Lying on the back", "ground", "lying down on back resting sleep bed sunbathing", lying=True)
def _(r):
    R = _aa((0, math.radians(90), 0)) @ _aa((math.radians(-90), 0, 0))
    _lie(r, -90)
    r._leg("left", R @ r.o("left", (.06, -.80, .60)), R @ r.o("left", (.0, -.72, -.69)), rel=(8, 0, 0), knee=R @ np.array([0, 0, 1.0]))
    r._leg("right", R @ r.o("right", (.10, -1, .0)), R @ r.o("right", (.05, -1, -.01)), rel=(30, 10, 0), knee=R @ np.array([0, 0, 1.0]))
    r.spine(3, 0, 0)
    r.nod(8, 5, 0)
    r.settle(0)
    for s, a, b in (("left", 30, 26), ("right", 24, 34)):
        S = r.world(s + "_arm")[1]
        u = R @ r.o(s, _n((math.sin(math.radians(a)), -math.cos(math.radians(a)), -.12)))
        f = R @ r.o(s, _n((math.sin(math.radians(a - b)), -math.cos(math.radians(a - b)), .02)))
        l1, l2 = np.linalg.norm(r.j(s + "_elbow") - r.j(s + "_arm")), np.linalg.norm(r.j(s + "_hand") - r.j(s + "_elbow"))
        W = S + u * l1 + f * l2
        W[1] = max(W[1], .035 * r.u)
        r.arm(s, W, R @ r.o(s, (1, 0, -.2)), f, R @ r.o(s, (-.35, 0, -1)), gap=.006)


@_pose("lie_side", "Asleep on the side", "ground", "sleeping asleep side fetal bed nap lying", lying=True)
def _(r):
    R = _aa((0, math.radians(90), 0)) @ _aa((math.radians(-90), 0, 0)) @ _aa((0, math.radians(-82), 0))
    up = R @ np.array([0, 1.0, 0])
    R = _aa(np.cross(up, [0, 1.0, 0]) * math.radians(5)) @ R  # shoulders are wider than hips
    r.rot["hips"] = R
    r._D = r._blocks = None
    z = R @ np.array([0, 0, 1.0])
    r._leg("left", R @ np.array([.0, -.72, .69]), R @ np.array([-.10, -.55, -.83]), rel=(24, 0, 0), knee=z)
    r._leg("right", R @ np.array([.0, -.90, .44]), R @ np.array([.02, -.72, -.70]), rel=(24, 0, 0), knee=z)
    r.spine(16, 0, 3)
    r.nod(12, 0, 4)
    r.settle(0)
    r.hand("left", "relaxed", 1.1)
    c = r.world("spine_3")[1]
    W = c + R @ np.array([.02, .02, .33]) * r.u
    W[1] = .045 * r.u
    r.arm("left", W, R @ np.array([.4, -1, .3]), R @ np.array([-.2, .35, 1]), np.array([0, -1.0, 0]), gap=.006)
    r.hand("right", "relaxed", 1.0)
    H = r.world("head")[1]
    W = H + R @ np.array([-.02, -.05, .24]) * r.u
    W[1] = .04 * r.u
    pole = R @ np.array([0, -1, .75])
    r.arm("right", W, (pole[0], .12, pole[2]), R @ np.array([.0, 1, -.15]), np.array([0, 1.0, 0]), gap=.006)
    r.settle(0)


@_pose("lie_front", "Lying on the front", "ground", "prone sniper sunbathing lying reading elbows", lying=True)
def _(r):
    R = _aa((0, math.radians(35), 0)) @ _aa((math.radians(76), 0, 0))
    r.rot["hips"] = R
    r._D = r._blocks = None
    k = R @ np.array([0, 0, 1.0])
    flat = _aa((0, math.radians(35), 0))
    for s, a in (("left", .16), ("right", .10)):
        r._leg(s, flat @ r.o(s, (a, .02, -1)), flat @ r.o(s, (a, .0, -1)), rel=(66, 0, 0), knee=np.array([0, -1.0, 0]))
    r.spine(-46, 0, 0)
    r.settle(0)
    r.face(28, 0, 0)
    for s in SIDES:
        S = r.world(s + "_arm")[1]
        r.hand(s, "press", 1.2)
        W = S + flat @ r.o(s, (-.09, 0, .22)) * r.u
        W[1] = .035 * r.u
        r.arm(s, W, flat @ r.o(s, (.9, -1, -.2)), flat @ r.o(s, (-.45, 0, .9)), np.array([0, -1.0, 0]), gap=.006)


@_pose("dead", "Lying lifeless", "ground", "dead unconscious knocked out corpse body killed fainted", lying=True)
def _(r):
    R = _aa((0, math.radians(72), 0)) @ _aa((math.radians(-90), 0, 0)) @ _aa((0, math.radians(-7), 0))
    r.rot["hips"] = R
    r._D = r._blocks = None
    z = R @ np.array([0, 0, 1.0])
    r._leg("left", R @ np.array([.48, -.86, .10]), R @ np.array([-.52, -.85, -.06]), rel=(34, 0, 0), knee=R @ np.array([1.0, 0, .35]))
    r._leg("right", R @ np.array([-.14, -1, .02]), R @ np.array([-.10, -1, -.03]), rel=(34, 16, 0), knee=z)
    r.spine(2, 6, -8)
    r.nod(-4, 42, -10)
    r.settle(0)
    for s, u, f in (("left", (.80, .60, -.10), (.25, .96, .02)), ("right", (.72, -.70, -.12), (.96, -.20, .03))):
        r.hand(s, "limp")
        S = r.world(s + "_arm")[1]
        l1, l2 = np.linalg.norm(r.j(s + "_elbow") - r.j(s + "_arm")), np.linalg.norm(r.j(s + "_hand") - r.j(s + "_elbow"))
        W = S + R @ r.o(s, _n(u)) * l1 + R @ r.o(s, _n(f)) * l2
        W[1] = max(W[1], .035 * r.u)
        r.arm(s, W, R @ r.o(s, (1, 0, -.3)), R @ r.o(s, f), R @ r.o(s, (0, .1, 1)), gap=.006)


# ---- idle variants: a still of somebody who is only waiting, for game loops and close-ups
@_pose("idle_look", "Idle: looking aside", "idle", "idle waiting look around bus stop")
def _(r):
    r.hips(0, 5, 2.5, dx=.022)
    r.stand((.075, -.015, 8), (.125, .05, 20), .999)
    r.spine(3, 6, -3)
    r.face(32, 1, -2)
    r.hang("left", 6, 1, 14, 24)
    r.hang("right", 6, 7, 23, 32)


@_pose("idle_shift", "Idle: other leg", "idle", "idle waiting shift weight bored")
def _(r):
    r.hips(1, 6, 5, dx=.034)
    r.stand((.060, -.01, 7), (.145, .06, 24), .999)
    r.spine(4.5, -6, -7)
    r.face(-9, 3, -4)
    r.hang("left", 7, -1, 15, 22)
    r.hang("right", 6, 6, 24, 34)


@_pose("idle_breath", "Idle: deep breath", "idle", "idle breathing breathe in tall")
def _(r):
    r.hips(-1, -2, 0)
    r.stand((.10, .01, 12), (.10, -.01, 11), .9995)
    r.spine(-4.5, 1, 0, low=.1)
    r._shrug = {"left": 3.5, "right": 3.5}
    r.face(0, -4, 0)
    for s in SIDES:
        r.hang(s, 9, -2, 12, 18)


@_pose("idle_wrist", "Idle: holding the wrist", "idle", "idle waiting patient holding arm nervous")
def _(r):
    r.hips(1, -5, -3, dx=-.022)
    r.stand((.12, .05, 18), (.075, -.015, 8), .999)
    r.spine(4, 4, 3)
    r.face(5, 3, 3)
    r.hand("right", "relaxed", 1.1)
    r.touch("right", "belly_low", (-.62, -.78, .08), (1, -.15, -.45), of="hips", part=.35, shift=(.055, -.02, 0), lift=.016, palm=(-.15, -.1, -1), gap=.004)
    P, E = r.world("right_hand")[1], r.world("right_elbow")[1]
    q = P + _n(E - P) * .02 * r.ua
    f, n = _n((-.93, -.18, -.06)), _n((.0, -.15, -1.0))
    r.hand("left", "grip_thick", 1.05)
    r.arm("left", q - f * .080 * r.ua - n * .046 * r.ua, (1, -.3, -.35), f, n, gap=.004, over="right")


GROUPS = {"standing": "Standing", "gestures": "Gestures", "model": "Fashion", "moving": "Moving", "working": "Working", "fighting": "Fighting", "sitting": "Sitting", "ground": "On the ground", "idle": "Waiting", "reference": "For rigging"}


def table():
    """[(id, label, words)] of every pose, for the list of controls"""
    order = list(GROUPS)
    return [(k, p["label"], (*p["words"].split(), GROUPS[p["group"]].lower())) for k, p in sorted(POSES.items(), key=lambda t: (t[0] != "relaxed", order.index(t[1]["group"])))]


def moods():
    """[(id, label, words)] of every mood and lip-sync shape"""
    sound = {"say_" + k.lower(): v for k, v in _SOUNDS.items()}
    return [(k, f"Lip-sync: {sound[k]}" if k in sound else k.replace("_", " ").capitalize(), ("lip sync", "viseme", "speech") if k in sound else tuple(MOOD_WORDS.get(k, "").split())) for k in MOODS]


def hands():
    return [(k, v[0], tuple(v[1].split())) for k, v in HANDS.items()]


def pose(v, J, V=None):
    """Joint rotations for a set of character values. `J`: joints, `V`: the unposed skin (hm.model.Shape.V); without it hands and seat are estimated."""
    J = np.asarray(J, float)
    name, things = v.get("pose.name", "relaxed"), v.get("held") or ()  # what is in the hands: items of the wardrobe, see hm/outfit/hold.py
    if name == "relaxed" and things:
        name = next((it.info["stance"] for it in things if it.info.get("stance") in POSES), name)
    p, body = POSES.get(name) or POSES["relaxed"], (J, V)
    mirror = bool(v.get("pose.mirror"))
    if mirror:  # solve it for the mirrored body and turn the result round
        J, V = _mirrored(J, V)
    r = Rig(J, V, 0.0 if p["group"] == "reference" else float(v.get("pose.variation", .5)), int(v.get("identity.face_seed", 0) or 0))
    r.ground = p["group"] == "ground"
    p["fn"](r)
    given = {"left": v.get("pose.left_hand", "auto"), "right": v.get("pose.right_hand", "auto")}
    if mirror:
        given = {"left": given["right"], "right": given["left"]}
    for s in SIDES:
        h = given[s] if given[s] in HANDS else v.get("pose.hands", "auto")
        if h in HANDS:
            r.hand(s, h)
    if things:
        from .outfit import hold

        things = [it.other_hand() for it in things] if mirror else things
        if not v.get("swapped") and hold.swap(p, r.hand_shape, things):  # the free hand waves
            return pose(dict(v) | {"pose.mirror": not mirror, "swapped": True}, *body)
    rot = r.rot
    add = lambda j, w: rot.__setitem__(j, _mat(rot.get(j)) @ _aa(w))
    k = -1.0 if mirror else 1.0
    sl = v.get("pose.slouch", 0)
    if sl:
        for j, q in (("spine_1", .10), ("spine_2", .14), ("spine_3", .16), ("neck", .10), ("head", -.42)):
            add(j, (q * sl, 0, 0))
    t, n, l = v.get("pose.head_turn", 0) * k, v.get("pose.head_nod", 0), v.get("pose.head_tilt", 0) * k
    if t or n or l:
        for j, f in (("neck", .45), ("head", .55)):
            add(j, (.75 * n * f, 1.1 * t * f, -.6 * l * f))
    x, y = v.get("pose.look_x", 0) * k, v.get("pose.look_y", 0)
    if x or y:
        rot["left_eye"] = rot["right_eye"] = np.array([-GAZE_Y * y, GAZE_X * x, 0])
    if things:
        r._D = r._blocks = None
        stands = p["group"] == "fighting" and not p.get("needs") and any(it.info.get("carry") == "staff" for it in things)  # "holding a staff, casting a spell": it stands on the floor and the other hand does the magic
        hold.into_hands(r, dict(p) | {"group": "standing"} if stands else p, things, -float(v.get("sole", 0)))
        for s in SIDES:
            if given[s] in HANDS:
                r.hand(s, given[s])
    out = Pose({j: np.asarray(R, float) for j, R in rot.items()})
    out.root, out.seat = tuple(float(c) for c in r.root), r.seat
    return _flip(out) if mirror else out


def look_at(ch, azimuth=0.0, elevation=0.0):
    """{"pose.look_x", "pose.look_y"} so that a posed person looks into a camera at these angles (as in the shots: degrees to the person's left, degrees up)"""
    from . import model

    v = dict(ch.values) | {"pose.look_x": 0.0, "pose.look_y": 0.0}
    rot = pose(v, ch.shape.J, ch.shape.V)
    b = model.base()
    i, R = list(b.joint_names).index("head"), np.eye(3)
    while i >= 0:
        R = _mat(rot.get(b.joint_names[i])) @ R
        i = int(b.joint_parents[i])
    a, e = math.radians(azimuth), math.radians(elevation)
    d = R.T @ np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    x, y = math.atan2(d[0], d[2]) / GAZE_X, math.asin(max(-1, min(1, d[1]))) / GAZE_Y
    return {"pose.look_x": round(max(-1.0, min(1.0, x)), 3), "pose.look_y": round(max(-1.0, min(1.0, y)), 3)}


def _mat(r):
    return np.eye(3) if r is None else np.asarray(r, float) if np.shape(r) == (3, 3) else _aa(r)


def _other(n):
    return "right" + n[4:] if n.startswith("left") else "left" + n[5:] if n.startswith("right") else n


def _mirrored(J, V):
    from . import model

    b = model.base()
    at, _ = _names()
    M = np.array([-1.0, 1, 1])
    J2 = np.stack([J[at[_other(n)]] for n in b.joint_names]) * M
    return J2, None if V is None else np.asarray(V, float)[b.mirror] * M


def _flip(p):
    M = np.diag([-1.0, 1, 1])
    out = Pose({_other(j): M @ _mat(R) @ M for j, R in p.items()})
    out.root = (-p.root[0], *p.root[1:])
    out.seat = p.seat and dict(p.seat, centre=(-p.seat["centre"][0], p.seat["centre"][1]))
    return out


# joints and how far they may turn from the rest pose (degrees), used by the tests: a pose beyond this looks broken
LIMITS = {"hips": 200, "spine_1": 26, "spine_2": 30, "spine_3": 32, "neck": 45, "head": 55, "shoulder": 40, "arm": 175, "elbow": 155, "hand": 125, "leg": 135, "knee": 160, "foot": 75, "toe_base": 60}


def _seen(k):
    """Of the base vertices k: which are skin (no eyes, no inside of the mouth, no helpers)"""
    from . import model

    b = model.base()
    return np.isin(k, np.unique(b.F[b.faces_of("head", "body")]))


def add_seat(ch, sc):
    """A plain block under people who sit, as photographers use. Only for pictures: exports are made in the rest pose."""
    from . import props

    props.add(ch, sc)
    if sc.pose is not None and (POSES.get(ch.values.get("pose.name")) or {}).get("group") in ("sitting", "ground"):  # the camera sees all of somebody who sits or lies, not only as much as they are high
        from . import flesh, model

        k = np.arange(0, model.base().nv, 11)
        P = flesh.place(ch.shape.V[k], model.base().weights.tocsr()[k], ch.skinning(sc.thick), ch.skeleton()) + [0, sc.meta.get("lift", 0), 0]
        P = P[_seen(k)]
        sc.anchors["low"], sc.anchors["high"] = np.minimum(P.min(0) - .03, [np.inf, 0, np.inf]), P.max(0) + .03
        at, J = sc.skeleton.names.index, sc.skeleton.rest[:, :3, 3]
        for s in SIDES:
            for j in (at(s + "_knee"), at(s + "_elbow")):
                sc.anchors[sc.skeleton.names[j]] = np.asarray(sc.pose[j], float)[:3, :3] @ J[j] + np.asarray(sc.pose[j], float)[:3, 3]
    rot = ch.posing(sc.thick)
    if not rot.seat or sc.pose is None or not ch.values.get("pose.seat", True):
        return
    block(sc, rot.seat, np.asarray(sc.pose[ch.skeleton().names.index("hips")], float))


def block(sc, seat, hips=None):
    """Adds the block `seat` = {"top", "centre", "size"} (Pose.seat) to a scene. hips: their matrix in the pose of this scene; without it the block stands still in every pose."""
    from scipy import sparse as sp

    from .drape import ROUND as r
    from .scene import Material, Mesh

    top, (cx, cz), (w, d), lift = seat["top"], seat["centre"], seat["size"], sc.meta.get("lift", 0)
    a = np.radians(np.concatenate([np.linspace(k, k + 90, 6) for k in (180, 270, 0, 90)]))  # round edges and corners, as cloth hangs over them
    x, z, n = np.cos(a), np.sin(a), len(a)
    c = .06  # rounder corners than the cloth feels (hm/drape.py ROUND): a straight thread over a corner never lets it out
    ex, ez = cx + (w / 2 - c) * np.repeat([-1, 1, 1, -1], 6), cz + (d / 2 - c) * np.repeat([-1, -1, 1, 1], 6)
    P, F = [], []
    for y, e in [(-lift, c), (top * .5, c), *((top - r + r * np.sin(t), c - r + r * np.cos(t)) for t in np.radians(np.linspace(0, 90, 6)))]:
        P += list(np.stack([ex + e * x, np.full(n, y), ez + e * z], 1))
    for q in range(len(P) // n - 1):
        F += [(q * n + (i + 1) % n, q * n + i, q * n + n + i, q * n + n + (i + 1) % n) for i in range(n)]
    P.append(np.array([cx, top, cz]))
    F += [(len(P) - 1, len(P) - 1 - n + (i + 1) % n, len(P) - 1 - n + i, len(P) - 1 - n + i) for i in range(n)]
    P, F = np.array(P, float), np.array(F, np.int32)
    P[:, 1] += lift
    W = None
    if hips is not None:
        D = np.linalg.inv(hips)  # it stands still while the hips move, so it is hung on the hips the other way round
        P = P @ D[:3, :3].T + D[:3, 3]
        W = sp.csr_matrix((np.ones(len(P)), (np.arange(len(P)), np.full(len(P), sc.skeleton.names.index("hips")))), shape=(len(P), len(sc.skeleton.names)))
    uv = (P[:, [0, 2]] - P[:, [0, 2]].min(0)).astype(np.float32)
    sc.add_material(Material("seat", "plain", (.115, .118, .122), .62))
    sc.add_mesh(Mesh("seat", "prop", P.astype(np.float32), F, uv, F.copy(), "seat", W, meta={"two_sided": True, "prop": True}))
