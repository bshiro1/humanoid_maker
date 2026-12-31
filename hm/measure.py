"""Tape-measure functions on the body mesh: circumferences, breadths, lengths, volume and weight.

Loops are attached to the skin (fixed edge/parameter pairs), so they are differentiable in the identity
coefficients and travel with the body when its proportions change.
"""
from __future__ import annotations

import functools

import numpy as np

from . import geom, model

DENSITY = 1010.0  # kg per cubic metre, average for a living adult


def _cut(V, F, origin, normal):
    """Edge/parameter pairs where a plane crosses the given faces."""
    e, _ = geom.unique_edges(F)
    d = (V - origin) @ normal
    a, b = e[:, 0], e[:, 1]
    m = (d[a] * d[b]) < 0
    a, b = a[m], b[m]
    t = d[a] / (d[a] - d[b])
    return a, b, t


def _hull(P2):
    from scipy.spatial import ConvexHull

    return ConvexHull(P2).vertices


class Loop:
    """Convex-hull tape around a body part."""

    def __init__(self, V, F, origin, normal):
        normal = normal / np.linalg.norm(normal)
        a, b, t = _cut(V, F, origin, normal)
        P = V[a] * (1 - t)[:, None] + V[b] * t[:, None]
        x = np.cross(normal, [0, 0, 1.0]) if abs(normal[2]) < 0.8 else np.cross(normal, [1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(normal, x)
        h = _hull(np.stack([P @ x, P @ y], 1))
        self.a, self.b, self.t = a[h], b[h], t[h]

    def points(self, V):
        return V[self.a] * (1 - self.t)[:, None] + V[self.b] * self.t[:, None]

    def length(self, V):
        P = self.points(V)
        return float(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum())

    def extent(self, V, axis):
        P = self.points(V)[:, axis]
        return float(P.max() - P.min())


@functools.lru_cache(maxsize=1)
def tape():
    """Standard loops and points, located once on the template body."""
    b = model.base()
    V = b.V.astype(np.float64)
    J = {n: b.joints[i].astype(np.float64) for i, n in enumerate(b.joint_names)}
    skin = b.F[np.isin(b.part, [b.part_names.index("head"), b.part_names.index("body")])]
    c = V[skin].mean(1)
    # which limb a face belongs to comes from the skin weights, so a cutting plane never picks up a neighbouring part
    def share(*prefixes):
        idx = [i for i, n in enumerate(b.deform_names) if n.startswith(prefixes)]
        return np.asarray(b.weights[:, idx].sum(1)).ravel()[skin].mean(1)

    left_arm = share("left_arm", "left_elbow", "left_hand")
    any_arm = left_arm + share("right_arm", "right_elbow", "right_hand")
    left_leg = share("left_leg", "left_knee", "left_foot", "left_toe")
    any_leg = left_leg + share("right_leg", "right_knee", "right_foot", "right_toe")
    larm = skin[left_arm > 0.5]
    leg = skin[(left_leg > 0.25) & (c[:, 0] > 0.004)]
    torso = skin[(any_arm < 0.5) & (any_leg < 0.75)]
    hips = skin[(any_arm < 0.5) & (c[:, 1] > 0.70)]

    def level(faces, y, tilt=0.0):
        return Loop(V, faces, np.array([0, y, 0.0]), np.array([0, np.cos(tilt), np.sin(tilt)]))

    def limb(faces, p, q, t):
        return Loop(V, faces, p + (q - p) * t, q - p)

    H = V[:, 1].max()
    sh, el, wr = J["left_arm"], J["left_elbow"], J["left_hand"]
    hip, kn, an = J["left_leg"], J["left_knee"], J["left_foot"]
    navel = b.uv_faces[np.argmin(np.linalg.norm(b.uv[b.uv_faces].mean(1) - [.250, .214], axis=1))]
    ny = V[b.F[np.argmin(np.linalg.norm(b.uv[b.uv_faces].mean(1) - [.250, .214], axis=1))]].mean(0)[1]
    neck = 0.5 * (J["neck"] + J["head"])
    loops = {
        "neckcircumference": Loop(V, torso, neck + [0, 0.012, 0], np.array([0, 0.95, 0.30])),
        "chestcircumference": level(torso, 0.727 * H),
        "waistcircumference": level(torso, ny),
        "buttockcircumference": level(hips, 0.500 * H),
        "thighcircumference": level(leg, 0.445 * H),
        "lowerthighcircumference": limb(leg, hip, kn, 0.90),
        "calfcircumference": limb(leg, kn, an, 0.30),
        "anklecircumference": limb(leg, kn, an, 0.86),
        "bicepscircumferenceflexed": limb(larm, sh, el, 0.60),
        "forearmcircumferenceflexed": limb(larm, el, wr, 0.22),
        "wristcircumference": limb(larm, el, wr, 0.97),
        "headcircumference": Loop(V, skin[c[:, 1] > 1.5], np.array([0, 0.938 * H, 0]), np.array([0, 0.97, -0.18])),
    }
    return dict(loops=loops, navel_y=ny, J=J)


def weight_kg(V, b=None):
    """Body mass from enclosed volume. Small openings (eyes, mouth) do not matter at this scale."""
    b = b or model.base()
    return volume(V, b) * DENSITY


@functools.lru_cache(maxsize=1)
def _skin_tris():
    b = model.base()
    sk = np.isin(b.part, [b.part_names.index(p) for p in ("head", "body", "mouth")])
    T, _ = geom.triangulate(b.F[sk])
    return T


def volume(V, b=None):
    T = _skin_tris()
    P = np.asarray(V, dtype=np.float64)
    c = P[T].mean((0, 1))
    P = P - c
    return float(np.einsum("ij,ij->i", P[T[:, 0]], np.cross(P[T[:, 1]], P[T[:, 2]])).sum() / 6)


@functools.lru_cache(maxsize=1)
def _points():
    """Crotch and the vertices of the left foot."""
    b = model.base()
    V = b.V
    skin = np.unique(b.F[b.faces_of("body")])
    mid = skin[(np.abs(V[skin, 0]) < .004) & (V[skin, 1] > .65) & (V[skin, 1] < .95) & (np.abs(V[skin, 2]) < .05)]
    w = np.asarray(b.weights[:, [i for i, n in enumerate(b.deform_names) if n.startswith(("left_foot", "left_toe"))]].sum(1)).ravel()
    return int(mid[np.argmin(V[mid, 1])]), skin[(w[skin] > .5) & (V[skin, 1] < .06)]


def measure_all(V, J=None):
    """Readable measurements in centimetres and kilograms for a body in its rest pose. With the joints J also arm length and shoulder breadth."""
    t = tape()
    out = {k.replace("circumference", "").replace("flexed", "").replace("buttock", "hips").replace("lowerthigh", "knee"):
           round(l.length(V) * 100, 1) for k, l in t["loops"].items()}
    lo = float(V[:, 1].min())
    out["height"] = round(float(V[:, 1].max() - lo) * 100, 1)
    out["weight"] = round(weight_kg(V), 1)
    crotch, foot = _points()
    out["inseam"] = round(float(V[crotch, 1] - lo) * 100, 1)
    out["foot"] = round(float(np.ptp(V[foot, 2])) * 100, 1)
    if J is not None:
        j = {n: np.asarray(J[i], float) for i, n in enumerate(model.base().joint_names)}
        out["arm"] = round(float(np.linalg.norm(j["left_elbow"] - j["left_arm"]) + np.linalg.norm(j["left_hand"] - j["left_elbow"])) * 100, 1)
        out["shoulders"] = round(float(np.linalg.norm(j["left_arm"] - j["right_arm"])) * 100, 1)
    return out


# ---------------------------------------------------------------- from a tape measure to sliders
USES = {  # measurement: the sliders that may move to reach it
    "weight": ("body.bmi",), "chest": ("chest.width", "chest.depth", "chest.bust"), "waist": ("waist.width", "waist.depth", "belly.size"), "hips": ("hips.width", "hips.depth", "glutes.size"), "neck": ("neck.thickness",), "head": ("head.size",),
    "thigh": ("legs.thigh_size",), "knee": ("legs.knee_size",), "calf": ("legs.calf_size",), "ankle": ("legs.ankle_size",), "biceps": ("arms.upper_size",), "forearm": ("arms.forearm_size",), "wrist": ("arms.wrist_size",),
    "inseam": ("legs.length",), "foot": ("feet.size",), "arm": ("arms.length",), "shoulders": ("shoulders.width",),
}
NAMES = {"bust": "chest", "chest_girth": "chest", "hip": "hips", "seat": "hips", "inside_leg": "inseam", "leg": "inseam", "leg_length": "inseam", "upper_arm": "biceps", "bicep": "biceps", "foot_length": "foot", "arm_length": "arm", "sleeve": "arm", "shoulder": "shoulders", "shoulder_width": "shoulders", "size": "height", "mass": "weight"}
NEAR = {"weight": 1.0, "foot": .4}  # what counts as reached; 1 cm for everything else


def shoe_to_foot(size, system="eu", male=.5):
    """Length of the foot in centimetres for a shoe size."""
    size = float(size)
    if system == "eu":
        return size / 1.5 - 1.5
    return {"uk": (size + 23) / 3, "us": (size + 21 + round(male)) / 3}[system] * 2.54


def fit(character, wishes, units="cm"):
    """Slider values that give a body these tape measurements.

        fit(ch, {"chest": 102, "waist": 84, "hips": 98, "inseam": 80, "shoe_size_eu": 43, "weight": 78, "height": 181})

    character: a Character or a dict of control values. units: "cm" (and kilograms) or "in" (and pounds).
    Returns {"params": only what has to change, "measured": the new body, "missed": {name: (wanted, reached)}, "message": plain words}."""
    from scipy.optimize import lsq_linear

    from . import registry
    from .character import Character, _data, _skin_ids

    if isinstance(character, Character):
        seed, values = character.seed, dict(character.values)
    else:
        spec = character if "params" in character or "humanoid" in character else {"params": character}
        c0 = Character(spec)
        seed, values = c0.seed, dict(c0.values)
    want, notes = {}, []
    for k, x in wishes.items():
        n = str(k).strip().lower().replace(" ", "_").replace("-", "_")
        if n.startswith("shoe"):
            system = "us" if "us" in n else "uk" if "uk" in n else "eu"
            want["foot"] = shoe_to_foot(x, system, values["identity.sex"])
            continue
        n = NAMES.get(n, n)
        x = float(x)
        if units.startswith("in"):
            x *= .45359 if n == "weight" else 2.54 if n != "bmi" else 1
        if n == "height" and x < 3:
            x *= 100
        if n not in USES and n not in ("height", "bmi"):
            notes.append(f"'{k}' is not a measurement this can fit. Known: height, bmi, shoe_size_eu, {', '.join(USES)}.")
            continue
        want[n] = x
    P = registry.params()
    if "height" in want:
        h = float(np.clip(want["height"], 140, 215))
        if abs(h - want["height"]) > .05:
            notes.append(f"height {want['height']:g} cm is outside what the body can do (140 to 215 cm): used {h:g} cm.")
        values["body.height"] = h
        want.pop("height")
    if "bmi" in want:
        values["body.bmi"] = float(np.clip(want.pop("bmi"), P["body.bmi"].min, P["body.bmi"].max))
        fixed = True
    else:
        fixed = False
    ch = Character({"seed": seed}, dict(values))
    male = ch.body_sex
    knobs = [k for n in want for k in USES[n]]
    if not fixed and "body.bmi" not in knobs and any(n in want for n in ("chest", "waist", "hips", "thigh")):
        knobs.append("body.bmi")  # nobody asked for a weight: let it follow the girths
    if male > .5 and "chest.bust" in knobs:
        knobs.remove("chest.bust")
    if fixed and "body.bmi" in knobs:
        knobs.remove("body.bmi")
        notes.append("bmi and weight were both given: kept the bmi.")
    knobs = list(dict.fromkeys(knobs))
    if "weight" in want:  # a good first guess
        values["body.bmi"] = float(np.clip(want["weight"] / (ch.height_cm / 100) ** 2, P["body.bmi"].min, P["body.bmi"].max))
    d = _data()
    skin = _skin_ids()
    H = ch.height_cm / 100

    def body(v):
        c = Character({"seed": seed}, dict(v))
        c._heel = lambda: 0.0  # measured barefoot
        return c.shape

    def tape_of(V, J):
        k = H / float(np.ptp(V[skin, 1]))
        return measure_all(V * k, J * k)

    names, start = list(want), {k: float(values[k]) for k in knobs}
    lo = np.array([P[k].min for k in knobs], float)
    hi = np.array([P[k].max for k in knobs], float)
    scale = np.array([(12.0 if k == "body.bmi" else 1.0) for k in knobs])
    tol = np.array([NEAR.get(n, 1.0) * .4 for n in names])
    best = None
    for turn in range(7 if knobs else 1):
        sh = body(values)
        got = tape_of(sh.V, sh.J)
        miss = np.array([want[n] - got[n] for n in names])
        score = float((np.abs(miss) / tol).max()) if names else 0.0
        if best is None or score < best[0]:
            best = score, dict(values), got
        if not knobs or score < .6:
            break
        A = np.zeros((len(names), len(knobs)))
        for j, k in enumerate(knobs):
            if k == "body.bmi":
                e = .5 if values[k] + .5 <= hi[j] else -.5
                s2 = body({**values, k: values[k] + e})
                g2, step = tape_of(s2.V, s2.J), e
            else:
                i = d["at"][k]
                neg = values[k] + (miss.sum() > 0) * .02 < 0 and d["minus"][i] >= 0
                col, step = (d["minus"][i], -.2) if neg else (d["plus"][i], .2)
                g2 = tape_of(sh.V + abs(step) * (1 if neg else np.sign(step)) * d["M"][:, [col]].toarray().reshape(-1, 3), sh.J + abs(step) * d["SJ"][col])
            A[:, j] = [(g2[n] - got[n]) / step for n in names]
        x = np.array([values[k] for k in knobs])
        x0 = np.array([start[k] for k in knobs])
        ease = np.where(np.array(knobs) == "body.bmi", .08, .55)  # stay close to the person it was
        M = np.concatenate([A * scale / tol[:, None], np.diag(ease)])
        r = np.concatenate([miss / tol, ease * (x0 - x) / scale])
        z = lsq_linear(M, r, bounds=((lo - x) / scale - 1e-9, (hi - x) / scale + 1e-9)).x
        for k, q in zip(knobs, x + z * scale):
            values[k] = float(np.clip(q, P[k].min, P[k].max))
    _, values, got = best
    missed = {n: (round(want[n], 1), got[n]) for n in names if abs(want[n] - got[n]) > NEAR.get(n, 1.0)}
    unit = lambda n: "kg" if n == "weight" else "cm"
    for n, (w, g) in missed.items():
        full = [k for k in USES[n] if k in knobs and min(values[k] - P[k].min, P[k].max - values[k]) < .02]
        why = f" ({' and '.join(full)} {'are' if len(full) > 1 else 'is'} at the end of the range)" if full else " (it works against the other measurements)"
        notes.append(f"{n} {w:g} {unit(n)} is not possible together with the rest: the closest is {g:g} {unit(n)}{why}.")
    before = c0.values if not isinstance(character, Character) else character.values
    params = {k: round(float(values[k]), 3) for k in dict.fromkeys(["body.height", "body.bmi", *knobs]) if abs(float(values[k]) - float(before[k])) > 5e-4}
    return {"params": params, "measured": got, "missed": missed, "message": " ".join(notes) or "All measurements reached."}
