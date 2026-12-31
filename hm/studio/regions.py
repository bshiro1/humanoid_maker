"""Which controls belong to which place on the body: a click on the nose opens the nose."""
from __future__ import annotations

import functools

import numpy as np

from .. import model

# name -> (label, section, groups that are opened)
REGIONS = [
    ("none", "Body", "Body", ["Overall"]), ("nose", "Nose", "Face", ["Nose"]), ("eye", "Eyes", "Face", ["Eyes", "Eyelids", "Under the eyes"]), ("brow", "Brows", "Hair", ["Eyebrows"]), ("lips", "Lips", "Face", ["Lips", "Mouth"]),
    ("chin", "Chin", "Face", ["Chin"]), ("jaw", "Jaw", "Face", ["Jaw"]), ("cheek", "Cheeks", "Face", ["Cheeks", "Cheekbones"]), ("forehead", "Forehead", "Face", ["Forehead", "Brow bone"]), ("ear", "Ears", "Face", ["Ears"]),
    ("head", "Head", "Face", ["Head"]), ("neck", "Neck", "Body", ["Neck"]), ("shoulder", "Shoulders", "Body", ["Shoulders"]), ("chest", "Chest", "Body", ["Chest"]), ("back", "Back", "Body", ["Back"]), ("belly", "Waist and belly", "Body", ["Waist and belly"]),
    ("hip", "Hips", "Body", ["Hips"]), ("arm", "Arms", "Body", ["Arms"]), ("hand", "Hands", "Body", ["Hands"]), ("leg", "Legs", "Body", ["Legs"]), ("foot", "Feet", "Body", ["Feet"]),
]
NAMES = [r[0] for r in REGIONS]


@functools.lru_cache(maxsize=1)
def of_vertices():
    """Region number of every base vertex, from the face landmarks and the bones."""
    b = model.base()
    V, L = b.V, b.landmarks(b.V)
    at = {n: i for i, n in enumerate(NAMES)}
    out = np.zeros(b.nv, np.uint8)
    bone = np.asarray(b.weights.argmax(1)).ravel()
    names = [str(n) for n in b.deform_names]
    J = {n: b.joint_names.index(n) for n in b.joint_names}
    hip_y = float(b.landmarks(V)[8][1])
    rules = (("hand", "hand"), ("thumb", "hand"), ("index", "hand"), ("middle", "hand"), ("ring", "hand"), ("pinky", "hand"), ("little", "hand"), ("wrist", "hand"), ("foot", "foot"), ("toe", "foot"), ("ankle", "foot"), ("shoulder", "shoulder"), ("clavicle", "shoulder"), ("collar", "shoulder"),
             ("arm", "arm"), ("elbow", "arm"), ("leg", "leg"), ("knee", "leg"), ("thigh", "leg"), ("hip", "hip"), ("pelvis", "hip"), ("spine", "torso"), ("neck", "neck"), ("head", "head"), ("jaw", "head"), ("eye", "head"))
    kind = [next((r for w, r in rules if w in n.lower()), "head") for n in names]
    k = np.array(kind, object)[bone]
    for n in ("hand", "foot", "shoulder", "arm", "leg", "hip", "neck", "head"):
        out[k == n] = at[n]
    torso = k == "torso"
    front = V[:, 2] > np.interp(V[:, 1], [.9, 1.45], [0.0, -.02])
    # breast line about 13 cm below the collar bones, the belly begins below the ribs
    chest_y = np.interp(.62, [0, 1], [hip_y - .62, hip_y - .02])
    out[torso & front & (V[:, 1] > chest_y - .10)] = at["chest"]
    out[torso & front & (V[:, 1] <= chest_y - .10)] = at["belly"]
    out[torso & ~front] = at["back"]
    face = (V[:, 1] > L[8][1] - .012) & (k == "head")
    pts = [("chin", L[[6, 7, 8, 9, 10]] + [0, .008, 0]), ("jaw", L[[2, 3, 4, 5, 11, 12, 13, 14]]), ("nose", L[27:36]), ("nose", .5 * (L[[31, 35]] + L[[30, 30]])), ("eye", L[36:48]), ("eye", np.stack([L[36:42].mean(0), L[42:48].mean(0)])), ("brow", L[17:27]), ("lips", L[48:68]),
           ("cheek", .5 * (L[[2, 3, 13, 14]] + L[[48, 48, 54, 54]])), ("cheek", .55 * L[[1, 1, 15, 15]] + .45 * L[[41, 31, 46, 35]]), ("forehead", L[[17, 19, 21, 22, 24, 26]] + [0, .034, 0]), ("forehead", L[[19, 24]] + [0, .06, -.012])]
    P = np.concatenate([p for _, p in pts])
    w = np.concatenate([[at[n]] * len(p) for n, p in pts])
    near = np.nonzero(face & (V[:, 2] > float(L[[0, 16], 2].mean()) + .004) & (V[:, 1] < L[19][1] + .075))[0]
    d = np.linalg.norm(V[near, None] - P[None], axis=2)
    out[near] = w[d.argmin(1)]
    for g in ("ears", "ear", "left_ear", "right_ear"):
        if g in b.group_names:
            out[b.group(g)] = at["ear"]
    if not (out == at["ear"]).any():
        for s in (0, 16):
            c = L[s] + np.array([0, .012, -.018])
            out[(np.linalg.norm((V - c) * [1.6, .8, 1], axis=1) < .034) & (k == "head")] = at["ear"]
    _ = J
    return out


def table():
    """For the page: [{"name", "label", "section", "groups"}], in the order of the numbers."""
    return [{"name": n, "label": l, "section": s, "groups": g} for n, l, s, g in REGIONS]
