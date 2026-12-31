"""Simple shapes around the body: hit boxes and ragdoll parts with mass and joint limits, and what hair and loose cloth should bounce off.

Everything is a capsule in the local space of its joint (+Y runs along the bone, +Z is its front, +X = Y x Z). A positive turn about X swings
the end of a bone toward its front: a knee bends with negative X, an elbow with positive X."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import model

# joint: (end joint, share of the body weight male, female (de Leva 1996), {axis: (min, max) degrees}); chest and hips lie across the body
TORSO = {"hips": (.1117, .1247, {}), "spine_1": (.0816, .0732, dict(x=(-15, 35), y=(-15, 15), z=(-15, 15))), "spine_2": (.0817, .0733, dict(x=(-10, 25), y=(-20, 20), z=(-15, 15))), "spine_3": (.1596, .1545, dict(x=(-10, 15), y=(-15, 15), z=(-10, 10)))}
LIMBS = {"arm": ("elbow", .0271, .0255, dict(x=(-45, 130), y=(-80, 80), z=(-85, 90))), "elbow": ("hand", .0162, .0138, dict(x=(0, 145), y=(-80, 80), z=(-3, 3))), "hand": ("hand_middle_2", .0061, .0056, dict(x=(-35, 20), y=(-5, 5), z=(-75, 70))),
         "leg": ("knee", .1416, .1478, dict(x=(-20, 120), y=(-40, 40), z=(-25, 45))), "knee": ("foot", .0433, .0481, dict(x=(-140, 2), y=(-10, 10), z=(-3, 3))), "foot": ("toe_base", .0137, .0129, dict(x=(-45, 20), y=(-15, 15), z=(-15, 15)))}


def _r(a):
    return [round(float(x), 4) for x in np.atleast_1d(a)]


def body(ch, rig):
    """[{bone, offset, tail, radius, mass, limits, parent}] for the exported rest pose. Metres (times the export scale) and kilograms."""
    from .. import measure

    b = model.base()
    V = ch.shape.V.astype(np.float64) + [0, rig.lift, 0]
    if rig.repose is not None:
        A = (b.weights @ rig.repose.reshape(len(rig.repose), 16)).reshape(-1, 4, 4)
        V = np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3]
    k = float(np.linalg.norm(rig.world[rig.index("head"), :3, 3] - rig.world[rig.index("hips"), :3, 3]) / max(np.linalg.norm(ch.shape.J[b.joint_names.index("head")] - ch.shape.J[b.joint_names.index("hips")]), 1e-9))
    V = V * k  # export scale
    parts = list(TORSO) + ["neck", "head"] + [f"{s}_{n}" for s in ("left", "right") for n in LIMBS]
    own = {}
    for j, n in enumerate(b.joint_names):  # every joint belongs to the nearest listed one above it, collar bones to the chest
        i = j
        while b.joint_names[i] not in parts:
            i = int(b.joint_parents[i])
        own[j] = parts.index(b.joint_names[i])
    M = sp.csr_matrix((np.ones(len(b.deform_names)), (np.arange(len(b.deform_names)), [own[int(c)] for c in b.deform_control])), shape=(len(b.deform_names), len(parts)))
    W = np.asarray((b.weights @ M).todense())
    skin = np.zeros(b.nv, bool)
    skin[np.unique(b.F[b.faces_of("head", "body")])] = True
    top = np.where(skin, W.argmax(1), -1)
    kg, male = measure.weight_kg(ch.shape.V), float(np.clip(ch["identity.sex"], 0, 1))
    pos = lambda n: rig.world[rig.index(n), :3, 3]
    down = lambda n: np.degrees(np.arcsin(np.clip(-rig.world[rig.index(n), 1, 1], -1, 1)))
    out = []

    def add(n, a, e, r, share, limits, parent):
        m = rig.world[rig.index(n)]
        loc = lambda p: _r(m[:3, :3].T @ (p - m[:3, 3]))
        out.append(dict(bone=rig.names[rig.index(n)], offset=loc(a), tail=loc(e), radius=round(float(r), 4), mass=round(kg * share, 2), limits={q: list(map(int, v)) for q, v in limits.items()}, parent=parent and rig.names[rig.index(parent)]))

    for i, n in enumerate(TORSO):
        P = V[top == parts.index(n)]
        lo, hi = np.percentile(P, 4, 0), np.percentile(P, 96, 0)
        r = min((hi[2] - lo[2]) / 2, (hi[0] - lo[0]) / 2)
        c = (lo + hi) / 2
        if n != "hips":
            c[1] = P[:, 1].mean()
        w = max((np.percentile(np.abs(P[:, 0]), 90) if n != "spine_3" else pos("left_arm")[0] * .92) - r, 1e-3)
        m, f, lim = TORSO[n]
        add(n, c + [w, 0, 0], c - [w, 0, 0], r, f + (m - f) * male, lim, [None, "hips", "spine_1", "spine_2"][i])
    # neck and head
    H = V[top == parts.index("head")]
    eye = (pos("left_eye") + pos("right_eye")) / 2 if "left_eye" in rig.source else pos("head")
    C = H[H[:, 1] > eye[1]]
    lo, hi = C.min(0), C.max(0)
    r = (hi[0] - lo[0] + hi[2] - lo[2]) / 4
    crown = np.array([0, hi[1] - r, (lo[2] + hi[2]) / 2])
    N = V[top == parts.index("neck")]
    a, e = pos("neck"), pos("head")
    u = (e - a) / np.linalg.norm(e - a)
    q = N - a - np.outer((N - a) @ u, u)
    add("neck", a, e, np.percentile(np.linalg.norm(q, axis=1), 40), .012, dict(x=(-30, 25), y=(-35, 35), z=(-20, 20)), "spine_3")
    chin = np.array([0, H[:, 1].min() + r * .75, crown[2] + r * .25])
    add("head", crown, chin, r * .97, .0668 + .0026 * male - .012, dict(x=(-30, 25), y=(-35, 35), z=(-20, 20)), "neck")
    for s, sg in (("left", 1), ("right", -1)):
        for n, (end, m, f, lim) in LIMBS.items():
            me = f"{s}_{n}"
            P, a, e = V[top == parts.index(me)], pos(me), pos(f"{s}_{end}")
            if n == "foot":  # from the heel to the toes, flat on the floor
                r = (np.percentile(P[:, 0], 97) - np.percentile(P[:, 0], 3)) / 2 * .92
                y = P[:, 1].min() + r
                a, e = np.array([a[0], y, P[:, 2].min() + r]), np.array([P[P[:, 2] > np.percentile(P[:, 2], 90), 0].mean(), y, P[:, 2].max() - r])
            else:
                u = e - a
                L = np.linalg.norm(u)
                u /= L
                t = (P - a) @ u
                mid = P[(t > .12 * L) & (t < .88 * L)]
                q = mid - a - np.outer((mid - a) @ u, u)
                r = np.percentile(np.linalg.norm(q, axis=1), 62)
                c = np.median(q, 0) if n in ("leg", "arm", "knee") else 0
                a, e = a + c, e + c
            lim = dict(lim)
            if n == "arm":  # the range is counted from level arms
                lim["z"] = tuple(np.add(lim["z"], round(float(down(me)))))
            if sg < 0:
                lim["z"], lim["y"] = (-lim["z"][1], -lim["z"][0]), (-lim["y"][1], -lim["y"][0])
            add(me, a, e, r, f + (m - f) * male, lim, {"arm": "spine_3", "elbow": f"{s}_arm", "hand": f"{s}_elbow", "leg": "hips", "knee": f"{s}_leg", "foot": f"{s}_knee"}[n])
    return out


def inside(shapes, rig, P):
    """Signed distance (metres) of points to the nearest shape, negative = inside. For checks."""
    d = np.full(len(P), 1e9)
    for c in shapes:
        m = rig.world[rig.names.index(c["bone"])]
        a, e = (m[:3, :3] @ np.array(c[k]) + m[:3, 3] for k in ("offset", "tail"))
        u = e - a
        t = np.clip((P - a) @ u / max(u @ u, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - a - t[:, None] * u, axis=1) - c["radius"])
    return d
