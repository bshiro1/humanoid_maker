"""Brings takes of tools/motion_sources.py onto the average body of hm.model. Only used by tools/build_motion.py."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from hm.motion import core  # noqa: E402
from hm.motion.core import dot, soft, unit  # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _yaw(a):
    return core.rot(np.stack([0 * np.asarray(a), np.asarray(a), 0 * np.asarray(a)], -1))


def _frame(x, y):
    x = unit(np.asarray(x, float))
    y = unit(y - x * (x @ y))
    return np.stack([x, y, np.cross(x, y)], 1)


def calibrate(P, R, names, fingers, tip=None):
    """Where our bones point when the actor stands like this (P (J, 3), R (J, 3, 3), looking along +Z) -> {joint: turn that maps the actor's turns to ours}"""
    _, at, up = core.bones()
    J, _ = core.template()
    s = {n: P[i] for i, n in enumerate(names)}
    C = {n: np.eye(3) for n in ("hips", "spine_1", "spine_2", "spine_3", "neck", "head")}
    sink = np.radians(3 if fingers else 6)  # shoulders hang a little lower than in our A-pose
    C["left_shoulder"], C["right_shoulder"] = core.rot([0, 0, -sink]), core.rot([0, 0, sink])
    j = lambda n: J[at[n]]
    for side, k in (("left", 1.0), ("right", -1.0)):
        a, e, h = side + "_arm", side + "_elbow", side + "_hand"
        C[a] = core.between(j(e) - j(a), s[e] - s[a])
        C[e] = core.between(C[a] @ (j(h) - j(e)), s[h] - s[e]) @ C[a]
        d, across = j(h + "_middle_1") - j(h), j(h + "_index_1") - j(h + "_pinky_1")
        if fingers:
            C[h] = _frame(s[h + "_middle_1"] - s[h], s[h + "_index_1"] - s[h + "_pinky_1"]) @ _frame(d, across).T
            for f in FINGERS:
                for i in (1, 2, 3):
                    n, m = f"{h}_{f}_{i}", f"{h}_{f}_{i + 1}"
                    p = C[n[:-1] + str(i - 1)] if i > 1 else C[h]
                    C[n] = core.between(p @ (j(m) - j(n)), s[m] - s[n]) @ p
        else:  # the hands of the actor have no fingers: arms hang, thumbs forward and a little inward
            t = np.radians(28)
            f = tip[h] - s[h]
            palm = np.array([-k * np.cos(t), 0, -np.sin(t)])
            C[h] = _frame(f, np.cross(palm, f) * k) @ _frame(d, across).T
        l, n, f, t = side + "_leg", side + "_knee", side + "_foot", side + "_toe_base"
        C[l] = core.between(j(n) - j(l), s[n] - s[l])
        C[n] = core.between(C[l] @ (j(f) - j(n)), s[f] - s[n]) @ C[l]
        x, y = j(t) - j(f), s[t] - s[f]
        C[f] = C[t] = _yaw(np.arctan2(y[0], y[2]) - np.arctan2(x[0], x[2]))
    out = {n: R[i].T @ C[n] for i, n in enumerate(names) if n in C}
    k = leg_length(j) / leg_length(lambda n: s[n])
    out["drop"] = k * (s["hips"][1] - (s["left_leg"][1] + s["right_leg"][1]) / 2) - (j("hips") - j("left_leg"))[1]  # hip joints sit lower in some skeletons
    return out


def leg_length(j):
    return float(np.linalg.norm(j("left_knee") - j("left_leg")) + np.linalg.norm(j("left_foot") - j("left_knee")))


def level(R, P, names):
    """Turns an actor about the vertical axis so that the hips look along +Z"""
    at = {n: i for i, n in enumerate(names)}
    d = P[at["left_leg"]] - P[at["right_leg"]]
    Y = _yaw(-np.arctan2(-d[2], d[0]))
    return Y @ R, dot(Y, P - P[at["hips"]] * [1, 0, 1])


def leg(P, names):
    s = {n: i for i, n in enumerate(names)}
    d = lambda a, b: float(np.median(np.linalg.norm(P[:, s[a]] - P[:, s[b]], axis=1)))
    return d("left_leg", "left_knee") + d("left_knee", "left_foot")


def retarget(take, cal, foot_low, turn=0.0):
    """take -> clip on the average body. cal: calibrate(), foot_low: {side: height of the ankle when standing}"""
    names, at, up = core.bones()
    J, _ = core.template()
    T, s = len(take["R"]), {n: i for i, n in enumerate(take["names"])}
    Y = _yaw(turn)
    G = np.empty((T, len(names), 3, 3))
    for i, n in enumerate(names):
        if n in cal:
            G[:, i] = Y @ take["R"][:, s[n]] @ cal[n]
        else:
            G[:, i] = G[:, up[i]]
    k = (np.linalg.norm(J[at["left_knee"]] - J[at["left_leg"]]) + np.linalg.norm(J[at["left_foot"]] - J[at["left_knee"]])) / leg(take["P"], take["names"])
    P = dot(Y, take["P"])
    root = P[:, s["hips"]] * k
    root[:, 1] += J[at["left_foot"], 1] - k * (foot_low["left"] + foot_low["right"]) / 2 - J[at["hips"], 1] - cal["drop"]
    L = core.local(G)
    # feet at the places of the actor's feet
    X = core.fk(J, L, root)[1]
    for side in ("left", "right"):
        f = at[side + "_foot"]
        want = P[:, s[side + "_foot"]] * k
        want[:, 1] = J[f, 1] + (P[:, s[side + "_foot"], 1] - foot_low[side]) * k
        d = want - X[:, at[side + "_leg"]]
        i = f - 2
        pole = dot(G[:, i], unit([0, 0, 1.0]))
        from hm.motion import adapt

        l1, l2 = np.linalg.norm(J[i + 1] - J[i]), np.linalg.norm(J[f] - J[i + 1])
        adapt._limb(G, X, i, 0, X[:, i], want, l1, l2, pole)
    return dict(L=core.local(G), root=root, k=k)


def contacts(clip, fast=.32, high=.055, still=.10):
    """(T, 2): the foot carries weight: heel or ball near the floor and slow"""
    from hm.motion import adapt

    _, at, _ = core.bones()
    J, _ = core.template()
    G, X = core.fk(J, clip["L"], clip["root"])
    out = np.zeros((len(X), 2), bool)
    for k, side in enumerate(("left", "right")):
        f = at[side + "_foot"]
        H, B = adapt.sole(J, side)
        near = np.zeros(len(X), bool)
        for q in (H, B):
            p = X[:, f] + dot(G[:, f], q - J[f])
            v = np.linalg.norm(np.gradient(p, axis=0), axis=1) * core.FPS
            v = soft(v, 1.0)
            near |= ((v < fast) & (p[:, 1] < high)) | ((v < still) & (p[:, 1] < high * 1.8))
        out[:, k] = near
        for _ in range(2):  # no gaps or single frames
            n = out[:, k]
            out[1:-1, k] = np.where(n[:-2] == n[2:], n[:-2], n[1:-1])
    return out


def stride(clip):
    """Speed (metres a second, forward) at which the floor passes under the feet of a clip that walks on the spot"""
    from hm.motion import adapt

    _, at, _ = core.bones()
    J, _ = core.template()
    G, X = core.fk(J, clip["L"], clip["root"])
    v = []
    for side in ("left", "right"):
        f = at[side + "_foot"]
        for q in adapt.sole(J, side):
            p = X[:, f] + dot(G[:, f], q - J[f])
            d = np.gradient(p, axis=0) * core.FPS
            m = p[:, 1] < p[:, 1].min() + .02
            v += list(-d[m][:, 2])
    return float(np.median(v))
