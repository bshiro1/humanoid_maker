"""Motion clips for game files. `hm.motion.sample(ch, names)` gives clips as turns of our own joints in world axes, relative to the A rest pose and to the
parent (the convention of hm.poses); here they become local turns of the exported joints, whatever their names, directions and rest pose.

A clip: dict(name, fps, loop, joints (T, 64, 4) quaternions x y z w in the order of model.base().joint_names, root (T, 3) metres or None, morphs {shape: (T,)} or None).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .. import model
from . import bones


def sample(ch, names, warn):
    try:
        from .. import motion
    except ImportError:
        warn.append("animations: hm.motion does not exist in this version, the file has no clips")
        return []
    return motion.sample(ch, names if names != "all" else None)


def spoken(ch, lines):
    """Clips say_1, say_2 ...: these words with lips, eyes, head and hands, for engines that cannot read words themselves. lines: a list, or one text with | between the clips."""
    from ..motion import core, speak
    from ..motion import sample as clips

    lines = [x.strip() for x in (lines.split("|") if isinstance(lines, str) else map(str, lines)) if x.strip()]
    if not lines:
        return []
    c = clips(ch, ["talk_1"], face=False)[0]
    body, (_, at, _), out = core.mat(c["joints"].astype(float)), core.bones(), []
    for k, words in enumerate(lines):
        s = speak(words, seed=int(getattr(ch, "seed", 0) or 0) + k)
        i = np.arange(len(s["head"])) % (len(body) - 1)
        L, e = body[i].copy(), s["eyes"]
        for j, w in (("head", .6), ("neck", .4)):
            L[:, at[j]] = L[:, at[j]] @ core.rot(np.radians(s["head"]) * w)
        L[:, at["left_eye"]] = L[:, at["right_eye"]] = core.rot(np.stack([-e[:, 1], e[:, 0], 0 * e[:, 0]], 1))
        out.append({"name": f"say_{k + 1}", "label": words, "fps": c["fps"], "loop": False, "joints": core.quat(L).astype(np.float32), "root": c["root"][i], "morphs": {n: np.asarray(v, np.float32) for n, v in s["morphs"].items()},
                    "events": [], "speed": 0.0, "travel": [0.0, 0.0, 0.0]})
    return out


def local(J, rig, o, clip):
    """(turns (T, n, 4) x y z w, places of the hips (T, 3)) of the exported joints."""
    b = model.base()
    A = bones.build(J, o["naming"], "a", bool(rig.twist), o["fingertips"], o["root_bone"], o["scale"]).world  # the same joints in the pose that clips count from
    n, base = len(rig.names), len(A)
    q, root = np.asarray(clip["joints"], float), clip.get("root")
    R = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:2], 3, 3)
    rest = rig.local()
    hips, at = rig.index("hips"), {s: b.joint_names.index(s) for s in rig.source if s in b.joint_names}
    out, place = np.zeros((len(q), n, 4)), np.zeros((len(q), 3))
    twist = {rig.index(t["bone"]): (rig.index(t["source"]), t["share"], t["about"] == "own") for t in rig.twist}
    for t in range(len(q)):
        G = model.pose_transforms(J, {s: R[t, j] for s, j in at.items()}, root=(0, 0, 0) if root is None else root[t])[0]
        W = np.array(rig.world)
        L = np.array(rest)
        for i, (s, p) in enumerate(zip(rig.source, rig.parents)):
            if s in at and rig.kind[i] == "main" and i < base:
                W[i, :3, :3] = G[at[s], :3, :3] @ A[i, :3, :3]
                L[i, :3, :3] = (W[p, :3, :3].T if p >= 0 else np.eye(3)) @ W[i, :3, :3]
            elif p >= 0:
                W[i, :3, :3] = W[p, :3, :3] @ L[i, :3, :3]
        for i, (s, share, own) in twist.items():
            d = Rotation.from_matrix(rest[s, :3, :3].T @ L[s, :3, :3] if own else L[s, :3, :3] @ rest[s, :3, :3].T).as_quat()
            roll = 2 * np.arctan2(d[1] * (1 if d[3] >= 0 else -1), abs(d[3]))
            L[i, :3, :3] = rest[i, :3, :3] @ Rotation.from_rotvec([0, share * roll, 0]).as_matrix()
        out[t] = Rotation.from_matrix(L[:, :3, :3]).as_quat()
        h = (G[at["hips"], :3, 3] - J[b.joint_names.index("hips")]) * o["scale"] + rig.world[hips, :3, 3]
        p = rig.parents[hips]
        place[t] = h if p < 0 else rig.world[p, :3, :3].T @ (h - rig.world[p, :3, 3])
    flip = np.cumprod(np.where((out[1:] * out[:-1]).sum(-1) < 0, -1, 1), 0)  # neighbours on the same half of the sphere, or engines turn the long way
    out[1:] *= flip[..., None]
    return out, place


def lent(clips):
    """The clips of the library that these need, for the credits: somebody who says words moves the hands of talk_1."""
    return ["talk_1" if c["name"].startswith("say_") else c["name"] for c, *_ in clips]


def moved(rig, turns, place):
    """(T, n, 4, 4): matrices that move the skin of the rest pose, from the turns and places of local()."""
    T, n = turns.shape[:2]
    L = np.tile(np.asarray(rig.local(), float), (T, 1, 1, 1))
    L[:, :, :3, :3] = Rotation.from_quat(turns.reshape(-1, 4)).as_matrix().reshape(T, n, 3, 3)
    L[:, rig.index("hips"), :3, 3] = place
    W = L.copy()
    for i, p in enumerate(rig.parents):
        if p >= 0:
            W[:, i] = W[:, p] @ L[:, i]
    return W @ np.linalg.inv(np.asarray(rig.world, float))


def raised(clip, rig):
    """The clip with a seat that counts from the ground: whoever sits on it wears shoes."""
    s = clip.get("seat")
    return clip | {"seat": s | {"top": s["top"] + rig.lift}} if s and rig.lift else clip


def facts(clip):
    """What a game wants to know about a clip besides its curves: seconds of steps and hits, metres a second of a loop, metres travelled."""
    out = {"loop": bool(clip.get("loop", True))}
    for k in ("label", "events", "speed", "travel", "moves", "seat"):
        x = clip.get(k)
        if x is not None and np.size(x):
            out[k] = x.tolist() if isinstance(x, np.ndarray) else x
    return out


def table(clips):
    """The same for the information file."""
    return [{"name": c["name"], "seconds": round((len(q) - 1) / c["fps"], 3), "fps": c["fps"]} | facts(c) for c, q, _ in clips]


def add(G, B, rig, clips, meshes, compact=False):
    """Writes [(clip, turns, places)] as glTF animations. meshes: {node index: names of its blend shapes}. compact: turns in 8 bytes instead of 16, weights in 1 instead of 4 (plain glTF, no extension)."""
    from .glb import packed

    for clip, turns, place in clips:
        t = B.accessor((np.arange(len(turns)) / clip["fps"]).astype(np.float32)[:, None], None, True)
        an = {"name": clip["name"], "samplers": [], "channels": [], "extras": facts(clip)}

        def put(node, path, data):
            an["samplers"].append({"input": t, "output": data, "interpolation": "LINEAR"})
            an["channels"].append({"sampler": len(an["samplers"]) - 1, "target": {"node": int(node), "path": path}})

        for i in range(turns.shape[1]):
            if rig.kind[i] != "chain" and np.abs(turns[:, i] - turns[0, i]).max() > 1e-5 or rig.kind[i] in ("main", "twist"):
                put(i, "rotation", B.accessor(packed(turns[:, i]), normalized=True) if compact else B.accessor(turns[:, i].astype(np.float32)))
        put(rig.index("hips"), "translation", B.accessor(place.astype(np.float32)))
        m = clip.get("morphs") or {}
        for node, names in meshes.items():
            if m and any(k in m for k in names):
                w = np.stack([np.asarray(m.get(k, np.zeros(len(turns))), np.float32) for k in names], 1)
                put(node, "weights", B.accessor(packed(w.reshape(-1, 1), np.uint8), normalized=True) if compact else B.accessor(w.reshape(-1, 1)))
        G.setdefault("animations", []).append(an)
