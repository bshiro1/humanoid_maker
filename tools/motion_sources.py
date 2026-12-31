"""Reads motion files (glTF binary and BVH) into world rotations and places of our own joints. Only used by tools/build_motion.py.

A take: dict(R (T, J, 3, 3) world rotations, P (T, J, 3) metres, names: our joint names, fps). Y up; the caller turns the person to +Z.
"""
from __future__ import annotations

import json
import re
import struct

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FPS = 30
_SIDE = {"left": "l", "right": "r"}
UAL = {"hips": "pelvis", "spine_1": "spine_01", "spine_2": "spine_02", "spine_3": "spine_03", "neck": "neck_01", "head": "Head"}
ACCAD = {"hips": "Hips", "spine_1": "ToSpine", "spine_2": "Spine", "spine_3": "Spine1", "neck": "Neck", "head": "Head"}
for _s, _k in _SIDE.items():
    for _a, _b in (("shoulder", "clavicle"), ("arm", "upperarm"), ("elbow", "lowerarm"), ("hand", "hand"), ("leg", "thigh"), ("knee", "calf"), ("foot", "foot"), ("toe_base", "ball")):
        UAL[f"{_s}_{_a}"] = f"{_b}_{_k}"
    for _f in ("thumb", "index", "middle", "ring", "pinky"):
        for _i in (1, 2, 3):
            UAL[f"{_s}_hand_{_f}_{_i}"] = f"{_f}_0{_i}_{_k}"
        UAL[f"{_s}_hand_{_f}_4"] = f"{_f}_04_leaf_{_k}"
    for _a, _b in (("shoulder", "Shoulder"), ("arm", "Arm"), ("elbow", "ForeArm"), ("hand", "Hand"), ("leg", "UpLeg"), ("knee", "Leg"), ("foot", "Foot"), ("toe_base", "ToeBase")):
        ACCAD[f"{_s}_{_a}"] = _s.capitalize() + _b


AMC = {"hips": "root", "spine_1": "lowerback", "spine_2": "upperback", "spine_3": "thorax", "neck": "neck", "head": "head"}
for _s, _k in _SIDE.items():
    for _a, _b in (("shoulder", "shoulderjoint"), ("arm", "humerus"), ("elbow", "radius"), ("hand", "hand"), ("leg", "femur"), ("knee", "tibia"), ("foot", "foot"), ("toe_base", "toes")):
        AMC[f"{_s}_{_a}"] = _k + _b


def _world(parents, L, X):
    """Local rotations (T, N, 3, 3) and offsets (T, N, 3) -> world, parents before children in `order`."""
    R, P = np.empty_like(L), np.empty_like(X)
    done = set()
    while len(done) < len(parents):
        for i, p in enumerate(parents):
            if i in done or (p >= 0 and p not in done):
                continue
            if p < 0:
                R[:, i], P[:, i] = L[:, i], X[:, i]
            else:
                R[:, i] = R[:, p] @ L[:, i]
                P[:, i] = P[:, p] + np.einsum("tij,tj->ti", R[:, p], X[:, i])
            done.add(i)
    return R, P


def glb(path):
    """{name: take} of every animation in a .glb file, sampled at 30 frames a second"""
    raw = open(path, "rb").read()
    n = struct.unpack("<I", raw[12:16])[0]
    G, blob = json.loads(raw[20:20 + n]), raw[28 + n:]
    N = G["nodes"]
    parents = [-1] * len(N)
    for i, x in enumerate(N):
        for c in x.get("children", ()):
            parents[c] = i

    def read(a):
        a = G["accessors"][a]
        v = G["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        assert a["componentType"] == 5126 and v.get("byteStride", 4 * k) == 4 * k
        return np.frombuffer(blob, "<f4", a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k).astype(float)

    want = {v: k for k, v in UAL.items()}
    at = [i for i, x in enumerate(N) if x.get("name") in want]
    root = next(i for i, x in enumerate(N) if x.get("name") == "root")
    out = {}
    for an in G["animations"]:
        end = max(G["accessors"][s["input"]]["max"][0] for s in an["samplers"])
        T = max(int(round(end * FPS)), 1) + 1
        t = np.linspace(0, end, T)
        L = np.stack([np.tile(Rotation.from_quat(x.get("rotation", [0, 0, 0, 1])).as_matrix(), (T, 1, 1)) for x in N], 1)
        X = np.stack([np.tile(np.array(x.get("translation", [0, 0, 0]), float), (T, 1)) for x in N], 1)
        for c in an["channels"]:
            s, node = an["samplers"][c["sampler"]], c["target"]["node"]
            k, v = read(s["input"])[:, 0], read(s["output"])
            if s.get("interpolation") == "CUBICSPLINE":
                v = v[1::3]
            if c["target"]["path"] == "rotation":
                L[:, node] = (Slerp(k, Rotation.from_quat(v))(np.clip(t, k[0], k[-1])) if len(k) > 1 else Rotation.from_quat(np.repeat(v, T, 0))).as_matrix()
            elif c["target"]["path"] == "translation":
                X[:, node] = np.stack([np.interp(t, k, v[:, a]) for a in range(3)], 1)
        R, P = _world(parents, L, X)
        out[an["name"]] = dict(R=R[:, at], P=P[:, at], names=[want[N[i]["name"]] for i in at], fps=FPS, root=P[:, root] * [1, 0, 1])
    return out


def bvh(path):
    """The take of a .bvh file at 30 frames a second"""
    text = open(path, encoding="latin-1").read()
    head, data = text.split("MOTION", 1)
    names, parents, off, ch, stack, cur, ends = [], [], [], [], [], -1, {}
    for w in re.findall(r"(ROOT|JOINT|End Site|OFFSET|CHANNELS|\{|\})([^\n{}]*)", head):
        k, a = w[0], w[1].split()
        if k in ("ROOT", "JOINT"):
            names.append(a[0].split(":")[-1]), parents.append(cur), off.append(None), ch.append([])
            new = len(names) - 1
        elif k == "End Site":
            new = -2
        elif k == "{":
            stack.append(cur)
            cur = new
        elif k == "}":
            cur = stack.pop()
        elif k == "OFFSET":
            v = [float(x) for x in a]
            if cur == -2:
                ends[stack[-1]] = v
            else:
                off[cur] = v
        elif k == "CHANNELS":
            ch[cur] = a[1:]
    lines = data.strip().splitlines()
    dt = float(lines[1].split()[-1])
    M = np.array([[float(x) for x in l.split()] for l in lines[2:] if l.strip()])
    step = max(int(round(1 / (FPS * dt))), 1)
    M = M[::step]
    T = len(M)
    L, X, c = np.empty((T, len(names), 3, 3)), np.empty((T, len(names), 3)), 0
    for i in range(len(names)):
        X[:, i] = off[i]
        order, ang = "", []
        for name in ch[i]:
            if name.endswith("position"):
                X[:, i, "XYZ".index(name[0])] = M[:, c]
            else:
                order += name[0]
                ang.append(M[:, c])
            c += 1
        L[:, i] = Rotation.from_euler(order, np.stack(ang, 1), degrees=True).as_matrix()
    R, P = _world(parents, L, X)
    P /= 100
    at = {n: i for i, n in enumerate(names)}
    use = [(k, at[v]) for k, v in (ACCAD if "Hips" in at else AMC).items()]
    tip = {k: P[:, i] + R[:, i] @ np.array(ends[i]) / 100 for k, i in use if i in ends}
    return dict(R=R[:, [i for _, i in use]], P=P[:, [i for _, i in use]], names=[k for k, _ in use], fps=FPS, tip=tip, rest=_rest(off, parents, use, ends))


def _rest(off, parents, use, ends):
    """Places of the joints when nothing is turned"""
    X = np.zeros((len(off), 3))
    for i, p in enumerate(parents):
        X[i] = np.array(off[i]) + (X[p] if p >= 0 else 0)
    X /= 100
    return X[[i for _, i in use]], {k: X[i] + np.array(ends[i]) / 100 for k, i in use if i in ends}
