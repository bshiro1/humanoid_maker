"""Independent checks: re-reads a written file from disk and looks for everything that goes wrong in game engines.

    check_glb(path)      -> {"ok", "problems", "summary"}       numpy only, about a second
    khronos(path)        -> the official glTF validator, when node and the package are available (HM_GLTF_VALIDATOR = its folder)
    roundtrip(path, ...) -> imports the file into Blender, moves the bones and compares every point with our own skinning
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess

import numpy as np

_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
BUDGET = {1: 900_000, 2: 175_000, 3: 52_000, 4: 18_500, 5: 4_000}  # whole character, everything on


class Glb:
    def __init__(self, path):
        raw = pathlib.Path(path).read_bytes()
        self.problems = []
        magic, version, total = struct.unpack_from("<4sII", raw)
        if magic != b"glTF" or version != 2:
            raise ValueError("not a glTF 2.0 binary file")
        if total != len(raw):
            self.problems.append(f"file length {len(raw)} differs from the header ({total})")
        n, kind = struct.unpack_from("<I4s", raw, 12)
        self.js = json.loads(raw[20:20 + n])
        self.bin = b""
        if 20 + n < len(raw):
            m, kind = struct.unpack_from("<I4s", raw, 20 + n)
            self.bin = raw[28 + n:28 + n + m]
        need = self.js.get("buffers", [{"byteLength": 0}])[0]["byteLength"]
        if len(self.bin) < need:
            self.problems.append("the binary part is too short")
        self.cache = {}

    def _raw(self, view, offset, dt, n, count):
        v = self.js["bufferViews"][view]
        size = np.dtype(dt).itemsize
        start, stride = v.get("byteOffset", 0) + offset, v.get("byteStride") or size * n
        if offset + stride * (count - 1) + size * n > v["byteLength"] or v.get("byteOffset", 0) + v["byteLength"] > len(self.bin):
            raise ValueError("an accessor reads past the end of its data")
        if start % size:
            self.problems.append("misaligned accessor")
        if stride == size * n:
            return np.frombuffer(self.bin, dt, count * n, start).reshape(count, n)
        a = np.frombuffer(self.bin, np.uint8, stride * (count - 1) + size * n, start)
        i = np.arange(count)[:, None] * stride + np.arange(size * n)[None]
        return a[i].copy().view(dt).reshape(count, n)

    def accessor(self, i, raw=False):
        if (i, raw) in self.cache:
            return self.cache[i, raw]
        a = self.js["accessors"][i]
        dt, n, c = _DT[a["componentType"]], _N[a["type"]], a["count"]
        x = np.zeros((c, n), dt) if "bufferView" not in a else self._raw(a["bufferView"], a.get("byteOffset", 0), dt, n, c)
        if "sparse" in a:
            s = a["sparse"]
            k = self._raw(s["indices"]["bufferView"], s["indices"].get("byteOffset", 0), _DT[s["indices"]["componentType"]], 1, s["count"])[:, 0].astype(np.int64)
            v = self._raw(s["values"]["bufferView"], s["values"].get("byteOffset", 0), dt, n, s["count"])
            if len(k) and (k.max() >= c or np.any(np.diff(k) <= 0)):
                self.problems.append("sparse indices are out of range or not ascending")
            x = x.copy()
            x[k] = v
        if "min" in a and dt == np.float32 and (np.abs(x.min(0) - a["min"]).max() > 1e-5 or np.abs(x.max(0) - a["max"]).max() > 1e-5):
            self.problems.append(f"accessor {i}: min/max are wrong")
        if dt == np.float32 and not np.isfinite(x).all():
            self.problems.append(f"accessor {i}: contains values that are not numbers")
        if a.get("normalized") and not raw:
            x = x.astype(np.float64) / np.iinfo(dt).max
        self.cache[i, raw] = x
        return x

    def nodes(self, turns=None):
        """World matrices. turns: {node index: extra local rotation (3x3)}"""
        N = self.js["nodes"]
        W = [None] * len(N)

        def local(i):
            n = N[i]
            M = np.eye(4)
            if "matrix" in n:
                return np.array(n["matrix"], float).reshape(4, 4).T
            x, y, z, w = n.get("rotation", (0, 0, 0, 1))
            M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            if turns and i in turns:
                M[:3, :3] = M[:3, :3] @ turns[i]
            M[:3, :3] *= np.array(n.get("scale", (1, 1, 1)), float)
            M[:3, 3] = n.get("translation", (0, 0, 0))
            return M

        stack = [(i, np.eye(4)) for i in self.js["scenes"][self.js.get("scene", 0)]["nodes"]]
        while stack:
            i, P = stack.pop()
            if W[i] is not None:
                self.problems.append("a node is used twice in the tree")
                continue
            W[i] = P @ local(i)
            stack += [(c, W[i]) for c in N[i].get("children", ())]
        return W

    def skinned(self, node, turns=None, weights=None):
        """[(points, triangles, primitive)] of a mesh node after skinning."""
        n = self.js["nodes"][node]
        W = self.nodes(turns)
        out = []
        for p in self.js["meshes"][n["mesh"]]["primitives"]:
            at = p["attributes"]
            V = self.accessor(at["POSITION"]).astype(np.float64)
            for w, t in zip(weights or (), p.get("targets", ())):
                if w and "POSITION" in t:
                    V = V + w * self.accessor(t["POSITION"])
            if "skin" in n:
                sk = self.js["skins"][n["skin"]]
                ibm = self.accessor(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
                D = np.stack([W[j] for j in sk["joints"]]) @ ibm
                A = np.zeros((len(V), 4, 4))
                for s in range(4):
                    if f"JOINTS_{s}" in at:
                        J, w = self.accessor(at[f"JOINTS_{s}"], True).astype(np.int64), self.accessor(at[f"WEIGHTS_{s}"])
                        for c in range(4):
                            A += w[:, c, None, None] * D[J[:, c]]
                V = np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3]
            elif W[node] is not None:
                V = V @ W[node][:3, :3].T + W[node][:3, 3]
            out.append((V, self.accessor(p["indices"])[:, 0].astype(np.int64).reshape(-1, 3), p))
        return out


def check_glb(path, budgets=None, human=True, scale=1.0):
    """budgets: tier numbers, in the order of the levels in the file. scale: units per metre in the file.
    `problems` are mistakes in the file, `notes` only things worth knowing."""
    from PIL import Image

    g = Glb(path)
    P, js, notes = g.problems, g.js, []
    say = lambda x: x in P or P.append(x)
    tris, verts, names_seen, mats = 0, 0, set(), set()
    levels = {}
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    joints = js["skins"][0]["joints"] if js.get("skins") else []
    if joints:  # rest pose times inverse bind must do nothing
        W = g.nodes()
        ibm = g.accessor(js["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        e = (np.abs(np.stack([W[j] for j in joints]) @ ibm - np.eye(4)) / [1, 1, 1, scale]).max()
        if e > 1e-4:
            say(f"the bind pose is off by {e:.4f}")
        s = [np.linalg.norm(W[j][:3, :3], axis=0) for j in joints]
        if np.abs(np.array(s) - 1).max() > 1e-3:
            say("bones are scaled")
        if len({js["nodes"][j]["name"] for j in joints}) != len(joints):
            say("two bones have the same name")
    rng = np.random.default_rng(1)
    turns, swing = {}, {}
    for j in joints:  # a stress pose: every joint turned by up to 25 degrees
        a = rng.uniform(-.44, .44, 3)
        t = np.linalg.norm(a)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]) / t
        turns[j] = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
        m = re.search(r"_\d+_(\d+)$", js["nodes"][j]["name"])  # joints of hair and tails: neighbours swing the same way, never each for itself
        turns[j] = swing.setdefault(m[1], turns[j]) if m else turns[j]
    for ni, nd in enumerate(js["nodes"]):
        if "mesh" not in nd:
            continue
        me = js["meshes"][nd["mesh"]]
        lv = int(nd["name"].rsplit("_LOD", 1)[1]) if "_LOD" in nd["name"] else 0
        tn = me.get("extras", {}).get("targetNames", [])
        names_seen |= set(tn)
        rest, bent = g.skinned(ni), g.skinned(ni, turns)
        for (V, T, p), (V2, _, _) in zip(rest, bent):
            at = p["attributes"]
            X = g.accessor(at["POSITION"]).astype(np.float64)
            n = len(X)
            counts = {js["accessors"][a]["count"] for a in at.values()}
            if counts != {n}:
                say(f"{nd['name']}: attributes have different lengths")
            if T.max(initial=0) >= n:
                say(f"{nd['name']}: triangle points at a missing vertex")
                continue
            V, V2, X = V / scale, V2 / scale, X / scale
            if "skin" in nd and np.abs(V - X).max() > 2e-4:
                say(f"{nd['name']}: skinned rest pose differs from the stored points by {1000 * np.abs(V - X).max():.1f} mm")
            N = g.accessor(at["NORMAL"])
            if np.abs(np.linalg.norm(N, axis=1) - 1).max() > 5e-3:
                say(f"{nd['name']}: normals are not unit length")
            if "TANGENT" in at:
                t = g.accessor(at["TANGENT"])
                if np.abs(np.linalg.norm(t[:, :3], axis=1) - 1).max() > (.01 if g.js["accessors"][at["TANGENT"]]["componentType"] == 5120 else 5e-3) or not np.isin(t[:, 3], (-1, 1)).all():
                    say(f"{nd['name']}: bad tangents")
            for s in range(4):
                if f"JOINTS_{s}" in at:
                    J, w = g.accessor(at[f"JOINTS_{s}"], True), g.accessor(at[f"WEIGHTS_{s}"], True).astype(np.int64)
                    if J.max() >= len(joints):
                        say(f"{nd['name']}: weight on a missing bone")
                    total = w.sum(1) if s == 0 else total + w.sum(1)
            if "JOINTS_0" in at and (total != 65535).any():
                say(f"{nd['name']}: weights do not add up to 1")
            if len(tn) != len(p.get("targets", ())):
                say(f"{nd['name']}: {len(tn)} blend shape names for {len(p.get('targets', ()))} shapes")
            for k, tg in zip(tn, p.get("targets", ())):
                D = np.abs(g.accessor(tg["POSITION"])) / scale
                d, top = D.max(), .11 if nd["name"].startswith("lowpoly") else .08  # the eyes of a chibi are 8 cm tall
                if d > top and k.startswith(("jaw", "mouth")):  # the jaw of a wolf is long, its tip goes further: up to half of the depth of what moves
                    top = max(top, .5 * np.ptp(X[(D > .002).any(1), 2]))
                if d > top:
                    say(f"{nd['name']}: blend shape {k} moves points by {100 * d:.0f} cm")
            e = lambda Q: np.linalg.norm(Q[T] - Q[T[:, [1, 2, 0]]], axis=2)
            a, b = e(V), e(V2)
            if a.max() > (.8 if budgets and lv < len(budgets) and budgets[lv] >= 4 else .6) and human:  # the cape of level 4 has few and long triangles
                say(f"{nd['name']}: an edge is {a.max():.2f} m long")
            if human and np.percentile(b - a, 99.9) > .16:
                say(f"{nd['name']}: comes apart when the bones move ({np.percentile(b - a, 99.9) * 100:.0f} cm)")
            area = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
            flat = (area < 1e-14).mean()
            if flat > .02:
                say(f"{nd['name']}: {100 * flat:.0f}% of the triangles have no area")
            tris += len(T)
            verts += n
            levels[lv] = levels.get(lv, 0) + len(T)
            if js["materials"][p["material"]].get("extras", {}).get("kind") != "none":
                lo, hi = np.minimum(lo, V.min(0)), np.maximum(hi, V.max(0))
            mats.add(p["material"])
            if p["material"] >= len(js["materials"]):
                say("a mesh uses a missing material")
    sizes = []
    for im in js.get("images", ()):
        v = js["bufferViews"][im["bufferView"]]
        data = g.bin[v["byteOffset"]:v["byteOffset"] + v["byteLength"]]
        with Image.open(io.BytesIO(data)) as I:
            w, h = I.size
            I.draft("RGB", (64, 64))
            I.load()
        sizes.append((w, h))
        if w & (w - 1) or h & (h - 1):
            say(f"texture {im.get('name')} is {w}x{h}, not a power of two")
    if human and tris:
        H = hi[1] - min(lo[1], 0)
        if not (.75 if budgets and min(budgets) == 5 else 1.2) < H < 2.75:  # low-poly figures may be as small as toys
            say(f"the character is {H:.2f} m tall, is the scale right?")
        if abs(lo[1]) > .03:
            say(f"the feet are {100 * lo[1]:.1f} cm from the floor")
        if abs(lo[0] + hi[0]) > .25:
            say("the character is not centred")
    for (lv, t), tier in zip(sorted(levels.items()), budgets or ()):
        if t > BUDGET.get(tier, 1e9):
            notes.append(f"tier {tier} has {t} triangles, the budget is {BUDGET[tier]}")
    from .info import face_map

    missing = [n for n in face_map()["arkit"] if n not in names_seen] if names_seen else []
    return dict(ok=not P, problems=P, notes=notes, summary=dict(ok=not P, triangles=[levels[k] for k in sorted(levels)], vertices=verts, height_m=round(float(hi[1]), 3), joints=len(joints), blend_shapes=len(names_seen), arkit_missing=missing, materials=len(mats), textures=[f"{w}x{h}" for w, h in sizes]))


def khronos(path, package=None):
    """Runs the official validator. Returns None when node or the package is missing, else {errors, warnings, infos, messages}."""
    node, pkg = shutil.which("node"), package or os.environ.get("HM_GLTF_VALIDATOR")
    if not node or not pkg or not pathlib.Path(pkg).exists():
        return None
    js = "const v=require(process.argv[1]),f=require('fs');v.validateBytes(new Uint8Array(f.readFileSync(process.argv[2])),{maxIssues:200}).then(r=>console.log(JSON.stringify({i:r.issues,n:r.info})))"
    r = subprocess.run([node, "-e", js, str(pathlib.Path(pkg).resolve()), str(path)], capture_output=True, text=True, timeout=180)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    i = json.loads(r.stdout)["i"]
    by = {}
    for m in i["messages"]:
        by.setdefault((m["severity"], m["code"]), []).append(m["pointer"] + ": " + m["message"])
    return dict(errors=i["numErrors"], warnings=i["numWarnings"], infos=i["numInfos"], messages={f"{'EWIH'[s]} {c} x{len(v)}": v[0] for (s, c), v in by.items()})


def roundtrip(path, turns, world, weights=None, play=None):
    """Imports a .glb or .fbx into an empty Blender, turns joints and reads the points back.
    turns: {joint name: 3x3 rotation in the joint's own axes}, world: {joint name: 4x4 rest matrix, metres, Y up}, weights: {expression: value}.
    play: (clip, frame) uses an animation inside the file instead.
    Returns {mesh name: points (n, 3), Y up} and what else was found."""
    import tempfile

    from ..render import worker

    with tempfile.TemporaryDirectory(prefix="hm_check_") as d:
        r = worker().call({"op": "script", "file": str(pathlib.Path(__file__).resolve().parents[1] / "blender" / "export_check.py"),
                           "args": {"file": str(pathlib.Path(path).resolve()), "turns": {k: np.asarray(v).tolist() for k, v in turns.items()}, "world": {k: np.asarray(v).tolist() for k, v in world.items()}, "weights": weights or {}, "out": d, "play": play}})
        out = {k: np.load(pathlib.Path(d) / f) for k, f in r.pop("meshes").items()}
    return out, r


def compare_glb(path, turns, weights=None):
    """Largest distance in millimetres between Blender's and our own posed points, per mesh."""
    g = Glb(path)
    ids = {n["name"]: i for i, n in enumerate(g.js["nodes"])}
    W = g.nodes()
    pts, info = roundtrip(path, turns, {k: W[ids[k]] for k in turns}, weights)
    t = {ids[k]: np.asarray(v) for k, v in turns.items()}
    out = {}
    for i, n in enumerate(g.js["nodes"]):
        if "mesh" in n and n["name"] in pts:
            me = g.js["meshes"][n["mesh"]]
            w = [(weights or {}).get(k, 0) for k in me.get("extras", {}).get("targetNames", ())]
            P = np.concatenate([v for v, _, _ in g.skinned(i, t, w)])
            Q = pts[n["name"]]
            out[n["name"]] = float(np.linalg.norm(P - Q, axis=1).max() * 1000) if len(P) == len(Q) else f"{len(Q)} points instead of {len(P)}"
    return out, info


def pose_turns(names):
    """A pose that uses every main joint a little and the big ones a lot. names: {our joint: name in the file}."""
    from ..model import axis_angle

    rng = np.random.default_rng(4)
    big = {"left_arm": (.2, .4, .5), "right_elbow": (1.1, 0, .2), "left_knee": (1.2, 0, 0), "right_leg": (-.9, .2, 0), "neck": (.2, .4, 0), "left_hand_index_2": (.9, 0, 0), "spine_2": (.2, .2, .1)}
    return {n: axis_angle(np.array(big.get(k, rng.uniform(-.12, .12, 3)))) for k, n in names.items() if k != "root"}
