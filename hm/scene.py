"""The neutral container every module fills and every renderer/exporter reads.

A Scene is one character at one quality tier: meshes, hair strands, materials, textures and a skeleton, all in the rest
(A) pose. Units are metres, Y up, facing +Z, the character's left is +X (same as glTF). Nothing here depends on Blender.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
import scipy.sparse as sp

ROLES = ("body", "eye_l", "eye_r", "cornea_l", "cornea_r", "tear_l", "tear_r", "teeth", "gums", "tongue", "garment", "accessory", "hair_cards", "lashes", "cap")


@dataclasses.dataclass
class Texture:
    """data is (H, W, C) with row 0 at the TOP of the image; uv (0, 0) is the bottom-left corner."""

    name: str
    data: np.ndarray  # uint8, uint16 or float32
    space: str = "srgb"  # srgb (colour) | data (anything that is not a colour)


@dataclasses.dataclass
class Material:
    """kind picks the shader: skin eye cornea tear teeth gums tongue hair hair_cards cloth leather metal plastic glass plain

    Numbers are used where there is no map. `maps` goes from slot to texture name. Slots: base_color, normal (tangent space,
    OpenGL +Y), displacement (float metres, or uint16 with params["displacement_scale"] = metres for full range, midpoint 0.5),
    roughness, metallic, specular, alpha, orm (occlusion, roughness, metallic packed), subsurface, emission, coat.
    """

    name: str
    kind: str = "plain"
    base_color: tuple = (0.8, 0.8, 0.8)  # linear
    roughness: float = 0.5
    metallic: float = 0.0
    alpha: float = 1.0
    maps: dict = dataclasses.field(default_factory=dict)
    params: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Mesh:
    name: str
    role: str
    V: np.ndarray  # (n, 3) rest pose
    F: np.ndarray  # (m, 4) int, triangles repeat the last index
    uv: np.ndarray  # (k, 2)
    uvF: np.ndarray  # (m, 4) int
    material: str | list  # one name, or a list indexed by `fmat`
    W: sp.csr_matrix | None = None  # (n, bones) skin weights, rows sum to 1
    morphs: dict = dataclasses.field(default_factory=dict)  # name -> (index int32 (k,), delta float32 (k, 3))
    N: np.ndarray | None = None  # (n, 3) optional normals
    fmat: np.ndarray | None = None  # (m,) index into `material` when that is a list
    meta: dict = dataclasses.field(default_factory=dict)  # two_sided, layer, lod, flat (bool), item id ...
    bind: sp.csr_matrix | None = None  # (n, base model vertices): how the mesh follows the skin; gives it every expression. Not saved
    shift: np.ndarray | None = None  # (n, 3) metres added after the bones: how loose cloth falls in the pose meta["shift_of"] (hm/drape.py)

    @property
    def materials(self):
        return [self.material] if isinstance(self.material, str) else list(self.material)


@dataclasses.dataclass
class Strands:
    """Hair as polylines: S strands with K points each."""

    name: str
    role: str  # scalp brow lash beard vellus body
    P: np.ndarray  # (S, K, 3) float32 rest pose
    radius: np.ndarray  # (S, K) metres
    material: str
    tint: np.ndarray | None = None  # (S,) 0..1 random per strand, used for colour variation
    W: sp.csr_matrix | None = None  # (S, bones): each strand follows its root, or (S * K, bones): every point has its own weights
    surface: tuple | None = None  # (tri (S, 3) base-model vertex ids, bary (S, 3)): where each root sits on the skin
    xform: np.ndarray | None = None  # (S, 3, 4) how the current expression moves and turns each root (filled in by Character.scene)
    meta: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Skeleton:
    names: list
    parents: np.ndarray
    rest: np.ndarray  # (B, 4, 4) world matrices in the rest pose


@dataclasses.dataclass
class Scene:
    name: str
    tier: int
    skeleton: Skeleton
    meshes: list = dataclasses.field(default_factory=list)
    strands: list = dataclasses.field(default_factory=list)
    materials: dict = dataclasses.field(default_factory=dict)
    textures: dict = dataclasses.field(default_factory=dict)
    pose: np.ndarray | None = None  # (B, 4, 4) skinning matrices (world * inverse rest); None = rest pose
    expression: dict = dataclasses.field(default_factory=dict)  # morph name -> weight
    anchors: dict = dataclasses.field(default_factory=dict)  # named points for cameras: eyes, mouth, head, hips ... (posed)
    meta: dict = dataclasses.field(default_factory=dict)
    hidden: np.ndarray | None = None  # bool per base-model vertex: skin that clothes cover completely. Body faces there are removed. Not saved
    thick: np.ndarray | None = None  # (nv,) metres of cloth on top of the skin, for poses that touch it. Not saved
    sink: np.ndarray | None = None  # (nv, 3) metres: covered skin gives way inwards, so that it does not cut through the cloth. Not saved

    # ---- building
    def add_mesh(self, m: Mesh):
        self.meshes.append(m)
        return m

    def add_material(self, m: Material):
        self.materials[m.name] = m
        return m.name

    def add_texture(self, name, data, space="srgb"):
        self.textures[name] = Texture(name, data, space)
        return name

    def add_strands(self, s: Strands):
        self.strands.append(s)
        return s

    def mesh(self, name):
        return next(m for m in self.meshes if m.name == name)

    # ---- numbers
    def triangles(self):
        return int(sum((1 + (m.F[:, 2] != m.F[:, 3])).sum() for m in self.meshes))

    # ---- posing
    def posed(self) -> "Scene":
        """A copy with expression and pose baked into the points."""
        from . import flesh, geom

        out = dataclasses.replace(self, meshes=[], strands=[], pose=None, expression={})
        bend = None if self.pose is None else flesh.Bend(self.pose, self.skeleton)
        now = None
        if bend is not None and any(m.shift is not None for m in self.meshes):
            from . import drape

            now = drape.key(self.pose)
        for m in self.meshes:
            V = np.array(m.V, dtype=np.float64)
            for k, w in self.expression.items():
                if w and k in m.morphs:
                    i, d = m.morphs[k]
                    V[i] += w * d
            if self.pose is not None and m.W is not None:
                V = flesh.place(V, m.W, bend, None)
                fall = m.shift if m.shift is not None and m.meta.get("shift_of") == now and len(m.shift) == len(V) else None
                if m.meta.get("wide_sleeves"):
                    from .outfit import sleeves

                    H = sleeves.hang(m, V, self.pose, self.skeleton)
                    if fall is not None:
                        fall = fall * (1 - np.clip(np.linalg.norm(H - V, axis=1, keepdims=True) / .02, 0, 1))
                    V = H
                if fall is not None:
                    V += fall
            N = None
            if m.N is not None and m.meta.get("part") == "machine":  # plates keep the flat faces and round rims they were built with
                N = np.asarray(m.N, np.float64)
                if self.pose is not None and m.W is not None:
                    N = geom.normalize(np.einsum("nij,nj->ni", bend.turns(m.W)[0], N))
                N = N.astype(np.float32)
            out.meshes.append(dataclasses.replace(m, V=V.astype(np.float32), N=N, morphs={}, shift=None))
        for s in self.strands:
            P = np.array(s.P, dtype=np.float64)
            if s.xform is not None and self.expression:
                P = np.einsum("nij,nkj->nki", s.xform[:, :, :3], P) + s.xform[:, None, :, 3]
            if self.pose is not None and s.W is not None:
                if s.W.shape[0] == len(P):
                    R, t = bend.turns(s.W)
                    P = np.einsum("nij,nkj->nki", R, P) + t[:, None]
                    P += (bend.press(P[:, 0].copy(), s.W) - P[:, 0])[:, None]
                else:
                    P = flesh.place(P.reshape(-1, 3), s.W, bend, None).reshape(P.shape)
            out.strands.append(dataclasses.replace(s, P=P.astype(np.float32), xform=None))
        return out

    # ---- disk
    def save(self, folder):
        """Write scene.json + one .npy per array. Fast to write, memory-mapped when read, no compression."""
        d = pathlib.Path(folder)
        d.mkdir(parents=True, exist_ok=True)
        n = [0]

        def put(a):
            if a is None:
                return None
            f = f"a{n[0]:04d}.npy"
            n[0] += 1
            np.save(d / f, np.ascontiguousarray(a))
            return f

        def putW(W):
            if W is None:
                return None
            W = W.tocsr()
            return {"data": put(W.data.astype(np.float32)), "indices": put(W.indices.astype(np.int32)), "indptr": put(W.indptr.astype(np.int32)), "shape": list(W.shape)}

        js = {
            "name": self.name, "tier": self.tier, "meta": self.meta, "expression": self.expression, "anchors": {k: [float(x) for x in v] for k, v in self.anchors.items()},
            "pose": put(self.pose), "skeleton": {"names": list(self.skeleton.names), "parents": [int(p) for p in self.skeleton.parents], "rest": put(self.skeleton.rest)},
            "materials": {k: dataclasses.asdict(m) for k, m in self.materials.items()},
            "textures": {k: {"space": t.space, "data": put(t.data)} for k, t in self.textures.items()},
            "meshes": [{"name": m.name, "role": m.role, "material": m.material, "meta": m.meta, "V": put(m.V.astype(np.float32)), "F": put(m.F.astype(np.int32)), "uv": put(m.uv.astype(np.float32)),
                        "uvF": put(m.uvF.astype(np.int32)), "N": put(m.N), "fmat": put(m.fmat), "shift": put(m.shift), "W": putW(m.W), "morphs": {k: [put(i.astype(np.int32)), put(np.asarray(v, np.float32))] for k, (i, v) in m.morphs.items()}} for m in self.meshes],
            "strands": [{"name": s.name, "role": s.role, "material": s.material, "meta": s.meta, "P": put(s.P.astype(np.float32)), "radius": put(np.asarray(s.radius, np.float32)), "tint": put(s.tint),
                         "W": putW(s.W), "surface": None if s.surface is None else [put(s.surface[0]), put(s.surface[1])], "xform": put(s.xform)} for s in self.strands],
        }
        (d / "scene.json").write_text(json.dumps(js, default=_plain), encoding="utf8")
        return d

    @staticmethod
    def load(folder, mapped=True) -> "Scene":
        """mapped: arrays stay on disk and are read when needed (the files are then locked on Windows)."""
        d = pathlib.Path(folder)
        js = json.loads((d / "scene.json").read_text(encoding="utf8"))
        get = lambda f: None if f is None else np.load(d / f, mmap_mode="r" if mapped else None)
        getW = lambda w: None if w is None else sp.csr_matrix((get(w["data"]), get(w["indices"]), get(w["indptr"])), shape=w["shape"])
        sk = js["skeleton"]
        s = Scene(js["name"], js["tier"], Skeleton(sk["names"], np.array(sk["parents"]), np.array(get(sk["rest"]))), meta=js["meta"], expression=js["expression"],
                  anchors={k: np.array(v) for k, v in js["anchors"].items()}, pose=None if js["pose"] is None else np.array(get(js["pose"])))
        s.materials = {k: Material(**m) for k, m in js["materials"].items()}
        s.textures = {k: Texture(k, get(t["data"]), t["space"]) for k, t in js["textures"].items()}
        for m in js["meshes"]:
            s.meshes.append(Mesh(m["name"], m["role"], get(m["V"]), get(m["F"]), get(m["uv"]), get(m["uvF"]), m["material"], getW(m["W"]),
                                 {k: (get(i), get(v)) for k, (i, v) in m["morphs"].items()}, get(m["N"]), get(m["fmat"]), m["meta"], shift=get(m.get("shift"))))
        for h in js["strands"]:
            s.strands.append(Strands(h["name"], h["role"], get(h["P"]), get(h["radius"]), h["material"], get(h["tint"]), getW(h["W"]),
                                     None if h["surface"] is None else (get(h["surface"][0]), get(h["surface"][1])), get(h["xform"]), h["meta"]))
        return s


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def skin_points(V, W, D):
    """Linear blend skinning of points with (B, 4, 4) matrices: what a game engine does. Pictures bend with hm.flesh, which keeps the volume of the joints."""
    A = (W @ np.asarray(D, dtype=np.float64).reshape(len(D), 16)).reshape(-1, 4, 4)
    return np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3]
