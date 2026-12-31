"""glTF 2.0 binary writer in plain numpy: skinned meshes, blend shapes, PBR materials with extensions, spring chains, levels of detail."""
from __future__ import annotations

import json
import pathlib
import struct

import numpy as np

from . import bones as bones_

FLOAT, U8, U16, U32 = 5126, 5121, 5123, 5125
_CODE = {np.dtype(np.int8): 5120, np.dtype(np.int16): 5122, np.dtype(np.float32): FLOAT, np.dtype(np.uint8): U8, np.dtype(np.uint16): U16, np.dtype(np.uint32): U32}
_TYPE = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


class Buffer:
    """Collects binary data and the bufferViews / accessors that describe it."""

    def __init__(self):
        self.parts, self.size, self.views, self.accessors, self.seen = [], 0, [], [], {}

    def view(self, data: bytes, target=None, stride=None):
        pad = -self.size % 4
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        v = {"buffer": 0, "byteOffset": self.size, "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        if target:
            v["target"] = target
        self.parts.append(data)
        self.size += len(data)
        self.views.append(v)
        return len(self.views) - 1

    @staticmethod
    def _range(a):
        lo, hi = a.min(0), a.max(0)
        return ([float(x) for x in lo], [float(x) for x in hi]) if a.dtype == np.float32 else ([int(x) for x in lo], [int(x) for x in hi])

    def accessor(self, a, target=None, bounds=False, normalized=False):
        a = np.ascontiguousarray(a)
        a = a[:, None] if a.ndim == 1 else a.reshape(len(a), -1)
        key = (a.shape, a.dtype.str, normalized, target, hash(a.tobytes())) if a.nbytes > 4096 else None
        if key in self.seen and key is not None:
            return self.seen[key]
        k = a.shape[1] * a.itemsize
        if target == 34962 and k % 4:  # vertex attributes must sit on four byte steps
            a = np.concatenate([a, np.zeros((len(a), (4 - k % 4) // a.itemsize), a.dtype)], 1)
        n = k // a.itemsize
        acc = {"bufferView": self.view(a.tobytes(), target, a.shape[1] * a.itemsize if target == 34962 else None), "componentType": _CODE[a.dtype], "count": len(a), "type": _TYPE[n]}
        if normalized:
            acc["normalized"] = True
        if bounds:
            acc["min"], acc["max"] = self._range(a[:, :n])
        self.accessors.append(acc)
        self.seen[key] = len(self.accessors) - 1
        return len(self.accessors) - 1

    def sparse(self, n, idx, val, bounds=False):
        """An accessor that is zero except at idx. Whole numbers (compact) count as shares of the largest one."""
        idx = np.asarray(idx)
        val = np.ascontiguousarray(val, None if np.asarray(val).dtype.kind == "i" else np.float32)
        it = np.uint16 if n <= 65535 else np.uint32
        acc = {"componentType": _CODE[val.dtype], "count": int(n), "type": _TYPE[val.shape[1]]} | ({"normalized": True} if val.dtype.kind == "i" else {})
        if len(idx):
            acc["sparse"] = {"count": len(idx), "indices": {"bufferView": self.view(idx.astype(it).tobytes()), "componentType": _CODE[np.dtype(it)]}, "values": {"bufferView": self.view(val.tobytes())}}
        if bounds:
            lo, hi = (val.min(0), val.max(0)) if len(idx) else (np.zeros(3), np.zeros(3))
            if len(idx) < n:
                lo, hi = np.minimum(lo, 0), np.maximum(hi, 0)
            num = int if val.dtype.kind == "i" else lambda x: float(np.float32(x))
            acc["min"], acc["max"] = [num(x) for x in lo], [num(x) for x in hi]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def quaternion(R):
    """3x3 rotation to (x, y, z, w)."""
    m = np.asarray(R, np.float64)
    K = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0], [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0], [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                  [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]]]) / 3
    w, v = np.linalg.eigh(K)
    q = v[:, -1]
    return q if q[3] >= 0 else -q


def packed(x, kind=np.int16):
    """Numbers from -1 to 1 as whole ones: directions, small distances in metres (steps of .03 mm), turns, weights"""
    top = np.iinfo(kind).max
    return np.round(np.clip(x, 0 if kind == np.uint8 else -1, 1) * top).astype(kind)


def quantize_weights(W):
    """Weights as 16 bit integers whose rows sum to exactly 65535, as the format demands."""
    q = np.floor(np.asarray(W, np.float64) * 65535 + 1e-7).astype(np.int64)
    r = np.arange(len(q))
    q[r, np.argmax(W, 1)] += 65535 - q.sum(1)
    return q.astype(np.uint16)


def write(path, levels, rig, name="Humanoid", spec=None, lods="nodes", sparse=True, morph_normals=True, extras=None, vrm=None, clips=(), compact=False):
    """levels: list of dict(tier, geos, looks, images), most detailed first. All of them share the skeleton.
    lods: nodes (separate meshes named _LOD0, _LOD1 ...) or msft (MSFT_lod extension). compact: directions, texture places, blend shapes and clips in half the room
    (KHR_mesh_quantization, read by three.js and Babylon). Returns a dict with counts."""
    B = Buffer()
    G = {"asset": {"version": "2.0", "generator": "Humanoid Maker"}, "scene": 0, "scenes": [{"name": name, "nodes": []}], "nodes": [], "meshes": [], "skins": [], "accessors": B.accessors, "bufferViews": B.views, "buffers": []}
    ext = set()
    nodes = G["nodes"]
    # skeleton
    local = rig.local()
    for i, n in enumerate(rig.names):
        nd = {"name": n}
        t, q = local[i, :3, 3], quaternion(local[i, :3, :3])
        if np.abs(t).max() > 1e-9:
            nd["translation"] = [float(np.float32(x)) for x in t]
        if abs(q[3]) < 1 - 1e-12:
            q = q.astype(np.float32)
            nd["rotation"] = [float(x) for x in q / np.linalg.norm(q)]
        kids = [int(k) for k in np.nonzero(rig.parents == i)[0]]
        if kids:
            nd["children"] = kids
        nodes.append(nd)
    roots = [int(i) for i in np.nonzero(rig.parents < 0)[0]]
    for t in rig.twist:
        nodes[rig.index(t["bone"])]["extras"] = {"twist": {"source": rig.names[rig.index(t["source"])], "axis": [0, 1, 0], "about": t["about"], "share": t["share"]}}
    for c in rig.chains:
        nodes[c["joints"][0]]["extras"] = {"spring": {"joints": [rig.names[j] for j in c["joints"]], **{k: float(c[k]) for k in ("stiffness", "drag", "gravity", "radius")}}}
    ibm = rig.inverse_bind().astype(np.float32)
    ibm[:, 3] = (0, 0, 0, 1)
    G["skins"].append({"name": "skeleton", "joints": list(range(len(rig.names))), "skeleton": roots[0], "inverseBindMatrices": B.accessor(ibm.transpose(0, 2, 1).reshape(-1, 16))})
    G["scenes"][0]["nodes"] += roots
    # textures and materials, then the meshes of every level
    images, textures, materials = [], [], []
    many = len(levels) > 1
    groups, counts, jt = [], [], np.uint8 if len(rig.names) < 256 else np.uint16
    for li, lv in enumerate(levels):
        tid = {}
        for im in lv["images"].values():
            images.append({"name": im.name, "mimeType": im.mime, "bufferView": B.view(im.file)})
            tid[im.name] = len(textures)
            if im.mime == "image/webp":
                ext.add("EXT_texture_webp")
                textures.append({"sampler": 0, "extensions": {"EXT_texture_webp": {"source": len(images) - 1}}})
            else:
                textures.append({"sampler": 0, "source": len(images) - 1})
        mid = {}
        for n, L in lv["looks"].items():
            mid[n] = len(materials)
            materials.append(_material(L, tid, ext, f"{n}_LOD{li}" if many else n))
        ids, written = [], 0
        for g in lv["geos"]:
            prims = g.primitives({n: L.uv_scale for n, L in lv["looks"].items() if L.uv_scale})
            names = list(g.morphs)
            mesh = {"name": g.name, "primitives": []}
            for p in prims:
                n = len(p["P"])
                uv = np.stack([p["uv"][:, 0], 1 - p["uv"][:, 1]], 1).astype(np.float32)
                inside = compact and uv.size and uv.min() >= 0 and uv.max() <= 1  # a pattern that repeats needs numbers beyond 1
                at = {"POSITION": B.accessor(p["P"], 34962, True), "NORMAL": B.accessor(packed(p["N"]), 34962, normalized=True) if compact else B.accessor(p["N"], 34962),
                      "TEXCOORD_0": B.accessor(np.round(uv * 65535).astype(np.uint16), 34962, normalized=True) if inside else B.accessor(uv, 34962)}
                if "normal" in lv["looks"][p["material"]].images:  # without a normal map nobody reads tangents
                    at["TANGENT"] = B.accessor(packed(p["T"], np.int8), 34962, normalized=True) if compact else B.accessor(p["T"], 34962)
                W = quantize_weights(p["W"])
                J = np.where(W > 0, p["J"], 0)
                for s in range(0, max(J.shape[1], 1), 4):
                    j, w = np.zeros((n, 4), jt), np.zeros((n, 4), np.uint16)
                    k = min(4, J.shape[1] - s)
                    j[:, :k], w[:, :k] = J[:, s:s + k], W[:, s:s + k]
                    at[f"JOINTS_{s // 4}"], at[f"WEIGHTS_{s // 4}"] = B.accessor(j, 34962), B.accessor(w, 34962, normalized=True)
                I = p["I"].ravel()
                pr = {"attributes": at, "indices": B.accessor(I.astype(np.uint16 if n <= 65535 else np.uint32), 34963), "material": mid[p["material"]]}
                if names:
                    pr["targets"] = [_target(B, g.morphs[k], p["src"], len(g.V), n, sparse, morph_normals, compact) for k in names]
                mesh["primitives"].append(pr)
            if names:
                mesh["weights"] = [0.0] * len(names)
                mesh["extras"] = {"targetNames": names}
            G["meshes"].append(mesh)
            written += sum(len(p["I"]) for p in prims)
            nodes.append({"name": f"{g.name}_LOD{li}" if many else g.name, "mesh": len(G["meshes"]) - 1, "skin": 0})
            ids.append(len(nodes) - 1)
        groups.append(ids)
        counts.append(written)
    if many and lods == "msft":
        tops = []
        for li, ids in enumerate(groups):
            nodes.append({"name": f"{name}_LOD{li}", "children": ids})
            tops.append(len(nodes) - 1)
        nodes[tops[0]]["extensions"] = {"MSFT_lod": {"ids": tops[1:]}}
        nodes[tops[0]]["extras"] = {"MSFT_screencoverage": [round(.5 * .4 ** i, 4) for i in range(len(tops) - 1)] + [0.0]}
        ext.add("MSFT_lod")
        G["scenes"][0]["nodes"].append(tops[0])
    else:
        G["scenes"][0]["nodes"] += [i for g in groups for i in g]
    if clips:
        from . import motion

        motion.add(G, B, rig, clips, {i: G["meshes"][nd["mesh"]]["extras"]["targetNames"] for i, nd in enumerate(nodes) if "mesh" in nd and "weights" in G["meshes"][nd["mesh"]]}, compact)
    if materials:
        G["materials"] = materials
    if images:
        G |= {"images": images, "textures": textures, "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]}
    ex = {"humanoid": {"spec": spec or {}, "tiers": [lv["tier"] for lv in levels], "rest_pose": rig.pose, "bone_naming": rig.style, **(extras or {})}}
    G["extras"] = ex
    if vrm is not None:
        from . import vrm as vrm_

        vrm_.extend(G, ext, rig, vrm)
    if compact:
        ext.add("KHR_mesh_quantization")
    must = sorted(ext & {"EXT_texture_webp", "KHR_mesh_quantization"})
    if ext:
        G["extensionsUsed"] = sorted(ext)
    if must:
        G["extensionsRequired"] = must
    G["buffers"] = [{"byteLength": B.size + (-B.size % 4)}]
    js = json.dumps(G, separators=(",", ":"), default=_plain).encode()
    js += b" " * (-len(js) % 4)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = B.size + (-B.size % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + size))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", size, b"BIN\0"))
        for b in B.parts:
            f.write(b)
        f.write(b"\0" * (-B.size % 4))
    return {"bytes": path.stat().st_size, "triangles": counts, "joints": len(rig.names), "materials": len(materials), "images": len(images), "extensions": sorted(ext)}


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _target(B, morph, src, nv, n, sparse, normals, compact=False):
    """One blend shape for the written vertices of a primitive."""
    i, d, dn = morph
    where = np.full(nv, -1, np.int64)
    where[i] = np.arange(len(i))
    k = where[src]
    at = np.nonzero(k >= 0)[0]
    out = {}
    for sem, v in (("POSITION", d), ("NORMAL", dn if normals else None)):
        if v is None:
            continue
        x = v[k[at]]
        use = np.abs(x).max(1, initial=0) > (1e-7 if sem == "POSITION" else 2e-3)
        a, x = at[use], x[use]
        if compact:
            x = packed(x, np.int16 if sem == "POSITION" else np.int8)
        if sparse and len(a) * (3 * x.itemsize + (2 if n <= 65535 else 4)) < n * 3 * x.itemsize * .9:
            out[sem] = B.sparse(n, a, x, sem == "POSITION")
        else:
            full = np.zeros((n, 3), x.dtype if compact else np.float32)
            full[a] = x
            out[sem] = B.accessor(full, 34962, sem == "POSITION", normalized=compact)
    return out


def _material(L, tid, ext, name):
    tex = lambda slot, **k: {"index": tid[L.images[slot]], **k}
    r = lambda x: round(float(x), 5)
    pbr = {"baseColorFactor": [r(min(max(x, 0), 1)) for x in (*L.base_color, L.alpha)], "metallicFactor": r(L.metallic), "roughnessFactor": r(L.roughness)}
    m = {"name": name, "pbrMetallicRoughness": pbr, "extras": {"kind": L.kind, "hints": L.hints}}
    if "base_color" in L.images:
        pbr["baseColorTexture"] = tex("base_color")
    if "orm" in L.images:
        pbr["metallicRoughnessTexture"] = tex("orm")
        m["occlusionTexture"] = tex("orm")
    if "normal" in L.images:
        m["normalTexture"] = tex("normal", **({"scale": r(L.normal_scale)} if abs(L.normal_scale - 1) > .01 else {}))
    if L.alpha_mode != "OPAQUE":
        m["alphaMode"] = L.alpha_mode
        if L.alpha_mode == "MASK":
            m["alphaCutoff"] = r(L.cutoff)
    if L.two_sided:
        m["doubleSided"] = True
    X, E = L.extra, {}
    if "emission" in X:
        m["emissiveFactor"] = [r(min(x, 1)) for x in X["emission"]]
        if "emission" in L.images:
            m["emissiveTexture"] = tex("emission")
        if X["emission_strength"] != 1:
            E["KHR_materials_emissive_strength"] = {"emissiveStrength": r(X["emission_strength"])}
    if "specular" in X:
        s = X["specular"]
        e = {"specularFactor": r(min(s, 1))}
        if s > 1:
            e["specularColorFactor"] = [r(s)] * 3
        if "specular_map" in X:
            e["specularTexture"] = {"index": tid[X["specular_map"]]}
        E["KHR_materials_specular"] = e
    if "ior" in X:
        E["KHR_materials_ior"] = {"ior": r(X["ior"])}
    if "coat" in X:
        e = {"clearcoatFactor": r(min(X["coat"], 1)), "clearcoatRoughnessFactor": r(X["coat_roughness"])}
        if "coat_map" in X:
            e["clearcoatTexture"] = {"index": tid[X["coat_map"]]}
            if X.get("coat_rough_map"):  # green
                e["clearcoatRoughnessTexture"] = {"index": tid[X["coat_map"]]}
        E["KHR_materials_clearcoat"] = e
    if "sheen" in X:
        E["KHR_materials_sheen"] = {"sheenColorFactor": [r(min(x, 1)) for x in X["sheen"]], "sheenRoughnessFactor": r(X["sheen_roughness"])}
        if "sheen_map" in X:
            E["KHR_materials_sheen"] |= {k: {"index": tid[X["sheen_map"]]} for k in ("sheenColorTexture", "sheenRoughnessTexture")}
    if "transmission" in X:
        E["KHR_materials_transmission"] = {"transmissionFactor": r(X["transmission"])}
    if "anisotropy" in X:
        E["KHR_materials_anisotropy"] = {"anisotropyStrength": r(min(X["anisotropy"], 1)), "anisotropyRotation": r(X["anisotropy_rotation"])}
    if E:
        m["extensions"] = E
        ext.update(E)
    return m
