"""Readers for MakeHuman garments (.mhclo, .obj, .mhmat). Used only by the import tools, never at run time."""
import os
import re

import numpy as np

SHEAR = {f"{s}shear_{a}": (s, i) for s in ("", "l_", "r_") for i, a in enumerate("xyz")}

def load_mhclo(path):
    d = dict(path=path, name=None, uuid=None, author=None, license_lines=[], header=[], obj=None, material=None, tags=[], z_depth=50, max_pole=None,
             scale=[None]*3, shear={}, mhw=None, delete=[], other={}, basemesh=None)
    ref, wgt, off, st = [], [], [], 0; dele = []
    for line in open(path, encoding="utf-8", errors="replace"):
        w = line.split()
        if not w: continue
        k = w[0]
        if k.startswith("#"):
            t = line.strip("# \t\r\n"); d["header"].append(t)
            if re.search(r"licen[sc]e|cc0|cc.?by|agpl|gpl", t, re.I): d["license_lines"].append(t)
            mm = re.match(r"author:?\s+(.+)", t, re.I)
            if mm: d["author"] = mm.group(1).strip()
            continue
        if k == "verts": st = 1; continue
        if k == "delete_verts": st = 3; continue
        if k == "weights": st = 2; continue
        num = re.match(r"^-?\d", k)
        if st == 1 and num:
            if len(w) == 1: ref.append((int(k),)*3); wgt.append((1., 0., 0.)); off.append((0., 0., 0.))
            else:
                ref.append(tuple(int(x) for x in w[:3])); wgt.append(tuple(float(x) for x in w[3:6]))
                off.append(tuple(float(x) for x in w[6:9]) if len(w) >= 9 else (0., 0., 0.))
            continue
        if st == 3 and (num or k == "-"):
            seq = False
            for t in w:
                if t == "-": seq = True
                else:
                    v = int(t)
                    if seq: dele.extend(range(dele[-1] + 1, v + 1)); seq = False
                    else: dele.append(v)
            continue
        if st == 2 and num: continue
        r = " ".join(w[1:])
        if k in ("x_scale", "y_scale", "z_scale"): d["scale"]["xyz".index(k[0])] = (int(w[1]), int(w[2]), float(w[3]))
        elif k in SHEAR: d["shear"][k] = tuple(w[1:])
        elif k == "obj_file": d["obj"] = r
        elif k == "material": d["material"] = r
        elif k == "tag": d["tags"].append(r.lower())
        elif k == "z_depth": d["z_depth"] = int(float(w[1]))
        elif k == "max_pole": d["max_pole"] = int(float(w[1]))
        elif k == "name": d["name"] = r
        elif k == "uuid": d["uuid"] = r
        elif k == "basemesh": d["basemesh"] = r
        elif k.startswith("vertexboneweights"): d["mhw"] = r
        elif k.lower().rstrip(":") in ("license", "author"):
            if k.lower().startswith("lic"): d["license_lines"].append(line.strip())
            else: d["author"] = r
        else: d["other"].setdefault(k, r)
    d["ref"] = np.array(ref, np.int64).reshape(-1, 3); d["wgt"] = np.array(wgt).reshape(-1, 3); d["off"] = np.array(off).reshape(-1, 3)
    d["delete"] = np.array(sorted(set(dele)), np.int64)
    return d

def axis_scale(c, body):
    """per-axis offset scale. x/y/z_scale: |body[a]-body[b]| / den. (l_|r_)shear_*: a b s0 s1 -> |body[a]-body[b]| / |s1-s0|."""
    S = np.ones(3)
    for a, ax in enumerate("xyz"):
        sc = c["scale"][a]
        if sc: S[a] = abs(body[sc[0], a] - body[sc[1], a]) / sc[2]; continue
        for k in ("shear_" + ax, "l_shear_" + ax, "r_shear_" + ax):
            if k in c["shear"]:
                p, q, s0, s1 = c["shear"][k]; S[a] = abs(body[int(p), a] - body[int(q), a]) / abs(float(s1) - float(s0)); break
    return S

def fit(c, body):
    """asset vertices in native space, following the current body shape"""
    return np.einsum("nk,nkd->nd", c["wgt"], body[c["ref"]]) + c["off"] * axis_scale(c, body)

def load_mhmat(path):
    d = {}; lic = []
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.strip()
        if not t: continue
        if t.startswith(("#", "//")):
            if re.search(r"licen[sc]e|cc0|cc.?by|agpl|gpl", t, re.I): lic.append(t.strip("#/ "))
            continue
        w = t.split(None, 1); d.setdefault(w[0], w[1].strip() if len(w) > 1 else "")
    d["_license_lines"] = lic; return d

def find_ci(folder, rel):
    """case-insensitive file lookup next to an asset"""
    p = os.path.normpath(os.path.join(folder, rel.replace("\\", "/")))
    if os.path.isfile(p): return p
    b = os.path.basename(p).lower(); q = os.path.dirname(p)
    for base in (q, folder):
        if os.path.isdir(base):
            for f in os.listdir(base):
                if f.lower() == b: return os.path.join(base, f)
    return None


def load_obj(path):
    """Points, uvs, faces (quads, triangles repeat the last index; larger polygons are split) and uv faces."""
    v, vt, f, ft = [], [], [], []
    for l in open(path, encoding="utf8", errors="replace"):
        w = l.split()
        if not w:
            continue
        if w[0] == "v":
            v.append([float(x) for x in w[1:4]])
        elif w[0] == "vt":
            vt.append([float(x) for x in w[1:3]])
        elif w[0] == "f":
            q = [t.split("/") for t in w[1:]]
            a = [int(t[0]) for t in q]
            c = [int(t[1]) if len(t) > 1 and t[1] else 1 for t in q]
            a = [x - 1 if x > 0 else len(v) + x for x in a]
            c = [x - 1 if x > 0 else len(vt) + x for x in c]
            if len(a) == 4:
                f.append(a), ft.append(c)
            else:
                for k in range(1, len(a) - 1):
                    f.append([a[0], a[k], a[k + 1], a[k + 1]]), ft.append([c[0], c[k], c[k + 1], c[k + 1]])
    return np.array(v), np.array(vt or [[0.0, 0.0]]), np.array(f, np.int32), np.array(ft, np.int32)
