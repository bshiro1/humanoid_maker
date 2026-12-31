"""Writes a finished garment into the wardrobe: one mesh, metric uv, stitch lines, coarser versions, folds and shade as pictures."""
from __future__ import annotations

import json
import time
import types

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from hm import bake, geom, lod
from hm.outfit import atlas, library, stitch

AO_SOFT = {"chiton_long": .55}  # deep pleats: the fit fills the groove between the legs, but its shade stayed in the picture as a black line
BUDGET = {2: 20000, 3: 4500, 4: 1300}
INNER = {"inner": .25, "tiny": .4, "button": 3.0, "rivet": 2.0, "cord": 2.0, "strap": 2.0, "solid": 1.5, "outer": 1.0}
SKIP = {2: {"tiny"}, 3: {"inner", "tiny", "rivet"}, 4: {"inner", "tiny", "rivet", "button", "cord", "solid"}}


def assemble(fin, regions):
    """Everything as one mesh with uv in metres. regions: list of names. Returns dict and the shift of every island."""
    X = fin.X
    num = {n: i for i, n in enumerate(regions)}
    isl = {}
    F, Q, UF, reg, tag, ilab, k = [], [], [], [], [], [], 0
    key = []
    for g in fin.grids.values():
        if g.tag == "off":
            continue
        a, h = g.ids, np.arange(g.ids.size).reshape(g.ids.shape) + k
        f = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4)
        u = np.stack([h[:-1, :-1], h[:-1, 1:], h[1:, 1:], h[1:, :-1]], -1).reshape(-1, 4)
        i = isl.setdefault(g.island, len(isl))
        q = g.Q.reshape(-1, 2)
        F.append(f), UF.append(u), Q.append(q), reg.append(np.full(len(f), num[g.region])), tag.append(np.full(len(f), g.tag, dtype=object)), ilab.append(np.full(len(f), i))
        key.append(np.c_[np.full(len(q), i), np.round(q * 2e5).astype(np.int64)])
        k += len(q)
    at = {}
    for chart, f, r, t in fin.solids:
        uv, uf, _ = fin.charts[chart]
        i = isl.setdefault(chart, len(isl))
        if chart not in at:
            at[chart] = k
            Q.append(uv), key.append(np.c_[np.full(len(uv), i), np.round(uv * 2e5).astype(np.int64)])
            k += len(uv)
        F.append(f), UF.append(uf + at[chart]), reg.append(np.full(len(f), num[r])), tag.append(np.full(len(f), t, dtype=object)), ilab.append(np.full(len(f), i))
    F, UF, Q, key = np.concatenate(F), np.concatenate(UF), np.concatenate(Q), np.concatenate(key)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    M = dict(X=X, F=F, Q=Q[first], uvF=inv.reshape(-1)[UF], region=np.concatenate(reg), tag=np.concatenate(tag), island=np.concatenate(ilab), names=isl)
    # quads that shrank to a line are dropped, quads with one short side become triangles
    f = M["F"]
    dead = (f[:, 0] == f[:, 2]) | (f[:, 1] == f[:, 3]) | ((f[:, 0] == f[:, 1]) & (f[:, 2] == f[:, 3])) | ((f[:, 1] == f[:, 2]) & (f[:, 3] == f[:, 0]))
    if dead.any():
        for a in ("F", "uvF", "region", "tag", "island"):
            M[a] = M[a][~dead]
    for a, b, order in ((0, 1, (1, 2, 3, 3)), (1, 2, (2, 3, 0, 0)), (3, 0, (0, 1, 2, 2))):
        m = M["F"][:, a] == M["F"][:, b]
        if m.any():
            M["F"][m], M["uvF"][m] = M["F"][m][:, order], M["uvF"][m][:, order]
    return M


def compact(M):
    used, inv = np.unique(M["F"], return_inverse=True)
    M["X"], M["F"] = M["X"][used], inv.reshape(M["F"].shape).astype(np.int32)
    u, inv = np.unique(M["uvF"], return_inverse=True)
    M["Q"], M["uvF"] = M["Q"][u], inv.reshape(M["uvF"].shape).astype(np.int32)
    M["old"] = used
    return M


def followers(fin, M):
    """lead: the point every point moves with when a garment is fitted to a body or pushed off the layer below (cloth leads itself; folds, pockets and buttons
    follow the cloth they are sewn to). pull: points on the inside, whose own need for room moves the outside as well."""
    from scipy.spatial import cKDTree

    n0, X, old = fin.n0, fin.X, M["old"]
    new = np.full(len(X), -1)
    new[old] = np.arange(len(old))
    lead = np.arange(len(X))
    base = old[old < n0]
    tree = cKDTree(X[base])
    add = old[old >= n0]
    lead[add] = base[tree.query(X[add])[1]]
    for a, b in fin.lead.items():
        if new[a] >= 0 and new[b] >= 0:
            lead[a] = b
    for _, f, _, tag in fin.solids:  # hard things as a whole
        if tag not in ("cord", "strap"):
            i = np.unique(f)
            lead[i] = base[tree.query(X[i].mean(0))[1]]
    pull = np.zeros(len(X), bool)
    for g in fin.grids.values():
        if g.tag == "inner":
            pull[g.ids.ravel()] = True
    pull[:n0] = False
    return new[lead[old]].astype(np.int32), pull[old]


def write(fin, info, folder=None, fine=None, log=print, budget=None, sizes=(1024, 512, 1024)):
    """info: fields of item.json; info["regions"] in order. fine: (X, F, {island: Q ...}) of a finer drape for small wrinkles (see make.py)."""
    t0 = time.time()
    info = dict(info)
    names = [r["name"] for r in info["regions"]]
    M = compact(assemble(fin, names))
    X, F, uvF = M["X"], M["F"], M["uvF"]
    isl = np.unique(M["island"], return_inverse=True)[1]
    uv, metres = atlas.pack(M["Q"], uvF, isl)
    # where each island went
    shift = {}
    for n, i in M["names"].items():
        f = np.nonzero(M["island"] == i)[0]
        if len(f):
            j = uvF[f[0], 0]
            shift[n] = uv[j].astype(float) * metres - M["Q"][j]
    pts, num, kind = [], [], []
    for n, q, k in fin.lines:
        if n in shift and len(q) > 1:
            pts.append((q + shift[n]) / metres), num.append(len(q)), kind.append(stitch.number(k))
    mesh = dict(V=X, F=F, uv=uv, uvF=uvF, region=M["region"])
    if pts:
        mesh |= dict(stitch_pts=np.concatenate(pts).astype(np.float32), stitch_n=np.array(num, np.int32), stitch_kind=np.array(kind, np.uint8))
    mesh["lead"], mesh["pull"] = followers(fin, M)
    # coarser versions
    counts = {1: int((1 + (F[:, 2] != F[:, 3])).sum())}
    budget = BUDGET | (budget or {})
    imp0 = np.array([INNER.get(t, 1.0) for t in M["tag"]])
    keep_all = {}
    for t in (2, 3, 4):
        k = ~np.isin(M["tag"], list(SKIP[t]))
        f, uf, rg = F[k], uvF[k], M["region"][k]
        imp = np.zeros(len(X))
        np.maximum.at(imp, f.ravel(), np.repeat(imp0[k], 4))
        n = int((1 + (f[:, 2] != f[:, 3])).sum())
        target = min(budget[t], int(n * {2: .75, 3: .5, 4: .3}[t]))
        L = lod.simplify(X, f, uv, uf, target=target, importance=np.maximum(imp, .05), fmat=rg)
        mesh[f"F{t}"], mesh[f"uvF{t}"], mesh[f"region{t}"] = L.vertices[L.F], L.uvs[L.uvF], rg[L.face_source]
        counts[t] = len(L.F)
        keep_all[t] = mesh[f"F{t}"], mesh[f"uvF{t}"]
    log(f"  mesh {counts}, {len(X)} points, square of {metres:.2f} m, {time.time() - t0:.0f} s")
    d = library.ITEMS / info["id"] if folder is None else folder
    d.mkdir(parents=True, exist_ok=True)
    maps = {}
    from PIL import Image

    # folds of the fine cloth in the terms of the coarse one
    out = ~np.isin(M["tag"], ["inner"])
    high = bake.Corners(X, F[out], uv, uvF[out])
    for t, size in ((3, sizes[0]), (4, sizes[1])):
        n, m = bake.rebase_normals(high, bake.Corners(X, *keep_all[t], uv=uv) if False else bake.Corners(X, keep_all[t][0], uv, keep_all[t][1]), size)
        Image.fromarray(bake.pad(n, m)).save(d / f"normal{t}.png", optimize=True)
        maps[f"normal{t}"] = f"normal{t}.png"
    if fine is not None:
        n, m = small_wrinkles(fin, M, uv, metres, shift, fine, sizes[2])
        Image.fromarray(n).save(d / "normal.png", optimize=True)
        maps["normal"] = "normal.png"
    # shade in folds, under collars and inside
    who = fin.who
    S = geom.Surface(np.concatenate([X, who.V]), np.concatenate([geom.triangulate(F)[0], geom.triangulate(who.F)[0] + len(X)]))
    N = geom.vertex_normals(X, F)
    ao = S.ambient_occlusion(X, N, 40, .07, .0012)
    A = geom.adjacency(len(X), F)
    ao = .5 * ao + .5 * (A @ ao) / np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    ao = 1 - AO_SOFT.get(info["id"], 1) * (1 - ao)
    img, m = bake.paint(ao, F, uv, uvF, sizes[0])
    img = bake.pad((np.clip(img, 0, 1)[..., None] * 255 + .5).astype(np.uint8), m)[..., 0]
    Image.fromarray(img).save(d / "ao.jpg", quality=90)
    maps["ao"] = "ao.jpg"
    info |= dict(ref=who.name, moves="cloth", metres=round(float(metres), 5), maps=maps, shell=True)
    info.setdefault("thickness", round(2 * fin.t, 5))
    info.setdefault("gap", .0015)
    info.setdefault("title", info["label"]), info.setdefault("author", "Humanoid Maker"), info.setdefault("licence", "Apache-2.0"), info.setdefault("url", "")
    info.setdefault("changes", "own work: sewn and draped by tools/sew")
    info["triangles"] = counts
    library.save(info, mesh, folder)
    log(f"  written to {d}, {time.time() - t0:.0f} s")
    return d


def small_wrinkles(fin, M, uv, metres, shift, fine, size):
    """Normal map with the wrinkles that the mesh is too coarse for. fine: dict(X, F, UV, uvF, island): a finer drape of the same panels, uv in table metres."""
    U = np.empty((len(fine["Q"]), 2))
    for n, (a, b) in fine["span"].items():
        U[a:b] = (fine["Q"][a:b] + shift[n]) / metres
    out = np.isin(M["tag"], ["outer"])
    low = bake.Corners(M["X"], M["F"][out], uv, M["uvF"][out])
    high = bake.Corners(fine["X"], fine["F"], U, fine["uvF"])
    island = np.full(len(uv), -1)
    island[M["uvF"][out].ravel()] = np.repeat(M["island"][out], 4)
    island, place = island[low.TU[:, 0]], high.TU[:, 0]
    part = lambda c, k: types.SimpleNamespace(UV=c.UV[k], N=c.N[k], tan=c.tan[k])
    flat = np.array([128, 128, 255], np.uint8)
    img, m = np.full((size, size, 3), flat), bake.raster(low.UV, size)[0] >= 0  # places the fine drape does not know (pockets, plackets) stay flat
    for n, (a, b) in fine["span"].items():  # panel by panel: hidden parts of one panel lie over its neighbours in the picture and would leave dark, turned-over patches there
        i, j = island == M["names"].get(n, -2), (place >= a) & (place < b)
        if i.any() and j.any():
            q, w = bake.rebase_normals(part(high, j), part(low, i), size)
            w &= bake.raster(high.UV[j], size)[0] >= 0
            img[w] = q[w]
    bad = m & (img[..., 2] < 160)  # more than 75 degrees off is no wrinkle but a fold the simple mesh does not have
    if bad.any():
        w = np.clip(1.5 * gaussian_filter(binary_dilation(bad, iterations=4).astype(np.float32), 3), 0, 1)[..., None]
        v = geom.normalize((img.astype(np.float32) - 128) / 127.5 * (1 - w) + np.array([0, 0, 1.0], np.float32) * w)
        img = np.clip(v * 127.5 + 128.5, 0, 255).astype(np.uint8)
    return bake.pad(img, m), m
