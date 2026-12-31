"""Loose fibres that catch the light at the edge of cloth in close-ups. Without them every silhouette looks like plastic.

apply() adds them as strands (0.4 - 3 mm long, 10 - 20 micrometres thick, much longer for fur) to every garment whose material sheds fibres (`fuzz` in
fabric.py), densest near the face, along open edges and on folds. opts: fuzz False = off, fuzz_count = how many at most, fuzz_focus = (x, y, z, radius) in metres."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import geom
from ..scene import Material, Strands
from . import fabric

COUNT = 200000


def apply(ch, scene, placed, opts):
    J = dict(zip(__import__("hm.model", fromlist=["base"]).base().joint_names, ch.shape.J))
    focus = opts.get("fuzz_focus") or (*(np.asarray(J["neck"]) + [0, .02, .06]), .34)
    jobs = []
    for m in scene.meshes:
        if m.role != "garment" or not len(m.F):
            continue
        T, of = geom.triangulate(m.F)
        A = geom.face_areas(m.V, np.c_[T, T[:, 2]])
        near = np.exp(-((m.V[T].mean(1) - np.asarray(focus[:3])) ** 2).sum(1) / (2 * focus[3] ** 2))
        for i, n in enumerate(m.materials):
            mat = scene.materials[n]
            c = fabric.get(mat.params["fabric"]) if mat.params.get("fabric") else {}
            if not c.get("fuzz") or c.get("shader") != "cloth":
                continue
            on = np.ones(len(T), bool) if m.fmat is None else m.fmat[of] == i
            w = A * 1e4 * c["fuzz"] * (near + .05) * on
            jobs.append((m, T, w * _edges(m, T), mat, c))
    total = sum(j[2].sum() for j in jobs)
    if not total:
        return
    k = min(1.0, int(opts.get("fuzz_count", COUNT)) / total)
    for n, (m, T, w, mat, c) in enumerate(jobs):
        S = int(w.sum() * k)
        if S >= 20:
            grow(ch, scene, m, T, w, mat, c, S, ch.rng("fuzz", m.name, n))


def _edges(m, T):
    """More fibres where cloth ends or bends."""
    e = geom.boundary_edges(m.F)
    out = np.zeros(len(m.V), bool)
    out[np.unique(e)] = True
    N = geom.vertex_normals(m.V.astype(np.float64), m.F)
    bend = 1 - np.minimum(np.einsum("nd,nd->n", N[T[:, 0]], N[T[:, 1]]), np.einsum("nd,nd->n", N[T[:, 1]], N[T[:, 2]]))
    return 1 + 2.5 * (out[T].sum(1) >= 2) + np.clip(bend * 8, 0, 1.5)


def grow(ch, scene, m, T, w, mat, c, S, rng):
    cum = np.cumsum(w)
    t = np.minimum(np.searchsorted(cum, rng.random(S) * cum[-1]), len(T) - 1)
    r = np.sqrt(rng.random(S))
    q = rng.random(S)
    B = np.stack([1 - r, r * (1 - q), r * q], 1).astype(np.float32)
    uvT, _ = geom.triangulate(m.uvF)
    uv = np.einsum("nk,nkd->nd", B, m.uv[uvT[t]])
    keep, col = _look(scene, mat, uv)
    if not keep.all():
        t, B, uv, col = t[keep], B[keep], uv[keep], col[keep]
        S = len(t)
        if S < 20:
            return
    V = m.V.astype(np.float32)
    N = geom.vertex_normals(m.V.astype(np.float64), m.F).astype(np.float32)
    root = np.einsum("nk,nkd->nd", B, V[T[t]])
    n = geom.normalize(np.einsum("nk,nkd->nd", B, N[T[t]])).astype(np.float32)
    root += n * (float(m.meta.get("thickness", 0)) * .92)
    fur = c["kind"] in ("fur", "feather")
    lo, hi = c["fuzz_length"]
    ln = (lo + (hi - lo) * rng.random(S) ** (1.0 if fur else 2.2)).astype(np.float32)
    K_ = 7 if fur else 6
    # start direction: leaning over, fur combed down the cloth
    a = geom.normalize(np.cross(n, geom.normalize(rng.normal(size=(S, 3))))).astype(np.float32)
    if fur:
        e = _down(m, uvT, T)[t]
        a = geom.normalize(e + .45 * a).astype(np.float32)
    lift = rng.uniform(.25, .9, (S, 1)) if fur else rng.beta(1.6, 1.8, (S, 1)) * 1.25
    d = geom.normalize(a + n * lift).astype(np.float32)
    turn = rng.normal(0, .35 if fur else 1.25, (S, 3)).astype(np.float32)
    P = np.empty((S, K_, 3), np.float32)
    P[:, 0] = root - n * .00005
    x = root.copy()
    for k in range(1, K_):
        x = x + d * (ln / (K_ - 1))[:, None]
        P[:, k] = x
        d = d + turn / (K_ - 1) * 1.6 + rng.normal(0, .10 if fur else .32, (S, 3))
        d = d - n * (np.minimum(np.einsum("nd,nd->n", d, n), 0) * .8)[:, None]  # do not dive back into the cloth
        d = geom.normalize(d).astype(np.float32)
    thick = (rng.uniform(16, 34, S) if fur else rng.uniform(6, 12, S) * np.where(rng.random(S) < .12, 1.9, 1)).astype(np.float32) * 1e-6  # some are little bundles
    R = thick[:, None] * np.linspace(1, .35 if fur else .7, K_, dtype=np.float32)[None]
    W = None if m.W is None else (sp.csr_matrix((B.ravel(), (np.repeat(np.arange(S), 3), T[t].ravel())), shape=(S, len(V))) @ m.W).tocsr().astype(np.float32)
    skin = None
    if m.morphs:
        b = __import__("hm.model", fromlist=["base"]).base()
        from . import fit

        G = fit.felt(ch)[1]
        tri, bary, _, _ = G.closest(root.astype(np.float64))
        skin = (G.T[tri], bary)
    lab, centre = _groups(col, rng)
    for i, cc in enumerate(centre):
        s = np.flatnonzero(lab == i)
        if len(s) < 5:
            continue
        nme = f"{mat.name}_fuzz{i or ''}"
        scene.add_material(Material(nme, "fuzz", tuple(float(v) for v in cc), .5))
        scene.add_strands(Strands(nme, "fuzz", P[s], R[s], nme, rng.random(len(s)).astype(np.float32), None if W is None else W[s], None if skin is None else (skin[0][s], skin[1][s])))


def _down(m, uvT, T):
    """Direction down the cloth (against v) on every triangle."""
    X, U = m.V[T].astype(np.float64), m.uv[uvT].astype(np.float64)
    e1, e2, u1, u2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
    det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]
    return -geom.normalize((e2 * u1[:, :1] - e1 * u2[:, :1]) * np.sign(det)[:, None])


def _look(scene, mat, uv):
    """Which roots stand on cloth (not in a hole), and the linear colour there."""
    at = lambda im: im[np.clip(((1 - uv[:, 1]) * im.shape[0]).astype(int), 0, im.shape[0] - 1), np.clip((uv[:, 0] * im.shape[1]).astype(int), 0, im.shape[1] - 1)]
    keep = np.ones(len(uv), bool)
    if mat.maps.get("alpha"):
        keep &= at(np.asarray(scene.textures[mat.maps["alpha"]].data)).reshape(len(uv), -1)[:, 0] > 140
    if mat.maps.get("cover"):
        keep &= at(np.asarray(scene.textures[mat.maps["cover"]].data)).reshape(len(uv), -1)[:, 0] < 120
    n = mat.maps.get("base_color")
    c = fabric.to_linear(at(np.asarray(scene.textures[n].data))[:, :3]) if n else np.tile(np.float32(mat.base_color), (len(uv), 1))
    return keep, c


def _groups(col, rng, most=7):
    """Fibres have the colour of the cloth they grow from: gather the colours into a few groups."""
    g = np.sqrt(col)
    if g.std(0).max() < .035:
        return np.zeros(len(col), int), col.mean(0)[None]
    s = g[rng.integers(len(g), size=min(len(g), 4000))]
    c = s[[0]]
    while len(c) < most:
        d = ((s[:, None] - c[None]) ** 2).sum(-1).min(1)
        if d.max() < .003:
            break
        c = np.concatenate([c, s[[d.argmax()]]])
    for _ in range(6):
        l = ((s[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.stack([s[l == i].mean(0) if (l == i).any() else c[i] for i in range(len(c))])
    l = np.concatenate([((g[k:k + 20000, None] - c[None]) ** 2).sum(-1).argmin(1) for k in range(0, len(g), 20000)])
    return l, c ** 2
