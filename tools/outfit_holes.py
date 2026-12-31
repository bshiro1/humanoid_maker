"""Finds holes in the light versions (tiers 3 and 4) of garments and closes them: python tools/outfit_holes.py [ids|slot:outer ...] [--check]

What nobody sees is left out of a light version: the coat under the flap of its pocket. With few triangles the flap ends a little earlier than in the full mesh, and one looks through the
coat beside it. The full mesh and the light one are looked at from 8 sides; where the light one lies more than 2.5 cm behind, the triangles of tier 2 (or of the full mesh) of that spot are
put in. Run tools/outfit_relief.py again for things with "crisp"."""
import json
import os
import pathlib
import sys
import time

import numpy as np
from scipy import ndimage as nd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom, lod  # noqa: E402
from hm.outfit import library  # noqa: E402

STEP, DEEP, SMALLEST = .004, .025, 9  # metres between two rays, metres behind the full mesh, rays
MOST = {3: 500, 4: 220}  # triangles that one version may gain


def rays(V, a):
    """Parallel rays from angle a (0 = front): places, direction, shape."""
    z, x = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
    u, y = V @ x, V[:, 1]
    U, Y = np.meshgrid(np.arange(u.min(), u.max() + STEP, STEP), np.arange(y.min(), y.max() + STEP, STEP))
    far = (V @ z).max() + .05
    return U.ravel()[:, None] * x + Y.ravel()[:, None] * np.array([0, 1.0, 0]) + far * z, -z, U.shape


def depth(S, P, d):
    t, tri = S.raycast(P, np.tile(d, (len(P), 1)), 1e-6, 5.0)
    return np.where(tri < 0, 9.0, t), tri


def holes(it, tiers):
    """tier -> set of places (n, 3) on the full mesh that can be seen through, and how many spots."""
    V = it.V.astype(np.float64)
    full = geom.Surface(V, it.F)
    light = {t: geom.Surface(V, it.lod(t)[0]) for t in tiers}
    out = {t: [] for t in tiers}
    n = dict.fromkeys(tiers, 0)
    for a in np.arange(8) * np.pi / 4:
        P, d, shape = rays(V, a)
        D = depth(full, P, d)[0].reshape(shape)
        even = (nd.maximum_filter(D, 5) - nd.minimum_filter(D, 5) < .02) & (D < 8)
        for t in tiers:
            L = depth(light[t], P, d)[0].reshape(shape)
            lab, k = nd.label(even & (L - D > DEEP))
            size = np.bincount(lab.ravel(), minlength=k + 1)
            size[0] = 0
            big = size[lab] >= SMALLEST
            if big.any():
                n[t] += int((size >= SMALLEST).sum())
                i = np.nonzero((nd.binary_dilation(big, iterations=2) & even).ravel())[0]
                out[t].append(P[i] + d * D.ravel()[i][:, None])
    return {t: np.concatenate(x) if x else np.zeros((0, 3)) for t, x in out.items()}, n


def cuffs(id, wrist=.36, deep=.009, tiers=(2, 3, 4)):
    """--cuffs: a sleeve that runs under its own turned-back cuff. Nobody sees it there, but its long triangles, one corner at the hem and two above the cuff, cut through the cuff like red
    teeth. So the sleeve ends `deep` metres under the rim of the cuff: what lies lower goes, the corners of what crosses the rim move up along the cloth. wrist: metres from the middle of
    the body where to look for cuffs (arms held out). The cloth of the cuff is a region of its own (dye 2)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    from hm.outfit import coarse

    it = library.Item(json.loads((library.ITEMS / id / "item.json").read_text(encoding="utf8")))
    k, V, uv, m, note = coarse.folds(it)[0], it.V.astype(np.float64), it.uv.astype(np.float64), dict(it.mesh), []
    X, nv = np.abs(V[:, 0]), len(V)
    main = it.region == 0
    E = geom.unique_edges(it.F[main])[0]
    E = E[(E[:, 0] != E[:, 1]) & (X[E] > wrist - .06).all(1)]
    L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    G = coo_matrix((L, (E[:, 0], E[:, 1])), shape=(nv, nv)).tocsr()
    free = (k[E] < .3).all(1)
    lab = connected_components(coo_matrix((L[free], (E[free, 0], E[free, 1])), shape=(nv, nv)), directed=False)[1]
    ids = np.unique(E)
    top = np.zeros(nv, bool)  # the sleeve above the cuff: what hangs together with the elbow
    for s in (-1, 1):
        i = ids[(np.sign(V[ids, 0]) == s) & (k[ids] < .3)]
        if len(i):
            top |= (lab == np.bincount(lab[i[X[i] < X[i].min() + .03]]).argmax()) & (np.sign(V[:, 0]) == s) & (X > wrist - .06)
    far, back, _ = dijkstra(G, directed=False, indices=np.nonzero(top)[0], min_only=True, return_predecessors=True, limit=.5)
    low = np.zeros(nv, bool)
    low[ids] = ~top[ids] & (X[ids] > wrist) & np.isfinite(far[ids])
    n = lambda F: len(F) + int((F[:, 3] != F[:, 2]).sum())
    c, u = it.F[main].ravel(), it.uvF[main].ravel()
    o = np.argsort(c, kind="stable")
    first = np.searchsorted(c[o], np.arange(nv + 1))
    to = np.arange(nv)
    for i in np.nonzero(low)[0]:
        j = i
        while back[j] >= 0 and far[j] > deep and far[back[j]] >= .5 * deep:
            j = back[j]
        to[i] = j
    for t in tiers:
        if f"F{t}" not in it.mesh:
            continue
        F, U, r = (x.copy() for x in it.lod(t))
        old, sleeve = n(F), r == 0
        gone = sleeve & (low[F] & (far[F] > deep)).all(1)
        cross = sleeve & low[F].any(1) & ~gone
        q = cross[:, None] & (to[F] != F)
        for f, s in zip(*np.nonzero(q)):
            j = to[F[f, s]]
            can = np.unique(u[o[first[j]:first[j + 1]]])
            U[f, s] = can[np.linalg.norm(uv[can] - uv[U[f, s]], axis=1).argmin()]
        F = np.where(q, to[F], F)
        for a in range(3):  # a square that lost a side becomes a triangle
            x = (F[:, a] == F[:, a + 1]) & (F[:, 2] != F[:, 3])
            F[x, a:3], U[x, a:3] = F[x, a + 1:], U[x, a + 1:]
        x = (F[:, 3] == F[:, 0]) & (F[:, 2] != F[:, 3])
        F[x, 3], U[x, 3] = F[x, 2], U[x, 2]
        s = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]) & ~gone
        note.append(f"tier {t}: {old} triangles, {int(gone.sum())} under the cuffs gone, {int(q.any(1).sum())} shortened -> {n(F[s])}")
        m |= {f"F{t}": F[s].astype(np.int32), f"uvF{t}": U[s].astype(np.int32), f"region{t}": r[s].astype(np.uint8)}
    g = it.folder / "mesh.npz"
    q = g.with_name("mesh.tmp.npz")
    np.savez_compressed(q, **m)
    os.replace(q, g)
    print(id, "; ".join(note) or "nothing to do", flush=True)


def one(id, check=False):
    t0 = time.time()
    it = library.Item(json.loads((library.ITEMS / id / "item.json").read_text(encoding="utf8")))
    tiers = [t for t in (3, 4) if f"F{t}" in it.mesh]
    if it.moves != "cloth" or not tiers or "alpha" in it.info.get("maps", {}):
        return
    H, n = holes(it, tiers)
    note, m = [], dict(it.mesh)
    for t in tiers:
        if not len(H[t]):
            continue
        note.append(f"tier {t}: {n[t]} holes at " + " ".join(str(tuple(p)) for p in np.unique((H[t] * 10).round() / 10, axis=0)[:3].round(1).tolist()))
        if check:
            continue
        F, U, r = it.lod(2)
        S = geom.Surface(it.V.astype(np.float64), F)
        T, src = geom.triangulate(F)
        tri, _, dist, _ = S.closest(H[t])
        if np.mean(dist > .012) > .1:  # tier 2 is open there as well
            F, U, r = it.F, it.uvF, it.region
            S = geom.Surface(it.V.astype(np.float64), F)
            T, src = geom.triangulate(F)
            tri = S.closest(H[t])[0]
        f = np.unique(src[tri])
        have = {tuple(sorted(x)) for x in np.asarray(it.lod(t)[0]).tolist()}
        f = np.array([i for i in f if tuple(sorted(F[i].tolist())) not in have], int)
        add = len(f) + int((F[f][:, 3] != F[f][:, 2]).sum()) if len(f) else 0
        if not add or add > MOST[t]:
            note[-1] += f", NOT closed ({add} triangles)"
            continue
        a, b, c = it.lod(t)
        m |= {f"F{t}": np.concatenate([a, F[f]]).astype(np.int32), f"uvF{t}": np.concatenate([b, U[f]]).astype(np.int32), f"region{t}": np.concatenate([c, r[f]]).astype(np.uint8)}
        note[-1] += f", closed with {add} triangles"
    if note and not check:
        g = it.folder / "mesh.npz"
        if os.environ.get("KEEP"):
            q = pathlib.Path(os.environ["KEEP"]) / f"{id}_holes.npz"
            if not q.exists():
                np.savez_compressed(q, **{k: v for k, v in it.mesh.items() if k[-1] in "34" and k[0] in "Fur"})
        q = g.with_name("mesh.tmp.npz")
        np.savez_compressed(q, **m)
        os.replace(q, g)
    if note:
        print(id, "|", "; ".join(note), f"{time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    a, cat = [x for x in sys.argv[1:] if not x.startswith("--")], library.catalogue()
    ids = [i for x in a for i in ([k for k, d in cat.items() if d["slot"] == x[5:]] if x.startswith("slot:") else [x])] or sorted(cat)
    for i in ids:
        try:
            cuffs(i) if "--cuffs" in sys.argv else one(i, "--check" in sys.argv)
        except Exception as e:  # noqa: BLE001
            print(i, "failed:", type(e).__name__, e, flush=True)
    print("DONE", flush=True)
