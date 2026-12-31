"""A sound level 4 for things made of many loose parts: outfit_share.py pistol rifle backpack_space [--want 2600]
A simplifier that spends its triangles over the whole thing folds the big plain boxes away first (they cost little) and keeps the small dense parts: a gun or a
space pack was a handful of splinters at level 4. Where level 3 is light enough it serves for level 4 too. Else every loose part gets its share by size: parts that are
cheap at level 3 stay as they are, dense ones (slats, rails, hoses) are simplified one by one."""
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hm import geom, lod  # noqa: E402
from hm.outfit import library  # noqa: E402


def tris(F):
    F = geom.as_quads(F)
    return int(2 * len(F) - geom.is_tri(F).sum())


def share(id, want=2600):
    it = library.item(id)
    m, V = dict(it.mesh), it.V.astype(np.float64)
    a, was = tris(m["F3"]), tris(m["F4"]) if "F4" in m else 0

    def area(G):
        t = geom.triangulate(G)[0]
        return float(np.linalg.norm(np.cross(V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]]), axis=1).sum() / 2)

    F, U, R = geom.as_quads(m["F3"]), geom.as_quads(m["uvF3"]), m["region3"]
    if a > want * 1.1:
        n, lab = connected_components(coo_matrix((np.ones(3 * len(m["F"])), (geom.as_quads(m["F"])[:, [0, 1, 2]].ravel(), geom.as_quads(m["F"])[:, [1, 2, 0]].ravel())), (len(V), len(V))), directed=False)
        T, of = geom.triangulate(F)
        A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
        l, c, w = lab[T[:, 0]], np.bincount(lab[T[:, 0]], minlength=n), np.bincount(lab[T[:, 0]], weights=A, minlength=n)
        s = np.where(c > 0, np.maximum(w, 1e-9) ** .5, 0)
        goal, left = np.zeros(n), float(want)
        for _ in range(8):  # what cheap parts do not need goes to the dense ones
            open_ = (goal < c) & (c > 0)
            if left < 1 or not open_.any():
                break
            goal[open_] += left * s[open_] / s[open_].sum()
            goal = np.minimum(goal, c)
            left = want - goal.sum()
        out, f4, u4, r4 = [], geom.as_quads(m["F4"]), geom.as_quads(m["uvF4"]), m["region4"]
        for k in np.nonzero(c)[0]:
            q = lab[F[:, 0]] == k
            f, u, r = F[q], U[q], R[q]
            if goal[k] < .9 * c[k]:
                q4 = lab[f4[:, 0]] == k  # what level 4 had of this part, if it still has its shape
                if q4.any() and tris(f4[q4]) < .6 * c[k] and area(f4[q4]) > .8 * w[k]:
                    out.append((f4[q4], u4[q4], r4[q4]))
                    continue
                L = lod.simplify(V, f, m["uv"], u, target=max(int(goal[k]), 12), fmat=r if r.max() else None, total=True, border_weight=1.5)
                f, u, r = geom.as_quads(L.vertices[L.F]), geom.as_quads(L.uvs[L.uvF]), r[L.face_source]
            out.append((f, u, r))
        F, U, R = (np.concatenate(x) for x in zip(*out))
    m["F4"], m["uvF4"], m["region4"] = F.astype(np.int32), U.astype(np.int32), np.asarray(R, np.uint8)
    f = library.ITEMS / id / "mesh.npz"
    q = f.with_name("mesh.tmp.npz")
    np.savez_compressed(q, **m)
    os.replace(q, f)
    print(id, "level 3", a, "| level 4 was", was, "now", tris(F), flush=True)


if __name__ == "__main__":
    w = int(sys.argv[sys.argv.index("--want") + 1]) if "--want" in sys.argv else 2600
    for i in [x for x in sys.argv[1:] if not x.startswith("--") and not x.isdigit()]:
        share(i, w)
