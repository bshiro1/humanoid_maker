"""Capes and their light versions: python tools/outfit_capes.py [ids ...]     (without ids: cape_red cape_travel cape_fur)

The cloth of a cape is a net of columns and rows (tools/outfit_gear.py, cape). A light version made by dropping points anywhere frays the hem and opens slits between cloth and lining. Here it keeps
whole columns and rows, those that hold the folds best; the lining has the same ones, turned over, and shares the points of the rim, so that hem and sides are closed."""
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import outfit_gear  # noqa: E402, F401
from outfit_things import make  # noqa: E402

from hm.outfit import library  # noqa: E402

NU, NV = 121, 92  # columns and rows of the net
SIZE = {2: (61, 34), 3: (45, 17), 4: (27, 9)}  # how many of them stay


def best(P, n, always=()):
    """n of the lines P (lines, points, 3) that hold the shape best: the one farthest from the straight way between its kept neighbours comes next."""
    on = sorted({0, len(P) - 1, *always})
    while len(on) < n:
        x = np.arange(len(P))
        k = np.clip(np.searchsorted(on, x, side="right") - 1, 0, len(on) - 2)
        a, b = np.array(on)[k], np.array(on)[k + 1]
        t = ((x - a) / (b - a))[:, None, None]
        e = np.sqrt((((1 - t) * P[a] + t * P[b] - P) ** 2).sum(-1)).mean(1) + 2e-5 * np.minimum(x - a, b - x)
        e[on] = -1
        on = sorted([*on, int(e.argmax())])
    return np.array(on)


def light(id):
    it = library.item(id)
    z, n = dict(it.mesh), NU * NV
    V, F, U, r = it.V.astype(np.float64), it.F, it.uvF, it.region
    i, j = np.meshgrid(np.arange(NU - 1), np.arange(NV - 1), indexing="ij")
    a = (i * NV + j).ravel()
    want = {tuple(sorted(q)): k for k, q in enumerate(np.stack([a, a + NV, a + NV + 1, a + 1], 1).tolist())}
    own = [k for k, q in enumerate(r.tolist()) if q == 0]
    face = np.full(len(want), -1)  # which face of the mesh every square of the net is
    for k in own:
        c = want.get(tuple(sorted(F[k].tolist())))
        if c is not None:
            face[c] = k
    assert (face >= 0).all(), f"{id}: the cloth is not the net any more"
    lin = np.nonzero(r == 1)[0]  # the lining: the same squares in the same order, turned over
    inner = np.unique(F[lin])
    assert len(inner) == n and len(lin) == len(want) and np.linalg.norm(V[inner] - V[:n], axis=1).max() < .02, (id, len(inner), len(lin))
    back = {tuple(sorted(F[k].tolist())): k for k in lin.tolist()}
    G, uvo = V[:n].reshape(NU, NV, 3), lambda k, v: U[k][F[k].tolist().index(v)]
    isl = np.zeros(len(it.uv), int)
    cut = [x for x in range(1, NV - 1) if uvo(face[x - 1], x) != uvo(face[x], x)]  # where the picture was cut in two
    cutu = [x for x in range(1, NU - 1) if uvo(face[(x - 1) * (NV - 1)], x * NV) != uvo(face[x * (NV - 1)], x * NV)]
    for t, (nu, nv) in SIZE.items():
        cu, cv = best(G[:, NV // 3::6], nu, cutu), best(np.swapaxes(G, 0, 1)[:, ::5], nv, cut)
        f, u, g = [], [], []
        for a0, a1 in zip(cu[:-1], cu[1:]):
            for b0, b1 in zip(cv[:-1], cv[1:]):
                at = [(a0, b0, a0, b0), (a1, b0, a1 - 1, b0), (a1, b1, a1 - 1, b1 - 1), (a0, b1, a0, b1 - 1)]  # corner of the big square, and the small one that lies in it there
                c = [x * NV + y for x, y, _, _ in at]
                k = [face[x * (NV - 1) + y] for _, _, x, y in at]
                f.append(c), u.append([uvo(k_, c_) for k_, c_ in zip(k, c)]), g.append(0)
                k = [back[tuple(sorted(inner[F[k_]].tolist()))] for k_ in k]
                rim = lambda x, y: x in (0, NU - 1) or y in (0, NV - 1)
                f.append([c_ if rim(x, y) else inner[c_] for c_, (x, y, _, _) in zip(c, at)][::-1]), u.append([uvo(k_, inner[c_]) for k_, c_ in zip(k, c)][::-1]), g.append(1)
        old = it.lod(t)
        k = old[2] > 1  # collar, clasps and chain
        z |= {f"F{t}": np.concatenate([np.array(f), old[0][k]]).astype(np.int32), f"uvF{t}": np.concatenate([np.array(u), old[1][k]]).astype(np.int32), f"region{t}": np.concatenate([np.array(g), old[2][k]]).astype(np.uint8)}
    g = it.folder / "mesh.npz"
    q = g.with_name("mesh.tmp.npz")
    np.savez_compressed(q, **z)
    os.replace(q, g)
    tris = lambda F: len(F) + int((F[:, 3] != F[:, 2]).sum())
    print(id, {t: tris(z[f"F{t}"]) for t in SIZE}, flush=True)


if __name__ == "__main__":
    for i in [a for a in sys.argv[1:] if not a.startswith("--")] or ["cape_red", "cape_travel", "cape_fur"]:
        if "--light" not in sys.argv:
            make(i)
        light(i)
