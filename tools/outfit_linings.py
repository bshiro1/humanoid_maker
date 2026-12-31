"""Takes away what comes out of a cape: python tools/outfit_linings.py [ids ...]

The lining of a pleated cape lies three millimetres behind the cloth. In a narrow pleat there is no room for that, and it stands in front of the next fold as a dark patch.
Such faces go, in the full version and in every light one; through the gap one sees the back of the cloth itself. Without ids: everything that has a lining of its own cloth (fit._lined)."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom  # noqa: E402
from hm.outfit import coarse, fit, library  # noqa: E402


def out_of_the_cloth(item, t):
    """bool per face of version t ("", "2", "3", "4"): lining that lies outside of the cloth."""
    z, V = item.mesh, item.V.astype(np.float64)
    F = geom.as_quads(z["F" + t].astype(np.int32))
    s = coarse.sides(item)
    inside = (s[F] < 0).all(1)
    n = geom.vertex_normals(V, item.F) * s[:, None]
    S = geom.Surface(V, F[(s[F] > 0).all(1)])
    P = np.concatenate([V[F], V[F].mean(1, keepdims=True), .5 * (V[F] + V[np.roll(F, 1, 1)])], 1)
    k = P.shape[1]
    tri, bary, _, at = S.closest(P.reshape(-1, 3), max_dist=.012)
    h = np.einsum("nd,nd->n", P.reshape(-1, 3) - at, geom.normalize(np.einsum("nk,nkd->nd", bary, n[S.T[np.maximum(tri, 0)]])))
    return inside & ((tri >= 0) & (h > -.0004)).reshape(-1, k).any(1)


def main(ids):
    ids = ids or [i for i, d in library.catalogue().items() if d.get("moves", "cloth") == "cloth" and len(d.get("regions") or []) > 1 and fit._lined(library.item(i)) is not None]
    for i in ids:
        it, said = library.item(i), []
        z = dict(np.load(it.folder / "mesh.npz"))
        for t in ("", "2", "3", "4"):
            if "F" + t in z:
                bad = out_of_the_cloth(it, t)
                said.append(f"{bad.sum()} of {len(bad)}")
                for k in ("F", "uvF", "region"):
                    z[k + t] = z[k + t][~bad]
        library.save(it.info, z)
        print(f"{i}: lining faces taken away at tiers 1-4: {', '.join(said)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
