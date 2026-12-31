"""Splits the squares of both sheets of a garment along the same diagonal: python tools/outfit_diagonals.py [--check] ids ...

A square of four points that do not lie in one plane has two shapes, one per diagonal. Every program splits it from its first corner. The lining of a cape and the inner sheet of a plate are the
squares of the outside turned over, so they started at another corner and were split the other way: in a twisted square the lining then stood in front of the cloth as a whole dark square.
Now both sheets take the diagonal that lies further out. Only the order of the corners changes. KEEP=<folder> stores the old faces."""
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm.outfit import coarse, library  # noqa: E402


def turned(V, F, side):
    """bool per square: it has to start one corner later. side: 1 or -1 per point, -1 on the sheet that faces the body."""
    four = (F[:, 2] != F[:, 3]) & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 3])
    P = V[F].astype(np.float64)
    n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    out = np.sign(side[F].sum(1) + .5)[:, None]
    rise = np.einsum("nd,nd->n", (P[:, 0] + P[:, 2] - P[:, 1] - P[:, 3]) / 2, n * out)  # how much further out the diagonal 0-2 lies than the other one
    return four & (rise < -2e-5)


def main(ids, check=False):
    for i in ids:
        item = library.item(i)
        side, mesh, said = coarse.sides(item), {k: np.array(v) for k, v in item.mesh.items()}, []
        for t in ("", "2", "3", "4"):
            if "F" + t not in mesh or mesh["F" + t].shape[1] != 4:
                continue
            k = turned(mesh["V"], mesh["F" + t], side)
            for a in ("F" + t, "uvF" + t):
                mesh[a][k] = np.roll(mesh[a][k], -1, axis=1)
            said.append(f"tier {t or 1}: {int(k.sum())} of {len(k)}")
        print(f"{i}: squares split the other way: {', '.join(said)}", flush=True)
        if not check:
            path = ROOT / "data" / "outfit" / "items" / i / "mesh.npz"
            if os.environ.get("KEEP"):
                os.makedirs(os.environ["KEEP"], exist_ok=True)
                np.savez_compressed(os.path.join(os.environ["KEEP"], i + ".npz"), **{k: v for k, v in item.mesh.items() if k.startswith(("F", "uvF"))})
            with open(str(path) + ".tmp", "wb") as f:
                np.savez_compressed(f, **mesh)
            os.replace(str(path) + ".tmp", path)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a[0] != "-"], "--check" in sys.argv)
