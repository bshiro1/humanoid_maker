"""Takes points and dents out of the shape of an imported garment: python tools/outfit_soften.py top_bodice

Every place is a ball (middle, radius in metres, rounds) on the body the garment was fitted to; inside it the cloth is smoothed, softly fading out to its edge, and never closer to that body
than it was at its closest. Run it again after an import of one of these garments (tools/outfit_import.py), not twice on the same one."""
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom  # noqa: E402
from hm.outfit import fit, library  # noqa: E402

PLACES = {
    "top_bodice": [((.0785, 1.202, .165), .068, 60), ((-.0775, 1.202, .165), .068, 60)],  # a point on each cup: one round line
}


def soften(id):
    it = library.Item(json.loads((library.ITEMS / id / "item.json").read_text(encoding="utf8")))
    if it.info.get("softened"):
        return print(id, "is done already")
    V0 = it.V.astype(np.float64)
    V, A = V0.copy(), fit.links(it)
    for mid, radius, rounds in PLACES[id]:
        d = np.linalg.norm(V0 - np.array(mid), axis=1) / radius
        w = np.clip(1 - d, 0, 1)
        w = (w * w * (3 - 2 * w))[:, None]
        w = np.minimum(1, 1.8 * w)
        for _ in range(rounds):
            V += .6 * w * (A @ V - V)
    # smoothing makes a dome lower: pushed out again as one piece, so that the cup keeps its room
    N = geom.vertex_normals(V, it.F)
    for mid, radius, _ in PLACES[id]:
        d = np.linalg.norm(V0 - np.array(mid), axis=1) / radius
        k = d < .8
        low = np.percentile(np.einsum("nd,nd->n", V0[k] - V[k], N[k]), 60)
        V += np.clip(low, 0, .006) * (np.clip(1.15 - d, 0, 1) ** .5 * (d < 1.15))[:, None] * N
    move = np.linalg.norm(V - V0, axis=1)
    m = dict(it.mesh) | {"V": V.astype(np.float32)}
    f = it.folder / "mesh.npz"
    q = f.with_name("mesh.tmp.npz")
    np.savez_compressed(q, **m)
    os.replace(q, f)
    info = json.loads((it.folder / "item.json").read_text(encoding="utf8")) | {"softened": True}
    q = it.folder / "item.json.tmp"
    q.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf8")
    os.replace(q, it.folder / "item.json")
    print(id, f"moved {int((move > 2e-4).sum())} points, at most {move.max() * 1000:.1f} mm")


if __name__ == "__main__":
    for i in sys.argv[1:]:
        soften(i)
