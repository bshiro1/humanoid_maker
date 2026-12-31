"""Relief pictures for the light versions (tiers 3 and 4) of modelled and imported things: python tools/outfit_relief.py ids|slot:armor ... [--off]

The few triangles get the shading of the full mesh and of its own relief picture, as sewn garments always had it (tools/sew/item.py). Without it rolled edges, hoops and rivets
turn into flat facets and black dashes. The normals of both meshes are split where a thin edge turns over (hm.outfit.crisp), item.json says so with "crisp": true. --off takes them away again."""
import json
import os
import pathlib
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import bake, geom  # noqa: E402
from hm.outfit import crisp, library  # noqa: E402

SIZES = {3: 1024, 4: 512}


def corners(V, F, uv, uvF):
    used, inv = np.unique(F, return_inverse=True)
    v, f, _ = crisp(V[used].astype(np.float32), inv.reshape(F.shape).astype(np.int32), used)
    return bake.Corners(v, f, uv, uvF)


def relief(it, tier, detail, high):
    F, uvF, _ = it.lod(tier)
    n, m = bake.rebase_normals(high, corners(it.V, F, it.uv, uvF), SIZES[tier], detail=detail)
    bad = m & (n[..., 2] < 172)  # more than 70 degrees off: an edge the light version does not have, not a relief
    if bad.any():
        w = np.clip(1.6 * gaussian_filter(binary_dilation(bad, iterations=1).astype(np.float32), 1.2), 0, 1)[..., None]
        v = geom.normalize((n.astype(np.float32) - 128) / 127.5 * (1 - w) + np.array([0, 0, 1.0], np.float32) * w)
        n = np.clip(v * 127.5 + 128.5, 0, 255).astype(np.uint8)
    return bake.pad(n, m), float(bad.sum() / max(m.sum(), 1))


def one(id, off=False):
    t0 = time.time()
    it = library.Item(json.loads((library.ITEMS / id / "item.json").read_text(encoding="utf8")))
    if "lead" in it.mesh:
        return print(id, "is sewn and has its own")
    info, maps = dict(it.info), dict(it.info.get("maps", {}))
    for t in SIZES:
        maps.pop(f"normal{t}", None)
    info.pop("crisp", None)
    share = {}
    if not off:
        high = corners(it.V, it.F, it.uv, it.uvF)
        for t in SIZES:
            if not any(f"F{k}" in it.mesh for k in range(t, 1, -1)):
                continue
            n, share[t] = relief(it, t, it.picture("normal"), high)
            q = it.folder / f"normal{t}.tmp.png"
            Image.fromarray(n).save(q, optimize=True)
            os.replace(q, it.folder / f"normal{t}.png")
            maps[f"normal{t}"] = f"normal{t}.png"
        info["crisp"] = True
    info["maps"] = maps
    q = it.folder / "item.json.tmp"
    q.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf8")
    os.replace(q, it.folder / "item.json")
    if off:
        for t in SIZES:
            (it.folder / f"normal{t}.png").unlink(missing_ok=True)
    print(id, {t: round(100 * s, 1) for t, s in share.items()}, "% flattened,", f"{time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    a, cat = [x for x in sys.argv[1:] if not x.startswith("--")], library.catalogue()
    for x in a:
        for i in [k for k, d in cat.items() if d["slot"] == x[5:]] if x.startswith("slot:") else [x]:
            try:
                one(i, "--off" in sys.argv)
            except Exception as e:  # noqa: BLE001
                print(i, "FAILED", repr(e)[:200], flush=True)
