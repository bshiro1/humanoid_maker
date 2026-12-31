"""Sews garments: recipe -> panels -> drape -> finishing -> item of the wardrobe.

    .venv/Scripts/python.exe tools/sew/make.py tshirt jeans          make items (data/outfit/items/<id>)
    ... make.py --list                                                all recipes
    ... make.py tshirt --redrape                                      do not use the stored drape
    ... make.py tshirt --quick                                        coarse cloth only, for trying sizes (about 4 times faster)
    ... make.py tshirt --sheet C:/tmp/t.jpg [--zoom "neck:.04,1.5,.02:.3"]   picture without Blender
    ... make.py tshirt --stages C:/tmp/s.jpg                          built / relaxed / fallen: where does a drape go wrong?
    ... make.py tshirt --out C:/tmp/items                             write somewhere else
The drape is stored in %TEMP%/humanoid_maker_sew and used again as long as sizes, cloth and grid of the recipe stay the same."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import pathlib
import pickle
import pkgutil
import subprocess
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
for p in (HERE.parents[1], HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from hm import geom, room  # noqa: E402
from sew import blocks, body, cloth, drape, families, finish, garment, item, recipes, view  # noqa: E402

VERSION = 4  # change when stored drapes must not be used any more


def load():
    for m in pkgutil.iter_modules(recipes.__path__):
        importlib.import_module("sew.recipes." + m.name)
    return families.RECIPES


def sew(r, quick=False, redrape=False, log=print):
    """The draped garment, and its finer version for small wrinkles (or None)."""
    who = body.get(r.who)
    t = time.time()
    G = garment.Garment(who)
    r.build(G)
    G.ready()
    sim = families.resolve(r.sim, who)
    key = hashlib.md5(repr((VERSION, r.who, quick, sorted(sim.items(), key=str), [(k, p.ids.shape, p.cloth, p.keep, p.form, p.mu, p.gap, p.rank, p.crumple) for k, p in G.panels.items()], G.pins)).encode() + np.round(G.X, 5).tobytes() + b"".join(np.round(np.broadcast_to(np.asarray(a, float), p.ids.shape + (2,) * (np.ndim(a) == 3)), 5).tobytes() for p in G.panels.values() for a in (p.Q, p.su, p.sv, p.stiff)) + repr([(a, b, np.round(q, 4).tolist(), np.round(r_, 4).tolist(), d) for a, q, b, r_, d in G.glue]).encode() + repr(G.hinges).encode()).hexdigest()[:12]
    f = body.CACHE / f"drape_{r.id}.pkl"
    if f.exists() and not redrape:
        z = pickle.loads(f.read_bytes())
        if z["key"] == key:
            G.__dict__.update({k: v for k, v in z["G"].items() if k != "lines"})
            log(f"  stored drape used, {time.time() - t:.0f} s")
            return G, z["fine"]
    log(f"  {len(G.panels)} panels, {len(G.X)} points, built in {time.time() - t:.0f} s")
    room.wait(6)
    a = {"levels": 0 if quick else 1, "log": log} | sim
    if quick:
        a["levels"] = 0
    wrinkles = a.pop("wrinkles", not quick)
    drape.fall(G, **a)
    G.X = np.array(G.X)
    fine = drape.finer(G, a, log=log) if wrinkles else None
    body.CACHE.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in G.__dict__.items() if k not in ("who", "lines")}
    for p in G.panels.values():
        p.meta.clear()
    f.write_bytes(pickle.dumps(dict(key=key, G=keep, fine=fine)))
    return G, fine


def make(id, quick=False, redrape=False, out=None, sheet=None, zoom=(), only=None, log=print):
    r = load()[id]
    log(f"{id}: {r.label}")
    t = time.time()
    G, fine = sew(r, quick, redrape, log)
    blocks.part_collars(G, fine)
    fin = finish.Finish(G, r.thick)
    if r.relief:
        fine = raise_cloth(fin, r.relief, fine)
    r.finish(fin)
    if sheet:
        pictures(fin, r, sheet, zoom)
    d = None
    if only != "picture":
        d = item.write(fin, r.info, None if out is None else pathlib.Path(out) / id, fine, log)
    log(f"  {id} done in {time.time() - t:.0f} s")
    return fin, d


def raise_cloth(fin, relief, fine):
    """Quilting: moves the draped cloth, and its finer version for the wrinkles, outwards."""
    G, up, k = fin.G, np.zeros(fin.n0), np.full(fin.n0, np.inf)
    for n, p in G.panels.items():
        h = relief(n, p.Q)
        if h is not None:
            np.minimum.at(k, p.ids.ravel(), np.asarray(h).ravel())
    up = np.where(np.isfinite(k), k, 0)
    fin.base = fin.base + fin.N * up[:, None]
    fin.P = [fin.base]
    fin._look()
    if fine is None:
        return None
    X, N, h = fine["X"].astype(float), geom.vertex_normals(fine["X"].astype(float), fine["F"]), np.full(len(fine["X"]), np.inf)
    for n, (a, b) in fine["span"].items():
        r, c = (2 * d - 1 for d in G.panels[n].ids.shape)
        v = relief(n, fine["Q"][a:b].reshape(r, c, 2)) if r * c == b - a else None
        if v is None:
            continue
        # which points of the mesh lie at these table places
        k = np.full(len(fine["Q"]), -1)
        k[fine["uvF"].ravel()] = fine["F"].ravel()
        i = k[a:b]
        np.minimum.at(h, i[i >= 0], np.asarray(v).ravel()[i >= 0])
    return fine | {"X": (X + N * np.where(np.isfinite(h), h, 0)[:, None]).astype(np.float32)}


def pictures(fin, r, path, zoom=(), views=None):
    M = item.compact(item.assemble(fin, [x["name"] for x in r.info["regions"]]))
    cols = []
    for x in r.info["regions"]:
        h = x.get("color", "#8a8f98")
        cols.append([(int(h[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)])
    low = r.slot in ("bottom",)
    v = [dict(view=a, name=a) for a in (views or ("front", "q", "back"))]
    for z in zoom:
        n, c, tall, *d = z.split(":")
        v.append(dict(name=n, center=[float(x) for x in c.split(",")], tall=float(tall), view=[float(x) for x in d[0].split(",")] if d else (.45, .2, .85)))
    H = fin.who.H
    y = M["X"][:, 1]
    view.sheet(fin.who, M["X"], M["F"], path, views=v, tall=float(np.ptp(y)) * 1.12, center=(0, float(y.min() + y.max()) / 2, 0), cols=3, size=(480, 560), face_color=np.array(cols)[M["region"]])


def stages(id, path, zoom=(), seconds=.8, log=print):
    """One row each: as built, after the pieces found their size (no gravity), after a short fall."""
    import cv2

    r = load()[id]
    who = body.get(r.who)
    G = garment.Garment(who)
    r.build(G), G.ready()
    F, a = G.faces()[0], families.resolve(r.sim, who)
    sim = cloth.Sim(G.springs(1), G.X, who, a.get("shoes", False), 1, under=a.get("under"))
    v = [dict(view=x, name=x) for x in ("front", "q", "back")]
    for z in zoom:
        n, c, tall, *d = z.split(":")
        v.append(dict(name=n, center=[float(x) for x in c.split(",")], tall=float(tall), view=[float(x) for x in d[0].split(",")] if d else (.45, .2, .85)))
    y, rows = G.X[:, 1], []
    for k, name in enumerate(("built", "relaxed", "fallen")):
        if k == 1:
            sim.relax(1000)
        if k == 2:
            log(f"  speed after {seconds} s: {sim.run(seconds, damp=4, wind=.1, phi=.1) * 1000:.0f} mm/s, {sim.report()}")
        view.sheet(who, sim.X if k else G.X, F, path, views=v, tall=float(np.ptp(y)) * 1.12, center=(0, float(y.min() + y.max()) / 2, 0), cols=len(v), size=(1400 // len(v), 1600 // len(v)), face_color=np.tile([.42, .45, .5], (len(F), 1)))
        im = cv2.imread(path)
        cv2.putText(im, name, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        rows.append(im)
    cv2.imwrite(path, np.vstack(rows))


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # logs of background jobs can be read while they run
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ids", nargs="*"), a.add_argument("--list", action="store_true"), a.add_argument("--quick", action="store_true"), a.add_argument("--redrape", action="store_true")
    a.add_argument("--sheet"), a.add_argument("--zoom", action="append", default=[]), a.add_argument("--out"), a.add_argument("--only", choices=["picture"]), a.add_argument("--jobs", type=int, default=1), a.add_argument("--stages")
    o = a.parse_args()
    R = load()
    if o.list or not o.ids:
        for k, r in R.items():
            print(f"{k:24} {r.slot:12} {r.who:8} {r.label}")
    elif o.stages:
        stages(o.ids[0], o.stages, o.zoom)
    elif o.jobs > 1 and len(o.ids) > 1:
        todo, run = list(o.ids), []
        flags = [x for x, y in (("--quick", o.quick), ("--redrape", o.redrape)) if y] + (["--out", o.out] if o.out else [])
        while todo or run:
            while todo and len(run) < min(o.jobs, 2):
                run.append(subprocess.Popen([sys.executable, __file__, todo.pop(0), *flags]))
            run = [p for p in run if p.poll() is None]
            time.sleep(.5)
    else:
        bad = []
        for i in o.ids:
            for tries in range(4):
                try:
                    make(i, o.quick, o.redrape, o.out, o.sheet if o.sheet is None or len(o.ids) == 1 else o.sheet.replace(".jpg", f"_{i}.jpg"), o.zoom, o.only)
                    break
                except MemoryError:  # the computer is shared: wait until others are done
                    print(f"  {i}: not enough memory, trying again in 30 s")
                    gc.collect(), time.sleep(30)
                except Exception:
                    if len(o.ids) == 1:
                        raise
                    traceback.print_exc(limit=-3)
                    bad.append(i)
                    break
        if bad:
            sys.exit("failed: " + " ".join(bad))
