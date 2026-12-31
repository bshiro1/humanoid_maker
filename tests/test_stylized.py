"""Tier 5, the low-poly character: python tests/test_stylized.py (about a minute, no Blender)"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hm import geom, room  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.stylized import crowd, few, scene  # noqa: E402

LOOK = {"identity.sex": "female", "top.item": "tshirt_vneck_blue", "bottom.item": "jeans", "shoes.item": "sneakers_low", "hair.style": "bob"}
FACES = ("jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight", "browInnerUp")


def person(seed=5, **p):
    return Character({"seed": seed, "params": {k.replace("__", "."): v for k, v in p.items()}})


def triangles(sc):
    F = sc.meshes[0].F
    return int((1 + (F[:, 2] != F[:, 3])).sum())


def test_one_mesh():
    """One mesh, one material, one picture, at most four bones, finite numbers, good normals."""
    sc = scene(person(**LOOK))
    assert len(sc.meshes) == 1 and len(sc.materials) == 1 and len(sc.textures) == 1
    M = sc.meshes[0]
    assert 300 <= triangles(sc) <= 3000 and triangles(sc) == sc.meta["low_poly"]["triangles"]
    assert np.isfinite(M.V).all() and np.isfinite(M.N).all() and np.abs(np.linalg.norm(M.N, axis=1) - 1).max() < 1e-3
    W = M.W.tocsr()
    assert np.diff(W.indptr).max() <= 4 and np.abs(np.asarray(W.sum(1)).ravel() - 1).max() < 1e-5
    assert M.uv.min() >= 0 and M.uv.max() <= 1 and M.F.min() >= 0 and M.F.max() < len(M.V)
    im = next(iter(sc.textures.values())) if isinstance(sc.textures, dict) else sc.textures[0]
    im = getattr(im, "data", getattr(im, "image", im))
    assert im.shape[:2] == (512, 512)
    a, b, c = (M.V[M.F[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert (area > 1e-9).mean() > .98


def test_height():
    """The skin without hair, hat and soles is exactly as tall as the person."""
    for p in ({"body.height": 158}, {"body.height": 192, "identity.sex": "male", "hat.item": "hat_top", "shoes.item": "boots_combat", "hair.style": "quiff"}):
        ch = Character({"seed": 3, "params": p})
        sc = scene(ch)
        m, top = sc.meta["low_poly"], float(ch.shape.V[:, 1].max())  # shape: with the feet as the shoe holds them
        assert abs(m["body_height"] - top) < .002, (m["body_height"], top)
        assert abs(sc.meshes[0].V[:, 1].min()) < .03 and 0 <= m["sole"] < .09
        assert sc.meshes[0].V[:, 1].max() >= m["body_height"] + m["sole"] - .012


def test_faces():
    """The face shapes have the usual names, blinking closes the eyes, and nothing else moves with them."""
    sc = scene(person(identity__sex="male", hair__style="buzz_cut", low_poly__attitude="neutral"))
    M = sc.meshes[0]
    assert set(FACES) <= set(M.morphs), sorted(M.morphs)
    for s in ("Left", "Right"):
        i, d = M.morphs["eyeBlink" + s]
        assert .004 < np.abs(d[:, 1]).max() < .08 and len(i) < 60
    i, d = M.morphs["jawOpen"]
    assert d[:, 1].min() < -.008 and M.V[i, 1].min() > .6 * M.V[:, 1].max()


def test_budgets():
    """Every budget from 300 to 3000 is kept, the crowd figure has the same bones and a painted face."""
    ch = person(**(LOOK | {"hat.item": "beanie", "back.item": "wings_feather"}))
    for n in (300, 700, 1200, 2000, 3000):
        sc = scene(ch, triangles=n)
        assert triangles(sc) <= n * 1.04 + 2, (n, triangles(sc))
        assert bool(sc.meshes[0].morphs) == (n >= 700)
        far = np.linalg.norm(np.ptp(sc.meshes[0].V, axis=0) - np.ptp(scene(ch, triangles=3000).meshes[0].V, axis=0)) if n == 300 else 0
        assert far < .30, far
    sc = crowd(ch)
    assert triangles(sc) <= 420 and len(sc.materials) == 1 and sc.meta["low_poly"]["crowd"]


def test_styles_and_outline():
    from hm.stylized.little import STYLES

    size = {}
    for s in STYLES:
        sc = scene(person(low_poly__style=s, dress__item="dress_leopard"))
        size[s] = sc.meta["low_poly"]["body_height"]
        assert triangles(sc) <= 2500, (s, triangles(sc))
    assert size["chibi"] < .8 * size["adventure"]
    a, b = scene(person()), scene(person(low_poly__outline=.5))
    assert triangles(b) > 1.6 * triangles(a)


def test_same_again():
    a, b = scene(person(11)).meshes[0], scene(person(11)).meshes[0]
    assert np.array_equal(a.V, b.V) and np.array_equal(a.F, b.F) and np.array_equal(a.uv, b.uv)


def test_all_clothes(step=9):
    """A slice of the wardrobe, every item with the plain body. `python tests/test_stylized.py all` takes every item (some minutes)."""
    from hm.outfit import library

    slots = {"one_piece": "dress", "outer": "jacket", "mid": "layer", "eyewear": "glasses", "head": "hat", "underwear_top": "undertop", "underwear_bottom": "underwear", "legwear": "tights"}
    bad, n = [], 0
    for i, name in enumerate(sorted(library.catalogue())):
        if i % step:
            continue
        it = library.item(name)
        slot = slots.get(it.slot, it.slot)
        try:
            ch = Character({"seed": i, "params": {slot + ".item": name, "low_poly.style": ("adventure", "heroic", "slim", "chibi", "blocky", "toy")[i // step % 6]}})
            sc = scene(ch)
        except Exception as e:  # noqa: BLE001
            bad.append((name, repr(e)[:160]))
            continue
        n += 1
        if triangles(sc) > 3000 or not np.isfinite(sc.meshes[0].V).all():
            bad.append((name, triangles(sc)))
    assert not bad, bad
    print(f"  {n} items")


def test_reducer():
    """The mesh reducer keeps the shape of a ball and never exceeds the target."""
    a = np.linspace(0, np.pi, 24)
    b = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    V = np.array([[np.sin(x) * np.cos(y), np.cos(x), np.sin(x) * np.sin(y)] for x in a for y in b])
    F = np.array([[i * 48 + j, i * 48 + (j + 1) % 48, (i + 1) * 48 + (j + 1) % 48, (i + 1) * 48 + j] for i in range(23) for j in range(48)])
    first, inv = few.weld(V)
    T = inv[geom.triangulate(F)[0]]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]
    P, t, _, _ = few.simplify(V[first], T, 120)
    r = np.linalg.norm(P[np.unique(t)], axis=1)
    assert 100 <= len(t) <= 120 and r.min() > .93 and r.max() < 1.12, (len(t), r.min(), r.max())


def test_nothing_lies_in_the_same_place():
    """Engines draw both sides: two faces in one place flicker (hats and capes had an inside there). And a shirt does not hang out below dungarees."""
    sc = scene(person(9, identity__sex="male", hat__item="helmet_army", back__item="cape_fur", dress__item="overalls_denim", top__item="dress_shirt"))
    M = sc.meshes[0]
    V = np.round(np.asarray(M.V) / 1e-4).astype(np.int64)
    c = V[M.F].sum(1)
    n = np.unique(c, axis=0, return_counts=True)[1]
    assert (n > 1).sum() < 6, (n > 1).sum()
    from hm.stylized.figure import Figure

    f = Figure(person(9, dress__item="overalls_denim", top__item="dress_shirt")).build()
    assert not any(g.skirt for g in f.dress.cloth if g.slot == "top")


def test_speed():
    """A whole new person under a second once the program is warm (processor busy with other work: be generous)."""
    p = [LOOK, {"identity.sex": "male", "dress.item": "suit_black", "shoes.item": "shoes_oxford", "hair.style": "side_part"}]
    for q in p:
        scene(Character({"seed": 1, "params": q}))
    t = []
    for i in range(6):
        ch = Character({"seed": 40 + i // 2, "params": p[i % 2] | {"body.height": 160 + 4 * i}})
        ch.shape
        a = time.perf_counter()
        scene(ch)
        t.append(time.perf_counter() - a)
    print("  seconds:", " ".join(f"{x:.2f}" for x in t))
    assert min(t) < 1.5, t


if __name__ == "__main__":
    room.wait(4)
    if "all" in sys.argv:
        test_all_clothes(1)
        sys.exit()
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            t0 = time.time()
            f()
            print(f"ok {name} {time.time() - t0:.1f} s", flush=True)
