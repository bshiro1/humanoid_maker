"""Clothes: fit on different bodies, layers, hidden skin, layouts, licences.

python tests/test_outfit.py               quick: a dozen items on four bodies
python tests/test_outfit.py all [0/2]     the audit: every item on six bodies (or part 0 of 2), prints a table of everything suspicious
"""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import geom  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.outfit import fabric, fit, library, looks, wear  # noqa: E402

BODIES = {
    "woman": {"identity.sex": 0}, "man": {"identity.sex": 1}, "heavy woman": {"identity.sex": 0, "body.bmi": 36}, "strong man": {"identity.sex": 1, "body.bmi": 27, "body.muscle": 1.2},
    "thin tall man": {"identity.sex": 1, "body.bmi": 17.5, "body.height": 201}, "short old woman": {"identity.sex": 0, "body.height": 149, "identity.age": 82, "body.bmi": 27},
}
LICENCES = ("cc0", "cc-0", "cc by", "cc-by", "apache", "mit", "bsd", "public domain", "ofl", "self-made", "own work")
BUDGET = {1: 95000, 2: 95000, 3: 9000, 4: 3000}
_ch = {}


def body(name):
    if name not in _ch:
        ch = Character({"seed": 7, "params": BODIES[name]})
        V = ch.shape.V.astype(np.float64)
        F = fit.skin()[0]
        _ch[name] = ch, V, geom.Surface(V, F), geom.vertex_normals(V, F)
    return _ch[name]


def depth(name, X):
    """Metres above the skin (negative = inside) for points near the skin."""
    _, V, S, N = body(name)
    tri, bary, dist, pts = S.closest(np.asarray(X, np.float64), max_dist=.08)
    ok = tri >= 0
    n = geom.normalize(np.einsum("nk,nkd->nd", bary[ok], N[S.T[tri[ok]]]))
    return np.einsum("nd,nd->n", np.asarray(X, np.float64)[ok] - pts[ok], n)


def style(slot, layer=None):
    return {"slot": slot, "layer": library.SLOTS[slot][1] if layer is None else layer}


def put_on(name, ids):
    ch = body(name)[0]
    items = [library.item(i) for i in ids]
    return fit.dress(ch, [(it, style(it.slot, it.info.get("layer"))) for it in items])


def layout_error(it):
    """How far the unwrapped cloth is from its true size: share of the area that is stretched by more than 25 %."""
    F, uvF, _ = it.lod(1)
    T, _ = geom.triangulate(F)
    U, _ = geom.triangulate(uvF)
    e1, e2 = it.V[T[:, 1]] - it.V[T[:, 0]], it.V[T[:, 2]] - it.V[T[:, 0]]
    A = .5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    a, b = it.uv[U[:, 1]] - it.uv[U[:, 0]], it.uv[U[:, 2]] - it.uv[U[:, 0]]
    B = .5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * it.metres ** 2
    k = np.sqrt(B / np.maximum(A, 1e-12))
    return float(A[(k < .8) | (k > 1.25)].sum() / A.sum()), float(np.median(k))


def audit(it, bodies=BODIES, tiers=(1, 2, 3, 4)):
    """List of complaints about one item."""
    out = []
    i = it.info
    if it.slot not in library.SLOTS:
        return [f"unknown slot {it.slot}"]
    if not any(str(i.get("licence", "")).lower().startswith(x) for x in LICENCES):
        out.append(f"licence '{i.get('licence', '')}'")
    for r in it.regions:
        if r.get("fabric") and r["fabric"] not in fabric.table():
            out.append(f"unknown fabric {r['fabric']}")
    last = 1e9
    for t in tiers:
        F, uvF, reg = it.lod(t)
        n = len(geom.triangulate(F)[0])
        if n > BUDGET[t] or n < 8 or n > last:
            out.append(f"tier {t}: {n} triangles")
        if len(F) != len(uvF) or len(F) != len(reg) or F.max() >= len(it.V) or uvF.max() >= len(it.uv):
            out.append(f"tier {t}: broken indices")
        last = n
    if not np.isfinite(it.V).all() or it.uv.min() < -.01 or it.uv.max() > 1.01:
        out.append("points or layout out of range")
    bad, med = layout_error(it)
    jewel = it.slot in ("necklace", "bracelet", "earrings", "ring", "piercing", "belt", "back", "neckwear", "socks")  # chains, straps and beads have no pattern that could stretch
    painted = it.picture("color") is not None  # its pattern is part of the picture, only the fine weave follows the layout
    if it.moves == "cloth" and not jewel and (bad > (.75 if painted or it.slot == "head" else .35) or not .7 < med < 1.45):
        out.append(f"layout: {bad:.0%} stretched, median {med:.2f}")
    if it.folder.exists():
        mb = sum(f.stat().st_size for f in it.folder.iterdir()) / 2**20
        if mb > 12:
            out.append(f"{mb:.0f} MB")
        if not (it.folder / "thumb.jpg").exists():
            out.append("no thumbnail")
    if it.slot in ("held", "held_left"):
        return out
    for name in bodies:
        try:
            p = put_on(name, [it.id])[0]
        except Exception as e:
            out.append(f"{name}: {type(e).__name__} {e}")
            continue
        used = np.unique(it.F)
        h = depth(name, p.V[used])
        if not np.isfinite(p.V).all():
            out.append(f"{name}: not finite")
        limit = {"cloth": -.0004}.get(it.moves, -.004)
        share = float((h < limit).mean()) if len(h) else 0
        few = .02 if it.slot in ("back", "belt") else .004  # hard pouches and packs press into the clothes below them
        if share > (few if it.moves == "cloth" else .10) and i.get("push", True):  # push false: roots of horns and the like belong inside
            out.append(f"{name}: {share:.1%} inside the skin, deepest {h.min() * 1000:.1f} mm")
        if it.moves == "cloth" and it.slot not in ("back", "shoes"):  # does the shape survive? edges must not explode
            T, _ = geom.triangulate(it.F)
            e = lambda X: np.linalg.norm(X[T[:, 0]] - X[T[:, 1]], axis=1)
            k = e(p.V) / np.maximum(e(it.V), 1e-4)
            if np.percentile(k, 99.5) > 3.2 + (1.2 if "heavy" in name else 0):
                out.append(f"{name}: torn, edges {np.percentile(k, 99.5):.1f} times longer")
    return out


# ---------------------------------------------------------------- quick tests
def test_catalogue():
    C = library.catalogue()
    assert len(C) > 5
    for slot in ("top", "bottom", "shoes"):
        assert any(library.item(i).slot == slot for i in C), slot


def test_fit():
    rnd = np.random.default_rng(1)
    ids = sorted(library.catalogue())
    pick = [i for i in ("trunks", "briefs", "bandeau", "tshirt", "jeans", "tshirt_basic_old", "jeans_belted") if i in ids] + list(rnd.choice(ids, min(6, len(ids)), replace=False))
    for i in dict.fromkeys(pick):
        bad = [m for m in audit(library.item(i), {k: BODIES[k] for k in ("woman", "man", "heavy woman", "strong man")}) if "inside" in m or "torn" in m or "broken" in m or "Error" in m]
        assert not bad, (i, bad)


def test_layers():
    """Outer things stay outside of inner things."""
    ids = library.catalogue()
    inner = "tshirt" if "tshirt" in ids else "tshirt_basic_old"
    bottom = "jeans" if "jeans" in ids else "jeans_belted"
    for name in ("woman", "strong man"):
        P = {p.item.id: p for p in put_on(name, [inner, bottom, "field_jacket"])}
        a, b = P[inner], P["field_jacket"]
        S = geom.Surface(a.V, a.item.F)
        N = geom.vertex_normals(a.V, a.item.F)
        tri, bary, dist, pts = S.closest(b.V, max_dist=.01)
        ok = tri >= 0
        n = geom.normalize(np.einsum("nk,nkd->nd", bary[ok], N[S.T[tri[ok]]]))
        h = np.einsum("nd,nd->n", b.V[ok] - pts[ok], n)
        assert (h < -.002).mean() < .02, (name, (h < -.002).mean())


def test_hidden_skin():
    ch = Character({"params": {"top.item": "tshirt_basic_old", "bottom.item": "jeans_belted", "shoes.item": "oxford_shoes"}})
    sc = ch.scene(3, ("outfit",), posed=False)
    n = [m for m in sc.meshes if m.name == "body"][0]
    bare = Character({}).scene(3, (), posed=False).meshes[0]
    assert len(n.F) < .80 * len(bare.F), (len(n.F), len(bare.F))


def test_always_dressed():
    """Whatever a spec takes off, base underwear stays."""
    if not {"trunks", "briefs"} <= set(library.catalogue()):
        print("  (base underwear is not there yet)")
        return
    for sex in (0, .4, 1):
        for p in ({}, {"outfit.look": "none"}, {"outfit.look": "underwear"}, {"outfit.look": "none", "top.item": "none", "bottom.item": "none", "underwear.item": "none"}):
            w = [it.slot for it, _ in wear.chosen(Character({"params": {"identity.sex": sex} | p}))]
            assert "underwear_bottom" in w or "bottom" in w or "one_piece" in w, (sex, p, w)
            assert sex > .5 or "underwear_top" in w or "top" in w or "one_piece" in w, (sex, p, w)


def test_looks():
    T = looks.table()
    C = library.catalogue()
    for k, l in T.items():
        for slot, w in l["wear"].items():
            i = w if isinstance(w, str) else w.get("item")
            assert i in C or i in ("none", ""), (k, slot, i)


def all_items(part="0/1"):
    i, n = (int(x) for x in part.split("/"))
    ids = sorted(library.catalogue())[i::n]
    t, bad = time.time(), 0
    for k in ids:
        try:
            m = audit(library.item(k))
        except Exception as e:
            m = [f"{type(e).__name__}: {e}"]
        if m:
            bad += 1
            print(f"{k}: " + " | ".join(m), flush=True)
    print(f"{len(ids)} items, {bad} with remarks, {time.time() - t:.0f} s")
    return bad


if __name__ == "__main__":
    if "all" in sys.argv:
        all_items(sys.argv[2] if len(sys.argv) > 2 else "0/1")
        sys.exit()
    t0 = time.time()
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print(f"ok {k} {time.time() - t:.1f} s", flush=True)
    print(f"all good in {time.time() - t0:.1f} s")
