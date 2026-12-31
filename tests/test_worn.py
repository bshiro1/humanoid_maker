"""Clothes on somebody: wide sleeves hang, sashes lie in front of the cloth, aprons over wide skirts, linings under lace, cloth by name.

python tests/test_worn.py [name ...]
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from hm import api, geom, outfit  # noqa: E402
from hm.outfit import fabric, fit, library, paint, strings, wear  # noqa: E402

BALD = {"hair.style": "bald", "identity.age": 30}


def wearing(item=None, look="underwear", sex=0, **v):
    own = {library.SLOTS[library.item(item).slot][2] + ".item": item} if item else {}
    return api.create({"params": {"identity.sex": sex, "outfit.look": look, **BALD, **own, **v}})


def light(c, tier, item):
    """(points, faces) of one garment as it is drawn at a tier, before anything is hidden"""
    got, old = {}, outfit._mesh
    outfit._mesh = lambda ch, scene, t, opts, q, name, X, F, uvF, region: got.setdefault(q.item.id, (X, F)) and None
    try:
        c.scene(tier, ["outfit"])
    except Exception:  # noqa: BLE001  (what comes after the meshes misses them)
        pass
    finally:
        outfit._mesh = old
    return got.get(item)


def test_loose_ends():
    """The ends of a sash, a rope or a bow are not covered by the cloth they hang on, neither fitted nor at the light tiers."""
    for item in ("hanbok", "robe_wizard", "tunic_antique", "dirndl"):
        c = wearing(item)
        p = next(p for p in outfit.clothed(c)[0] if p.item.id == item)
        ends = strings.ends(p.item)
        assert ends, item
        cloth = np.zeros(len(p.V), bool)
        cloth[strings._cloth(p.item)[0]] = True
        o = fit.outward(p, fit.felt(c)[2])

        def hidden(X, F):
            G = F[cloth[F].all(1)]
            S, at, worst = geom.Surface(X, G), np.unique(G), 0.0
            near = cKDTree(X[at])
            for ids in ends:
                ids = np.intersect1d(ids, np.unique(F))
                if len(ids) > 5:
                    n = geom.normalize(o[at[near.query(X[ids], 24)[1]]].mean(1) * [1, .2, 1])
                    worst = max(worst, float((S.raycast(X[ids], n, 1e-6, .05)[1] >= 0).mean()))
            return worst

        share = {"fitted": hidden(p.V.astype(float), p.item.F)}
        for t in (3, 4):
            X, F = light(c, t, item)
            share[t] = hidden(np.asarray(X, float), F)
        print(f"   {item}: covered {({k: round(v, 3) for k, v in share.items()})}")
        assert max(share.values()) < .12, (item, share)


def test_apron_ends_stay_behind():
    """The bow of an apron hangs at the back: it is no loose end of the cloth in front (it went through the wearer in long spikes)."""
    assert not strings.ends(library.item("apron_frilled"))


def test_over_a_wide_skirt():
    """An apron over a skirt that stands far off the legs: no thread torn long, nothing of the skirt in front of it."""
    for look, sex in (("pioneer_her", 0), ("maid", 0)):
        c = wearing(look=look, sex=sex)
        placed = {p.item.id: p for p in outfit.clothed(c)[0]}
        a = next(p for k, p in placed.items() if k.startswith("apron"))
        s = next(p for p in placed.values() if p.item.slot in ("bottom", "one_piece"))
        E = geom.unique_edges(a.item.F)[0]
        l0, l1 = (np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) for V in (a.item.V, a.V))
        assert l1.max() < max(.06, 4 * np.quantile(l0, .999)), (look, l1.max())
        front = np.unique(a.item.F)
        front = front[(a.V[front, 2] > .04) & (a.V[front, 1] < .95)]
        n = geom.normalize(a.V[front] * [1, 0, 1])
        S = geom.Surface(np.asarray(s.V, float), s.item.F)
        covered = float((S.raycast(np.asarray(a.V[front], float), n, 1e-6, .05)[1] >= 0).mean())
        print(f"   {look}: longest edge {l1.max() * 1000:.0f} mm, {covered:.1%} of the apron behind the skirt")
        assert covered < .04, (look, covered)


def test_wide_sleeves_hang():
    """The long corner of a trumpet sleeve hangs below the arm and does not stand off like a wing."""
    from hm.outfit import sleeves

    for item in ("gown_medieval", "robe_wizard"):
        assert item in sleeves.WIDE
        sc = wearing(item, **{"pose.name": "relaxed"}).scene(3, ["skin", "outfit"])
        D, R, names = np.asarray(sc.pose, float), np.asarray(sc.skeleton.rest, float), list(sc.skeleton.names)
        hand = max(abs((D[i][:3, :3] @ R[i][:3, 3] + D[i][:3, 3])[0]) for i in (names.index("left_hand"), names.index("right_hand")))
        V = np.asarray(next(m for m in sc.posed().meshes if m.meta.get("item") == item).V)
        low = V[(np.abs(V[:, 0]) > .20) & (V[:, 1] > .5) & (V[:, 1] < 1.1)]
        assert len(low) and np.abs(low[:, 0]).max() < hand + .16, (item, float(np.abs(low[:, 0]).max()), hand)


def test_lining():
    """A lace dress has a lining, a sheer one shows what is worn below; both only when the cloth was chosen, not for garments that are open by themselves."""
    c = wearing("dress_summer", look="summer_dress" if "summer_dress" in outfit.looks.table() else "underwear", **{"dress.fabric": "lace_floral"})
    it, st = next((i, s) for i, s in wear.chosen(c) if i.id == "dress_summer")
    assert st["lined"] and not paint.see_through(it, st) and not it.info.get("see_through")
    maps = paint.paint(it, st, 512)
    assert "alpha" not in maps
    off = wearing("dress_summer", **{"dress.fabric": "lace_floral", "outfit.lining": "off"})
    it, st = next((i, s) for i, s in wear.chosen(off) if i.id == "dress_summer")
    assert not st["lined"] and paint.see_through(it, st) and "alpha" in paint.paint(it, st, 512)
    assert {"underwear_top", "underwear_bottom"} <= {s["slot"] for _, s in wear.chosen(off)}
    mesh = wearing("tshirt", sex=1, **{"top.fabric": "fishnet"}) if "tshirt" in library.catalogue() else None
    if mesh is not None:
        assert not next(s for i, s in wear.chosen(mesh) if i.id == "tshirt")["lined"]
    for c in ((.9, .9, .9), (.02, .02, .02), (.30, .02, .03)):
        k = paint.lining(np.float32(c))
        assert abs(paint.lum(k) - paint.lum(np.float32(c))) > .008, c  # lace can be told from its lining


def test_cloth_by_name():
    """Every cloth of the wardrobe can be asked for in plain words."""
    from hm import lexicon as lx

    T = fabric.table()
    assert set(lx.MATERIALS.values()) <= set(T), set(lx.MATERIALS.values()) - set(T)
    for text, control, want in (
            ("a woman in a sequined dress", "dress.fabric", "sequins"), ("a man in a seersucker suit", "dress.fabric", "seersucker"), ("a man in a canvas jacket", "jacket.fabric", "canvas"), ("a man in a crocodile leather jacket", "jacket.fabric", "leather_croc"),
            ("a woman in patent leather boots", "shoes.fabric", "vinyl"), ("a woman in a pink tulle skirt", "bottom.fabric", "tulle"), ("a brocade waistcoat", "layer.fabric", "floral_jacquard"), ("a holographic jacket", "jacket.fabric", "holo_foil")):
        assert api.create(text)[control] == want, (text, api.create(text)[control])
    for text, not_this in (("a knight in steel armor", "armor_leather"), ("a knight in blackened steel armor", "armor_leather"), ("a woman in a lace blouse", "blouse_laceup")):
        v = api.create(text).values
        assert not_this not in (v["armor.item"], v["top.item"]), text
    assert not [n for n in api.create("a woman in a sequined dress").notes if n["level"] == "warning"]
    assert api.create("a woman in a sheer blouse")["outfit.lining"] == "off"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and (len(sys.argv) < 2 or k[5:] in sys.argv[1:] or k in sys.argv[1:]):
            t = time.time()
            f()
            print(f"ok   {k} {time.time() - t:.1f} s", flush=True)
