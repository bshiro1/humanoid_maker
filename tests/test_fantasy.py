"""Races, forms, surfaces and parts: build at tiers 2 to 4 without holes, eyes and mouth close, every control does something."""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import api, model, registry  # noqa: E402
from hm.fantasy import parts, races, sculpt  # noqa: E402

BUDGET = {2: 12000, 3: 4000, 4: 1200}
COAT = {2: 33000, 3: 4700, 4: 950}  # locks of fur on the body (fur.cards) have their own share
SMALL = {"texture_size": 512}


def test_table():
    P = registry.params()
    assert set(races.ids()) == set(P["fantasy.race"].choice_ids)
    for n, t in races.RACES.items():
        for part in ("set", "any", "f", "m"):
            for k, v in t.get(part, {}).items():
                assert k in P, (n, k)
                for x in v if isinstance(v, tuple) else (v,):
                    if P[k].kind == "choice":
                        assert x in P[k].choice_ids, (n, k, x)
                    if P[k].kind == "slider":
                        assert P[k].min <= x <= P[k].max, (n, k, x)


def test_own_values_win():
    v, _ = registry.resolve({"params": {"fantasy.race": "orc", "teeth.tusks": .2, "identity.sex": 1.0}})  # a man: the brow of an orc woman is part of her own face
    a = races.settle(v, {"fantasy.race", "teeth.tusks"})
    assert a["teeth.tusks"] == .2 and a["body.muscle"] > .3 and a["skin.color"]
    b = races.settle(a | {"fantasy.race": "elf"}, {"fantasy.race"}, before=a)
    assert b["ears.elf_length"] > .3 and b["fantasy.brow"] == 0 and b["teeth.tusks"] == .2, "changing the race must take the old one back"
    c = races.settle(b | {"fantasy.race": "none"}, {"fantasy.race"}, before=b)
    assert c["ears.elf_length"] == 0 and not c["skin.color"]
    weak = races.settle(v | {"fantasy.strength": .5}, {"teeth.tusks"})
    assert 0 < weak["fantasy.brow"] < a["fantasy.brow"]


def test_women_have_faces_of_their_own():
    """The face of a woman of a people is a form of its own, the man keeps his, and somebody in between stands between the two"""
    X = model.base().V
    for n in sculpt.WOMEN:
        man, woman, half = sculpt.form(n), sculpt.form(n, 1.0), sculpt.form(n, .5)
        assert man is sculpt.field(n) and np.isfinite(woman).all() and woman.shape == X.shape
        assert np.linalg.norm(man - woman, axis=1).max() > .0015, f"{n}: a woman gets the face of the man"
        assert np.abs(half - (man + woman) / 2).max() < 1e-6, n


def test_beings_by_name():
    """What an AI types for a being comes out as that being, and what is missing is said aloud"""
    from hm import api, lexicon, roles

    P = registry.params()
    for words, row in lexicon._BEINGS:
        for w in words.split(","):
            assert w in lexicon.SPECIES and w in lexicon.BEINGS, w
        w = words.split(",")[0]
        if w.startswith("shadow") or w == "living shadow":
            continue  # shadow people are defined by hm/animals.py, which keeps the ears
        ch = api.create({"species": w} if roles.find(w)[0].role else "a " + w)  # a valkyrie is an occupation too
        said = " ".join(m["message"] for m in ch.notes if m["level"] != "info")
        if "species" in row:
            assert ch.values["fantasy.race"] == row["species"], (w, ch.values["fantasy.race"])
        for k, v in row.items():
            if k in P and P[k].kind == "slider" and isinstance(v, (int, float)) and not k.startswith("body."):
                assert abs(ch.values[k] - min(max(v, P[k].min), P[k].max)) < .02, (w, k, v, ch.values[k])
        for k in ("tail.style", "grown_wings.style", "animal_ears.style", "crest.style"):
            assert row.get(k, ch.values[k]) == ch.values[k], (w, k, ch.values[k])  # "none" too: no cat's tail on a rabbit girl
        assert row.get("note", "") in said, (w, said)
        assert np.isfinite(ch.shape.V).all() and np.ptp(ch.shape.V[:, 1]) < 2.7, w
        assert "not a known species" not in said and "There is no" not in said.replace(row.get("note", "-"), ""), (w, said)
    for text, k, v in (("a winged man", "grown_wings.style", "feather"), ("a horned woman", "horns.style", "swept"), ("a scaly man", "fantasy.skin", "scales"), ("a furry orc", "fantasy.skin", "fur"), ("a man in a furry coat", "fantasy.skin", "none"), ("a viking in a horned helmet", "horns.style", "none")):
        assert api.create(text).values[k] == v, (text, k)


def test_weak_forms():
    """Every form at a tenth of its strength too: a weak muzzle once had no points of its own and the face was lost"""
    for n in sculpt.FORMS:
        if f"fantasy.{n}" in registry.params():
            assert np.isfinite(races.person({"seed": 2, "params": {f"fantasy.{n}": .1}}).shape.V).all(), n


def test_eyes_and_mouth_close():
    """Of every race, with the worst form of the face"""
    b = model.base()
    for n in races.RACES:
        ch = races.person({"seed": 5, "params": {"fantasy.race": n, "identity.sex": 1.0, "expression.eyeBlinkLeft": 1.0, "expression.eyeBlinkRight": 1.0}})
        V = ch.shape.V
        assert np.isfinite(V).all() and np.ptp(V[:, 1]) < 2.6, n
        up, low, *_ = sculpt_lips()
        gap = np.linalg.norm(V[up] - V[low], axis=1)
        if ch.values["teeth.tusks"] >= .35:  # beside a tusk the lips stand open on purpose
            gap = gap[np.abs(np.abs(b.V[up, 0]) * 100 - 1.52) > 1.0]
        gap = gap.max() if ch.values["fantasy.ghoul_face"] < .3 else 0  # lips that have shrunk back never close
        assert gap < .0035, f"{n}: the lips stand {gap * 1000:.1f} mm apart"
        _, Y = _points(ch)
        for s in ("l", "r"):
            lid = _rows()[s][:, :]
            edge, under = Y[_rows()[s][0]], Y[_rows()["low_" + s][0]]
            d = np.linalg.norm(edge[:, None] - under[None], axis=2).min(1)
            assert np.median(d) < .0025, f"{n}: the lids stand {np.median(d) * 1000:.1f} mm apart"


def test_folk():
    """Every people of the small and the big folk is a face of its own, and hair and eyes follow the ancestry somebody chose"""
    faces = {"dwarf": "dwarf_face", "gnome": "gnome_face", "halfling": "halfling_face", "giant": "giant_face", "half_orc": "orc_face"}
    for n, f in faces.items():
        for sex in (0.0, 1.0):
            got = [races.person({"seed": s, "params": {"fantasy.race": n, "identity.sex": sex}}).values for s in range(1, 7)]
            assert all(v["fantasy." + f] > .35 and v["identity.age"] >= 29 for v in got), n
            assert len({(v["fantasy." + f], v["identity.age"], v["hair.style"]) for v in got}) > 2, f"{n}: all alike"
    for s in range(1, 9):
        v = races.person({"seed": s, "params": {"fantasy.race": "dwarf", "identity.african": 1.0}}).values
        assert v["hair.color"] in ("black", "soft_black", "dark_brown") and v["eyes.color"] in ("brown", "dark_brown"), s
    own = races.person({"seed": 1, "params": {"fantasy.race": "dwarf", "identity.african": 1.0, "hair.color": "ginger"}}).values
    assert own["hair.color"] == "ginger", "what somebody sets himself wins"
    a = lambda k: parts.tusks(races.person({"seed": 1, "params": {"teeth.tusks": .6, "fantasy.tusk_thickness": k}}), 3)[0][0]
    assert np.ptp(a(1.0)[:, 1]) < np.ptp(a(0.0)[:, 1]), "stout tusks are shorter"


def _points(ch):
    from hm import sculpt as face

    return face.face_points(ch, ch.expression(), ch.gaze())


def _rows():
    from hm import sculpt as face

    return face.rows()


def sculpt_lips():
    from hm import sculpt as face

    return face._lip_line()


def _sound(m, name):
    assert np.isfinite(m.V).all() and np.isfinite(m.uv).all(), name
    assert m.F.min() >= 0 and m.F.max() < len(m.V) and m.uvF.max() < len(m.uv), name
    assert m.W.shape[0] == len(m.V) and np.allclose(np.asarray(m.W.sum(1)).ravel(), 1, atol=1e-3), f"{name}: weights"
    if m.bind is not None:
        assert m.bind.shape[0] == len(m.V), name


def test_races_build():
    for i, n in enumerate(races.RACES):
        if i % 2 and "--all" not in sys.argv:  # their parts and surfaces are built one by one in test_every_choice
            continue
        ch = races.person({"seed": i, "params": {"fantasy.race": n, "identity.sex": float(i // 2 % 2)}})
        for tier in (2, 3, 4):  # the whole person at one of the three tiers, the parts at all
            whole = tier == 2 + i // 2 % 3
            sc = ch.scene(tier, ("skin", "eyes", "fantasy"), bake=False, **SMALL) if whole else _parts_only(ch, tier)
            mine = [m for m in sc.meshes if m.name.startswith("fantasy_")]
            for m in mine:
                _sound(m, f"{n} tier {tier} {m.name}")
                for q in m.materials:
                    assert q in sc.materials
            count = lambda ms: sum(int((1 + (m.F[:, 2] != m.F[:, 3])).sum()) for m in ms)
            t, coat = count(m for m in mine if m.name != "fantasy_coat"), count(m for m in mine if m.name == "fantasy_coat")
            assert coat <= COAT[tier], f"{n}: {coat} triangles of fur at tier {tier}"
            assert t <= BUDGET[tier], f"{n}: {t} triangles of parts at tier {tier}"
            for part in ("skin_head", "skin_body") if whole and n != "skeleton" and ch.values["cyber.body"] == "none" else ():  # bones have no skin
                a = sc.textures[sc.materials[part].maps["base_color"]].data
                assert a.shape == (512, 512, 3) and a.std() > 1, (n, part)


def test_every_choice():
    """Each form, surface, light and part builds and shows"""
    P = registry.params()
    plain = races.person({"seed": 2, "params": {}})
    V0 = plain.shape.V
    for n in sculpt.FORMS:
        d = np.abs(races.person({"seed": 2, "params": {"fantasy." + n: 1.0}}).shape.V - V0).max()
        assert .002 < d < .09, (n, d)
        D = sculpt.field(n)
        assert np.abs(D[model.base().mirror] * [-1, 1, 1] - D).max() < 1e-5, n
    feats = ("skin", "fantasy")
    small = SMALL | {"texture_size": 256, "bake": False}
    s0 = plain.scene(3, feats, **small)
    look = lambda sc: [sc.textures[sc.materials[p].maps["base_color"]].data.astype(int) for p in ("skin_head", "skin_body")]
    c0 = look(s0)
    on = {"fantasy.glow": {}, "fantasy.markings": {}, "fantasy.skin": {}, "cyber.arms": {}, "cyber.legs": {}, "face_plate.style": {}}
    for k in on:
        for x in P[k].choice_ids[1:]:
            c = look(races.person({"seed": 2, "params": {k: x}}).scene(3, feats, **small))
            assert max(np.abs(a - q).mean() for a, q in zip(c, c0)) > .15, (k, x)
    for k in ("horns.style", "animal_ears.style", "tail.style", "crest.style", "antenna.style", "halo.style", "cyber.eye"):
        for x in P[k].choice_ids[1:]:
            ch = races.person({"seed": 2, "params": {k: x}})
            for tier in (1, 4):
                sc = _parts_only(ch, tier)
                assert sc.meshes, (k, x)
                for m in sc.meshes:
                    _sound(m, f"{x} {tier}")
    t = [m for m in _parts_only(races.person({"seed": 2, "params": {"tail.style": "fox"}}), 2).meshes if m.meta.get("chains")]
    assert t and len(t[0].meta["chains"][0]["points"]) >= 6, "tails carry joints"


def test_water():
    """Dark back and pale face, scales and flecks that change only a part of the skin, lips of long mouths that touch, no ears left where they are drawn in"""
    small = SMALL | {"texture_size": 512, "bake": False}
    px = lambda k: races.person({"seed": 2, "params": {"skin.color": "#939a93"} | k}).scene(3, ("skin", "fantasy"), **small)
    img = lambda sc: sc.textures[sc.materials["skin_head"].maps["base_color"]].data[..., :3].astype(float)
    a = img(px({}))
    b = img(px({"fantasy.shading": 1.0}))
    assert (a - b).max() > 40 and np.median(a.mean(-1) - b.mean(-1)) < 60
    for k in ({"fantasy.skin": "scales", "fantasy.skin_area": "rise"}, {"fantasy.markings": "flecks"}):
        d = np.abs(img(px(k)) - a).mean(-1)
        assert .02 < (d > 4).mean() < .8, k
    up, low, *_ = sculpt_lips()
    for n in ("snout", "mer_face", "newt_face", "shell_face"):
        D = sculpt.field(n)
        assert np.linalg.norm(D[up] - D[low], axis=1).max() < .0018, n
    kinds = {round(float(races.person({"seed": s, "params": {"fantasy.race": "alien"}}).values["fantasy." + n]), 2) and n for s in range(1, 13) for n in ("newt_face", "shell_face", "tall_skull")}
    assert {"newt_face", "shell_face", "tall_skull"} <= kinds


def test_beasts():
    """Gums and teeth of a long face stay behind the lips, a lion has a mane and a lioness none, big cats have the coat that belongs to them"""
    from hm.fantasy import fur

    b = model.base()
    X = b.V * 100
    skin = np.nonzero((np.abs(X[:, 0]) < 1.6) & (X[:, 1] > 151.5) & (X[:, 1] < 156) & (X[:, 2] > 13.9))[0]
    for n in ("wolfkin", "foxfolk", "catfolk"):
        ch = races.person({"seed": 5, "params": {"fantasy.race": n, "identity.sex": 1.0}})
        V = ch.shape.V * 100
        for m in ch.scene(2, ("mouth",)).meshes:
            if m.name in ("gums", "teeth"):
                P = np.asarray(m.V) * 100
                P = P[np.abs(P[:, 0]) < 1.0]
                d = np.linalg.norm(P[:, None, :2] - V[skin][None, :, :2], axis=2)
                near = d < .28
                out = (P[:, 2] - np.where(near, V[skin][None, :, 2], -99).max(1))[near.any(1)].max()
                assert out < 0, f"{n}: {m.name} {out * 10:.1f} mm in front of the lips"
    cats = [races.person({"seed": s, "params": {"fantasy.race": "catfolk", "identity.sex": float(x)}}) for x in (0, 1) for s in range(1, 13)]
    assert not any(fur.mane(c) for c in cats[:12]) and any(fur.mane(c) for c in cats[12:])
    assert {c.values["fantasy.markings"] for c in cats} >= {"none", "tabby", "tiger", "leopard", "spots"}


def test_undead_skin():
    """Drained and grave skin on light and dark people: less colour, never white, never black, and the ghoul shows its teeth"""
    from hm.fantasy import undead

    X = model.base().V * 100
    d = sculpt.field("ghoul_face") * 100
    tip, lip = np.argmin(np.linalg.norm(X - [0, 157, 16], axis=1)), np.argmin(np.linalg.norm(X - [0, 153.7, 14.8], axis=1))
    assert d[tip, 2] < -1 and d[lip, 1] > .3
    for tone in ("#e0b8a0", "#4a2f24"):
        look = lambda k: races.person({"seed": 4, "params": {"skin.color": tone} | k}).scene(4, ("skin", "fantasy"), texture_size=256)
        px = lambda sc: sc.textures[sc.materials["skin_head"].maps["base_color"]].data[60:200, 60:200].reshape(-1, 3).astype(float)
        a, b, c = px(look({})), px(look({"fantasy.drained": 1.0})), px(look({"fantasy.grave": 1.0}))
        assert np.ptp(b.mean(0)) < .75 * np.ptp(a.mean(0)), tone
        assert b.max() < 250 and .7 < b.mean() / a.mean() < 1.4 and .4 < c.mean() / a.mean() < 1, tone


def test_wings():
    """Grown wings: whole, inside the budget, behind the body and its clothes, stiff on the shoulder blades, with a clear picture"""
    from hm import geom
    from hm.fantasy import wings
    from hm.scene import Scene

    b = model.base()
    for style in wings.STYLES:
        for sex, more in ((0.0, {}), (1.0, {"grown_wings.spread": 1.0, "grown_wings.wear": 1.0, "body.height": 200})):
            ch = races.person({"seed": 4, "params": {"identity.sex": sex, "grown_wings.style": style} | more})
            surf, normals = geom.Surface(ch.shape.V, b.F[b.faces_of("body")]), geom.vertex_normals(ch.shape.V, b.F)
            roots = [np.asarray(parts.ground(np.array(wings.ROOT[style]) * [s, 1, 1]) @ ch.shape.V.astype(float))[0] for s in (1, -1)]
            for tier in (1, 2, 3, 4):
                V, F, U, G, W = wings.pieces(ch, tier)
                assert np.isfinite(V).all() and F.max() < len(V) and G.max() < len(U) and U.min() >= 0 and U.max() <= 1, (style, tier)
                assert np.allclose(np.asarray(W.sum(1)).ravel(), 1, atol=1e-3)
                names = {b.deform_names[i] for i in np.unique(W.indices[W.data > .05])}
                assert names and all("spine" in n or "shoulder" in n for n in names), names
                assert tier == 1 or 2 * len(F) <= BUDGET[tier], f"{style}: {2 * len(F)} triangles at tier {tier}"
                assert V[:, 1].min() > .08, f"{style} tier {tier}: the wings drag on the floor"
                tri, bary = surf.closest(V.astype(float))[:2]  # only the root is inside the body
                deep = np.einsum("ij,ij->i", V - np.einsum("ijk,ij->ik", ch.shape.V[surf.T[tri]], bary), np.einsum("ijk,ij->ik", normals[surf.T[tri]], bary)) < -.01
                far = np.min([np.linalg.norm(V - r, axis=1) for r in roots], axis=0)
                assert not deep.any() or far[deep].max() < .065 * ch.height_cm / 100, f"{style} tier {tier}: the wings go through the body {far[deep].max() * 100:.0f} cm from the root"
        sc = Scene("x", 3, ch.skeleton())
        wings.apply(ch, sc, 3, {"fantasy_pixels": 256})
        a = sc.textures[sc.materials["fantasy_wings"].maps["alpha"]].data
        assert (a < 20).mean() > .08 and (a > 60).mean() > .02, style
        V = wings.pieces(ch, 3)[0]
        for k, x in (("grown_wings.size", .8), ("grown_wings.spread", .1)):
            c = wings.pieces(races.person({"seed": 4, "params": {"identity.sex": 1.0, "grown_wings.style": style, "grown_wings.spread": 1.0, "grown_wings.wear": 1.0, "body.height": 200, k: x}}), 3)[0]
            assert c.shape == V.shape and np.abs(c - V).max() > .02, (style, k)


def _parts_only(ch, tier):
    from hm.scene import Scene

    sc = Scene("x", tier, ch.skeleton())
    parts.apply(ch, sc, tier, {"fantasy_pixels": 256})
    return sc


def test_machines():
    """Robots: nothing of the person is left, every plate hangs on one bone, the jaw moves. People with machine limbs keep the rest of their body"""
    most = {1: 380000, 2: 135000, 3: 28000, 4: 11500}  # the whole robot; a person has skin, eyes, mouth and nails instead (1: 260,000 and more, 2: 80,000, 3: 25,000, 4: 9,000)
    count = lambda sc: sum(int((1 + (m.F[:, 2] != m.F[:, 3])).sum()) for m in sc.meshes)
    for i, body in enumerate(("worker", "scout", "veteran")):
        ch = races.person({"seed": 3 + i, "params": {"fantasy.race": "robot", "cyber.body": body, "identity.sex": float(i % 2), "expression.jawOpen": .5}})
        for tier in (1, 2, 3, 4) if i == 0 else (2 + i,):
            sc = ch.scene(tier, ("outfit", "fantasy"))
            assert {m.name for m in sc.meshes} <= {"machine_frame", "machine_plates", "machine_glass", "machine_marks"}, [m.name for m in sc.meshes]
            assert not sc.strands and not any(n.startswith(("skin", "eye", "mouth")) for n in sc.materials), list(sc.materials)
            assert most[tier] * .3 < count(sc) <= most[tier], (body, tier, count(sc))
            for m in sc.meshes:
                _sound(m, f"{body} {tier} {m.name}")
                assert all(q in sc.materials for q in m.materials)
                assert abs(np.asarray(m.W.sum(1)).ravel() - 1).max() < 1e-4
            plates = sc.mesh("machine_plates")
            soft = np.diff(plates.W.indptr) > 1  # only cables may bend
            assert soft.mean() < .12, (body, tier, soft.mean())
            j, d = plates.morphs["jawOpen"]
            assert len(j) and .015 < np.abs(d).max() < .05, "the jaw opens"
            X = plates.V[j]
            k = np.random.default_rng(1).integers(0, len(j), (2, 400))
            apart = lambda Q: np.linalg.norm(Q[k[0]] - Q[k[1]], axis=1)
            assert np.abs(apart(X + d) - apart(X)).max() < .002, "the jaw is stiff"
    for p in ({"cyber.arms": "both"}, {"cyber.arms": "hands"}, {"cyber.legs": "left"}, {"face_plate.style": "access"}):
        for tier in (2, 4):
            sc = races.person({"seed": 2, "params": p}).scene(tier, ("skin", "fantasy"), bake=False, **SMALL)
            mine = [m for m in sc.meshes if m.name.startswith("machine_")]
            assert mine and any(m.role == "body" and m.bind is not None for m in sc.meshes), p
            for m in mine:
                _sound(m, f"{p} {tier}")


def test_sliders():
    base = {"horns.style": "swept", "animal_ears.style": "cat", "tail.style": "devil", "crest.style": "fin", "antenna.style": "feelers", "halo.style": "ring"}
    size = lambda p: np.concatenate([m.V for m in _parts_only(races.person({"seed": 2, "params": base | p}), 3).meshes])
    a = size({})
    for k in ("horns.length", "horns.thickness", "horns.curl", "horns.spread", "animal_ears.size", "animal_ears.tilt", "tail.length", "tail.thickness", "tail.lift", "crest.size", "crest.length", "antenna.length", "halo.size"):
        c = size({k: .8})
        assert c.shape != a.shape or np.abs(c - a).max() > .002, k


def test_little_beings():
    """Tier 5: every people can be built and keeps what makes it recognisable"""
    high = {}
    for r in races.RACES:
        for sex in (0, 1):
            ch = races.person({"seed": 4 + sex, "params": {"identity.sex": sex, "fantasy.race": r}})
            sc = ch.scene(5)
            m = next(m for m in sc.meshes if m.name == "lowpoly")
            assert np.isfinite(m.V).all() and np.isfinite(m.uv).all(), r
            assert sc.meta["low_poly"]["triangles"] < 1.1 * ch["low_poly.triangles"], (r, sc.meta["low_poly"])
            high[r, sex] = float(m.V[:, 1].max()) / sc.meta["low_poly"]["body_height"]
    assert high["dragonborn", 1] > 1.02 and high["demon", 1] > 1.02, high  # their horns stand above the skull


def test_tier_five_machines():
    """A robot is a robot at tier 5 too: no skin, no face, no underwear, the jaw opens; a machine arm replaces the arm; in a crowd it stays small"""
    from hm import stylized

    for kind in ("worker", "scout", "veteran"):
        ch = races.person({"seed": 3, "params": {"fantasy.race": "robot", "cyber.body": kind}})
        for n in (None, 500):
            f = stylized.make(ch, {"triangles": n} if n else {})
            assert set(f.kit.part) == {"machine"}, (kind, n, set(f.kit.part))
            assert len(np.unique(np.concatenate(f.kit.F))) > 60 and f.kit.triangles() <= (n or 2400) * 1.05, (kind, n, f.kit.triangles())
            assert "jawOpen" in f.kit.morphs
    f = stylized.make(races.person({"seed": 5, "params": {"fantasy.race": "cyborg", "cyber.arms": "left", "outfit.look": "underwear"}}))
    assert "machine" in f.kit.part and "skin" in f.kit.part


def test_hooves_and_more_eyes():
    small = SMALL | {"texture_size": 256, "bake": False}
    for text, want in (("a satyr", "fantasy_hooves"), ("a spider woman", "fantasy_eyes"), ("an orc with broken tusks", "fantasy_tusks"), ("a horse man", "fantasy_hooves")):
        ch = api.create(text)
        for tier in (4, 3):
            _sound(next(m for m in ch.scene(tier, ("skin", "fantasy"), **small).meshes if m.name == want), f"{text} {tier}")


def test_skeleton():
    """Bare bones that walk: no skin, no eyes, no hair, and the feet on the ground"""
    ch = api.create("a skeleton king")
    d = api.describe(ch, measure=False)
    assert "bones" in str(d["facts"]["special"]) and not {"skin", "eyes", "hair"} & set(d["facts"]), d["facts"]
    for tier in (4, 3):
        M = {m.name: m for m in ch.scene(tier, **SMALL | {"texture_size": 256, "bake": False}).meshes}
        assert "skeleton" in M and not {"body", "eyes", "hair", "lashes", "brows"} & set(M), sorted(M)
        _sound(M["skeleton"], f"skeleton {tier}")
        assert abs(M["skeleton"].V[:, 1].min()) < .02 and np.ptp(M["skeleton"].V[:, 1]) > 1.5


if __name__ == "__main__":
    only = [a for a in sys.argv[1:] if a[0] != "-"]
    for k, f in list(globals().items()):
        if k.startswith("test_") and (not only or any(w in k for w in only)):
            t = time.time()
            f()
            print(f"ok {k} {time.time() - t:.1f}s", flush=True)
