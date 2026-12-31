"""Nails, hands and feet: python tests/test_nails.py (no Blender, small pictures)."""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import geom, model, nails, registry, skin, tiers  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.nails import extras, feet, plate, polish  # noqa: E402
from hm.scene import Scene  # noqa: E402

b = model.base()


def scene(tier, painted=True, size=512, **values):
    ch = Character({"params": {k.replace("__", "."): v for k, v in values.items()}})
    sc = Scene("t", tier, ch.skeleton())
    o = {"texture_size": size, "morphs": False, "skin_skip": ("head",)}
    tiers.add_body(ch, sc, tier, o)
    if painted:
        skin.apply(ch, sc, tier, o)
    nails.apply(ch, sc, tier, o)
    return ch, sc


def open_edges(m, low=.25):
    """Edges near the ground that do not have exactly two faces."""
    e = np.sort(np.stack([m.F, np.roll(m.F, -1, 1)], 2).reshape(-1, 2), 1).astype(np.int64)
    e = e[e[:, 0] != e[:, 1]]
    u, c = np.unique(e[:, 0] * len(m.V) + e[:, 1], return_counts=True)
    return int((m.V[u[c != 2] // len(m.V), 1] < low).sum())


def test_controls():
    P = registry.params()
    ids = [k for k in P if k.startswith(("nails.", "toenails."))]
    assert len(ids) == 25, len(ids)
    assert all(P[k].section == "Makeup" and P[k].group in ("Finger nails", "Toe nails") for k in ids)
    assert {c[0] for c in P["nails.shape"].choices} - {"auto"} == set(plate.SHAPES)
    assert {c[0] for c in P["nails.finish"].choices} == set(polish.FINISHES) and {c[0] for c in P["nails.design"].choices} == set(polish.DESIGNS)


def test_plates_sit_in_the_finger():
    """On very different bodies the middle of every plate lies just above the skin, and the skin beside it stands higher than the plate's edge."""
    for v in (dict(identity__sex="female"), dict(identity__sex="male", body__bmi=33, body__height=198), dict(identity__sex="female", body__bmi=17, body__height=150)):
        ch = Character({"params": {k.replace("__", "."): x for k, x in v.items()}})
        V = nails.body_points(ch)
        S = geom.Surface(V, b.F[b.faces_of("body")])
        for n in nails.make(ch):
            if n.toe:
                continue
            up = n.frame[3] / np.linalg.norm(n.frame[3])
            y = np.linspace(n.p[4] + 2, n.bed_end - 1, 5)
            x, h = n.place(np.zeros(5), y)
            P = n.world(x, y, h)
            t, tri = S.raycast(P + up * .005, np.tile(-up, (5, 1)), tmax=.02)
            gap = (t - .005)[tri >= 0] * 1000
            assert len(gap) == 5 and -.15 < gap.min() and gap.max() < 1.6, (n.name, v, gap.round(2))
            assert .7 < np.linalg.norm(n.frame[1]) * 1000 < 1.4 and .7 < np.linalg.norm(n.frame[2]) * 1000 < 1.4, n.name


def test_meshes():
    ch = Character({"params": {"identity.sex": "female"}})
    for shape in plate.SHAPES:
        for L in (0, 3, 20):
            ch.values["nails.shape"], ch.values["nails.length"] = shape, L
            n = nails.make(ch)[1]
            for tier in (1, 2, 3, 4):
                V, F, uv, free = plate.mesh(n, tier)
                assert np.isfinite(V).all() and uv.min() >= 0 and uv.max() <= 1 and F.max() < len(V), (shape, L, tier)
                assert np.ptp(V, axis=0).max() < .06
    for tier in (1, 2, 3, 4):
        V, F, uv, UF = extras.claw(n, tier, .6)
        assert np.isfinite(V).all() and F.max() < len(V) and UF.max() < len(uv)
        V = V.astype(float)
        T = F[:, :3]
        vol = np.einsum("nd,nd->n", V[T[:, 0]] - V.mean(0), np.cross(V[T[:, 1]] - V.mean(0), V[T[:, 2]] - V.mean(0))).sum()
        assert vol > 0, f"claw of tier {tier} is inside out"


def test_paint():
    ch = Character({})
    n = nails.make(ch)[1]
    base = polish.paint(n, polish.Look(), np.random.default_rng(1), 96)
    seen = [base.C]
    for L in [polish.Look(condition=c) for c in ("dirty", "ridged", "brittle", "yellowed", "bruised")] + [polish.Look(color="#aa1133", finish=f) for f in polish.FINISHES] + [polish.Look(color="#aa1133", design=d) for d in polish.DESIGNS[1:13] if d != "gems"]:
        S = polish.paint(n, L, np.random.default_rng(1), 96)
        for a in (S.C, S.R, S.M, S.K, S.H):
            assert np.isfinite(a).all()
        assert polish.normal(S).shape == (96, 96, 3)
        k = np.stack([S.C.mean(-1), S.R, S.M, S.K, S.H * 20], -1)
        for o in seen[1:]:
            assert np.abs(k - o).mean() > 1e-4, f"{L.finish} {L.design} {L.condition} looks like another one"
        seen.append(k)
    a, c = (polish.paint(n, polish.Look(color="#aa1133", design="flowers"), np.random.default_rng(4), 64).C for _ in range(2))
    assert np.array_equal(a, c)


def test_feet():
    for v in (dict(identity__sex="female"), dict(identity__sex="male", body__bmi=31)):
        for tier in (1, 2):
            ch, sc = scene(tier, painted=False, **v)
            m = sc.mesh("body")
            assert open_edges(m) == 0, "the new toes are not sewn on tightly"
            assert np.abs(np.asarray(m.W.sum(1)).ravel() - 1).max() < 1e-3 and m.bind.shape[0] == len(m.V)
            assert m.uvF.max() < len(m.uv) and m.uv.min() >= 0 and m.uv.max() <= 1
            assert m.V[:, 1].min() > ch.shape.V[:, 1].min() - .001, "a new toe hangs below the sole"
    # claws on toes stand on the ground, they do not go through it
    for race in ("dragonborn", "lizardfolk"):
        c, s = scene(3, painted=False, fantasy__race=race)
        assert s.mesh("toe_claws").V[:, 1].min() > c.shape.V[:, 1].min() - .0002, race
    # hidden under shoes: no toe may stay visible
    sc.hidden = b.V[:, 1] < .13
    n = len(m.F)
    tiers.hide_skin(sc)
    assert (sc.mesh("body").V[sc.mesh("body").F][:, 0, 1] > .10).all() and len(sc.mesh("body").F) < n
    assert not (sc.mesh("nails").V[sc.mesh("nails").F][:, 0, 1] < .2).any(), "toe nails must hide with the skin"
    # a raised heel: toes stay flat and connected
    ch = Character({"params": {"identity.sex": "female"}})
    ch._heel = lambda: .08
    V = nails.body_points(ch)
    X = feet.points(V, 0.0, 1)
    assert X[:, 1].min() > V[:, 1].min() - .003 and np.ptp(X[:, 2]) < .12 and np.ptp(X[:, 1]) < .06, (X.min(0), X.max(0))  # the shoes lift the person later


def test_scenes():
    for tier, most in ((1, 40000), (2, 11000), (3, 900), (4, 130)):
        t = time.perf_counter()
        ch, sc = scene(tier, nails__color="#7a1030", nails__design="gems" if tier < 3 else "french")
        m = sc.mesh("nails")
        tri = int((1 + (m.F[:, 2] != m.F[:, 3])).sum())
        assert tri <= most, (tier, tri)
        assert m.W.shape == (len(m.V), 88) and np.abs(np.asarray(m.W.sum(1)).ravel() - 1).max() < 1e-3
        assert "nails" in sc.materials and all(x in sc.textures for x in sc.materials["nails"].maps.values())
        print(f"  tier {tier}: {tri} nail triangles, scene {time.perf_counter() - t:.2f}s")
    ch, sc = scene(2, nails__claws=.5, toenails__claws=.4)
    assert {"claws", "toe_claws"} <= {m.name for m in sc.meshes} and "nails" not in {m.name for m in sc.meshes}


def test_paints_skin():
    ch, sc = scene(2, size=1024)
    ch2 = Character({})
    s2 = Scene("t", 2, ch2.skeleton())
    tiers.add_body(ch2, s2, 2, {"morphs": False})
    skin.apply(ch2, s2, 2, {"texture_size": 1024, "skin_skip": ("head",)})
    a, c = (s.textures[s.materials["skin_body"].maps["base_color"]].data.astype(int) for s in (sc, s2))
    d = np.abs(a - c).max(-1) > 3
    x, y, e = feet.CORNER[1]
    n = 1024
    assert d[int(n * (1 - y - e)):int(n * (1 - y)), int(n * x):int(n * (x + e))].mean() > .15, "no picture for the toes"
    assert d.mean() < .15


def test_no_cracks_in_the_toes():
    """The toes' picture once had black cracks where the old picture had a seam."""
    ch, sc = scene(2, size=2048)
    img = sc.textures[sc.materials["skin_body"].maps["base_color"]].data
    for side in (1, -1):
        x, y, e = feet.CORNER[side]
        n = int(round(e * 2048))
        a = img[2048 - int(round(y * 2048)) - n:2048 - int(round(y * 2048)), int(round(x * 2048)):int(round(x * 2048)) + n]
        m = feet._raster(n, side).mask
        assert a[m].max(-1).min() > 25, "black pixels between the toes"


def test_gaps_lie_between_the_toes():
    """Coarse feet: the painted gaps must land on the upper side of both feet, in the same places."""
    z = feet.data()
    x, y, e = z["gap_window"]
    for side, faces, x0 in ((1, z["gone_l"], x), (-1, z["gone_r"], 1.5 - x - e)):
        u = b.uv[b.uv_faces[faces]].reshape(-1, 2)
        assert u[:, 0].min() >= x0 - 1e-4 and u[:, 0].max() <= x0 + e + 1e-4, side


def test_age():
    """Old hands and feet: veins, tendons, hollows."""
    from hm.nails import details

    young, old = (details.strength(Character({"params": {"identity.age": a}})) for a in (22, 78))
    assert old[0] > 3 * young[0] and old[1] > 2 * young[1]
    h = np.linalg.norm(nails._deltas()["old"], axis=1)
    assert .001 < h.max() < .003 and (h[b.V[:, 1] > 1.2] == 0).all()
    ids, C = nails._bridge(0.0)
    assert np.linalg.norm(C, axis=1).max() < .009 and b.V[ids, 1].max() < .15


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.perf_counter()
            f()
            print(f"ok {k} {time.perf_counter() - t:.1f}s")
