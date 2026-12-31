"""Eyes and mouth: controls, triangle budgets, fit to the lids, blinking, repeatability, every special option. No Blender needed."""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import eyes, geom, model, mouth, registry  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.eyes import ball, colour, iris_colour, patterns, pupil  # noqa: E402
from hm.mouth import atlas, shape  # noqa: E402
from hm.scene import Scene  # noqa: E402

b = model.base()
SMALL = {"texture_size": 512}
tris = lambda m: int((1 + (m.F[:, 2] != m.F[:, 3])).sum())


def make(tier, features, seed=0, opts=SMALL, **params):
    ch = Character({"seed": seed, "params": {k.replace("__", "."): v for k, v in params.items()}})
    bad = [n for n in getattr(ch.notes, "items", ch.notes) if "error" in str(n)[:40]]
    assert not bad, bad
    return ch, ch.scene(tier, features, **opts)


def eyes_only(ch, tier, params):
    """The eye module on its own, without building a body each time. One character with changing controls, as in an editor."""
    old = dict(ch.values)
    ch.values.update(registry.resolve({"params": params})[0])
    sc = Scene("t", tier, None)
    eyes.apply(ch, sc, tier, SMALL)
    ch.values.clear()
    ch.values.update(old)
    return sc


def sound(sc):
    """Every mesh is finite, indexes only what it has, and belongs to bones; every material and picture it names exists."""
    for m in sc.meshes:
        assert np.isfinite(m.V).all() and np.isfinite(m.uv).all(), m.name
        assert m.F.min() >= 0 and m.F.max() < len(m.V) and m.uvF.max() < len(m.uv), m.name
        assert abs(np.asarray(m.W.sum(1)).ravel() - 1).max() < 1e-3, (m.name, "weights")
        for n in m.materials:
            assert n in sc.materials, (m.name, n)
    for m in sc.materials.values():
        for t in m.maps.values():
            assert t in sc.textures, (m.name, t)


def test_controls():
    P = [p for p in registry.params().values() if set(p.affects) & {"eyes", "mouth"} and p.id.split(".")[0] in ("eyes", "teeth", "gums", "tongue", "mouth")]
    eye, mouth = [p for p in P if "eyes" in p.affects], [p for p in P if "mouth" in p.affects]
    assert len(colour.PRESETS) >= 24 and len(eye) >= 45 and len(mouth) >= 35
    print(f"  {len(eye)} eye controls, {len(mouth)} mouth controls, {len(colour.PRESETS)} colours, {len(pupil.SHAPES)} pupils, {len(patterns.CONTACTS) - 1} lenses, {len(patterns.ARTIFICIAL) - 1} artificial eyes")


def test_colour():
    seen = {}
    for k in colour.PRESETS:
        l, r = iris_colour(Character({"params": {"eyes.color": k}}))
        assert len(l) == 3 and 0 <= min(l) and max(l) <= 1 and np.allclose(l, r)
        seen[k] = l
    assert seen["blue"][2] > seen["blue"][0] and seen["brown"][0] > 2 * seen["brown"][2]
    assert len({tuple(np.round(v, 3)) for v in seen.values()}) > .9 * len(seen)
    l, r = iris_colour(Character({"params": {"eyes.color": "blue", "eyes.right_color": "brown"}}))
    assert l[2] > l[0] and r[0] > r[2]


def test_eye_tiers():
    for tier, limit in ((1, 1e9), (2, 9000), (3, 2600), (4, 200)):
        ch, sc = make(tier, ["eyes"], eyes__color="green")
        sound(sc)
        for s, bone in (("l", "left_eye"), ("r", "right_eye")):
            own = [m for m in sc.meshes if m.name.endswith("_" + s)]
            assert sum(map(tris, own)) <= limit, (tier, sum(map(tris, own)))
            e = sc.mesh(f"eye_{s}")
            j = b.deform_names.index(bone)
            assert abs(np.asarray(e.W[:, j].todense()) - 1).max() < 1e-6
            c, r = ch.shape.eye[s]
            d = np.linalg.norm(e.V - c, axis=1)
            assert d.max() < r * 1.16 and (e.V[:, 2] - c[2]).max() > r * .9
        if tier <= 2:  # normals look outward
            n = geom.vertex_normals(e.V, e.F)
            assert np.einsum("ij,ij->i", n, geom.normalize(e.V - c)).mean() > .8


def test_no_gap_when_blinking():
    """The tear film bridges lid and eyeball at every stage of a blink: it starts on the lid and ends on the ball."""
    worst = 0.0
    for blink, look in ((0.0, 0.0), (0.0, .8), (.5, 0.0), (.5, -.8), (1.0, .6)):
        ch, sc = make(1, ["eyes"], expression__eyeBlinkLeft=blink, pose__look_x=look)
        ps = sc.posed()
        m = ps.mesh("tear_l")
        rows = 9
        X = m.V.reshape(-1, rows, 3)
        ball_ = ps.mesh("eye_l")
        gap = geom.Surface(ball_.V.astype(float), ball_.F).closest(X[:, -1].astype(float))[2]
        assert np.abs(gap).max() < .00015, (blink, look, np.abs(gap).max())
        assert np.linalg.norm(X[:, 0] - X[:, -1], axis=1).max() < .0035
        worst = max(worst, float(np.abs(gap).max()))
    print(f"  film to eyeball at most {worst * 1000:.3f} mm")


def test_blink_inside_a_game():
    """Exported scenes are not posed: the engine adds the blink shape itself. Half way the film must still reach the eyeball."""
    for tier, rows in ((2, 4), (3, 3)):
        ch, sc = make(tier, ["eyes"], opts=SMALL | {"posed": False})
        m, e = sc.mesh("tear_l"), sc.mesh("eye_l")
        for w in (0.0, .5):
            V = m.V.astype(float).copy()
            i, d = m.morphs["eyeBlinkLeft"]
            V[i] += w * d
            end = V.reshape(-1, rows, 3)[:, -1]
            c, r = ch.shape.eye["l"]
            far = np.linalg.norm(end - c, axis=1)
            gap = far - ball.surface_radius(np.arccos((end - c)[:, 2] / far), r)  # the surface this module draws
            assert np.abs(gap).max() < .00005, (tier, w, np.abs(gap).max())
        assert {"pupilWide", "pupilNarrow"} <= set(e.morphs)


def test_same_twice_and_cached():
    a, b_ = make(3, ["eyes", "mouth"], seed=5), make(3, ["eyes", "mouth"], seed=5)
    for m, n in zip(a[1].meshes, b_[1].meshes):
        assert np.array_equal(m.V, n.V), m.name
    for k, t in a[1].textures.items():
        assert np.array_equal(t.data, b_[1].textures[k].data), k
    ch = a[0]
    t = time.perf_counter()
    again = ch.scene(3, ["eyes", "mouth"], **SMALL)
    assert again.textures["teeth_color"].data.shape == a[1].textures["teeth_color"].data.shape
    print(f"  second build {time.perf_counter() - t:.2f} s")
    other = make(3, ["eyes"], seed=6)[1]
    assert not np.array_equal(other.textures["eye_color"].data, a[1].textures["eye_color"].data)


def test_every_special_eye():
    n, ch = 0, Character({})
    for key, options in (("eyes.pupil_shape", pupil.SHAPES), ("eyes.contact", patterns.CONTACTS), ("eyes.artificial", patterns.ARTIFICIAL)):
        for o in options:
            sound(eyes_only(ch, 3 if n % 4 else 1, {key: o[0], "eyes.glow": .5 if n % 3 == 0 else 0, "eyes.special_side": "left" if n % 5 == 0 else "both"}))
            n += 1
    for p in ({"eyes.blind": 1}, {"eyes.cataract": 1}, {"eyes.arcus": 1}, {"eyes.sclera": "black"}, {"eyes.tears": 1, "eyes.tear_tracks": 1}, {"eyes.blood_spot": 1, "eyes.redness": 1}, {"eyes.dull": 1}, {"identity.age": 90}, {"eyes.baked_highlight": True},
              {"eyes.color": "custom", "eyes.right_color": "custom"}, {"eyes.sector": 1, "eyes.central": 1, "eyes.freckles": 1}):
        for tier in (1, 4) if "eyes.tears" in p else (3,):
            sound(eyes_only(ch, tier, p))
        n += 1
    print(f"  {n} variants")


def test_mouth_tiers():
    for tier, limit in ((1, 1e9), (2, 32000), (3, 3000), (4, 600)):
        ch, sc = make(tier, ["mouth"])
        sound(sc)
        n = sum(tris(m) for m in sc.meshes if m.role in ("teeth", "gums", "tongue"))
        assert 0 < n <= limit, (tier, n)
        assert sc.materials["mouth"].kind == "mouth"
        if tier >= 3:
            assert {m.material for m in sc.meshes if m.role in ("teeth", "gums", "tongue")} == {"teeth"}


def test_teeth():
    assert [shape.tooth_id(x) for x in ("UL1", "upper right canine", "lower_left_6", "23", "nonsense")] == [0, 10, 21, 2, None]
    T = atlas.teeth()
    assert (np.bincount(T["of_vertex"][T["of_vertex"] >= 0], minlength=32) > 40).all()
    for level in (0, 1):
        G = atlas.gum(level)
        assert len(set(G["fill"][G["fill"] >= 0])) == 32
        assert len(atlas.ordered_loops(G["F"])) == 2  # only the outer rims of the two jaws stay open
    ch, sc = make(2, ["mouth"], teeth__missing=1.0)
    assert not [m for m in sc.meshes if m.role == "teeth"] and [m for m in sc.meshes if m.role == "gums"]
    ch, sc = make(2, ["mouth"], teeth__special=[{"tooth": "UL3", "state": "gold"}, {"tooth": "UR1", "state": "missing"}, {"tooth": "LL1", "state": "broken"}], teeth__braces="both", teeth__grill="diamond", teeth__grill_place="lower",
                  tongue__piercing=True, tongue__forked=True, teeth__sharp=1.0, teeth__crooked=1.0, teeth__chipped=1.0, teeth__decay=1.0, teeth__plaque=1.0, teeth__staining=1.0)
    sound(sc)
    names = {m.name for m in sc.meshes}
    assert {"teeth", "gums", "tongue", "braces", "grill", "tongue_stud"} <= names
    m = sc.mesh("teeth")
    assert len(m.material) == 2 and 0 < (m.fmat == 1).mean() < .1


def test_jaw():
    """Lower teeth and gums open with the jaw, upper ones stay, and the gums keep touching the teeth."""
    ch, sc = make(2, ["mouth"], expression__jawOpen=1.0)
    rest, open_ = dataclass_without_expression(sc), sc.posed()
    t0, t1 = rest.mesh("teeth").V, open_.mesh("teeth").V
    drop, tooth = (t0 - t1)[:, 1], atlas.template("teeth", *mouth.TEETH[2])["tooth"]
    base, own = -b.expr[:, b.expr_names.index("jawOpen")].toarray().reshape(-1, 3)[:, 1], atlas.teeth()["of_vertex"]
    assert abs(drop[tooth < 16]).max() < 1e-4 and drop[tooth == 16].min() > .015
    for k in range(16, 32):  # back teeth move less, they sit near the hinge: compare every tooth with the base model
        assert abs(drop[tooth == k].mean() - base[own == k].mean()) < 4e-4, atlas.NAMES[k]  # the whole person is scaled by a per cent or two to the wished height
    from scipy.spatial import cKDTree

    d0, d1 = (cKDTree(s.mesh("teeth").V).query(s.mesh("gums").V)[0] for s in (rest, open_))
    assert abs(d0 - d1).max() < .0015


def dataclass_without_expression(sc):
    import dataclasses

    return dataclasses.replace(sc, expression={}).posed()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.perf_counter()
            f()
            print(f"ok  {k}  {time.perf_counter() - t:.1f} s", flush=True)
