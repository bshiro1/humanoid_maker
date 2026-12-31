"""Hair: every style grows, nothing sits inside the body, colours do not need new strands, game hair keeps its budget."""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import hair, registry  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.hair import build, engine, extras, facial, field, options  # noqa: E402
from hm.hair.facial_styles import BEARDS, BROWS, LASHES  # noqa: E402
from hm.hair.styles import GROUPS, STYLES  # noqa: E402

t0 = time.time()


def person(style, sex=0.0, **kw):
    ch = Character({"params": {"hair.style": style, "identity.sex": sex, "identity.age": 30} | kw})
    ch.shape
    return ch


def test_tables():
    seen = [k for k, s in STYLES.items() if s["group"] in GROUPS]
    assert len(seen) >= 45 and len(BROWS) >= 14 and len(LASHES) >= 10 and len(BEARDS) >= 20
    ids = {c if isinstance(c, str) else c[0] for c in registry.params()["hair.style"].choices}
    assert set(seen) <= ids and "bald" in ids and "wisps" not in ids
    P = [p for p in registry.params().values() if p.id.split(".")[0] in ("hair", "brows", "lashes", "beard", "bodyhair")]
    assert sum("hair" in p.affects for p in P) > 100 and all(p.label for p in P)


def test_strands():
    """A few very different styles at full quality."""
    for style, sex, count in (("side_part", 1, 80000), ("long_layered", 0, 80000), ("box_braids", 0, 60000), ("buzz", 1, 70000)):
        ch = person(style, sex)
        H = build.scalp_strands(ch)
        assert len(H.P) > count and np.isfinite(H.P).all() and np.isfinite(H.R).all(), style
        d = 2e6 * H.R.max(1)
        assert 45 < np.median(d) < 100, (style, np.median(d))
        assert np.median(H.R[:, -1] / H.R[:, 0]) < .95
        s, _ = build.body(ch).sdf(H.P[:, 1:].reshape(-1, 3)[::11].astype(float))
        assert (s < -.0008).mean() < .004, (style, (s < -.0008).mean())
        # roots sit on the skin of this person
        pl = field.pool("scalp")
        p, _ = pl.on(ch.shape.V, build.body(ch).N, H.unit)
        assert np.abs(np.linalg.norm(H.P[:, 0] - p, axis=1)).max() < .002
    a, b = build.scalp_strands(person("bob")), build.scalp_strands(person("bob"))
    assert a is b  # same person, same hair, no work
    build._CACHE.clear()
    c = build.scalp_strands(person("bob"))
    assert np.array_equal(a.P, c.P)  # and exactly the same when grown again


def test_parting_and_hairline():
    """A parting is a line of a few millimetres, not a path; the front hairline begins with single hairs."""
    ch = person("long_straight")
    H, F, o = build.scalp_strands(ch), build.body(ch), options.scalp(ch)[1]
    assert np.median(np.linalg.norm(H.P[:, 1] - H.P[:, 0], axis=1)) < .002  # long hairs have points close to the root
    h0 = F.h(H.P[:, 0])
    m = (np.abs(h0[:, 0] - engine.part_line(o["part"], h0[:, 2])) < 1.2) & (h0[:, 2] > 2) & (h0[:, 2] < 10) & (h0[:, 1] > 14)
    a, b = H.P[m][:, :5], np.linspace(0, 1, 12)[None, None, :, None]
    Q = (a[:, :-1, None] * (1 - b) + a[:, 1:, None] * b).reshape(-1, 3).astype(float)
    q = F.h(Q[F.sdf(Q)[0] > .0001])  # every visible piece of hair near the parting
    d = 10 * (q[:, 0] - engine.part_line(o["part"], q[:, 2]))
    n = np.histogram(d, np.arange(-8, 8.1, .5))[0].astype(float)
    full = np.mean(np.r_[n[:6], n[-6:]])  # hair 5 to 8 mm away
    bare = .5 * (n[6:-6] < .4 * full).sum()  # millimetres where most of the scalp shows
    assert .5 <= bare <= 4.0 and n[14:18].min() > 0, (bare, (n / full).round(2))  # and single hairs cross it
    e = np.linspace(-.1, 1.2, 14)
    r = engine.edge_density(e, 0.0)
    assert (np.diff(r) >= 0).all() and r[3] < .1 and r[6] < .5 and r[-1] > .97


def test_natural_texture():
    """Nobody chose a texture: it follows the ancestry, and tight coils stay short, dense and off the scalp."""
    got = {}
    for an in ("african", "european", "asian"):
        got[an] = [options.natural_texture(c, STYLES["low_fade"]) for c in (Character({"params": {"identity." + an: 1.0, "identity.face_seed": s}}) for s in range(14))]
    assert got["african"].count("coily") >= 9 and "coily" not in got["european"] + got["asian"] and len(set(got["european"])) > 1
    assert options.natural_texture(person("long_straight", **{"identity.african": 1.0}), STYLES["long_straight"]) is None
    ch = person("low_fade", 1.0, **{"hair.texture": "coily"})
    H = build.scalp_strands(ch)
    lift = build.body(ch).sdf(H.P[:, -1].astype(float))[0]
    top = field.pool("scalp").h[H.unit][:, 1] > 17
    way = np.linalg.norm(np.diff(H.P[top], axis=1), axis=2).sum(1) / np.maximum(np.linalg.norm(H.P[top, -1] - H.P[top, 0], axis=1), 1e-5)
    assert np.median(way) > 1.7 and .003 < np.median(lift[top]) < .020, (np.median(way), np.median(lift[top]))


def test_colour_is_fast():
    ch = person("long_layered", **{"hair.color": "blond"})
    H = build.scalp_strands(ch)
    ch.scene(1, ["hair"])
    took = []
    for color in ("cherry", "bright_red", "copper"):  # the best of three: the computer may be busy with something else
        other = person("long_layered", **{"hair.color": color, "hair.ombre": .5, "hair.streaks": .3})
        assert build.scalp_strands(other) is H  # the very same strands
        t = time.time()
        sc = other.scene(1, ["hair"])
        took.append(time.time() - t)
        if took[-1] < 4:
            break
    assert min(took) < 4, took
    assert {s.role for s in sc.strands} >= {"scalp", "brow", "lash", "vellus"}
    assert sc.materials["hair"].params["sigma"][0] < sc.materials["hair"].params["sigma"][1]


def test_face():
    ch = person("crew", 1.0, **{"beard.style": "full"})
    for kind, lo, hi in (("brows", 500, 1700), ("lashes", 250, 600), ("beard", 9000, 40000), ("fuzz", 40000, 160000)):
        d = facial.get(ch, kind)
        assert lo < len(d["P"]) < hi, (kind, len(d["P"]))
        assert np.isfinite(d["P"]).all() and d["tri"].shape == (len(d["P"]), 3) and np.allclose(d["bary"].sum(1), 1, atol=1e-4)
    l = facial.get(ch, "lashes")
    up = l["upper"]
    assert .0065 < np.percentile(l["L"][up], 90) < .0125 and .004 < np.percentile(l["L"][~up], 90) < .009
    # never on the eyeball side: every root is farther from the eye centre than the eyeball surface
    for s in ("l", "r"):
        c, r = ch.shape.eye[s]
        m = l["left"] == (s == "l")
        assert np.linalg.norm(l["P"][m, 0] - c, axis=1).min() > r * .99
    assert facial.get(person("bob", **{"beard.style": "none"}), "beard") is None


def test_masks():
    ch = person("crew", 1.0, **{"beard.style": "goatee"})
    m = hair.skin_masks(ch)
    n = len(ch.shape.V)
    assert all(v.shape == (n,) and v.min() >= 0 and v.max() <= 1 for v in m.values()) and m["beard"].sum() > 100
    f = hair.skin_masks(person("bob", 0.0))
    assert f["beard"].sum() == 0 and f["scalp"].sum() > 500
    assert hair.shade(ch).shape == (3,) and set(hair.shade(ch, all=True)) >= {"scalp", "brow", "beard"}


def test_shell():
    V, F = hair.envelope(person("bob"), 500)
    assert 200 < len(F) <= 520 and F.max() < len(V)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    assert np.unique(e, axis=0, return_counts=True)[1].min() >= 2  # no holes
    assert len(hair.envelope(person("bald"))[0]) == 0


def test_cards():
    from hm.scene import Mesh  # noqa: F401

    for tier, style, sex, lo, hi in ((3, "bob", 0, 5000, 14000), (4, "bob", 0, 1500, 3500), (4, "box_braids", 0, 1500, 3500), (3, "high_ponytail", 0, 5000, 14000), (4, "side_part", 1, 1300, 3500), (3, "big_afro", 0, 9000, 14000), (4, "curly_fro", 0, 2500, 3500)):
        ch = person(style, sex, **({"beard.style": "full"} if sex else {}))
        sc = ch.scene(tier, ["hair"])
        ms = [m for m in sc.meshes if m.role in ("hair_cards", "lashes")]
        n = sum(int((1 + (m.F[:, 2] != m.F[:, 3])).sum()) for m in ms)
        assert lo < n < hi, (tier, style, n)
        for m in ms:
            assert np.isfinite(m.V).all() and m.uv.min() >= 0 and m.uv.max() <= 1 and np.allclose(np.asarray(m.W.sum(1)).ravel(), 1, atol=2e-3), m.name
        size = sc.textures["hair_base_color"].data.shape[0]
        assert size == {3: 2048, 4: 1024}[tier]
        if style in ("bob", "high_ponytail", "box_braids"):
            h = next(m for m in ms if m.name == "hair_cards")
            assert style == "bob" or len(h.meta["chains"]) >= 1


def test_hat():
    import types

    ch = person("afro", 0.0)
    H = build.scalp_strands(ch, 2)
    F = build.body(ch)
    # a simple cap: a ball around the skull, open below
    c = F.back(np.array([[0, 13.5, 3.5]]))[0]
    a, e = np.meshgrid(np.linspace(-np.pi, np.pi, 49), np.linspace(.1, np.pi / 2, 12), indexing="ij")
    V = c + .118 * np.stack([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)], -1).reshape(-1, 3) * F.size
    i = np.arange(49 * 12).reshape(49, 12)
    Q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    sc = types.SimpleNamespace(meta={"headwear": {"mesh": "hat", "mode": "tuck"}}, meshes=[types.SimpleNamespace(name="hat", V=V, F=Q)])
    T = extras.under_hat(ch, sc, H)
    top = lambda q: np.percentile(q.P[..., 1], 99.9)
    lid = c[1] + .118 * F.size + .001
    assert top(H) > lid + .005 and top(T) < lid
    sc.meta["headwear"]["mode"] = "hide"
    assert extras.under_hat(ch, sc, H) is None


def test_auto():
    """Random people get plausible hair without touching a control."""
    got = set()
    for i in range(24):
        ch = Character({"seed": 100 + i})
        got.add(options.style_id(ch))
        assert ch.sex > .5 or options.beard_id(ch) == "none"
    assert len(got) >= 10, got


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print(f"{k} ok {time.time() - t:.1f} s", flush=True)
    print(f"all ok in {time.time() - t0:.0f} s")
