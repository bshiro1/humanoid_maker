"""Cloth: materials, patterns, prints, wear and dirt, and the controls that reach them.

python tests/test_outfit_paint.py          everything, under a minute
python tests/test_outfit_paint.py speed    how long paint() takes on ten garments at 2048 and 4096"""
import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import registry  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.outfit import fabric, fit, library, paint, pattern, prints, state, wear  # noqa: E402

BARE = {"outfit.look": "underwear", "identity.sex": 1}
FULL = BARE | {"top.item": "tshirt", "bottom.item": "jeans", "shoes.item": "sneakers_low"}


def person(**k):
    return Character({"params": FULL | {a.replace("__", "."): b for a, b in k.items()}})


def styles(ch):
    return {st["slot"]: (it, st) for it, st in wear.chosen(ch)}


def differs(a, b):
    """Mean difference of two paintings, 0..255, over what is covered by cloth."""
    return max(np.abs(a[k].astype(np.int16) - b[k]).mean() if k in b else 9.0 for k in a)


def test_fabrics():
    T = fabric.table()
    assert len(T) >= 104
    assert set(T) == {x for g in fabric.GROUPS.values() for x in g.split()}, set(T) ^ {x for g in fabric.GROUPS.values() for x in g.split()}
    it = library.item("tshirt")
    seen = {}
    for n, k in enumerate(T):
        if n % 30 == 0:  # the scans are read by several threads: most of the time goes into unpacking them
            list(paint.pool().map(lambda i: fabric.tile(i, it.metres / 256), list(T)[n:n + 30]))
        m = paint.paint(it, {"fabric": k}, 256)
        assert m["base_color"].std() > 0 and np.isfinite(fabric.get(k)["rough"]), k
        seen[k] = np.concatenate([m["base_color"][::9, ::9].ravel(), m["normal"][::9, ::9].ravel(), m["orm"][::9, ::9].ravel(), m.get("alpha", np.full((256, 256), 255))[::9, ::9].ravel()]).astype(np.int16)
    ks = list(seen)
    twins = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:] if np.abs(seen[a] - seen[b]).max() == 0]
    assert not twins, twins
    assert any("alpha" in paint.paint(it, {"fabric": k}, 1024) for k in ("fishnet", "lace_floral"))


def test_patterns():
    x = np.linspace(-.2, .2, 160, dtype=np.float32)
    s, t = np.meshgrid(x, x)
    listed = {i for g in pattern.GROUPS.values() for i in g.split()}
    assert listed | {"solid"} == set(pattern.DESIGNS), listed ^ set(pattern.DESIGNS)
    for k in pattern.DESIGNS:
        if k == "solid" or pattern.needs_body(k):
            continue
        a = pattern.paint(k, s, t, [pattern.ground(k) if pattern.ground(k) is not None else np.float32([.5, .5, .5])], .0025)
        assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1.01, k
        assert np.ptp(a.reshape(-1, 3), 0).max() > .02, f"{k} shows nothing"


def test_patterns_on_clothes():
    """On a garment with a painted picture and on one without, small and large (the large ones are painted by several threads)."""
    plain = {}
    for i in ("tshirt", "jeans", "dress_shirt", "skirt_midi"):
        it = library.item(i)
        plain[i] = paint.paint(it, {}, 256)
        for k in ("floral", "tartan", "racing_stripes", "roses", "side_stripe"):
            assert differs(paint.paint(it, {"pattern": k}, 256), plain[i]) > .5, (i, k)
    for k in ("floral", "tropical", "circuit"):
        paint.paint(library.item("tshirt"), {"pattern": k}, 1024)


def test_stripes_meet():
    """At the seams that run up the garment, stripes of the two panels meet within a few millimetres."""
    for i, most in (("tshirt", .006), ("dress_shirt", .008), ("skirt_midi", .008), ("sweatshirt_crew", .008)):
        it = library.item(i)
        isl, sh = paint.shifts(it)
        F, U = it.F, it.uvF
        side = {}
        gap, ln = [], []
        for f in range(len(F)):
            for k in range(4):
                a, b = F[f, k], F[f, (k + 1) % 4]
                if a == b:
                    continue
                ua, ub = U[f, k], U[f, (k + 1) % 4]
                if a > b:
                    a, b, ua, ub = b, a, ub, ua
                o = side.setdefault((a, b), (isl[f], ua, ub))
                if o[0] != isl[f]:
                    e1, e2 = (it.uv[ub] - it.uv[ua]) * it.metres, (it.uv[o[2]] - it.uv[o[1]]) * it.metres
                    if min(abs(e1[1]) / np.linalg.norm(e1), abs(e2[1]) / np.linalg.norm(e2)) > .9:
                        t = [.5 * (it.uv[p][1] + it.uv[q][1]) * it.metres + sh[n, 1] for p, q, n in ((ua, ub, isl[f]), (o[1], o[2], o[0]))]
                        gap.append(abs(t[0] - t[1])), ln.append(np.linalg.norm(e1))
        if gap:
            o = np.argsort(gap)
            c = np.cumsum(np.array(ln)[o])
            m = np.array(gap)[o][np.searchsorted(c, c[-1] / 2)]
            print(f"    {i}: stripes miss each other by {m * 1000:.1f} mm on half of the seams")
            assert m < most, (i, m)


def test_prints():
    it = library.item("tshirt")
    base = paint.paint(it, {}, 512)
    for k in prints.ARTS:
        a = prints.make(k, None, "", "", (), "ink", .27, .0015)[0]
        assert .02 < (a[..., 3] > 127).mean() < .98 and a[a[..., 3] > 127][:, :3].std() + a[..., 3].std() > 1, k
    for k in ("wolf", "college", "glitch"):
        assert differs(paint.paint(it, {"prints": [{"art": k, "place": "chest"}]}, 512), base) > .02, k
    for k in prints.PLACES:
        q = library.item("jeans") if "leg" in k or k == "seat" else library.item("longsleeve")
        assert differs(paint.paint(q, {"prints": [{"art": "text", "text": "WORD", "place": k, "colors": ["#ff2020"]}]}, 1024), paint.paint(q, {}, 1024)) > .003, k
    looks = [paint.paint(it, {"prints": [{"art": "heart", "style": k}]}, 512) for k in prints.STYLES]
    assert all(differs(a, b) > .005 for i, a in enumerate(looks) for b in looks[i + 1:])
    for f in prints.FONTS:
        assert differs(paint.paint(it, {"prints": [{"art": "text", "text": "Agent 7", "font": f}]}, 512), base) > .01, f
    from PIL import Image

    with tempfile.TemporaryDirectory() as d:
        f = pathlib.Path(d) / "own.png"
        Image.new("RGBA", (60, 40), (20, 200, 40, 255)).save(f)
        assert differs(paint.paint(it, {"prints": [{"art": "image", "image": str(f)}]}, 512), base) > .1
    paint.paint(it, {"prints": [{"art": "image", "image": "C:/not/there.png"}, {"art": "nonsense"}, {}]}, 256)


def test_words_can_be_read():
    it = library.item("tshirt")
    for cloth in ("#ffffff", "#101114", "#8a8a8a", "#d8cfa0"):
        a, b = (paint.paint(it, {"colors": [cloth], "prints": p}, 1024)["base_color"].astype(int) for p in ([{"art": "text", "text": "READ ME"}], []))
        assert np.abs(a - b).max() > 85, cloth


def test_states():
    for i, skip in (("jeans", ()), ("tshirt", ()), ("leather_jacket", ("pilling", "frayed"))):
        it = library.item(i)
        base = paint.paint(it, {}, 768)
        for k in state.STATES:
            if k in skip:
                continue
            a, b = paint.paint(it, {k: .7}, 768), paint.paint(it, {k: .7}, 768) if i == "jeans" else None
            assert differs(a, base) > (.004 if k in ("pilling", "frayed", "torn") else .08), (i, k, differs(a, base))
            assert b is None or all((a[m] == b[m]).all() for m in a), f"{k} is not the same twice"
        assert (paint.paint(it, {"torn": .8}, 768)["alpha"] < 60).any()
    a, b = (paint.paint(library.item("tshirt"), {"stains": .8, "seed": s}, 512) for s in (0, 1))
    assert differs(a, b) > .05


def test_controls():
    P = registry.params()
    for k in state.STATES:
        assert f"outfit.{k}" in P, k
        assert abs(styles(person(**{f"outfit__{k}": .6}))["top"][1][k] - .6) < 1e-6
    st = styles(person(outfit__mud=.8, top__dirt=-1, outfit__torn=.8, bottom__torn=-1, top__print_text="7", outfit__marks=4))
    assert st["top"][1]["mud"] == 0 and st["bottom"][1]["mud"] == .8
    assert st["bottom"][1]["torn"] == 0 and st["top"][1]["torn"] == .8 and st["underwear_bottom"][1]["torn"] == 0
    assert st["top"][1]["prints"][0]["art"] == "number" and st["top"][1]["seed"] == 4
    assert st["top"][0].info["see_through"] and not library.item("tshirt").info.get("see_through"), "holes must show what lies below, and the wardrobe must stay as it is"
    for k in ("top", "bottom", "dress", "layer", "jacket"):
        assert {p for p, _, *_ in [(c[0],) + tuple(c[1:]) for c in P[f"{k}.print_place"].choices]} <= set(prints.PLACES)
        assert set(P[f"{k}.print"].choice_ids) == {"", "text", "number", "image"} | set(prints.ARTS)
    ch = person(outfit__prints=[{"text": "9", "slot": "top", "place": "back"}, {"print": "wolf"}, {"print": "bolt", "slot": "bottom"}])
    st = styles(ch)
    assert [p["art"] for p in st["top"][1]["prints"]] == ["number", "wolf"] and st["bottom"][1]["prints"][0]["art"] == "bolt"
    woman = Character({"params": {"outfit.look": "underwear", "identity.sex": 0, "top.item": "tshirt", "bottom.item": "jeans", "outfit.torn": .7}})
    assert {"underwear_top", "underwear_bottom"} <= set(styles(woman)), "underwear stays on under torn clothes"


def test_nothing_is_silent():
    say = lambda **k: " | ".join(m for _, _, m in wear.remarks(person(**k)))
    assert not say() and not say(top__print="wolf")
    assert "no picture" in say(top__print_image="C:/not/there.png")
    assert "only with a print" in say(top__print_color="#ff0000")
    st = styles(person(jacket__print="wolf"))  # a print on a jacket brings a jacket
    assert "nothing is worn" in say(jacket__print="wolf") or st["outer"][1]["prints"][0]["art"] == "wolf"
    assert "stain" in say(outfit__stain_color="#00ff00") or person(outfit__stain_color="#00ff00").values["outfit.stains"] > 0  # a colour of stains brings stains
    assert "can carry" in say(outfit__prints=[{"print": "wolf", "slot": "jacket"}])


def test_plain_words():
    P = registry.params()
    for text, pre, want in (("ripped jeans", "bottom", {"bottom.torn": .6}), ("a black t-shirt with a wolf print", "top", {"top.print": "wolf"}), ("muddy boots", "shoes", {"outfit.mud": .5}), ("shirt with the number 10 on the back", None, {"top.print": "number", "top.print_text": "10", "top.print_place": "back"}),
                             ("hoodie that says 'Good Day'", "layer", {"layer.print_text": "Good Day"}), ("not ripped jeans", "bottom", {}), ("vintage tee with a skull graphic", "top", {"top.print": "skull", "top.print_style": "cracked"}), ("blue dress", "dress", {}), ("floral print dress", "dress", {})):
        got = wear.said(text, pre)
        assert got == want, (text, got)
        assert set(got) <= set(P)


def test_socks():
    assert "socks" in styles(person()) and "socks" not in styles(person(socks__item="none")) and "socks" not in styles(person(shoes__item="flip_flops"))


def test_skin_stays_under_holes():
    ch = person(outfit__torn=.8)
    V = ch.shape.V.astype(np.float64)
    from hm import geom

    N = geom.vertex_normals(V, fit.skin()[0])
    whole = person()
    assert fit.hide(fit.dress(ch, wear.chosen(ch)), V, N).sum() < fit.hide(fit.dress(whole, wear.chosen(whole)), V, N).sum()


def test_tier_pictures():
    """Tiers 3 and 4 use the bend picture made for their coarse mesh when the item has one."""
    import copy

    it = copy.copy(library.item("tshirt"))
    it.info = it.info | {"creases": 0}
    flat = np.full((64, 64, 3), (128, 128, 255), np.uint8)
    tilt = np.full((64, 64, 3), (190, 128, 238), np.uint8)
    it.picture = lambda k: {"normal": flat, "normal3": tilt}.get(k)
    a = {t: paint.paint(it, {"tier": t}, 256)["normal"][..., 0].astype(float).mean() for t in (2, 3, 4)}
    assert a[3] > a[2] + 5 and abs(a[4] - a[2]) < 1, a


def speed(n=1):
    out = {}
    for size in (2048, 4096):
        t = []
        for i, st in (("tshirt", {}), ("jeans", {"colors": ["#26334a"]}), ("dress_shirt", {"pattern": "tartan"}), ("sweater_crew", {"pattern": "nordic"}), ("leather_jacket", {}), ("skirt_midi", {"pattern": "floral"}), ("jeans", {"fade": .6, "torn": .4}), ("tshirt", {"prints": [{"art": "wolf"}]}), ("bomber_jacket", {"dirt": .5}), ("sneakers_low", {"mud": .5}))[:: 1 if n > 1 else 2]:
            fine = {"fine": size == 4096}
            it = library.item(i)
            paint.paint(it, st | fine, size)
            a = time.perf_counter()
            paint.paint(it, st | fine, size)
            t.append(time.perf_counter() - a)
            if n > 1:
                print(f"    {size} {i} {json.dumps(st)}: {t[-1]:.2f} s", flush=True)
        out[size] = float(np.mean(t))
        print(f"    paint at {size}: {out[size]:.2f} s on average, {max(t):.2f} s at most")
        if n == 1:
            break
    return out


def test_speed():
    assert speed()[2048] < 2.0  # the goal is .6 on a free computer


if __name__ == "__main__":
    if "speed" in sys.argv:
        speed(2)
        sys.exit()
    t0 = time.time()
    for k, f in list(globals().items()):
        if k.startswith("test_") and (len(sys.argv) < 2 or any(a in k for a in sys.argv[1:])):
            t = time.time()
            f()
            print(f"ok {k} {time.time() - t:.1f} s", flush=True)
    print(f"all good in {time.time() - t0:.1f} s")
