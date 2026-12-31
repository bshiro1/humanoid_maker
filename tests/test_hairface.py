"""Brows, lashes, beards and peach fuzz: places, sizes, colours, cards. python tests/test_hairface.py"""
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
import numpy as np  # noqa: E402

from hm import sculpt  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.hair import atlas, cards, color, facecards, facial, masks, options  # noqa: E402

t0 = time.time()


def person(sex=0.0, age=30.0, **kw):
    return Character({"seed": 21, "params": {"identity.sex": sex, "identity.age": age, "identity.european": 1.0, "hair.style": "crew", "hair.color": "brown"} | kw})


def test_lashes():
    for kw in ({}, {"lashes.mascara": .9}, {"lashes.style": "dramatic"}, {"sex": 1.0, "age": 68.0}):
        ch = person(**kw)
        d = facial.get(ch, "lashes")
        up = d["upper"]
        for m, lo, hi, a, b in ((up, 55, 190, .0055, .0155), (~up, 25, 110, .0028, .0095)):
            n = m.sum() / 2
            assert lo < n < hi, n
            assert a < np.percentile(d["L"][m], 80) < b, np.percentile(d["L"][m], 80)
        # in front of the eyeball, outside of the skin
        for s in ("l", "r"):
            c, r = ch.shape.eye[s]
            P = d["P"][d["left"] == (s == "l")]
            assert np.linalg.norm(P.reshape(-1, 3) - c, axis=1).min() > r * .99
        dist = facial.skin(ch).closest(d["P"][:, 4:].reshape(-1, 3))[2]
        assert (dist < -.0002).mean() < .012, (kw, (dist < -.0002).mean())
        # upper ones leave the lid forward and end higher than they began
        eye = np.where(d["left"][:, None], ch.shape.eye["l"][0], ch.shape.eye["r"][0])
        far = lambda k: np.linalg.norm(d["P"][:, k] - eye, axis=1)
        assert (far(-1) > far(0) + .001).mean() > .95, kw
        if not kw:
            P = d["P"][up]
            assert np.median(P[:, -1, 1] - P[:, 0, 1]) > .0004, np.median(P[:, -1, 1] - P[:, 0, 1])


def test_brows():
    n, wild = {}, {}
    for name, kw in dict(groomed={"brows.style": "tapered"}, natural={"brows.style": "natural"}, man={"sex": 1.0, "brows.style": "bushy"}).items():
        d = facial.get(person(**kw), "brows")
        n[name] = len(d["P"]) / 2
        x = np.abs(d["h"][:, 0])
        front, full = ((x > .65) & (x < 1.0)).sum(), ((x > 2.0) & (x < 2.35)).sum()
        assert front < .75 * full, (name, front, full)  # single hairs at the nose
        assert np.std(np.log(d["L"])) > .2 and np.std(np.log(d["R"][:, 1])) > .2  # no two hairs alike
        e = d["P"][:, -1] - d["P"][:, 0]
        a = np.degrees(np.arctan2(e[:, 1], np.abs(e[:, 0])))
        assert np.median(a[x < 1.0]) > 45 and np.median(a[x > 4.6]) < 25  # upright at the nose, lying flat at the tail
        wild[name] = np.std(a[(x > 2.2) & (x < 3.2)])
    assert n["groomed"] < n["man"] and wild["groomed"] < wild["man"], (n, wild)
    old, young = facial.get(person(age=80.0), "brows"), facial.get(person(age=30.0), "brows")
    assert len(old["P"]) < .9 * len(young["P"])
    # left to nature the brows of 80 years are half grey; who asked for brown hair keeps them mostly brown
    grey = lambda **kw: facial.brow_tones(person(age=80.0, **kw))["grey"]
    assert grey(**{"hair.grey": 0.0}) > .3 and .02 < grey() < .2, (grey(**{"hair.grey": 0.0}), grey())


def test_colours():
    red = lambda s: color.seen(s)[0] / color.seen(s)[2]
    for c in ("black", "dark_brown", "brown", "chestnut", "light_brown", "dark_blond", "auburn", "ginger"):
        ch = person(1.0, **{"hair.color": c})
        hair, brow, lash = (np.asarray(t["sigma"]) for t in (options.tones(ch), facial.brow_tones(ch), facial.lash_tones(ch)))
        assert brow @ [.3, .6, .1] >= hair @ [.3, .6, .1] and lash @ [.3, .6, .1] > brow @ [.3, .6, .1] * .8, c
        assert brow[0] / brow[2] > hair[0] / hair[2] - .02, c  # never redder
    sc = person(1.0, 72.0, **{"beard.style": "stubble"}).scene(1, ["hair"])
    assert {"brows", "brows_white", "beard_white"} <= {s.name for s in sc.strands}


def test_beard_edges():
    ch = person(1.0, **{"beard.style": "stubble"})
    pl = facial.FD.pool("beard")
    L, rho = facial.beard_length(facial.beard_params(ch))
    assert ((rho > .02) & (rho < .6)).mean() > .10  # a wide band where it thins out
    neck = pl.h[:, 1] < -1.0
    y = pl.h[neck, 1]
    q = np.array([rho[neck][(y > a) & (y < a + .5)].mean() for a in np.arange(-5, -1, .5)])
    assert (np.diff(q) > -.06).all() and np.ptp(q) > .3 and np.abs(np.diff(q)).max() < .45, q
    m = masks.skin_masks(ch)["beard"]
    assert m.max() <= 1 and ((m > .05) & (m < .5)).sum() > .15 * (m > .05).sum()
    curls = Character({"seed": 5, "params": {"identity.sex": 1.0, "identity.african": 1.0, "beard.style": "short"}})
    P = facial.get(curls, "beard")["P"].astype(float)
    way = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) / np.linalg.norm(P[:, -1] - P[:, 0], axis=1)
    assert np.median(way) > 1.35, np.median(way)  # springs, not bristles


def test_cards():
    spent = {}
    for tier in (2, 3, 4):
        ch = person(1.0, **{"beard.style": "short"})
        sc = ch.scene(tier, ())
        at = atlas.Atlas({2: 4096, 3: 2048, 4: 1024}[tier])
        out = dict(atlas=at, meshes={}, slots=list(range(16)))
        body = cards.Body(sc, ch)
        [facial.get(ch, k) for k in ("brows", "lashes", "beard")]
        t = time.time()
        n = [f(ch, body, at, tier, out) for f in (facecards.brows, facecards.lashes, facecards.beard)]
        spent[tier] = time.time() - t
        lo, hi = {2: (600, 2600), 3: (250, 900), 4: (60, 160)}[tier]
        assert lo < n[0] + n[1] < hi, n
        for name in ("brows", "lashes"):
            V, F, uv, N, B = out["meshes"][name]
            assert np.isfinite(V).all() and 0 <= uv.min() and uv.max() <= 1 and np.allclose(np.asarray(B.sum(1)).ravel(), 1, atol=2e-3)
            d = body.closest(V.astype(float))[2]
            assert (d < -.0006).mean() < .05, (tier, name, (d < -.0006).mean())
        # with closed eyes lashes turn with the lid and keep their length
        V, F, _, _, B = out["meshes"]["lashes"]
        Y = V + B @ (sculpt.face_points(ch, {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0})[1] - ch.shape.V)
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]]])
        size = lambda X: np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
        k = (size(Y) / size(V))[size(V) > .0004]
        assert np.percentile(k, 1) > .45 and np.percentile(k, 99) < 1.8, (tier, np.percentile(k, [1, 50, 99]))
        assert at.cover(atlas.LASH[True]) > .01 and at.cover(atlas.BROW[1]) > .02
    print("   cards of the face:", {k: round(v, 2) for k, v in spent.items()}, "s")


def test_speed():
    ch = person(1.0, **{"beard.style": "full"})
    ch.shape, facial.BL.body(ch), facial.BL.body(ch, False), facial.skin(ch)
    [facial.get(person(1.0, 31.0, **{"beard.style": "full"}), k) for k in ("brows", "lashes", "beard", "fuzz")]  # compiled code is ready
    t = time.time()
    n = [len(facial.get(ch, k)["P"]) for k in ("brows", "lashes", "beard", "fuzz")]
    t = time.time() - t
    print("   strands", n, f"{t:.2f} s")
    assert t < 8 and n[3] <= 62000  # 1 s on a free computer


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print(f"{k} ok {time.time() - t:.1f} s", flush=True)
    print(f"all ok in {time.time() - t0:.0f} s")
