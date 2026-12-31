"""Skin, make-up and marks. Pictures are small (512 px), so this checks logic and colours, not beauty.

python tests/test_skin.py            the quick part (under a minute on a free computer)
python tests/test_skin.py controls   every single skin, make-up and mark control must change the picture
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cv2
import numpy as np  # noqa: E402

from hm import registry  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.skin import facepaint, looks, paint, tattoo  # noqa: E402

S = 512


def person(seed=3, **p):
    ch = Character({"seed": seed, "params": {k.replace("__", "."): v for k, v in p.items()}})
    assert not ch.notes.errors, ch.notes
    return ch


def sheet(ch, part="head", size=S):
    cv = paint.paint(ch, part, size)
    assert np.isfinite(cv.rgb[cv.mask]).all() and np.isfinite(cv.h[cv.mask]).all(), "broken numbers in the skin"  # they come out as pure black
    r, s, m = paint.surface_maps(cv)
    return cv, cv.base_color(), r, m, np.clip(cv.h, -1500, 1500)


def test_tables_agree():
    assert set(looks.DESIGNS) == set(facepaint.DESIGNS) and set(looks.TATTOOS) == set(tattoo.DESIGNS)


def test_same_spec_same_picture():
    a, b = sheet(person())[1], sheet(person())[1]
    assert np.array_equal(a, b)
    assert np.abs(a.astype(int) - sheet(person(4))[1]).mean() > .3


def test_tones():
    """Darker words give darker skin, always redder than green and greener than blue."""
    last = 999
    for t in ("porcelain", "fair", "light", "medium", "olive", "tan", "brown", "dark", "deep"):
        if t not in registry.params()["skin.tone"].choice_ids:
            continue
        cv, img, *_ = sheet(person(**{"skin.tone": t}))
        c = img[cv.mask].reshape(-1, 3).mean(0)
        assert c[0] > c[1] > c[2], (t, c)
        assert c.sum() < last + (12 if t in ("olive", "tan") else 0), (t, c, last)
        last = c.sum()


def test_skin_colour_is_what_was_asked():
    for want in ("#c58c6b", "#6b4330", "#7fae6a", "#6f8fc0"):
        cv, img, *_ = sheet(person(**{"skin.color": want}))
        g = cv.A["r_cheek"] > .8
        got = img[g].reshape(-1, 3).mean(0)
        ask = np.array([int(want[i:i + 2], 16) for i in (1, 3, 5)])
        assert np.abs(got - ask).max() < 26, (want, got.round())


def test_sizes_and_types():
    ch = person()
    for part in ("head", "body"):
        cv, img, r, m, _ = sheet(ch, part)
        assert img.dtype == np.uint8 and img.shape == (S, S, 3) and r.dtype == np.uint8 and m is None
        assert np.isfinite(cv.h).all() and np.abs(cv.h[cv.mask]).max() < 6000  # micrometres
        d, k = cv.displacement()
        assert d.dtype == np.uint16 and k < .012


def test_beard_shadow():
    """Only on skin that grows a beard, stronger for dark hair."""
    dark = {}
    for name, p in (("woman", {}), ("man", {"identity.sex": 1, "beard.style": "none", "hair.color": "dark_brown"}), ("blond", {"identity.sex": 1, "beard.style": "none", "hair.color": "blond" if "blond" in registry.params()["hair.color"].choice_ids else "light_blond", "beard.color": "auto"})):
        ch = person(**{"identity.european": 1, **p})
        cv, img, *_ = sheet(ch)
        ref = paint.paint(person(**{"identity.european": 1, **p, "beard.shadow": -1}), "head", S).base_color() if name != "woman" else img
        dark[name] = ref[cv.A["r_chin"] > .5].astype(float).mean() - img[cv.A["r_chin"] > .5].astype(float).mean()
    assert dark["man"] > 4 and dark["man"] > 1.5 * dark["blond"] and abs(dark["woman"]) < .5, dark


def test_every_look_and_design():
    base = sheet(person())[1].astype(int)
    P = registry.params()
    n = 0
    for pid in ("makeup.look", "facepaint.design"):
        if pid not in P:
            continue
        for c in P[pid].choice_ids:
            if c in ("none", "auto", "custom", "natural"):
                continue
            d = np.abs(sheet(person(**{pid: c}))[1].astype(int) - base)
            assert (d.max(2) > 6).mean() > .0008, (pid, c)
            n += 1
    print(f"  {n} looks and face paints change the face")


def test_random_people_have_whole_skin():
    """Forty random mixtures of everything that touches the skin: no broken numbers, no black faces."""
    r = np.random.default_rng(4)
    P = [p for p in registry.params().values() if "skin" in p.affects]
    for i in range(40):
        v = {}
        for p in r.permutation(np.array(P, object))[: len(P) // (2 + 6 * (i % 2))]:
            if p.kind == "slider":
                v[p.id] = float(r.choice([p.min, p.max, r.uniform(p.min, p.max)]))
            elif p.kind == "choice":
                v[p.id] = str(r.choice(p.choice_ids))
            elif p.kind == "toggle":
                v[p.id] = bool(r.random() < .5)
        v = {k: x for k, x in v.items() if k not in ("skin.color",)}
        cv, img, *_ = sheet(Character({"seed": int(r.integers(1 << 30)), "params": {"identity.sex": float(r.random()), "identity.age": float(r.uniform(18, 90)), **v}}), "head" if i % 3 else "body", 512)
        lum = img[cv.mask].mean(1)
        assert np.median(lum) > 12 and (lum < 4).mean() < .25, (i, float(np.median(lum)), v)


def test_lips_follow_the_shape():
    """The red begins where this person's lip rolls over: with bigger lips the edge moves on the shape, and the red goes with it."""
    from hm.skin import lipline
    from hm.skin.atlas import atlas

    A = atlas("head", 1024)
    seen = []
    for seed in range(1, 13):
        ch = person(seed, **{"identity.sex": (.03, .97)[seed % 2], "identity.age": 20 + 4 * seed})
        hi, lo = lipline.shift(ch)
        for v in (hi, lo):
            assert np.isfinite(v).all() and -2.61 <= v.min() and v.max() <= .71 and abs(v[0]) + abs(v[-1]) < .05 and np.abs(np.diff(v)).max() < .45, (seed, v)
        f = lipline.field(ch, A)
        red = (f > 0) & (A["lip_s"] > -8)
        assert .55 < red.sum() / (A["lip_s"] > 0).sum() < 1.9, seed
        seen.append(hi[[20, 30, 40]])
    assert np.std(seen, axis=0).max() > .25, "everybody has the same lip edge"
    man = sheet(person(1, **{"identity.sex": .97, "beard.style": "stubble"}))[1].astype(float)  # the shadow of a beard stays off the red
    ls, y = cv2.resize(lipline.field(person(1, **{"identity.sex": .97, "beard.style": "stubble"}), A), (S, S)), cv2.resize(A["lip_y"], (S, S))
    up, down = (man[(ls > 1.2) & (ls < 4) & k].mean(0) for k in (y > 1, y < -1))
    assert up[0] / up[1] > .9 * down[0] / down[1], ("upper lip is grey", up, down)


def test_crows_feet_fan_out():
    """The folds beside the eye spread like a fan: no two of them cross (they once looked like a scratched star)"""
    from hm.skin import wrinkles
    from hm.skin.draw import places

    q = places("head")
    for seed in range(14):
        L = [(sd, p) for sd, _, p, _, _ in wrinkles.crows_feet(q, np.random.default_rng(seed), seed / 14)]
        for i, (s, a) in enumerate(L):
            assert np.abs(a[:, 0]).min() > 45, seed  # nothing on the lids
            for t, b in L[i + 1:]:
                if s != t:
                    continue
                u, v = ((np.stack([.75 * np.abs(p[:, 0]) - .66 * p[:, 2], p[:, 1]], 1)) for p in (a, b))
                d, e, w = u[1:, None] - u[:-1, None], v[None, 1:] - v[None, :-1], v[None, :-1] - u[:-1, None]
                k = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
                k = np.where(np.abs(k) < 1e-9, 1e-9, k)
                x, y = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / k, (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / k
                assert not ((x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)).any(), seed


def test_expression_wrinkles_for_games():
    """The extra normal map differs only where the mask says so, every channel has its place, both halves of the face alike."""
    from hm.skin import expression_maps as em, wrinkles

    ch = person(**{"identity.age": 45})
    cv = paint.paint(ch, "head", S)
    n, m = em.maps(ch, cv, S)
    d = np.abs(n.astype(int) - cv.normal()).max(2) > 6
    assert d.mean() > .002, d.mean()
    assert (m.max(2)[d] > 20).mean() > .97, (m.max(2)[d] > 20).mean()
    P = cv.A["P"]
    for i in range(4):
        w = m[..., i].astype(float)
        left, right = w[(P[..., 0] > .002) & cv.A.mask].sum(), w[(P[..., 0] < -.002) & cv.A.mask].sum()
        assert left > 500 and .5 < left / right < 2, (i, left, right)
    known = {n for g in wrinkles.DRIVES.values() for n in g}
    assert all(set(x) <= known for x in em.DRIVERS.values()) and sorted(g for x in em.GROUPS.values() for g in x) == sorted(k for k in wrinkles.DRIVES)
    assert em.weights({"mouthSmileLeft": 1})["b"][0] > .5 > em.weights({"mouthSmileLeft": 1})["b"][1]


def _context(pid):
    """What has to be on for a control to have something to act on."""
    P = registry.params()
    g = pid.split(".")[0]
    out = {}
    on = {"lipstick": {"lipstick.amount": 1}, "eyeshadow": {"makeup.look": "full_glam"}, "eyeliner": {"makeup.look": "full_glam"}, "blush": {"blush.amount": .8}, "contour": {"contour.amount": .8}, "highlight": {"highlight.amount": .8},
          "freckles": {"freckles.amount": .7}, "moles": {"moles.amount": .8}, "wrinkles": {"identity.age": 70, "expression.mood": "happy"}, "makeup": {"makeup.look": "full_glam"}, "brows": {"makeup.look": "full_glam"},
          "glitter": {"glitter.amount": 1}, "face_paint": {"face_paint.design": "sugar_skull", "face_paint.amount": .8}, "bruise": {"bruise.eye_left": 1, "bruise.cheek": 1}, "scars": {"scar.brow": 1, "scar.cheek": 1, "scars.brow": 1, "scars.cheek": 1}}
    out |= on.get(g, {})
    for i in range(1, 7):
        if g == f"tattoo{i}":
            out[f"tattoo{i}.design"] = "tribal" if "tribal" in P[f"tattoo{i}.design"].choice_ids else [c for c in P[f"tattoo{i}.design"].choice_ids if c != "none"][0]
        if g == f"scar{i}":
            k = f"scar{i}.type" if f"scar{i}.type" in P else f"scar{i}.style"
            if k in P:
                out[k] = [c for c in P[k].choice_ids if c != "none"][0]
    if pid.endswith(".flip"):
        out[g + ".design"] = "dragon"
    if pid == "marks.birthmark_size":
        out["marks.birthmark"] = "forehead"
    if pid == "lipstick.second_color":
        out["lipstick.style"] = "ombre"
    if pid == "lipstick.liner_color":
        out["lipstick.liner"] = 1
    if pid == "makeup.concealer":
        out = {}
    if g == "blood":
        out["blood.splatter"] = .7
    return {k: v for k, v in out.items() if k in P and k != pid}


def _seen(ch, part):
    """Colour, shine and relief (one step = 1.5 micrometres) in numbers that can be compared."""
    a = sheet(ch, part)
    return a[1], a[2], (a[4] / 1.5).astype(np.int16)


def every_control(only=None):
    P = registry.params()
    ids = [p for p in P.values() if p.section in ("Skin", "Makeup", "Marks") and any(a in ("skin", "makeup") for a in p.affects) and p.kind != "list" and p.kind != "text" and p.id != "mascara.amount"]  # mascara is on the lashes, see check_controls.py hair
    if only and "/" in only:  # "0/3": the first of three parts, to run them side by side
        i, n = (int(x) for x in only.split("/"))
        ids = ids[i::n]
    elif only:
        ids = [p for p in ids if any(o in p.id for o in only.split(","))]
    dead, cache, t = [], {}, time.time()
    for p in ids:
        ctx = _context(p.id)
        key = repr(sorted(ctx.items()))
        if key not in cache:
            c = person(**ctx)
            cache[key] = [_seen(c, part) for part in ("head", "body")]
        if p.kind in ("slider", "int"):
            vals = [p.max if p.default < p.max else p.min]
        elif p.kind == "toggle":
            vals = [not p.default]
        elif p.kind == "color":
            vals = ["#20c040"]
        else:
            vals = [c for c in p.choice_ids if c != p.default][:2]
        best = 0
        for v in vals:
            c = person(**{**ctx, p.id: v})
            for part, old in zip(("head", "body"), cache[key]):
                new = _seen(c, part)
                best = max(best, *(int((np.abs(n.astype(int) - o.astype(int)).reshape(S * S, -1).max(1) > 2).sum()) for n, o in zip(new, old)))
                if best >= 8:
                    break
            if best >= 8:
                break
        if best < 8:  # pixels of a sheet that is only 512 wide: thin lines cover few of them
            dead.append(p.id)
    print(f"  {len(ids)} controls in {time.time() - t:.0f} s, without effect: {', '.join(dead) or 'none'}")
    return dead


if __name__ == "__main__":
    if "controls" in sys.argv:
        sys.exit(bool(every_control(sys.argv[2] if len(sys.argv) > 2 else None)))
    t0 = time.time()
    want = sys.argv[1:]  # names of single tests, or nothing for all of them
    for k, f in list(globals().items()):
        if k.startswith("test_") and (not want or any(w in k for w in want)):
            t = time.time()
            f()
            print(f"ok {k} {time.time() - t:.1f} s", flush=True)
    print(f"all good in {time.time() - t0:.1f} s")
