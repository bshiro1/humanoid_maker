"""Every shape control: has an effect, does the same left and right, makes no folds or spikes; lids and lips stay closed; it is fast.

    python tests/test_shapes.py                 the checks
    python tests/test_shapes.py --table 0       numbers of every control at both ends on a woman (1: a man), worst first
"""
import functools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scipy.spatial import cKDTree  # noqa: E402

from hm import geom, measure, model, registry, sculpt, traits  # noqa: E402
from hm.character import Character, _data  # noqa: E402

b = model.base()
ONE_SIDED = ("crooked", "broken", "shift", "asym", "smirk", "uneven.", "mouth.tilt")  # controls that are meant to differ left and right


def person(sex, seed=7, **more):
    c = Character({"seed": seed, "params": {"identity.sex": sex, "identity.asymmetry": 0, **more}})
    c._heel = lambda: 0.0
    return c


def controls():
    P = registry.params()
    return [k for k in _data()["at"] if k in P]


def ends(k):
    p = registry.params()[k]
    return [x for x in (p.max, p.min) if abs(x - p.default) > 1e-6]


@functools.lru_cache(maxsize=1)
def zones():
    F = b.F[b.faces_of("head", "body")]
    hid = b.group("mouth_sock") | b.group("eye_sockets")
    F = F[~hid[F].any(1)]
    e, _ = geom.unique_edges(F)
    near = np.zeros(b.nv, bool)
    for s in ("l", "r"):
        near[np.unique(np.concatenate([sculpt.rows()[s].ravel(), sculpt.rows()["low_" + s].ravel()]))] = True
    A = geom.adjacency(b.nv, F).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    return F, e, np.unique(F), near, A, deg


@functools.lru_cache(maxsize=1)
def lip_pairs():
    """Vertices of the upper lip and what they touch on the lower lip."""
    up, low = np.nonzero(b.group("upper_lip"))[0], np.nonzero(b.group("lower_lip"))[0]
    N = model.vertex_normals(b.V)
    d, i = cKDTree(b.V[low]).query(b.V[up])
    ok = (d < .0016) & (np.einsum("ij,ij->i", N[up], N[low[i]]) < -.3)
    return up[ok], low[i[ok]]


def lip_gap(V):
    """Millimetres between the lips along the line of the mouth; negative: they cut into each other."""
    u, w = lip_pairs()
    N = model.vertex_normals(V)
    n = N[w] - N[u]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return np.einsum("ij,ij->i", V[u] - V[w], n) * 1000


def lid_gap(ch):
    """Millimetres between the edges of the lids when the eyes are shut."""
    Y = sculpt.face_points(ch, {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0})[1].astype(float)
    R, worst = sculpt.rows(), 0.0
    n = int(np.argmin(np.abs(R["u"] - 1))) + 1
    for s in ("l", "r"):
        q, p = Y[R["low_" + s][1]], Y[R[s][1, 1:n - 1]]  # row 0 lies inside, the lids touch at row 1
        p, q = np.abs(p[:, 0:2]) * [1, 1], q[np.argsort(np.abs(q[:, 0]))][:, :2] * [1, 1]
        q[:, 0] = np.abs(q[:, 0])
        above = p[:, 1] > np.interp(p[:, 0], q[:, 0], q[:, 1])  # an upper lid that lies over the lower one is closed
        a, d = q[:-1], np.diff(q, axis=0)
        t = np.clip(np.einsum("pij,ij->pi", p[:, None] - a, d) / np.maximum((d * d).sum(1), 1e-14), 0, 1)
        worst = max(worst, float((np.linalg.norm(p[:, None] - (a + t[..., None] * d), axis=2).min(1) * above).max()))  # seen from the front
    return worst * 1000


def survey(sex, ids=None, lids=True):
    """One row for every control and end: what it does to a person."""
    F, e, skin, near, A, deg = zones()
    base = person(sex)
    V0 = base.shape.V.astype(float)
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    l0 = np.linalg.norm(V0[e[:, 0]] - V0[e[:, 1]], axis=1)
    g0, out = lip_gap(V0), []
    inner = ~near[F].any(1)
    for k in ids or controls():
        for x in ends(k):
            ch = person(sex, **{k: x})
            V = ch.shape.V.astype(float)
            D = V - V0
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            flip = (np.einsum("ij,ij->i", n, n0) < 0) & (np.linalg.norm(n0, axis=1) > 2e-8)
            size = np.linalg.norm(D if k.startswith("teeth") else D[skin], axis=1)
            rough = np.linalg.norm(D - (A @ D) / deg[:, None], axis=1)
            rough[near] = 0
            g = lip_gap(V)
            M = D[b.mirror] * [-1, 1, 1]
            head = k.split(".")[0] in ("eyes", "eyelids", "brow_ridge", "under_eyes", "face", "cheekbones", "cheeks", "forehead", "temples", "head", "nose")
            out.append(dict(id=k, x=x, effect=size.max() * 1000, mirror=np.linalg.norm((D - M)[skin], axis=1).max() * 1000, flips=int((flip & inner).sum()), lid_flips=int((flip & ~inner).sum()),
                            stretch=float((np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) / l0)[l0 > .0012].max()), rough=rough[skin].max() * 1000, lips=float(np.minimum(g, 0).min()), open=float((g - np.maximum(g0, 0)).max()),
                            lids=lid_gap(ch) if lids and head else 0.0))
    return out


def test_every_control():
    t = time.perf_counter()
    ids = controls()
    rows = survey(0, ids[::2]) + survey(1, ids[1::2])
    none = sorted({r["id"] for r in rows if r["effect"] < .3})
    uneven = sorted({r["id"] for r in rows if r["mirror"] > max(.3, .03 * r["effect"]) and not any(w in r["id"] for w in ONE_SIDED)})
    folds = [(r["id"], r["x"], r["flips"]) for r in rows if r["flips"] > (30 if r["id"].startswith("ears.") else 12)]  # the points of elven ears are pulled out of a few faces
    lips = [(r["id"], r["x"], round(r["lips"], 2), round(r["open"], 2)) for r in rows if r["lips"] < -1.9 or r["open"] > 1.0 and r["id"] not in ("mouth.parted", "teeth.tusks")]
    lids = [(r["id"], r["x"], round(r["lids"], 2)) for r in rows if r["lids"] > .5]
    print("  %d controls, %d shapes, %.0f s | weakest effect mm %.2f | worst: mirror mm %.3f, flipped faces %d, lips cut %.2f, lips open %.2f, lids open %.2f" % (
        len(ids), len(rows), time.perf_counter() - t, min(r["effect"] for r in rows), max([r["mirror"] for r in rows if not any(w in r["id"] for w in ONE_SIDED)]),
        max(r["flips"] for r in rows), min(r["lips"] for r in rows), max(r["open"] for r in rows if r["id"] not in ("mouth.parted", "teeth.tusks")), max(r["lids"] for r in rows)))
    assert not none, ("no effect", none)
    assert not uneven, ("left and right differ", uneven)
    assert not folds, ("folds", folds)
    assert not lips, ("lips", lips)
    assert not lids, ("lids", lids)


def extreme(i, share=.25, only=None):
    """A person with a quarter of all controls at one of their ends."""
    r = np.random.default_rng(900 + i)
    v = {}
    for k in controls():
        if r.random() < share and (only is None or k.split(".")[0] in only):
            v[k] = float(r.choice(ends(k)))
    return person(i % 2, seed=i, **{**v, "identity.asymmetry": 1.0})


def test_extremes_together():
    worst = dict(flips=0, lips=0.0, lids=0.0, height=0.0)
    F, e, skin, near, A, deg = zones()
    inner = ~near[F].any(1)
    for i in range(16):
        c, c0 = extreme(i), person(i % 2, seed=i)
        V, V0 = c.shape.V.astype(float), c0.shape.V.astype(float)
        assert np.isfinite(V).all()
        n, n0 = (np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]) for X in (V, V0))
        worst["flips"] = max(worst["flips"], int(((np.einsum("ij,ij->i", n, n0) < 0) & inner & (np.linalg.norm(n0, axis=1) > 2e-8)).sum()))
        worst["lips"] = min(worst["lips"], float(lip_gap(V).min()))
        worst["lids"] = max(worst["lids"], lid_gap(c))
        worst["height"] = max(worst["height"], abs(measure.measure_all(c.shape.V)["height"] - c.height_cm))
    print("  a quarter of all controls at their ends, 16 people:", {k: round(v, 2) for k, v in worst.items()})
    assert worst["flips"] < 160 and worst["lips"] > -2.6 and worst["lids"] < .8 and worst["height"] < .3, worst


def test_tables_name_real_controls():
    bad = [(t, i) for t in ("SHOWN", "LEAN", "FAT", "OLD", "TRAINED", "BUILT") for i in getattr(traits, t) if i not in traits.LIMITS]
    assert not bad, bad


def test_fit():
    want = {"chest": 102, "waist": 84, "hips": 98, "inseam": 80, "shoe_size_eu": 43, "weight": 78, "height": 181}
    r = measure.fit({"identity.sex": 1}, want)
    c = person(1, seed=0, **r["params"])
    c.values["identity.asymmetry"] = 1.0
    got = r["measured"]
    off = {k: round(got["foot"] / 1 - measure.shoe_to_foot(43) if k == "shoe_size_eu" else got[k] - w, 2) for k, w in want.items()}
    print("  wanted minus reached:", off, "|", r["message"])
    assert not r["missed"] and max(map(abs, off.values())) <= 1.0
    r = measure.fit({"identity.sex": 0}, {"waist": 55, "hips": 130, "weight": 50, "height": 175})
    assert r["missed"] and "not possible" in r["message"]


def test_speed():
    person(0).shape
    T = []
    for i in range(12):
        c = Character({"seed": 100 + i})
        t = time.perf_counter()
        c.shape
        T.append(time.perf_counter() - t)
    print("  seconds for a shape: median %.3f, slowest %.3f" % (np.median(T), max(T)))
    assert np.median(T) < .15


if __name__ == "__main__":
    if "--table" in sys.argv:
        sex = int(sys.argv[sys.argv.index("--table") + 1])
        rows = survey(sex)
        for r in rows:
            r["uneven"] = 0.0 if any(w in r["id"] for w in ONE_SIDED) else r["mirror"] / max(r["effect"], .5) * 100  # percent of the effect
        for key, sign in (("effect", 1), ("mirror", -1), ("uneven", -1), ("flips", -1), ("lid_flips", -1), ("rough", -1), ("lips", 1), ("open", -1), ("lids", -1)):
            print(key + ":", ", ".join("%s%s %.2f" % (r["id"], "+" if r["x"] > 0 else "-", r[key]) for r in sorted(rows, key=lambda r: sign * r[key])[:13]))
        import json

        if len(sys.argv) > 3:
            Path(sys.argv[-1]).write_text(json.dumps([{k: (v if isinstance(v, str) else float(v)) for k, v in r.items()} for r in rows]))
    else:
        for n, f in list(globals().items()):
            if n.startswith("test_"):
                t = time.perf_counter()
                f()
                print("ok", n, round(time.perf_counter() - t, 1), "s")
