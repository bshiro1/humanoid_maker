"""Reduced bodies for tiers 3 and 4: budgets, symmetry, bones, blinking, sealed lips, bending, normal maps. No Blender needed."""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import bake, geom, model, poses, tiers  # noqa: E402
from hm.character import Character  # noqa: E402

b = model.base()
SPECS = [{"seed": 9, "params": {"identity.sex": 0, "identity.asian": .6}}, {"seed": 21, "params": {"identity.sex": 1, "identity.age": 75}}]
_kept = {}


def character(i=0):
    if i not in _kept:
        _kept[i] = Character(SPECS[i])
    return _kept[i]


def body(tier, i=0, **opts):
    k = (tier, i, tuple(sorted(opts.items())))
    if k not in _kept:
        _kept[k] = character(i).scene(tier, features=(), **{"posed": False, "bake": False, **opts}).meshes[0]
    return _kept[k]


def tris(F):
    return int(len(F) + (F[:, 2] != F[:, 3]).sum())


def shaped(m, weights):
    X = np.asarray(m.V, np.float64).copy()
    for n, w in weights.items():
        if n in m.morphs:
            i, d = m.morphs[n]
            X[i] += w * d
    return X


def test_budgets_and_indices():
    for tier, lo, hi in ((3, 22000, 24000), (4, 8000, 9000)):
        r, m = tiers.reduced(tier), body(tier, full_body=False)
        n = tris(r["F"])
        assert lo <= n <= hi, (tier, n)
        assert r["F"].min() >= 0 and r["F"].max() < len(r["vertices"]) and r["uvF"].max() < len(m.uv)
        assert len(np.unique(r["vertices"])) == len(r["vertices"])  # every vertex is one of the template
        P = b.V[r["vertices"]]
        T, _ = geom.triangulate(r["F"])
        area = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) / 2
        assert (area > 1e-10).all()
        # left and right are the same mesh
        twin = np.asarray(b.mirror)[r["vertices"]]
        assert set(twin.tolist()) == set(r["vertices"].tolist())
        A = {frozenset(f) for f in r["vertices"][T].tolist()}
        M = {frozenset(f) for f in twin[T].tolist()}
        assert len(A & M) > .985 * len(A), (tier, len(A & M) / len(A))


def test_bones_and_expressions():
    full = body(2)
    skin = np.unique(b.F[b.faces_of(*tiers.SKIN_PARTS)])
    names = {n for i, n in enumerate(b.expr_names) if np.abs(b.expr[:, i].toarray().reshape(-1, 3)[skin]).max() > 1e-3}
    assert len(names) >= 51  # everything but the tongue, which comes with the mouth module
    for tier in (2, 3, 4):
        m = body(tier)
        assert m.W.shape[1] == full.W.shape[1] == len(b.deform_names)
        assert abs(np.asarray(m.W.sum(1)).ravel() - 1).max() < 1e-5 and m.W.data.min() >= 0
        have = {n for n, (i, d) in m.morphs.items() if len(i)}
        missing = {n for n in names if n not in have and not n.startswith("tongue")}
        assert not missing, (tier, missing)
    for tier in (3, 4):
        assert np.diff(body(tier).W.tocsr().indptr).max() <= tiers.INFLUENCES[tier] == 4
    j, w = tiers.top_weights(full.W, 4)
    assert j.shape[1] == 4 and abs(w.sum(1) - 1).max() < 1e-6 and (np.diff(w, axis=1) <= 1e-12).all()


def test_shape_is_kept():
    for i in (0, 1):
        ch = character(i)
        F = b.F[b.faces_of(*tiers.SKIN_PARTS)]
        s = geom.Surface(ch.shape.V.astype(np.float64), F)
        for tier, most in ((3, 1.6), (4, 5.0)):
            d = s.closest(body(tier, i).V)[2]
            assert np.percentile(d, 99) * 1000 < most, (tier, np.percentile(d, 99) * 1000)


def _front(m, X, x, y, z):
    """Depth of the first skin behind a grid of rays that look from the front to the back (-Z). -inf where nothing is hit."""
    O = np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], 1)
    t, tri = geom.Surface(X, m.F).raycast(O, np.tile([0.0, 0, -1], (len(O), 1)))
    return np.where(tri >= 0, z - t, -np.inf).reshape(x.shape)


def test_eyes_close():
    for i in (0, 1):
        ch = character(i)
        for tier in (2, 3, 4):
            m = body(tier, i)
            for s in "lr":
                c, r = ch.shape.eye[s]
                x, y = np.meshgrid(np.linspace(-.015, .015, 61) + c[0], np.linspace(-.010, .010, 41) + c[1])
                q = np.stack([x - c[0], y - c[1]], -1)
                ball = c[2] + np.sqrt(np.maximum(r * r - (q ** 2).sum(-1), 0))
                side = {"l": "Left", "r": "Right"}[s]
                seen = lambda w: (_front(m, shaped(m, {f"eyeBlink{side}": w}), x, y, c[2] + .06) < ball - 1e-4).mean()
                opened, half, closed = seen(0), seen(.5), seen(1)
                assert opened > .10 and half < opened * .75 and closed < .004, (i, tier, s, opened, half, closed)


def test_lips_seal():
    for i in (0, 1):
        ch = character(i)
        lips = ch.shape.V[b.group("lips")] if "lips" in getattr(b, "group_names", ()) else b.landmarks(ch.shape.V)[48:60]
        lo, hi = lips.min(0), lips.max(0)
        x, y = np.meshgrid(np.linspace(lo[0] * .92, hi[0] * .92, 81), np.linspace(lo[1], hi[1], 61))
        ref = _front(body(2, i), np.asarray(body(2, i).V, float), x, y, hi[2] + .05)
        wide = _front(body(2, i), shaped(body(2, i), {"jawOpen": 1}), x, y - .01, hi[2] + .05)
        for tier, hole, most in ((3, .008, .06), (4, .012, .14)):
            m = body(tier, i)
            gap = (_front(m, np.asarray(m.V, float), x, y, hi[2] + .05) < ref - .006).mean()
            assert gap < hole, (i, tier, gap)
            now = _front(m, shaped(m, {"jawOpen": 1}), x, y - .01, hi[2] + .05)
            differ = ((now < hi[2] - .02) != (wide < hi[2] - .02)).mean()  # the open mouth has the same outline
            assert differ < most, (i, tier, differ)


def test_joints_bend():
    ch = character(1)
    F = b.F[b.faces_of(*tiers.SKIN_PARTS)]
    for name in ("sit", "fists", "arms_crossed"):
        D = model.pose_transforms(ch.shape.J, poses.pose({"pose.name": name}, ch.shape.J))[1]

        def bend(W, V):
            A = (W @ D.reshape(len(D), 16)).reshape(-1, 4, 4)
            return np.einsum("nij,nj->ni", A[:, :3, :3], np.asarray(V, float)) + A[:, :3, 3]

        s = geom.Surface(bend(b.weights, ch.shape.V), F)
        for tier, most in ((3, 2.0), (4, 6.0)):
            m = body(tier, 1)
            d = s.closest(bend(m.W, m.V))[2] * 1000
            assert np.percentile(d, 99) < most, (name, tier, np.percentile(d, 99), d.max())


def test_normal_map_matches_the_full_surface():
    ch = character(0)
    for tier, size in ((3, 1024), (4, 512)):
        sc = ch.scene(tier, features=(), posed=False, texture_size=size)
        m = sc.meshes[0]
        N = bake.smooth_normals(m.V, m.F)
        for part in ("head", "body"):
            mat = sc.materials["skin_" + part]
            img = sc.textures[mat.maps["normal"]].data
            assert img.shape == (size, size, 3) and img.dtype == np.uint8 and img[..., 2].min() > 60
            f = m.fmat == m.materials.index("skin_" + part)
            low = bake.Corners(m.V, m.F[f], m.uv, m.uvF[f], N)
            flat = np.full((size, size, 3), (128, 128, 255), np.uint8)
            got, mask = bake.shade_normals(low, img)
            want, seen = bake.shade_normals(tiers._high_surface(ch)[part], flat)
            k = mask & seen
            a = np.degrees(np.arccos(np.clip((got[k] * want[k]).sum(-1), -1, 1)))
            assert k.mean() > .3 and a.mean() < .7 and np.percentile(a, 98) < 2.5, (tier, part, a.mean(), np.percentile(a, 98))


def test_hidden_skin_goes():
    ch = character(0)
    for tier in (2, 3, 4):
        sc = ch.scene(tier, features=(), posed=False, bake=False)
        cover = np.zeros(b.nv, bool)
        cover[(ch.shape.V[:, 1] > .95) & (ch.shape.V[:, 1] < 1.25)] = True
        before = tris(sc.meshes[0].F)
        sc.hidden = cover
        tiers.hide_skin(sc)
        m = sc.meshes[0]
        assert before * .5 < tris(m.F) < before * .97
        left = np.unique(m.F)
        y = np.asarray(m.V)[left, 1]
        assert not ((y > 1.03) & (y < 1.17) & (np.abs(np.asarray(m.V)[left, 0]) < .08)).any()


def mixed_up(ch, tier, size=.012):
    """Share of the dressed person where a player sees another garment than on the full version: rays from 8 sides, rest pose."""
    from hm import outfit
    from hm.outfit import coarse, fit

    placed = outfit.clothed(ch)[0]
    laid = coarse.stack(ch, tier, placed, outfit.GAP[tier], outfit.SINK[tier])
    lo, hi = np.min([p.V.min(0) for p in placed], 0), np.max([p.V.max(0) for p in placed], 0)
    c, y = (lo + hi) / 2, np.arange(lo[1], hi[1], size)
    side = np.arange(-.75, .75, size)
    O, D = [], []
    for a in np.arange(8) * np.pi / 4:
        d = np.array([np.sin(a), 0, np.cos(a)])
        x, h = (g.ravel() for g in np.meshgrid(side, y))
        O.append(np.c_[c[0] + x * d[2] + 2 * d[0], h, c[2] - x * d[0] + 2 * d[2]]), D.append(np.tile(-d, (len(x), 1)))
    O, D = np.concatenate(O), np.concatenate(D)
    see = []
    for parts in ([(p.V, p.item.F) for p in placed], [laid[id(p)][:2] for p in placed]):
        V, F, who, k = [fit.felt(ch)[0]], [fit.skin()[0]], [np.full(len(fit.skin()[0]), -1)], len(fit.felt(ch)[0])
        for i, (X, f) in enumerate(parts):
            V.append(np.asarray(X, float)), F.append(f + k), who.append(np.full(len(f), i))
            k += len(X)
        T, src = geom.triangulate(np.concatenate(F))
        t, hit = geom.Surface(np.concatenate(V), np.concatenate(F)).raycast(O, D, 1e-6, 4)
        see.append((np.where(hit >= 0, np.concatenate(who)[src[np.maximum(hit, 0)]], -2)))
    a, b = (s.reshape(8, len(y), len(side)) for s in see)
    from scipy.ndimage import minimum_filter, maximum_filter

    calm = np.stack([minimum_filter(x, 3) == maximum_filter(x, 3) for x in a])  # not along the outlines, a centimetre does not matter there
    bad = calm & (a != b)
    names = [p.item.id for p in placed] + ["nothing", "skin"]
    worst = {}
    for i, j in zip(a[bad], b[bad]):
        worst[names[j] + " instead of " + names[i]] = worst.get(names[j] + " instead of " + names[i], 0) + 1
    n = max((a >= 0).sum(), 1)
    return bad.sum() / n, {k: round(v / n, 4) for k, v in sorted(worst.items(), key=lambda q: -q[1])[:4]}


def test_layers_do_not_cut_through_each_other():
    """A shirt under dungarees: light versions are laid on each other again (hm/outfit/coarse.py)."""
    ch = Character({"seed": 4, "params": {"identity.sex": 0, "top.item": "dress_shirt", "dress.item": "overalls_denim", "shoes.item": "clogs"}})
    for t in (3, 4):
        s, what = mixed_up(ch, t)
        print(f"  tier {t}: {100 * s:.2f} % shows the wrong garment", what)
        assert s < (.01 if t == 3 else .025)


def test_light_versions_look_like_the_full_one():
    """What a player sees of them from 16 sides (tools/outfit_light.py): outline, shading, colour, depth."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
    import outfit_light as light
    from hm.outfit import library

    for k in ("clogs", "hat_straw_wide", "overalls_denim", "cape_fur", "necklace_pearl"):
        it = library.item(k)
        eye = light.Eye(it, None if it.moves == "cloth" else it.ref.astype(float), light.kind_of(it) == "tiny")
        s = {t: eye(*it.lod(t)[:2]) for t in (3, 4)}
        print("  ", k, s)
        assert s[3][0] < .12 and s[4][0] < .22, (k, s)


def test_occlusion_and_speed():
    ch = character(0)
    sc = ch.scene(4, features=(), posed=False)
    tiers.occlusion(ch, sc, 512)
    a = sc.textures[sc.materials["skin_head"].maps["occlusion"]].data
    assert a.shape == (512, 512) and a.dtype == np.uint8 and a.min() < 150 and a.max() == 255 and a.mean() > 200
    x = ch.scene(3, features=(), posed=False).textures
    t = time.perf_counter()
    y = ch.scene(3, features=(), posed=False).textures
    s = time.perf_counter() - t
    assert all((x[k].data == y[k].data).all() for k in x)  # same character, same picture
    assert s < 4, s
    print(f"  tier 3 with its normal maps: {s:.2f} s")


if __name__ == "__main__":
    t0 = time.perf_counter()
    for k, f in list(globals().items()):
        if k.startswith("test_") and (len(sys.argv) < 2 or sys.argv[1] in k):
            t = time.perf_counter()
            f()
            print(f"ok {k} {time.perf_counter() - t:.1f} s")
    print(f"all good in {time.perf_counter() - t0:.1f} s")
