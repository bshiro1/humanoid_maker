"""Woven dresses with a plain faced neckline: the sheath, the evening dress of the 1920s, the ball gown. Table numbers are for the reference woman (waist .356 below the shoulder point, hips .64)."""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.ndimage import gaussian_filter1d

from hm import geom

from .. import blocks, details as D, drape
from ..duo import ORGANZA, before, hugged, ironed, lay_over, rows_as, two_piece
from ..families import FOLD, HOLD, RECIPES, SEAMS_KNIT, Recipe, measured, regions
from ..garment import Seg
from ..robes import girdle

ACROSS = dict(under=(.004, .86, "across"))  # a narrow skirt spans the gap between the legs


def dress(id, label, main, info, cloth="suiting", grid=.0130, thick=.0009, hem=.030, more=None, extra_build=None, extra_finish=None, sim=None, **p):
    """A sleeveless dress cut in one piece from shoulder to hem; neckline and armholes are faced, so no band shows."""

    def build(G):
        q = measured(G.who, p | dict(cloth=cloth, sleeve="none"))
        blocks.trunk(G, q | dict(cloth=cloth), grid)
        G.notes["p"] = q
        G.notes["top"] = float(G.who.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
        if extra_build:
            extra_build(G, q)

    def finish(f):
        for l in ("neck", "arm_l", "arm_r"):
            f.hem(l, FOLD, t=2.6 * thick)
        f.hem("hem", FOLD, t=2.6 * thick), f.along("hem", hem, "blind")
        f.seams(SEAMS_KNIT)
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "twill"} | main, **(more or {}))
    return Recipe(id, label, "one_piece", "female", build, finish, dict(id=id, label=label, slot="one_piece", regions=r, gap=.0018) | info, dict(under=None) | (sim or {}), thick, p | dict(cloth=cloth, grid=grid))


# ---------------------------------------------------------------- the sheath
def _sheath(f):
    """Darts at bust, waist and back, a hidden zip in the back seam and a short overlapped slit below it."""
    W = f.who.waist_y - f.G.notes["top"]
    F, B = f.grids["front"].Q, f.grids["back"].Q
    q = f.G.notes["p"]
    z = np.linspace(0, 1, 60)
    for s in (1, -1):
        f.stitch("front", np.stack([s * (.084 - .006 * np.sin(np.pi * z)), W + .118 - .250 * z], 1), "groove")
        f.stitch("back", np.stack([s * (.082 - .006 * np.sin(np.pi * z)), W + .150 - .290 * z], 1), "groove")
        edge = F[:, -1] if s > 0 else F[:, 0]
        o = np.argsort(edge[:, 1])
        y = W + .062  # the bust dart climbs from the side seam to the tip of the bust
        x = float(np.interp(y, edge[o, 1], edge[o, 0]))
        f.stitch("front", np.stack([x + (s * .118 - x) * z, y + .040 * z], 1), "groove")
    y0 = float(B[0, :, 1].min()) + .001
    slit = y0 + .165
    f.stitch("back", np.stack([0 * z, slit + (-q["neck_back"] - .001 - slit) * z], 1), "groove")
    f.lip("slit", "back", np.stack([0 * z, y0 + (slit - y0) * z], 1), .014, .0020, side=1)


before(dress("dress_shift", "Sheath dress", dict(fabric="twill", color="#26303f"), dict(tags=["dress", "sheath dress", "shift dress", "office dress", "work dress", "day dress", "business", "cocktail dress", "knee-length dress", "sleeveless", "classic", "elegant", "tailored", "smart", "little black dress", "simple dress", "plain dress"]),
      extra_finish=_sheath, fit="slim", ease=.045, length=.975, strap=.060, neck_shape="boat", neck_front=.088, neck_back=.050, neck_open=.050, armhole_low=.010, scoop=.62, fitted=.040, hem_width=1.015, tail=.006, sim=ACROSS | dict(wrinkles=False)),
       hugged(lambda X: np.clip((1.36 - X[:, 1]) / .08, 0, 1), rounds=90, gap=.0050, edge=.05))


# ---------------------------------------------------------------- the twenties
def fringe(f, name, y, drop, region="fringe", gap=.0032, step=.014, n=168, sheets=2, panels=("front", "back"), lean=.10, flare=.0095, seed=4, ruffle=None, points=None):
    """Rows of threads that hang from a line around the garment at the height y: they fall straight from the widest place they have touched. Two sheets behind each other, so the gaps show threads and not cloth."""
    F = f.G.faces(list(panels))[0]
    q = f.base[F]
    P = np.concatenate([f.base[np.unique(F)], q.mean(1)] + [.5 * (q[:, i] + q[:, (i + 1) % 4]) for i in range(4)])
    B = f.who.V
    P = np.concatenate([P, B[(np.abs(B[:, 0]) < .30) & (B[:, 1] < P[:, 1].min() + .02)]])  # below the hem the threads lie on the legs
    near = P[np.abs(P[:, 1] - y) < .03]
    c0 = np.array([0, .5 * (near[:, 2].min() + near[:, 2].max())])
    th = np.linspace(-np.pi, np.pi, n + 1)[:-1] + np.pi / n
    rnd = np.random.default_rng(seed)

    def outline(h):
        B = P[np.abs(P[:, 1] - h) < .013][:, [0, 2]] - c0
        if len(B) < 40:
            return None
        a, r = np.arctan2(B[:, 0], B[:, 1]), np.hypot(*B.T)
        v = np.array([np.max(r, where=np.abs((a - k + np.pi) % (2 * np.pi) - np.pi) < .05, initial=0) for k in th])
        ok = v > 0
        return gaussian_filter1d(np.interp(th, th[ok], v[ok], period=2 * np.pi), 1.6, mode="wrap")

    for s in range(sheets):
        rows = int(round(drop / step)) + 1
        hs = y - np.linspace(0, drop, rows)
        wave = sum(np.sin(k * th + rnd.uniform(0, 6.3)) * a for k, a in ((9, .5), (17, .8), (31, .6)))
        if ruffle:  # soft folds of uneven width that open towards the edge
            k, a = ruffle
            ph = k * th + sum(rnd.uniform(.2, .6) * np.sin(j * th + rnd.uniform(0, 6.3)) for j in (2, 3, 5, 7))
            wave = a / .0024 * (np.sin(ph) + .35 * np.sin(2 * ph + 1.1)) * (1 + .3 * np.sin(3 * th + rnd.uniform(0, 6.3)))
        R, last = [], None
        for i, h in enumerate(hs):
            r = outline(h)
            hang = None if last is None else last - lean * (hs[i - 1] - h)
            r = hang if r is None else r + gap + .0022 * (sheets - 1 - s) if hang is None else np.maximum(r + gap + .0022 * (sheets - 1 - s), hang)
            last = r
            R.append(r + (.0024 * wave + flare) * (i / (rows - 1)) ** 1.3)
        R = np.array(R)
        Y = np.broadcast_to(hs[:, None], R.shape).copy()
        cut = gaussian_filter1d(rnd.normal(0, .016, n), .7, mode="wrap") - .008 * s
        if ruffle:
            cut = cut * .15
        if points:  # corners of square cloths hang lowest
            m, deep, phase = points
            cut = cut - deep * np.abs(2 * ((m * th / (2 * np.pi) + phase) % 1) - 1) ** 1.25
        Y += cut[None] * (np.linspace(0, 1, rows)[:, None] ** (1 if points else 2))
        X = np.stack([np.sin(th)[None] * R, Y, np.cos(th)[None] * R + c0[1]], -1)[::-1]
        ring = np.concatenate([X, X[:, :1]], 1)
        x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring[-1], axis=0), axis=1))]
        ids = f.add(X)
        Q = np.stack(np.broadcast_arrays(x[None] + .0011 * s, (hs - hs[-1])[::-1][:, None]), -1)
        f.grid(f"{name}{s}", None, Q, region=region, ids=np.concatenate([ids, ids[:, :1]], 1))


def _beads(f, panel, pts, width=.0052, t=.0016, region="accent", lift=.0034):
    """A line of beads: a narrow strip along a path on the table."""
    pts = np.asarray(pts, float)
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0, l[-1], max(8, int(l[-1] / .009)))
    q = np.stack([np.interp(s, l, pts[:, k]) for k in (0, 1)], 1)
    P, N = f.spot(panel, q[None], lift)
    f.strap("beads", P[0], N[0], width, t, region=region)


def _flapper(f):
    H = f.who.hip_y + .055  # the seam that sits low on the hips
    top = f.G.notes["top"]
    y = H - top
    for k, (at, drop) in enumerate(((H - .020, .175), (H - .165, .175), (H - .310, .165))):
        fringe(f, f"fringe_{k}_", at, drop, seed=4 + k)
    girdle(f, "band", H, .034, t=.0022, region="accent", tight=2.5, front=np.pi, panels=("front", "back"))
    z = np.linspace(0, 1, 2)[:, None]
    for i in range(4):  # nested chevrons that open like a fan above the low waist
        low, up, x = y + .030 + .046 * i, y + .205 + .050 * i, .172 - .012 * i
        for s in (1, -1):
            _beads(f, "front", [[0, low], [s * .5 * x, low + .40 * (up - low)], [s * x, up]], width=.0076 if i % 2 == 0 else .0052, t=.0020)
    for i in range(2):
        low, up, x = y + .030 + .060 * i, y + .165 + .060 * i, .165
        for s in (1, -1):
            _beads(f, "back", [[0, low], [s * .5 * x, low + .40 * (up - low)], [s * x, up]], width=.0066, t=.0020)
    for p in ("front", "back"):  # beads around the neckline
        T = f.G.panels[p].Q[-1]
        a = T[np.abs(T[:, 0]) < f.G.notes["p"]["neck"] + .001]
        n = np.gradient(a, axis=0)
        n = np.stack([n[:, 1], -n[:, 0]], 1) / np.linalg.norm(n, axis=1)[:, None]
        n = n * np.sign(-n[len(n) // 2, 1])
        b, m = a + n * .0092, len(a) // 2
        for half in (b[1:m + 1][::-1], b[m:-1]):  # from the middle outwards, as the chevrons
            _beads(f, p, half, width=.0076, t=.0022)


dress("dress_flapper", "Flapper dress", dict(fabric="georgette", color="#17403a"), dict(tags=["flapper dress", "flapper", "1920s", "twenties", "roaring twenties", "art deco", "gatsby", "charleston", "jazz age", "fringe dress", "fringed dress", "beaded dress", "party dress", "evening dress", "speakeasy", "dancer", "drop waist", "vintage dress"]),
      cloth="silk", extra_finish=_flapper, fit="regular", ease=.075, length=1.000, strap=.036, neck_shape="v", neck_front=.165, neck_back=.120, neck_open=.034, armhole_low=.022, scoop=.70, shape=[(.36, .955), (.60, 1.050)], hem_width=1.12, tail=.0, thick=.0007, grid=.0135, hem=.012, sim=ACROSS | dict(wrinkles=False),
      more=dict(accent=dict(fabric="sequins", color="#d8bb7a", dye=2), fringe=dict(fabric="fringe", color="#17403a", dye=1)))


def tier(f, name, y, drop, region="skirt", waves=26, amp=.010, flare=.030, gap=.0045, points=None, n=236, step=.020, lean=.03, seed=7, panels=("skirt_front", "skirt_back", "waistband"), t=.0012):
    """A ring of cloth that is laid over a sewn skirt: a gathered tier, or with points=(how many, metres, phase) a hem of handkerchief corners."""
    fringe(f, name, y, drop, region=region, gap=gap, step=step, n=n, sheets=1, panels=panels, lean=lean, flare=flare, seed=seed, ruffle=(waves, amp), points=points)
    f.slab(name + "0", t, free=("bottom",))


# ---------------------------------------------------------------- the ball gown
def _ball(f):
    q = f.G.notes["p"]
    z = np.linspace(0, 1, 60)
    L = q["length"]
    for s in (1, -1):  # boned seams of the bodice
        for x0, x1, up in ((.046, .092, -.215), (.092, .150, -.250)):
            f.stitch("front", np.stack([s * (x0 + (x1 - x0) * z ** 1.5), -L + .003 + z * (L + up)], 1), "ridge")
        f.stitch("back", np.stack([s * (.050 + .034 * z ** 1.4), -L + .003 + z * (L - .150)], 1), "ridge")
    b = float(-q["neck_back"])
    f.stitch("back", np.stack([0 * z, -L + .003 + z * (L + b - .005)], 1), "groove")
    girdle(f, "sash", f.who.waist_y + .010, .050, t=.0026, region="accent", tight=3, folds=.0016, front=np.pi, panels=("front", "back", "waistband", "skirt_front", "skirt_back"))
    for n in ("skirt_front", "skirt_back"):  # a woven border above the hem
        rows_as(f, n, .030, .165, "trim")


before(two_piece("gown_ball", "Ball gown", dict(cloth=ORGANZA, flare=3.2, gather=1.30, low_end=.012, low=.0, ease=.17, gap=.0070), cloth="suiting", fit="slim", ease=.026, fitted=.020, length=.420, hem_width=.680, sleeve="none", strap=.052, neck_shape="sweetheart", neck_open=.070, neck_front=.168, neck_back=.125, armhole_low=.006, scoop=.62, pinned=True,
          grid=.0140, skirt_grid=.0275, thick=.0011, skirt_thick=.0011, gap=.0034, least=.0042, extra_finish=_ball, hem=.018, main=dict(fabric="satin", color="#6f8fb8"),
          more=dict(skirt=dict(fabric="satin", color="#6f8fb8", dye=1), trim=dict(fabric="floral_jacquard", color="#8ea8cb", dye=2), accent=dict(fabric="satin", color="#d9e2ee", dye=2)),
          info=dict(tags=["ball gown", "ballgown", "princess dress", "princess gown", "princess", "royal", "queen", "full skirt", "fairytale", "cinderella", "debutante", "waltz", "wedding", "prom dress", "quinceanera", "floor-length", "evening gown", "masquerade", "18th century", "19th century"])),
       lay_over(("skirt_front", "skirt_back", "waistband"), ("front", "back"), gap=.0035, rounds=10))
before(RECIPES["gown_ball"], ironed(reach=.10))


# ---------------------------------------------------------------- halter necks: the front hangs from a strap around the neck, the back is bare
STILL = dict(under=None, relax=0, coarse=[], levels=0, wrinkles=False)  # everything falls while it is built


def _halter(back_low=.0):
    """The dress falls with shoulders like any other; then the back is cut off below the shoulder blades and its shoulders go away."""

    def build(G, q):
        G.ready()
        drape.fall(G, coarse=HOLD, levels=1, log=None)
        G.rebase()
        t, b = G.notes["trunk"], G.panels["back"]
        C, ns, nn, R1 = t["C"], t["ns"], t["nn"], t["R1"]
        step = np.linalg.norm(np.diff(b.Q[: R1 + 1, C], axis=0), axis=1).mean()
        r = R1 - int(round(back_low / step))
        b.ids, b.Q = b.ids[: r + 1], b.Q[: r + 1]
        for a in ("su", "sv", "stiff"):
            if np.ndim(getattr(b, a)):
                setattr(b, a, getattr(b, a)[: r + 1])
        seams = []
        for x, y, kind in G.seams:
            if not (isinstance(x, Seg) and isinstance(y, Seg)) or "back" not in (x.panel, y.panel):
                seams.append((x, y, kind))
            elif "top" not in (x.side, y.side):
                cut = lambda s: dataclasses.replace(s, a=0, b=r)
                seams.append((cut(x), cut(y), kind))
        G.seams = seams
        G.lines["neck"] = [Seg("front", "top", ns, C + nn)], False
        G.lines["arm_l"], G.lines["arm_r"] = ([Seg("front", "right", r, -1)], False), ([Seg("front", "left", r, -1)], False)
        G.lines["back_top"] = [Seg("back", "top", 0, -1)], False
        G.pins += list(G.panels)

    return build


def _neck_strap(f, t=.0026, up=.034, region="main", over=.034):
    """From one side of the front over the shoulder, around the nape and down to the other side; it lies on the ends of the front."""
    k, p = f.G.notes["trunk"], f.G.panels["front"]
    step = np.linalg.norm(np.diff(p.Q[:, k["C"]], axis=0), axis=1).mean()
    m = max(2, int(round(over / step)))
    ends, W = [], 0
    for a, b in ((k["C"] + k["nn"], 2 * k["C"]), (0, k["ns"])):
        X = f.X[p.ids[-m - 1:, a:b + 1]]
        ends.append((X.mean(1), f.N[p.ids[-m - 1:, a:b + 1]].mean(1)))
        W = max(W, float(np.linalg.norm(X[-1, -1] - X[-1, 0])))
    (L, nL), (R, nR) = ends
    s = np.linspace(0, np.pi, 61)
    c = .5 * (L[-1] + R[-1])
    P = np.stack([c[0] + .5 * (L[-1, 0] - R[-1, 0]) * np.cos(s), c[1] + up * np.sin(s), c[2] - .095 * np.sin(s)], 1)
    S, N = f.who.surface, f.who.N

    def skin(P):
        tri, b, _, q = S.closest(P, max_dist=.2)
        return q, geom.normalize(np.einsum("nk,nkd->nd", b, N[S.T[tri]]))

    for _ in range(14):
        q, n = skin(P)
        P = q + n * .0040
        P[1:-1] = .5 * P[1:-1] + .25 * (P[2:] + P[:-2])
        P[0], P[-1] = L[-1], R[-1]
    n = skin(P)[1]
    A = np.concatenate([L[:-1] + geom.normalize(nL[:-1]) * .0016, P, R[:-1][::-1] + geom.normalize(nR[:-1][::-1]) * .0016])
    n = np.concatenate([nL[:-1], n, nR[:-1][::-1]])
    for _ in range(5):
        n[1:-1] = .5 * n[1:-1] + .25 * (n[2:] + n[:-2])
        A[1:-1] = .5 * A[1:-1] + .25 * (A[2:] + A[:-2])
    f.strap("neck_strap", A + geom.normalize(n) * .0008, geom.normalize(n), W + .004, t, region=region)


def _seam(waistband, gap=.0012):
    """A narrow band of the same cloth over the join of bodice and skirt: at the light levels a gap in this line showed the skin."""
    def lay(f):
        y = f.X[f.grids["front"].ids[0]][:, 1], f.X[f.grids["back"].ids[0]][:, 1]
        print(f"  lower edge of the bodice: front {y[0].min():.3f} .. {y[0].max():.3f}, back {y[1].min():.3f} .. {y[1].max():.3f}; it has to lie below {f.who.waist_y - .0037 + waistband:.3f}")
        girdle(f, "waist_seam", f.who.waist_y - .0037 + waistband / 2, waistband + .008, t=.0020, gap=gap, region="main", tight=3, front=np.pi, stitch=(.003, waistband + .005), panels=("front", "back", "waistband", "skirt_front", "skirt_back"))
    return lay


def halter(id, label, skirt, main, info, cloth="silk", more=None, back_low=.0, extra=None, waistband=.030, belted=False, over=True, **p):
    def finish(f):
        f.hem("back_top", FOLD, t=.0024)
        _neck_strap(f)
        if not belted:
            _seam(waistband)(f)
        if extra:
            extra(f)

    more = dict(skirt=dict(main) | {"dye": 1}) | (more or {})
    p = dict(fit="slim", ease=.030, fitted=.024, length=.388, hem_width=.682, sleeve="none", strap=.031, neck_shape="v", neck_open=.030, neck_front=.215, neck_back=.060, armhole_low=.010, scoop=.72, pinned=True, grid=.0135, skirt_grid=.0195, gap=.0032, least=.0040) | p
    skirt = {"gap": .0066} | skirt  # its waist lies outside the lower edge of the bodice
    r = two_piece(id, label, skirt, cloth=cloth, waistband=waistband, main=main, more=more, info=info, extra_build=_halter(back_low), extra_finish=finish, sim=STILL, **p)
    return before(r, lay_over(("skirt_front", "skirt_back", "waistband"), ("front", "back"), gap=.0030, rounds=10)) if over else r


def _belted(f):
    y = f.who.waist_y + .010
    X, N = girdle(f, "belt", y, .040, t=.0032, region="belt", tight=3, stitch=(.004, .036), panels=("front", "back", "waistband", "skirt_front", "skirt_back"))
    m = X.shape[0] // 2
    x, n = X[m, 0], N[0]
    side = np.array([n[2], 0, -n[0]])
    for a, b, w, h in ((-.021, 0, .0050, .056), (.021, 0, .0050, .056), (0, .0255, .047, .0050), (0, -.0255, .047, .0050)):
        V, F, uv, uF = D.box(w / 2, h / 2, .0022)
        f.solid("buckle", *D.put((V + [a, b, 0], F, uv, uF), (x + n * .0050, side, np.array([0, 1.0, 0]), n)), "buckle", "button")


halter("dress_halter_belted", "Belted halter dress", dict(cloth="poplin", flare=2.7, gather=1.35, low_end=.430, low=.0, ease=.10), dict(fabric="poplin", color="#b3202e"),
       dict(tags=["halter dress", "belted dress", "1950s", "fifties", "rockabilly", "swing dress", "pin-up", "full skirt", "summer dress", "party dress", "dance dress", "backless", "open back", "knee-length", "red dress"]),
       more=dict(belt=dict(fabric="leather", color="#1b1a1c", dye=2), buckle=dict(fabric="brass", color="#b08d4a")), extra=_belted, belted=True, cloth="poplin", skirt_stiff=1.6)
halter("dress_halter_knee", "Knee-length halter dress", dict(cloth="silk", flare=1.15, gather=1.0, low_end=.455, low=.0, ease=.050), dict(fabric="georgette", color="#7a1c2b"),
       dict(tags=["halter dress", "halter neck", "silk dress", "cocktail dress", "evening", "party dress", "summer dress", "open back", "backless", "knee-length", "date night", "elegant", "flowing"]), waistband=.022, over=False)
halter("dress_halter_long", "Long halter dress", dict(cloth="chiffon", flare=1.55, gather=1.30, low_end=.050, low=.0, ease=.060), dict(fabric="georgette", color="#5b1a66"),
       dict(tags=["halter dress", "long dress", "maxi dress", "flowing dress", "evening dress", "gown", "summer", "beach wedding", "bridesmaid", "open back", "backless", "grecian", "elegant", "floor-length"]), waistband=.050)


def _tiers(f):
    y = f.who.waist_y + .010
    for k, (at, drop, waves) in enumerate(((y, .235, 21), (y - .195, .235, 25), (y - .390, .225, 29))):
        tier(f, f"tier_{k}_", at, drop, waves=waves, amp=.0095 + .001 * k, seed=11 + k, gap=.0040 + .0012 * (2 - k))
    _seam(.040, .0092)(f)  # over the gathered edge of the first tier


def _corners(f):
    y = f.who.waist_y + .010
    tier(f, "under_", y - .10, .430, waves=16, amp=.012, flare=.030, points=(8, .190, .5), seed=21, gap=.0040)
    tier(f, "over_", y, .360, waves=14, amp=.013, flare=.035, points=(8, .180, .0), seed=22, gap=.0085)
    _seam(.040, .0115)(f)


_PURPLE = dict(fabric="georgette", color="#5b1a66")
halter("dress_tiered_halter", "Tiered halter dress", dict(cloth="silk", flare=1.75, gather=1.10, low_end=.440, low=.0, ease=.070), _PURPLE,
       dict(tags=["halter dress", "tiered dress", "ruffles", "ruffled dress", "frills", "layered skirt", "dance dress", "latin", "salsa", "flamenco", "party dress", "summer", "backless", "knee-length"]), waistband=.040, extra=_tiers, belted=True)
halter("dress_handkerchief", "Handkerchief halter dress", dict(cloth="silk", flare=1.50, gather=1.10, low_end=.560, low=.0, ease=.070), _PURPLE,
       dict(tags=["halter dress", "handkerchief hem", "asymmetric hem", "pointed hem", "fairy", "pixie", "summer", "party dress", "flowing", "layered", "bohemian", "dance dress", "backless", "witch"]), waistband=.040, extra=_corners, belted=True)


# ---------------------------------------------------------------- camisole top with a gathered skirt
before(two_piece("dress_camisole", "Camisole dress with full skirt", dict(cloth="poplin", flare=1.55, gather=1.50, low_end=.360, low=.0, ease=.085, gap=.0066), cloth="silk", fit="slim", ease=.040, fitted=.034, length=.404, hem_width=.686, extra_finish=_seam(.026), sleeve="none", strap=.018, neck_shape="scoop", neck_open=.038, neck_front=.185, neck_back=.165, armhole_low=.014, scoop=.80, pinned=True,
                 waistband=.026, grid=.0140, skirt_grid=.0195, thick=.0009, skirt_thick=.0009, gap=.0032, least=.0040, hem=.020, main=dict(fabric="georgette", color="#5d4f86", pattern="ditsy"), more=dict(skirt=dict(fabric="georgette", color="#5d4f86", dye=1)),
                 info=dict(tags=["camisole dress", "strappy dress", "summer dress", "sundress", "floral dress", "midi dress", "full skirt", "gathered skirt", "thin straps", "holiday", "beach", "picnic", "everyday", "casual", "boho"])),
       lay_over(("skirt_front", "skirt_back", "waistband"), ("front", "back"), gap=.0030, rounds=10))


# ---------------------------------------------------------------- lace yoke, suede fringe, studs
def _smooth(id, rounds=70, gap=.0050, top=1.34):
    before(RECIPES[id], hugged(lambda X: np.clip((top - X[:, 1]) / .08, 0, 1), rounds=rounds, gap=gap, edge=.05))


def _yoke(f):
    """Lace from the top of the bust to the neck and above the hem, a ribbon at the waist."""
    r0 = f.G.notes["trunk"]["R1"] * 2 ** f.G.level
    for n in ("front", "back"):
        g = f.grids[n]
        r = r0 + int(round((.030 if n == "front" else .045) / np.linalg.norm(np.diff(g.Q[r0:, g.Q.shape[1] // 2], axis=0), axis=1).mean()))
        ids, Q = g.ids, g.Q
        f.grid(n + "/yoke", None, Q[r:], island=n + "/yoke", region="lace", ids=ids[r:])
        g.ids, g.Q = ids[: r + 1], Q[: r + 1]
        g.meta.pop("lift", None)
        rows_as(f, n, .0, .085, "lace")
    girdle(f, "ribbon", f.who.waist_y + .004, .024, t=.0018, region="accent", tight=2.5, front=np.pi, panels=("front", "back"))


dress("dress_black_lace", "Black dress with lace", dict(fabric="georgette", color="#121114"), dict(tags=["lace dress", "black dress", "lace yoke", "illusion neckline", "evening", "gothic", "cocktail dress", "elegant", "satin", "goth", "vampire", "mourning", "party dress", "knee-length", "sleeveless", "romantic"]),
      cloth="satin", extra_finish=_yoke, fit="slim", ease=.045, length=1.000, strap=.052, neck_shape="boat", neck_front=.070, neck_back=.045, neck_open=.036, armhole_low=.010, scoop=.62, fitted=.036, hem_width=1.200, tail=.020, thick=.0007, sim=dict(wrinkles=False),
      more=dict(lace=dict(fabric="lace_chantilly", color="#121114", dye=1), accent=dict(fabric="satin", color="#1b191d", dye=2)))
_smooth("dress_black_lace")


def _cowgirl(f):
    top = f.G.notes["top"]
    for k, (at, drop) in enumerate(((1.232, .150), (f.who.hip_y + .040, .190), (.622, .175))):
        fringe(f, f"fringe_{k}_", at, drop, seed=31 + k, sheets=1, flare=.012)
    for y in (1.232, f.who.hip_y + .040):
        girdle(f, "seam", y, .012, t=.0022, region="main", tight=2.0, front=np.pi, panels=("front", "back"))
    for p in ("front", "back"):
        f.stitch(p, np.stack([np.linspace(-.12, .12, 60), np.full(60, 1.250 - top)], 1), "top")


dress("dress_fringe_suede", "Fringed suede dress", dict(fabric="suede", color="#8a4a2b"), dict(tags=["suede dress", "fringe dress", "fringed dress", "western", "cowgirl", "festival", "hippie", "boho", "bohemian", "native", "seventies", "70s", "country singer", "rodeo", "short dress", "sleeveless", "leather dress"]),
      cloth="twill", extra_finish=_cowgirl, fit="slim", ease=.060, length=.880, strap=.055, neck_shape="v", neck_front=.150, neck_back=.060, neck_open=.030, armhole_low=.014, scoop=.62, fitted=.060, hem_width=1.080, tail=.0, thick=.0013, sim=ACROSS | dict(wrinkles=False),
      more=dict(fringe=dict(fabric="fringe_suede", color="#8a4a2b", dye=1)))
_smooth("dress_fringe_suede")


def _studs(f):
    """Dark piping with steel studs along the curved seams, a stud every three centimetres."""
    W, L = f.who.waist_y - f.G.notes["top"], f.G.notes["p"]["length"]
    for n, up in (("front", -.115), ("back", -.105)):
        for s in (1, -1):
            y = np.linspace(-L + .012, up, 120)
            x = s * np.interp(y, [-L, W - .20, W, W + .16, up], [.104, .108, .076, .098, .128])
            x = gaussian_filter1d(x, 6, mode="nearest")
            _beads(f, n, np.stack([x, y], 1), width=.0080, t=.0014)
            l = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
            for d in np.arange(.012, l[-1] - .006, .030):
                D.tack(f, n, (np.interp(d, l, x), np.interp(d, l, y)), d=.0085, lift=.0018, sides=10)
    q = f.G.notes["p"]
    B = f.grids["back"].Q
    f.stitch("back", np.stack([np.zeros(80), np.linspace(B[0, :, 1].min() + .001, -q["neck_back"] - .001, 80)], 1), "groove")


dress("dress_studded_grey", "Fitted grey dress with studs", dict(fabric="stretch", color="#8b8d92"), dict(tags=["studded dress", "studs", "fitted dress", "grey dress", "party", "rock", "edgy", "punk", "club", "night out", "short dress", "sheath dress", "cyberpunk", "future", "sleeveless"]),
      extra_finish=_studs, fit="slim", ease=.040, length=.890, strap=.058, neck_shape="crew", neck_front=.080, neck_back=.040, neck_open=.030, armhole_low=.010, scoop=.62, fitted=.032, hem_width=1.000, tail=.004, sim=ACROSS | dict(wrinkles=False),
      more=dict(accent=dict(fabric="stretch", color="#26262a", dye=2), metal=dict(fabric="steel", color="#b9bcc0")))
_smooth("dress_studded_grey", rounds=90)
