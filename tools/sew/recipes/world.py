"""Everyday dresses the wardrobe lacked, and clothes from around the world."""
from __future__ import annotations

import numpy as np

from hm import geom

from .. import blocks, details as D
from ..families import FOLD, RECIPES, SEAMS_KNIT, Recipe, chinos, measured, regions, shirt, top, trousers
from ..finish import shape_grid, turned
from ..garment import Seg
from ..outerwear import fronts
from ..robes import facing, girdle, hanging, knot, robe
from .wanted import _border

ACROSS = dict(under=(.004, .86, "across"))  # a narrow skirt spans the gap between the legs


def _taut(along=.955, across=1.0):
    """Stretch cloth that is cut shorter than the body: it lies smooth over waist and hips."""

    def build(G, q):
        w = G.who
        top_ = float(w.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
        for k in ("front", "back"):
            y = top_ + G.panels[k].Q[..., 1]
            soft = lambda a, b: 1 / (1 + np.exp(-(y - a) / .018)) - 1 / (1 + np.exp(-(y - b) / .018))
            # the back is hollow above the seat: it needs less cloth than the front
            G.panels[k].sv = along - (.075 if k == "back" else .0) * soft(w.waist_y - .02, w.armpit) - (.075 if k == "back" else .055) * soft(w.hip_y - .02, w.waist_y - .02)
            G.panels[k].su = across

    return build


# ---------------------------------------------------------------- tight stretch dress
top("dress_bodycon", "Bodycon dress", who="female", slot="one_piece", cloth="lycra", mu=.8, fit="tight", ease=-.030, length=.965, sleeve="long", sleeve_slack=.004, neck_shape="scoop", neck_front=.115, neck_back=.045, neck_open=.030, band=.011, band_ratio=.94, rib="jersey",
    fitted=.010, hem_width=.915, extra_build=_taut(), hem=.020, sleeve_hem=.018, thick=.0010, grid=.0125, sim=ACROSS | dict(wrinkles=False), main=dict(fabric="jersey", color="#8e1f2f"),
    info=dict(tags=["bodycon dress", "bodycon", "tight dress", "stretch dress", "pencil dress", "club dress", "party dress", "clubbing", "night out", "cocktail dress", "figure-hugging", "jersey dress", "midi dress"]))
top("dress_bodycon_mini", "Short bodycon dress, sleeveless", who="female", slot="one_piece", cloth="lycra", mu=.8, fit="tight", ease=-.030, length=.815, sleeve="none", strap=.042, neck_shape="scoop", neck_front=.150, neck_back=.080, neck_open=.034, band=.010, band_ratio=.95, arm_band=0, rib="jersey",
    fitted=.010, hem_width=.970, extra_build=_taut(), hem=.020, thick=.0010, grid=.0125, sim=ACROSS | dict(wrinkles=False), main=dict(fabric="jersey", color="#17181c"),
    info=dict(tags=["bodycon dress", "mini dress", "tight dress", "little black dress", "club dress", "party dress", "clubbing", "night out", "short dress", "stretch dress", "sleeveless"]))


# ---------------------------------------------------------------- slip dress
def _slip(id, label, main, info, strap=.011, grid=.0135, thick=.0006, **p):
    """Satin that hangs from two thin straps: a trunk whose shoulders are only as wide as the strap."""

    def build(G):
        q = measured(G.who, p | dict(cloth="satin", sleeve="none", strap=.03))
        q["shoulder"] = 2 * (q["neck"] + strap)
        q["drop"] = .010
        blocks.trunk(G, q, grid)
        G.notes["p"] = q

    def finish(f):
        for l in ("neck", "arm_l", "arm_r"):
            f.hem(l, FOLD, t=2.4 * thick), f.along(l, .0042, "fine")
        f.hem("hem", FOLD), f.along("hem", .010, "fine")
        f.seams(SEAMS_KNIT)

    r = regions({"fabric": "satin", "color": "#c9b8a8"} | main)
    return Recipe(id, label, "one_piece", "female", build, finish, dict(id=id, label=label, slot="one_piece", regions=r, gap=.0018) | info, dict(under=None), thick, p | dict(grid=grid, strap=strap))


_slip("dress_slip", "Slip dress", dict(color="#b9a48f"), dict(tags=["slip dress", "satin dress", "silk dress", "cami dress", "spaghetti straps", "thin straps", "nineties", "90s", "evening", "date night", "minimalist", "bias cut", "midi dress"]),
      fit="slim", ease=.045, length=1.085, neck_shape="v", neck_front=.235, neck_back=.215, neck_back_shape=1.7, neck_open=.043, armhole_low=.018, scoop=.85, fitted=.085, hem_width=1.42, tail=.020)


# ---------------------------------------------------------------- wrap dress
def _tie(front, height=.042, ends=(.40, .33), **kw):
    def belt(f, y):
        X, N = girdle(f, "sash", y, height, t=.0026, region="belt", folds=.0014, front=front, **kw)
        knot(f, "knot", X, N, height * .80, .0024, "belt", ends, spread=.45, puff=.006)

    return belt


robe("dress_wrap", "Wrap dress", who="female", cloth="silk", wrap=.140, vee=.335, fit="slim", ease=.060, length=1.080, hem_width=1.72, tail=.072, sleeve="three_quarter", bicep=.345, cuff=.330, waist=.0, waist_ease=.020, shape=[(.60, 1.13)], belt=_tie(-.85), trim=_border(.022, t=.0016, region="main"), hem=.018, neck_open=.024,
     thick=.0007, grid=.0150, main=dict(fabric="georgette", color="#2f5d50"), more=dict(belt=dict(fabric="georgette", color="#2f5d50")),
     info=dict(tags=["wrap dress", "v-neck dress", "tie waist", "office dress", "day dress", "midi dress", "wedding guest", "work dress", "elegant", "crossover", "belted dress", "seventies"]))


# ---------------------------------------------------------------- knitted vest
def knit_vest(id, label, main, info=None, who="male", rib=.040, hem_band=.058, arm=.026, thick=.0020, grid=.0145, more=None, **p):
    """Sleeveless V-neck pullover with ribbed edges."""

    def build(G):
        q = measured(G.who, p | dict(cloth="knit", sleeve="none", hem_band=hem_band))
        blocks.trunk(G, q, grid)
        G.notes["p"] = q
        blocks.band(G, "hemband", "hem", hem_band, grid * .85, up=False, ratio=.90, cloth="rib", region="rib", stiff=2, gap=.0035, thick=2 * thick)
        blocks.band(G, "collar", "neck", rib * .72, grid * .75, ratio=.92, rank=1, stiff=5, cloth="rib", region="rib", thick=2 * thick)
        for k in "lr":
            blocks.band(G, f"armband_{k}", f"arm_{k}", arm, grid * .75, ratio=.84, stiff=5, cloth="rib", region="rib", thick=2 * thick)

    def finish(f):
        for l in ("hemband", "collar", "armband_l", "armband_r"):
            f.hem(l, FOLD, t=2 * thick)
        f.seams(SEAMS_KNIT | {"band": [(0.0, "ridge", "b")]})

    r = regions({"fabric": "sweater_knit", "color": "#3c4a3a"} | main, rib={"fabric": "rib_knit", "dye": 1, "color": main.get("color", "#3c4a3a")}, **(more or {}))
    return Recipe(id, label, "mid", who, build, finish, dict(id=id, label=label, slot="mid", regions=r, gap=.0055, least=.008) | (info or {}), dict(under=(.009, 1.03)), thick, p | dict(grid=grid, rib=rib, hem_band=hem_band))


knit_vest("sweater_vest", "Sweater vest", dict(color="#4a5a48"), dict(tags=["sweater vest", "knitted vest", "tank top knit", "slipover", "pullunder", "preppy", "golfer", "college", "school", "grandpa", "professor", "argyle", "nerd", "v-neck", "academia"]),
          fit="regular", ease=.090, length=.655, neck_shape="v", neck_front=.215, neck_open=.020, neck_back=.022, shoulder=.362, armhole_low=.034, hem=1.04, gap=.0050, least=.010)


# ---------------------------------------------------------------- shorts to the knee
chinos("shorts_bermuda", "Bermuda shorts", inseam=.285, fit="regular", hem=.030, hem_width=.560, main=dict(fabric="twill", color="#b9a27c"),
       info=dict(tags=["bermuda shorts", "bermudas", "chino shorts", "knee shorts", "walking shorts", "golf shorts", "khaki shorts", "summer", "tourist", "smart casual", "shorts"]))


# ---------------------------------------------------------------- kaftan, abaya, boubou
def _bands(neck=.034, front=.030, cuff=.055, hem=0.0, down=None, region="accent", t=.0018):
    """Contrast bands around the neckline, down the front middle and at the sleeves. down: how far the front band reaches (None: to the hem)."""

    def finish(f):
        q = f.G.notes["p"]
        y0, L = -q["neck_front"], q["length"]
        if front:
            n = 7
            U, V = np.meshgrid(np.linspace(-front, front, n), np.linspace(-L + .003 if down is None else y0 - down, y0 + .002, 120))
            f.patch("band_front", "front", np.stack([U, V], -1), t=t, region=region)
            f.around("band_front", .0024, "fine", ("bottom", "right", "left"))
            f.stitch("band_front", np.stack([np.zeros(100), np.linspace(V[0, 0] + .002, y0 - .001, 100)], 1), "ridge")
        t_ = f.G.notes["trunk"]
        C, ns, nn = t_["C"], t_["ns"], t_["nn"]
        if neck:
            facing(f, "band_neck", [([Seg("front", "top", C, C + nn), Seg("back", "top", ns, C)], ("front", "back")), ([Seg("front", "top", C, C - nn), Seg("back", "top", 2 * C - ns, C)], ("front", "back"))], neck, t=t, region=region, smooth=4)
        if cuff:
            for s in "lr":
                facing(f, "band_cuff_" + s, [([Seg("sleeve_" + s, "bottom", 0, -1)], ("sleeve_" + s,))], cuff, t=t, region=region, lift=.0016, smooth=1)
        if hem:
            facing(f, "band_hem", [([Seg("front", "bottom", 0, -1), Seg("back", "bottom", 0, -1)], ("front", "back"))], hem, t=t, region=region)

    return finish


KAFTAN = dict(slot="one_piece", band=.010, band_ratio=.98, band_cloth="poplin", neck_open=.022, sleeve="long", sim=dict(under=None), hem=.016, sleeve_hem=.014, seams={"armhole": [(0.0, "ridge", "b")]})
top("kaftan", "Kaftan", who="female", cloth="silk", rib="georgette", neck_shape="v", neck_front=.180, neck_back=.026, fit="relaxed", ease=.30, length=1.355, hem_width=2.05, bicep=.56, cuff=.74, sleeve_slack=-.055, shoulder_drop=.030, thick=.0008, grid=.0185,
    extra_finish=_bands(neck=.036, front=.026, cuff=.050), main=dict(fabric="georgette", color="#1f6f78"), more=dict(accent=dict(fabric="floral_jacquard", color="#c9a24a", dye=2)),
    info=dict(tags=["kaftan", "caftan", "moroccan", "arabic", "middle eastern", "loose dress", "resort", "beach cover-up", "bohemian", "embroidered", "djellaba", "eid", "ramadan", "maxi dress"]), **KAFTAN)
top("abaya", "Abaya", who="female", cloth="satin", rib="georgette", neck_shape="crew", neck_front=.080, neck_back=.022, fit="relaxed", ease=.27, length=1.385, hem_width=2.10, bicep=.48, cuff=.54, sleeve_slack=.010, shoulder_drop=.020, thick=.0008, grid=.0185,
    extra_finish=_bands(neck=.022, front=.012, cuff=.040), main=dict(fabric="georgette", color="#141416"), more=dict(accent=dict(fabric="satin", color="#26262b", dye=2)),
    info=dict(tags=["abaya", "black abaya", "muslim", "arabic", "modest", "saudi", "emirati", "middle eastern", "jilbab", "islamic", "gulf", "long black dress", "chador"]), **KAFTAN)
top("boubou", "Boubou", who="male", cloth="poplin", rib="poplin", neck_shape="v", neck_front=.170, neck_back=.026, fit="oversized", ease=.44, length=1.36, hem_width=2.20, bicep=.80, cuff=1.02, armhole=.36, sleeve_slack=-.060, shoulder_drop=.060, thick=.0008, grid=.0205,
    extra_finish=_bands(neck=.046, front=.052, cuff=0, down=.230), main=dict(fabric="poplin", color="#2b4fa0"), more=dict(accent=dict(fabric="floral_jacquard", color="#e2c15a", dye=2)),
    info=dict(tags=["boubou", "bubu", "agbada", "grand boubou", "african", "west african", "nigerian", "senegalese", "dashiki", "wax print", "ankara", "wide robe", "kaftan"]), **KAFTAN)


# ---------------------------------------------------------------- thobe
def _thobe(f):
    q = f.G.notes["p"]
    for s in "lr":
        f.along("cuff_" + s, .060, "top")
    f.patch("chest_pocket", "front", shape_grid(.108, .128, corner=.010) + [.100, -.190], t=.0014, mouth="top", puff=.0008)
    f.around("chest_pocket", .0018, "fine")


top("thobe", "Thobe", who="male", slot="one_piece", cloth="poplin", band_cloth="stiff", rib="poplin", collar=dict(region="main", stand=.030, stand_front=.024, leaf=.046, point=.066, spread=-.026), placket=.330, neck_open=.006, collar_ease=.030, fit="regular", ease=.165, sleeve="long", sleeve_slack=.012, bicep=.410, cuff=.285,
    length=1.435, hem_width=1.42, hem=.030, sleeve_hem=.026, thick=.0009, grid=.0180, sim=dict(under=None), extra_finish=_thobe, seams={"armhole": [(.0030, "top", "b")]}, main=dict(fabric="poplin", color="#f1f0ea"),
    more=dict(buttons=dict(fabric="pearl", color="#f3f0e6"), thread=dict(fabric="poplin", color="#dedcd2")),
    info=dict(tags=["thobe", "thawb", "dishdasha", "kandura", "arab", "saudi", "emirati", "gulf", "qatari", "sheikh", "muslim", "white robe", "middle eastern", "ankle-length shirt", "jubba", "galabeya"]))


# ---------------------------------------------------------------- sherwani
def _sherwani(f):
    q = f.G.notes["p"]
    k = f.who.H / 1.803
    L = q["length"]
    gold = dict(t=.0017, region="accent")
    facing(f, "band_front", [([Seg("front_l", "left", 0, -1)], ("front_l",))], .040, step=.0055, **gold)
    for s in "lr":
        facing(f, "band_cuff_" + s, [([Seg("sleeve_" + s, "bottom", 0, -1)], ("sleeve_" + s,))], .070, **gold)
        Q = f.G.panels["front_" + s].Q
    C = f.grids["collar"].Q
    x = np.linspace(C[0, 0, 0] + .001, C[0, -1, 0] - .001, 150)
    for h in (.12, .88):
        f.stitch("collar", np.stack([x, np.full(150, C[0, 0, 1] + h * (C[-1, 0, 1] - C[0, 0, 1]))], 1), "ridge")
    g = f.grids["collar"]
    g.region = "accent"
    fronts(f, lambda m, s: (f.patch("welt_" + s, "front_" + s, turned(shape_grid(.140, .018), (.150, -.560 * k), 5) if s == "l" else m(turned(shape_grid(.140, .018), (.150, -.560 * k), 5))[:, ::-1], t=.0024, puff=.0003)))
    f.patch("chest_welt", "front_l", turned(shape_grid(.095, .020), (.125, -.235 * k), 6), t=.0024, puff=.0003, region="accent")
    # slits at both sides, below the hip
    B = f.grids["back"].Q
    y0 = B[0, :, 1].min() + .001
    for i, sg in ((0, -1), (-1, 1)):
        y = np.linspace(y0 + .004, -.700 * k, 70)
        x = np.interp(y, B[:, i, 1], B[:, i, 0]) - sg * .004
        f.lip(f"slit{i}", "back", np.stack([x, y], 1), .012, .0028, side=-sg)


shirt("sherwani", "Sherwani", slot="outer", cloth="suiting", ext=.018, buttons=13, collar=False, stand=.044, cuff=0, tail=.0, back_longer=0, yoke=0, pocket=False, fit="slim", ease=.130, length=1.055, hem=1.300, shape=[(.46, .965)], bicep=.375, cuff_size=.270, cuff_ratio=1.0, first=.030, last=.36, thick=.0013, grid=.0165,
      button=dict(d=.0135, t=.0048, holes=0, lift=.0022), stitch="blind", extra_finish=_sherwani, sim=dict(under=(.010, 1.05)), gap=.0050, least=.009, main=dict(fabric="floral_jacquard", color="#efe4c9"),
      more=dict(accent=dict(fabric="floral_jacquard", color="#b48a3a", dye=2), buttons=dict(fabric="brushed_gold", color="#caa24c"), thread=dict(fabric="poplin", color="#cdb98a")),
      info=dict(tags=["sherwani", "achkan", "indian", "pakistani", "groom", "wedding", "bollywood", "nehru", "south asian", "mughal", "prince", "maharaja", "festive", "knee-length coat", "diwali", "eid"]))


# ---------------------------------------------------------------- salwar
def _salwar(f):
    b = f.grids["waistband"].Q
    x, h = np.linspace(b[0, 0, 0], b[0, -1, 0], 240), b[-1, 0, 1]
    for k in (.3, .7):
        f.stitch("waistband", np.stack([x, np.full(240, h * k)], 1), "top")
    for l in ("hem_l", "hem_r"):
        for d in (.010, .020, .030, .040):
            f.along(l, d, "top")


trousers("salwar", "Salwar, loose trousers", who="male", cloth="poplin", fit="wide", heavy=False, shoes=False, thick=.0008, hem=.050, waistband=.034, hip=1.10, thigh=.74, knee=.62, hem_width=.300, inseam=.735, grid=.0175, extra_finish=_salwar, main=dict(fabric="poplin", color="#e9e2d0"),
         info=dict(tags=["salwar", "shalwar", "salwar kameez", "shalwar kameez", "pakistani", "indian", "punjabi", "patiala", "afghan", "baggy trousers", "loose trousers", "sirwal", "south asian"]))


# ---------------------------------------------------------------- lehenga: choli and skirt; both are worn with other things too
from ..duo import ORGANZA, before, hugged, knife_pleats, lay_over, rows_as, two_piece  # noqa: E402
from ..families import skirt  # noqa: E402


def _choli(f):
    facing(f, "band_neck", _ring(f), .020, t=.0016, region="accent", smooth=3)
    for s in "lr":
        facing(f, "band_cuff_" + s, [([Seg("sleeve_" + s, "bottom", 0, -1)], ("sleeve_" + s,))], .030, t=.0016, region="accent", lift=.0010, smooth=1)
    facing(f, "band_hem", [([Seg("front", "bottom", 0, -1), Seg("back", "bottom", 0, -1)], ("front", "back"))], .022, t=.0016, region="accent")


def _ring(f):
    """Both halves of a closed neckline, from the front middle to the middle of the back."""
    t = f.G.notes["trunk"]
    C, ns, nn = t["C"], t["ns"], t["nn"]
    return [([Seg("front", "top", C, C + nn), Seg("back", "top", ns, C)], ("front", "back")), ([Seg("front", "top", C, C - nn), Seg("back", "top", 2 * C - ns, C)], ("front", "back"))]


CHOLI = dict(cloth="heavy_jersey", fit="tight", ease=-.005, length=.335, sleeve="short", neck_shape="scoop", neck_front=.150, neck_back=.105, neck_open=.040, band=.007, band_ratio=.98, hem=0, sleeve_hem=0, thick=.0009, grid=.0120)
top("choli", "Choli, short blouse", who="female", slot="top", hem_width=.760, rib="satin", extra_finish=_choli, sim=dict(under=None), main=dict(fabric="satin", color="#8c1633"), more=dict(accent=dict(fabric="floral_jacquard", color="#cda349", dye=2)),
    info=dict(tags=["choli", "sari blouse", "indian blouse", "crop blouse", "lehenga choli", "ghagra choli", "bollywood", "indian", "south asian", "belly dancer", "cropped", "short blouse"]), **CHOLI)


def _border_hem(*bands, panels=("front", "back")):
    """Bands of the second colour at the hem of a skirt: (from, to) in metres above the hem."""

    def finish(f):
        for p in panels:
            g = f.grids[p]
            Q, ids = g.Q, g.ids
            c = Q.shape[1] // 2
            h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, c], axis=0), axis=1))]
            rows = [(int(np.abs(h - a).argmin()), max(int(np.abs(h - b).argmin()), int(np.abs(h - a).argmin()) + 1)) for a, b in bands]
            cut = sorted({0, len(h) - 1} | {x for r in rows for x in r})
            for i, (a, b) in enumerate(zip(cut[:-1], cut[1:])):
                reg = "accent" if any(r[0] <= a and b <= r[1] for r in rows) else g.region
                if b == len(h) - 1:
                    g.ids, g.Q, g.region = ids[a:], Q[a:], reg
                else:
                    f.grid(f"{p}/b{i}", None, Q[a:b + 1], island=f"{p}/b{i}", region=reg, ids=ids[a:b + 1])

    return finish


skirt("skirt_lehenga", "Lehenga skirt", cloth="satin", flare=2.45, length=.930, low=.035, waistband=.040, hem=0, thick=.0010, grid=.0205, zip=False, extra_finish=_border_hem((0, .115), (.150, .172), (.205, .215)), main=dict(fabric="floral_jacquard", color="#8c1633"),
      more=dict(accent=dict(fabric="floral_jacquard", color="#cda349", dye=2)), info=dict(tags=["lehenga", "ghagra", "chaniya", "indian skirt", "wide skirt", "embroidered skirt", "bollywood", "south asian", "wedding", "bride", "festive", "navratri", "maxi skirt", "flared"]))


# ---------------------------------------------------------------- sari
def laid_cloth(f, way, R=36, C=124, folds=7, deep=.0085, t=.0022, gap=.0060, border=(4, 3), end=.17, seed=3, regions_=("main", "accent"), name="pallu", panels=("front", "back", "sleeve_l", "sleeve_r", "skirt_front", "skirt_back", "waistband")):
    """A long cloth that is laid over the finished clothes in pleats that run along it. way(v, n) -> n places for the row v (0 lower or outer edge .. 1 upper or inner edge), far enough outside; it is pushed out of the
    clothes and the body, pleated and given woven borders along both edges (border: rows) and at its end (end: metres)."""
    from scipy.ndimage import gaussian_filter

    w = f.who
    v = np.linspace(0, 1, R + 1)
    X = np.stack([way(q, C + 1) for q in v])
    for _ in range(5):
        X[1:-1, 1:-1] = .4 * X[1:-1, 1:-1] + .15 * (X[:-2, 1:-1] + X[2:, 1:-1] + X[1:-1, :-2] + X[1:-1, 2:])
    S = geom.Surface(f.base, f.G.faces([p for p in panels if p in f.G.panels])[0])

    def free(X, dist):
        sh = X.shape
        for _ in range(4):
            tri, bary, _, pts = S.closest(X.reshape(-1, 3), max_dist=.06)
            n = geom.normalize(np.einsum("nk,nkd->nd", bary, f.N[S.T[np.maximum(tri, 0)]]))
            need = np.where(tri >= 0, np.clip(dist - np.einsum("nd,nd->n", X.reshape(-1, 3) - pts, n), 0, .05), 0)
            D_ = (n * need[:, None]).reshape(sh)
            for _ in range(2):
                D_[1:-1, 1:-1] = np.where(np.abs(D_[1:-1, 1:-1]).sum(-1, keepdims=True) > 0, D_[1:-1, 1:-1], .25 * (D_[:-2, 1:-1] + D_[2:, 1:-1] + D_[1:-1, :-2] + D_[1:-1, 2:]))
            X = X + D_
        return blocks.push_out(w, X, dist + .001, 2)

    X = free(X, gap)
    N = geom.normalize(np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)))
    c = np.array([0, 1, 0]) * X + [0, 0, .01]
    N = N * np.sign((N * (X - c)).sum(-1).mean())
    u, V = np.linspace(0, 1, C + 1)[None], v[:, None]
    wide = np.linalg.norm(np.diff(X, axis=0), axis=-1).sum(0)[None]
    r = np.random.default_rng(seed)
    a = r.uniform(0, 6.3, 6)
    narrow = np.clip(1.25 - wide / .40, .25, 1)  # deep where the cloth is gathered, flat where it lies spread out
    h = deep * narrow * np.abs(np.cos(np.pi * (folds * V + .20 * np.sin(2 * np.pi * (.9 * u + .3 * V) + a[0]) * (1 - narrow * .6)))) ** .6
    h = h + .0030 * (1 - narrow) * (1 + np.sin(2 * np.pi * (2.2 * V + .5 * u) + a[1])) + .0016 * np.sin(2 * np.pi * (3.1 * u + 1.3 * V) + a[2])
    X = X + N * gaussian_filter(np.maximum(h, 0), (.5, 1.0), mode="nearest")[..., None]
    X = free(X, .8 * gap)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=-1).mean(0))]
    across = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=-1).max(1))]
    Q = np.stack(np.broadcast_arrays(along[None], across[:, None]), -1)
    P = f.add(X)
    e = int(np.abs(along - (along[-1] - end)).argmin()) if end else C
    b0, b1 = border
    parts = [("low", slice(0, b0 + 1), slice(0, e + 1), 1), ("", slice(b0, R - b1 + 1), slice(0, e + 1), 0), ("up", slice(R - b1, R + 1), slice(0, e + 1), 1)] + ([("end", slice(0, R + 1), slice(e, C + 1), 1)] if end else [])
    for n, i, j, k in parts:
        f.grid(f"{name}{n}", None, Q[i, j], region=regions_[k], ids=P[i, j], island=name)
    free_ = {"low": ("bottom", "left"), "": ("left",), "up": ("top", "left"), "end": ("right", "bottom", "top")}
    for n, *_ in parts:
        g = f.grids[f"{name}{n}"]
        # the grid may have been turned round: name its free sides by where they lie
        sides = []
        for s in ("bottom", "top", "left", "right"):
            q = {"bottom": g.Q[0], "top": g.Q[-1], "left": g.Q[:, 0], "right": g.Q[:, -1]}[s]
            if np.ptp(q[:, 1]) < 1e-6 and (abs(q[0, 1]) < 1e-6 or abs(q[0, 1] - across[-1]) < 1e-6) or np.ptp(q[:, 0]) < 1e-6 and (abs(q[0, 0]) < 1e-6 or abs(q[0, 0] - along[-1]) < 1e-6):
                sides.append(s)
        f.slab(f"{name}{n}", t, free=tuple(sides))
    # it goes with chest and back, never with the arm: a lowered arm would lift the cloth beside the neck
    f.follow(np.arange(P.min(), f.n), np.concatenate([f.G.panels[p].ids.ravel() for p in ("front", "back", "skirt_front", "skirt_back", "waistband") if p in f.G.panels]))
    return X


def reach(f, panels, lo, hi):
    """How far body and clothes reach at a height in a direction (0 front, 90 the wearer's left), as a function (heights, radians)."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    w = f.who
    ids = np.unique(np.concatenate([f.G.panels[p].ids.ravel() for p in panels if p in f.G.panels]))
    B = w.V[np.unique(w.F_torso)]
    P = np.concatenate([f.base[ids], B])
    ys, turn = np.linspace(lo, hi, 60), np.radians(np.arange(-360, 365, 5))
    way = np.stack([np.sin(turn), np.cos(turn)])
    far = np.stack([(P[np.abs(P[:, 1] - y) < .018][:, [0, 2]] @ way).max(0) for y in ys])
    far = gaussian_filter(np.maximum(gaussian_filter(far, (1.5, 1.5), mode="nearest"), far), (1.2, 1.2), mode="nearest")
    I = RegularGridInterpolator((ys, turn), far, bounds_error=False, fill_value=None)
    return lambda y, a: I(np.stack([np.clip(y, lo, hi), a], -1))


def over_shoulder(f, low, high, start=-150.0, stop=(42.0, 32.0), xs=(.168, .094), end_y=.50, end_x=(.235, -.060), panels=("front", "back", "skirt_front", "skirt_back", "waistband")):
    """Way of a sari: from the back round the right side, across the chest to the left shoulder and down the back. low, high: functions (0..1 along the front) -> height of the two edges, metres for a woman of 1.68 m."""
    w = f.who
    k = w.H / 1.678
    r = reach(f, panels, .30 * k, 1.40 * k)

    def way(v, n):
        p = np.linspace(0, 1, 170)
        a = np.radians(start + (stop[0] + (stop[1] - stop[0]) * v - start) * p)
        y = k * ((1 - v) * low(p) + v * high(p))
        d = r(y, a) + .008
        L = np.stack([np.sin(a) * d, y, np.cos(a) * d], -1)
        top = w.ridge(np.array([(xs[0] + (xs[1] - xs[0]) * v) * k]))[0] + [0, .012, 0]
        s = np.linspace(0, 1, 30)[1:, None]
        up = L[-1] * (1 - s) ** 2 + np.array([.5 * (top[0] + L[-1, 0]), top[1] + .004, L[-1, 2] * .97]) * 2 * s * (1 - s) + top * s ** 2
        # down the back
        yb = np.linspace(1.36 * k, end_y * k, 90)
        q = np.clip((1.36 * k - yb) / (1.36 * k - end_y * k), 0, 1)
        x = top[0] * (1 - q ** .8) + (end_x[0] + (end_x[1] - end_x[0]) * v) * k * q ** .8
        z = np.full(90, .10)
        for _ in range(6):
            z = r(yb, np.pi - np.arctan2(x, z))
            z = np.sqrt(np.maximum(z ** 2 - .75 * x ** 2, .004))
        z = -np.maximum.accumulate(z + .010)
        B = np.stack([x, yb, z], -1)
        dn = top * (1 - s) ** 2 + np.array([top[0], top[1] + .004, B[0, 2] * .97]) * 2 * s * (1 - s) + B[0] * s ** 2
        A = np.concatenate([L, up, dn, B[1:]])
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        return np.stack([np.interp(np.linspace(0, l[-1], n), l, A[:, c]) for c in range(3)], 1)

    return way


def front_pleats(x0=-.045, pitch=.026, n=7, spread=.60, depth=.0075, panel="skirt_front"):
    """Relief of the folded front of a sari: n knife pleats side by side that open towards the hem."""

    def relief(name, Q):
        if name != panel:
            return None
        Q = np.asarray(Q, float)
        x, y = Q[..., 0], Q[..., 1]
        down = np.clip((y.max() - y) / np.ptp(y), 0, 1)
        t = (x / (1 + spread * down) - x0) / pitch
        k = t - np.floor(t)
        fold = np.minimum(k / .72, np.clip((1 - k) / .28, 0, 1)) ** .8  # rises slowly, falls steeply
        side = np.clip(np.minimum(t, n - t) / .35, 0, 1)
        return depth * (.45 + .55 * down) * fold * side * np.clip(down / .03, 0, 1)

    return relief


def _sari(f):
    _border_hem((0, .070), panels=("skirt_front", "skirt_back"))(f)
    facing(f, "band_neck", _ring(f), .014, t=.0016, region="accent", smooth=3)
    for s in "lr":
        facing(f, "band_cuff_" + s, [([Seg("sleeve_" + s, "bottom", 0, -1)], ("sleeve_" + s,))], .026, t=.0016, region="accent", lift=.0010, smooth=1)
    laid_cloth(f, over_shoulder(f, lambda p: .950 + .365 * p ** 3.0, lambda p: 1.062 + .305 * p ** .85))


two_piece("sari", "Sari", dict(cloth="satin", flare=.62, low_end=.030, low=.0, top=1.035, region="main"), cloth="heavy_jersey", fit="tight", ease=.0, length=.325, sleeve="short", neck_shape="scoop", neck_front=.135, neck_back=.120, neck_open=.040, hem_width=.765, grid=.0140, skirt_grid=.0220, skirt_thick=.0010, waistband=.034, gap=.0030, least=.006,
          extra_finish=_sari, main=dict(fabric="georgette", color="#a3142a"), more=dict(skirt=dict(fabric="georgette", color="#a3142a", dye=1), choli=dict(fabric="satin", color="#c2912f", dye=3), accent=dict(fabric="floral_jacquard", color="#d9b04e", dye=2)), region="choli",
          info=dict(tags=["sari", "saree", "indian", "bollywood", "indian dress", "south asian", "bengali", "tamil", "sri lankan", "bride", "wedding", "diwali", "festive", "silk sari", "nivi", "traditional", "hindu"]))


# ---------------------------------------------------------------- japan: hakama, haori
from ..robes import cushion, rope, waistline  # noqa: E402


def _hakama(f):
    k = f.who.H / 1.803
    for s, m in (("l", 1), ("r", -1)):  # pressed pleats: five in front, one behind, on each side
        n = "front_" + s
        Q = f.grids[n].Q
        lo, hi = Q[0], Q[-1]
        a0, a1 = lo[:, 0].min(), lo[:, 0].max()
        b0, b1 = hi[:, 0].min(), hi[:, 0].max()
        for i, u in enumerate((.14, .32, .50) if m > 0 else (.86, .68, .50)):
            y = np.linspace(lo[:, 1].min() + .008, hi[:, 1].min() - .012, 120)
            q = np.clip((y - y[0]) / (y[-1] - y[0]), 0, 1)
            x = (a0 + (a1 - a0) * u) * (1 - q) + (b0 + (b1 - b0) * u) * q
            f.lip(f"pleat{i}_{s}", n, np.stack([x, y], 1), .018, .0060, side=-m)
        n = "back_" + s
        Q = f.grids[n].Q
        lo, hi = Q[0], Q[-1]
        y = np.linspace(lo[:, 1].min() + .008, hi[:, 1].min() - .012, 120)
        q = np.clip((y - y[0]) / (y[-1] - y[0]), 0, 1)
        x = lo[:, 0].mean() * (1 - q) + hi[:, 0].mean() * q
        f.lip("pleatb_" + s, n, np.stack([x, y], 1), .018, .0060, side=m)
    P = ("front_l", "front_r", "back_l", "back_r", "waistband")
    y = float(f.base[f.G.ids("waistband")][:, 1].mean())
    X, N = girdle(f, "band", y - .012, .044, t=.0036, region="belt", tight=4, stitch=(.004, .040), panels=P)
    X2, N2 = waistline(f, y - .012, .0075, .030, 4, 4, panels=P)
    # the bow lies across, its ends hang down
    p, n = X[X.shape[0] // 2, 0], N[0]
    for i, (sg, L, up) in enumerate(((1, .105, .004), (-1, .105, .004), (1, .085, -.016), (-1, .085, -.016))):
        t = np.linspace(0, 1, 9)
        q = p + np.outer(t * L * sg, [1.0, 0, 0]) + np.array([0, up, 0]) + np.outer(.010 + .006 * np.sin(np.pi * t) + (0 if i < 2 else .004), n)
        q[:, 2] -= .30 * (t * L) ** 2 / .16
        f.strap(f"bow{i}", q, np.repeat(n[None], 9, 0), .024, .0040, region="belt")
    f.strap("bow_knot", p + np.outer(np.linspace(-.022, .022, 9), [0, 1.0, 0]) + np.outer(.012 + .008 * np.sqrt(1 - np.linspace(-1, 1, 9) ** 2), n), np.repeat(n[None], 9, 0), .026, .0040, region="belt")
    for sg, L in ((1, .30), (-1, .26)):
        hanging(f, f"end{sg}", p + n * .008 + np.array([sg * .012, -.010, 0]), .22 * sg, L, .026, .0030, region="belt", lift=.0060)
    # stiff board behind
    b = f.spot("back_l", np.array([[f.grids["back_l"].Q[-1, -1, 0] - .002, f.grids["back_l"].Q[-1, -1, 1] - .01]]))[0][0]
    U, V = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(0, 1, 7))
    half = .125 - .040 * V
    X3 = np.stack([-U * half, y - .030 + .092 * V, np.zeros_like(U)], -1)
    from ..robes import TRUNK  # noqa: F401
    r = np.linalg.norm(X2[1][:, [0, 2]] - X2[1][:, [0, 2]].mean(0), axis=1)
    back = X2[1][:, 2].min()
    X3[..., 2] = back - .004 + .55 * (U * half) ** 2 / .11
    f.grid("board", X3, np.stack([U * half, .092 * V], -1), region="belt")
    f.slab("board", .0050, free=("left", "right", "top", "bottom"))


trousers("hakama", "Hakama", who="male", cloth="twill", fit="wide", heavy=False, shoes=False, thick=.0011, hem=.020, waistband=.036, rise=.345, hip=1.24, thigh=.93, knee=1.02, hem_width=1.10, inseam=.720, grid=.0190, extra_finish=_hakama, main=dict(fabric="twill", color="#2a3048"),
         more=dict(belt=dict(fabric="twill", color="#2a3048", dye=2)), info=dict(tags=["hakama", "japanese", "samurai", "aikido", "kendo", "ronin", "swordsman", "wide pleated trousers", "pleated trousers", "archer", "kyudo", "miko", "shrine", "traditional", "edo"], layer=33))


def _haori(f):
    # the cord that holds the fronts: two loops with tassels
    k = f.who.H / 1.803
    ends = []
    for s, m in (("l", 1), ("r", -1)):
        Q = f.grids["front_" + s].Q
        e = Q[:, 0 if s == "l" else -1]
        y = -.330 * k
        A, N = f.spot("front_" + s, np.array([[np.interp(y, e[:, 1], e[:, 0]) + m * .020, y]]))
        ends.append((A[0] + N[0] * .006, N[0]))
    (a, na), (b, nb) = ends
    t = np.linspace(0, 1, 17)[:, None]
    mid = .5 * (a + b) + np.array([0, -.040, .010])
    P = a * (1 - t) ** 2 + mid * 2 * t * (1 - t) + b * t ** 2
    rope(f, "himo", P, r=.0036, region="cord")
    c = P[8]
    for i, x in enumerate((-.010, .010)):
        z = np.linspace(0, 1, 6)
        f.solid(f"tassel{i}", *D.tube(c + np.outer(z * .055, [x * 2, -1.0, .06]) + [x, -.004, .004], .001 * np.array([2.5, 4.2, 4.6, 4.9, 5.2, 4.6]), 9), "cord", "cord")
    D.button(f, "front_l", (-.004, -.330 * k), d=.001, t=.0005) if False else None


def _haori_band(f, left, right):
    facing(f, "band", [(left, ("front_l", "back")), (right, ("front_r", "back"))], .048, t=.0030, region="main", smooth=6)


robe("haori", "Haori", who="male", slot="outer", cloth="linen", wrap=.004, part=(.022, .060, .16), vee=.420, fit="relaxed", ease=.24, length=.900, hem_width=1.34, neck_open=.016, neck_back=.030, bicep=.56, cuff=.64, sew_cuff=.45, sleeve_slack=-.070, shoulder_drop=.030, waist_ease=None, belt=None, trim=_haori_band, hem=.024, placket_stiff=40,
     thick=.0011, grid=.0180, sim=dict(under=(.012, 1.10)), gap=.0080, least=.013, extra_finish=_haori, main=dict(fabric="linen", color="#2c3a4f"), more=dict(cord=dict(fabric="satin", color="#e4dcc8", dye=2)),
     info=dict(gap=.0060, tags=["haori", "happi", "hanten", "kimono jacket", "noragi", "japanese jacket", "japanese", "samurai", "ronin", "edo", "traditional", "open jacket", "anime", "swordsman"]))


# ---------------------------------------------------------------- china: hanfu
def _hanfu(f):
    for p in ("front_l", "front_r", "back"):
        Q = f.grids[p].Q
        y = f.G.notes["belt_table"]
        c = Q.shape[1] // 2
        rows_as(f, p, 0, float(y - Q[0, c, 1]), "skirt")
    for s in "lr":
        facing(f, "band_cuff_" + s, [([Seg("sleeve_" + s, "bottom", 0, -1)], ("sleeve_" + s,))], .050, t=.0018, region="accent", lift=.0016, smooth=1)
    y = f.G.notes["belt_y"]
    X, N = girdle(f, "sash", y, .105, t=.0034, region="belt", tight=4, folds=.0006)
    X, N = waistline(f, y - .012, .0070, .020, 3, 4)
    girdle(f, "sash_trim", y + .040, .012, t=.0030, region="accent", gap=.0044, tight=4)
    p, n = X[1, 0], N[0]
    for i, (sg, L, w) in enumerate(((1, .74, .030), (-1, .66, .030))):
        hanging(f, f"ribbon{i}", p + n * (.004 + .003 * i) + np.array([sg * .012, 0, 0]), .10 * sg, L, w, .0018, region="accent", lift=.0050, sway=.05)
    for sg in (1, -1):  # bow
        t = np.linspace(0, 1, 17)
        o = np.sin(np.pi * t)
        P = p + n * .008 + np.outer(sg * .070 * np.sin(np.pi * t) ** .8, [1.0, 0, 0]) + np.outer(.026 * np.sin(2 * np.pi * t) - .020 * o, [0, 1.0, 0]) + np.outer(.010 * o, n)
        f.strap(f"loop{sg}", P, np.cross(np.gradient(P, axis=0), n), .022, .0016, region="accent")


def _at_belt(up):
    def build(G, q):
        top_ = float(G.who.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
        G.notes["belt_table"] = G.who.waist_y + up - top_

    return build


robe("hanfu", "Hanfu", who="female", cloth="silk", wrap=.150, vee=.400, fit="relaxed", ease=.130, length=1.440, hem_width=2.35, tail=.03, bicep=.46, cuff=1.02, sleeve_slack=-.020, neck_back=.026, waist=.085, waist_ease=.070, belt=None, trim=_border(.052, region="accent"), hem=.012, thick=.0008, grid=.0185,
     extra_build=_at_belt(.085), extra_finish=_hanfu, main=dict(fabric="georgette", color="#eef0ea", dye=3), more=dict(accent=dict(fabric="floral_jacquard", color="#4f7f86"), belt=dict(fabric="satin", color="#b8d2cf"), skirt=dict(fabric="georgette", color="#8fb5b3", dye=1)),
     info=dict(tags=["hanfu", "chinese", "chinese dress", "wuxia", "xianxia", "han dynasty", "tang", "ming", "imperial", "traditional chinese", "wide sleeves", "ruqun", "goddess", "fairy", "ancient china", "historical"], cut="any"))


# ---------------------------------------------------------------- korea: hanbok
def _hanbok_collar(f, left, right):
    facing(f, "band", [(left, ("front_l", "back")), (right[1:], ("front_r", "back"))], .036, t=.0026, region="accent", smooth=6)
    facing(f, "white_collar", [(left[1:], ("front_l", "back")), (right[1:], ("front_r", "back"))], .017, t=.0022, region="white", lift=.0032)


def _hanbok(f):
    for s in "lr":
        facing(f, "band_cuff_" + s, [([Seg("sleeve_" + s, "bottom", 0, -1)], ("sleeve_" + s,))], .055, t=.0018, region="accent", lift=.0024, smooth=1)
    # the two long ribbons, tied into one loop on the wearer's right chest
    y = -.215 * f.who.H / 1.678
    A, N = f.spot("front_l", np.array([[-.030, y]]))
    p, n = A[0] + N[0] * .003, N[0]
    for i, (sg, L) in enumerate(((1, .78), (-1, .70))):
        hanging(f, f"ribbon{i}", p + n * (.004 + .0035 * i) + np.array([sg * .010, 0, 0]), .10 * sg, L, .046, .0018, region="ribbon", lift=.0060, sway=.03)
    t = np.linspace(0, 1, 19)
    o = np.sin(np.pi * t)
    P = p + n * .010 + np.outer(.095 * o ** .8, [1.0, .12, 0]) + np.outer(.030 * np.sin(2 * np.pi * t) - .010 * o, [0, 1.0, 0]) + np.outer(.012 * o, n)
    f.strap("loop", P, np.cross(np.gradient(P, axis=0), n), .036, .0018, region="ribbon")
    f.strap("loop_knot", p + n * .012 + np.outer(np.linspace(-.020, .020, 7), [0, 1.0, 0]) + np.outer(.004 * (1 - np.linspace(-1, 1, 7) ** 2), n), np.repeat(n[None], 7, 0), .024, .0022, region="ribbon")
    _border_hem((.040, .120), panels=("skirt_front", "skirt_back"))(f)


two_piece("hanbok", "Hanbok", dict(cloth=ORGANZA, flare=2.05, top=1.190, low_end=.040), cloth="satin", fit="slim", ease=.110, wrap=.050, vee=.200, length=.375, neck_open=.016, neck_back=.022, hem_width=.985, bicep=.40, cuff=.33, sleeve_slack=.0, grid=.0150, skirt_grid=.0240, thick=.0010, skirt_thick=.0010, trim=_hanbok_collar, hem=.010,
          gap=.0060, least=.010, extra_finish=_hanbok, main=dict(fabric="georgette", color="#f3e3b8", dye=2),
          more=dict(skirt=dict(fabric="georgette", color="#b3273f", dye=1), accent=dict(fabric="floral_jacquard", color="#7a2a3c", dye=3), ribbon=dict(fabric="satin", color="#b3273f", dye=1), white=dict(fabric="poplin", color="#f6f4ee", dye=0)),
          info=dict(tags=["hanbok", "korean", "korean dress", "joseon", "jeogori", "chima", "traditional korean", "k-drama", "seollal", "chuseok", "gisaeng", "palace", "historical", "wedding"]))


# ---------------------------------------------------------------- vietnam: ao dai with its wide trousers
def _slit_dress(id, label, main, more=None, info=None, who="female", cloth="satin", grid=.0140, thick=.0008, open_at=-.010, collar=.040, extra_finish=None, sim=None, slot="top", **p):
    """A long tight tunic that is open at both sides from the waist down (open_at: metres above the natural waist)."""

    def build(G):
        w = G.who
        q = measured(w, {"gap": .0050, "least": .008, "thick": 2 * thick, "collar_ease": .026} | p | {"cloth": cloth, "open_sides": True})
        t = blocks.trunk(G, q, grid)
        G.notes["p"] = q
        C, R1, Rr = t["C"], t["R1"], t["R1"] + t["R2"]
        y = w.waist_y + open_at - t["H0"] - G.notes["raised"]
        r0 = int(np.abs(G.panels["front"].Q[:R1, 0, 1] - y).argmin())
        G.sew(Seg("front", "right", r0, R1), Seg("back", "left", r0, R1), "plain")
        G.sew(Seg("front", "left", r0, R1), Seg("back", "right", r0, R1), "plain")
        G.lines["arm_l"] = [Seg("front", "right", R1, Rr), Seg("back", "left", Rr, R1)], True
        G.lines["arm_r"] = [Seg("back", "right", R1, Rr), Seg("front", "left", Rr, R1)], True
        for k in ("front", "back"):
            G.lines["rim_" + k] = [Seg(k, "left", r0, 0), Seg(k, "bottom", 0, 2 * C), Seg(k, "right", 0, r0)], False
        blocks.sleeve(G, q, grid, "l"), blocks.sleeve(G, q, grid, "r")
        blocks.band(G, "collar", "neck", collar, min(grid * .75, .0095), ratio=.97, rank=1, stiff=5, cloth="stiff", region="main", thick=2.2 * thick)

    def finish(f):
        f.hem("collar", FOLD, t=2.4 * thick)
        for l in ("rim_front", "rim_back", "cuff_l", "cuff_r"):
            f.hem(l, FOLD, t=2.2 * thick), f.along(l, .007, "fine")
        f.seams(SEAMS_KNIT | {"armhole": [(0.0, "ridge", "b")]})
        if extra_finish:
            extra_finish(f)

    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=regions({"fabric": "satin"} | main, **(more or {})), gap=.0030) | (info or {}), dict(under="trousers") | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, open_at=open_at, collar=collar))


def _ao(f):
    q = f.G.notes["p"]
    # the slanted closing from the neck to the armpit
    y0 = -q["neck_front"]
    c = np.stack([np.linspace(.004, .150, 60), y0 + .001 - .085 * np.linspace(0, 1, 60) ** 1.15], 1)
    f.lip("closing", "front", c, .010, .0016, side=1)
    for i in (12, 30, 48):
        D.button(f, "front", c[i], d=.0095, t=.0040, holes=0, lift=.0008)


_slit_dress("ao_dai", "Ao dai tunic", dict(fabric="georgette", color="#c8213a"), more=dict(buttons=dict(fabric="brushed_gold", color="#d7b45a"), thread=dict(fabric="satin", color="#8f1527")), extra_finish=_ao, fit="slim", ease=.040, fitted=.045, length=1.300, hem_width=1.120, sleeve="long", sleeve_slack=.010, bicep=.300, cuff=.235, neck_open=.004, neck_back=.018,
            info=dict(tags=["ao dai", "vietnamese", "vietnam", "tunic", "long tunic", "side slits", "tet", "lunar new year", "traditional", "southeast asian", "stand collar", "elegant", "school uniform"]))
trousers("trousers_palazzo", "Palazzo trousers", who="female", cloth="satin", fit="wide", heavy=False, shoes=False, thick=.0008, hem=.018, waistband=.034, thigh=.72, knee=.70, hem_width=.74, above_floor=.030, grid=.0165, main=dict(fabric="satin", color="#efebe2"),
         info=dict(tags=["palazzo pants", "palazzo trousers", "wide-leg trousers", "wide leg pants", "wide trousers", "flowing trousers", "silk trousers", "ao dai trousers", "culottes", "elegant", "summer", "loose trousers"]))


# ---------------------------------------------------------------- stretch jersey lies on the body like a skin
def _skin_tight(X):
    """Everything between bust and hem; the sleeves keep the folds of the drape."""
    return np.clip((.205 - np.abs(X[:, 0])) / .035, 0, 1) * np.clip((1.40 - X[:, 1]) / .06, 0, 1)


for _id in ("dress_bodycon", "dress_bodycon_mini"):
    before(RECIPES[_id], hugged(_skin_tight, gap=.0052, creases=.0016))
before(RECIPES["hanbok"], lay_over(("front_l", "front_r", "back"), ("skirt_front", "skirt_back", "waistband")))
before(RECIPES["salwar"], hugged(lambda X: np.clip((X[:, 1] - .70) / .22, 0, 1), rounds=16, gap=.008, edge=.02))
RECIPES["sari"].relief = front_pleats()
