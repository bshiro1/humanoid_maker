"""Garments every game project asks for in its first week: lab coats, robes, bathrobe, kilt, kimono, chef's jacket ..."""
import numpy as np

from hm import geom

from .. import details as D
from ..aprons import half_apron
from ..families import FOLD, flip_x, jacket, joggers, shirt, sweat, top
from ..finish import shape_grid, turned
from ..garment import Seg
from ..onepiece import jumpsuit
from ..outerwear import fronts
from ..robes import cinch, cushion, facing, girdle, hanging, kilt, knot, robe, rope, rope_belt, scarf, waistline


# ---------------------------------------------------------------- lab coats
def _patch_pocket(f, name, panel, at, w, h, m=None, corner=.010, t=.0020, hem=.028, puff=.0022, kind="top", turn=0.0):
    """Patch pocket with one row of stitches and a hem at its mouth. at: middle of the upper edge, m: mirror for the right side."""
    q = turned(shape_grid(w, h, corner=corner), at, turn)
    q = q if m is None else m(q)[:, ::-1]
    f.patch(name, panel, q, t=t, mouth="top", puff=puff, mouth_open=.0014)
    f.around(name, .0022, kind)
    f.stitch(name, q[-1] * (1 - hem / h) + q[0] * (hem / h), kind)


def _lab(f):
    q = f.G.notes["p"]
    y = -.665 * f.who.H / 1.803
    fronts(f, lambda m, s: _patch_pocket(f, "pocket_" + s, "front_" + s, (.168, y), .175, .200, None if s == "l" else m))
    _patch_pocket(f, "chest_pocket", "front_l", (.128, -.235), .108, .130, corner=.008, hem=.022, puff=.0012)
    for l in ("hem", "cuff_l", "cuff_r"):
        f.along(l, .024, "top")
    for l in ("edge_l", "edge_r"):
        f.along(l, .0060, "top")
    for n in ("lapel_l", "lapel_r"):
        f.around(n, .0055, "top", ("bottom", "right", "left"))
    f.around("collar", .0055, "top", ("left", "top", "right"))
    # slit behind: the left half laps over the right one
    B = f.grids["back"].Q
    y0 = B[0, :, 1].min() + .001
    c = np.stack([np.zeros(60), np.linspace(y0, y0 + .30, 60)], 1)
    f.lip("slit", "back", c, .012, .0022, side=1)
    f.stitch("back", c + [-.006, 0], "top"), f.stitch("back", np.array([[-.006, y0 + .30], [.020, y0 + .306]]), "bartack")
    # half belt behind
    f.patch("half_belt", "back", shape_grid(.300, .044, corner=.004) + [0, -.435 * f.who.H / 1.803], t=.0024, puff=.0004)
    f.around("half_belt", .0026, "top", ("bottom", "right", "top", "left"))
    for x in (-.128, .128):
        D.button(f, "half_belt", (x, -.457 * f.who.H / 1.803), d=.0180, t=.0032, lift=.0010)


LAB = dict(cloth="twill", rank=True, fit="regular", ease=.20, roll=.265, lapel=.082, gorge=.066, buttons=4, button_gap=.150, waisted=.03, hem=1.36, length=1.055, thick=.0011, grid=.0170, across=.0135, flaps=False, welt=False, front_curve=None, sleeve_buttons=0,
           extra_finish=_lab, main=dict(fabric="twill", color="#eef0f0"), more=dict(buttons=dict(fabric="plastic", color="#e6e4dc"), thread=dict(fabric="poplin", color="#d4d6d6")))
_TAGS = ["lab coat", "white coat", "scientist", "doctor", "laboratory", "chemist", "medical", "pharmacist", "researcher", "professor"]
jacket("lab_coat", "Lab coat", fasten=3, room=.020, info=dict(tags=_TAGS + ["buttoned"]), **LAB)
jacket("lab_coat_open", "Open lab coat", fasten=0, part=(.010, .035, .30), placket_stiff=70, settle=[(.7, 2, .1, 0, .25), (.5, 4, .05, 0, .5), (.4, 12, 0, 0, 1)], info=dict(tags=_TAGS + ["open", "unbuttoned", "mad scientist"]), **LAB | dict(ease=.175, waisted=.05, hem=1.30))  # more cloth than that ripples at the free edge


# ---------------------------------------------------------------- robes
def _border(width, t=.0024, up_to=None, **kw):
    """Collar band of one width around the neck and down the front edge that lies outside. up_to=0: only the neckline."""

    def trim(f, left, right):
        L, R = left if up_to is None else left[1:], right[1:]  # the lower edge of the right front is covered
        facing(f, "band", [(L, ("front_l", "back")), (R, ("front_r", "back"))], width, t=t, **kw)

    return trim


def _sash(height=.060, t=.0032, ends=(.36, .30), region="belt", folds=.0016, **kw):
    def belt(f, y):
        X, N = girdle(f, "sash", y, height, t=t, region=region, folds=folds, **kw)
        knot(f, "knot", X, N, height * .86, t, region, ends)

    return belt


robe("robe_wizard", "Wizard robe", cloth="flannel", wrap=.030, vee=.20, fit="relaxed", ease=.24, length=1.485, hem_width=2.55, bicep=.46, cuff=.60, sleeve_slack=.020, waist=-.030, waist_ease=.060, belt=_sash(.066, region="accent"),
     trim=_border(.042, region="accent"), main=dict(fabric="flannel", color="#2b4379"), more=dict(accent=dict(fabric="satin", color="#b8963f")), info=dict(tags=["robe", "wizard", "mage", "sorcerer", "long robe", "magic", "fantasy", "priest", "wizard robe"]))


# ---------------------------------------------------------------- bathrobe
def _shawl(f, left, right):
    def wide(s, L):
        a = np.minimum(s, L - s)  # from the lower ends
        return .012 + .080 * np.clip((a - .02) / .26, 0, 1) ** .7

    facing(f, "collar", [([left[1], left[2]], ("front_l", "back")), ([right[1], right[2]], ("front_r", "back"))], wide, t=.0060, region="main", roll=.010, roll_width=.022, stitch=(.012,), smooth=12)


def _bath(f):
    fronts(f, lambda m, s: _patch_pocket(f, "pocket_" + s, "front_" + s, (.185, -.66 * f.who.H / 1.803), .165, .180, None if s == "l" else m, t=.0042, puff=.0030, hem=.045))
    for l in ("cuff_l", "cuff_r"):
        f.along(l, .085, "ridge"), f.along(l, .089, "top")


robe("bathrobe", "Bathrobe", cloth="fleece", wrap=.135, vee=.50, fit="relaxed", ease=.21, length=1.10, hem_width=1.46, bicep=.44, cuff=.40, sleeve_slack=-.035, waist=-.015, waist_ease=.075, thick=.0024, grid=.0180, belt=_sash(.052, t=.0050, ends=(.42, .36), region="main", folds=.0010),
     trim=_shawl, hem=.035, stitch="top", extra_finish=_bath, main=dict(fabric="terry", color="#efede6"), more=dict(thread=dict(fabric="poplin", color="#d9d5ca")), info=dict(tags=["bathrobe", "dressing gown", "terry", "towel", "spa", "hotel", "morning", "robe", "wellness"]))


# ---------------------------------------------------------------- scarf
scarf("scarf_wool", "Wool scarf", info=dict(tags=["scarf", "wool scarf", "knitted", "winter", "warm", "neck", "christmas"]), main=dict(fabric="chunky_knit", color="#a3282c"))


# ---------------------------------------------------------------- kimono and yukata
def _kimono_collar(f, left, right):
    facing(f, "band", [(left, ("front_l", "back")), (right[1:], ("front_r", "back"))], lambda s, L: np.full(len(s), .056), t=.0026, region="main", smooth=6)
    facing(f, "under_collar", [(left[1:], ("front_l", "back")), (right[1:], ("front_r", "back"))], .013, t=.0022, region="white", lift=.0032)


def _obi(f, y):
    girdle(f, "obi", y, .165, t=.0045, region="accent", tight=5, stitch=(.004, .161))
    X, N = waistline(f, y, .0085, .014, 3, 5)
    rope(f, "cord", X[1], r=.0040, region="cord")
    p, n = X[1, 0], N[0]
    side = np.array([1.0, 0, 0])
    k = np.linspace(0, 2 * np.pi, 18)
    for j, a in enumerate((.5, -.5)):
        u = np.array([np.cos(a), np.sin(a), 0])
        rope(f, f"knot{j}", p + np.outer(np.cos(k), u) * .011 + np.outer(np.sin(k), n) * .006 + n * .002, r=.0036, region="cord", step=.004)
    B, _ = waistline(f, y + .03, .004, .20, 3, 5, front=np.pi)
    z = float(B[:, 0, 2].min())  # the drum bow behind: a soft cushion, and the flap that comes out below it
    cushion(f, "tail", (0, y - .060, z + .008), .235, .150, .022, region="accent")
    cushion(f, "bow", (0, y + .045, z + .012), .270, .235, .070, region="accent", sway=.05)


KIMONO = dict(slot="one_piece", fit="regular", neck_back=.030, bicep=.54, cuff=.62, sew_cuff=.52, sleeve_slack=-.045, shoulder_drop=.030, trim=_kimono_collar)
robe("kimono", "Kimono", who="female", cloth="satin", wrap=.170, vee=.47, ease=.13, length=1.345, hem_width=1.16, waist=.025, waist_ease=.075, belt=_obi, thick=.0010, main=dict(fabric="satin", color="#f6efe4"),
     more=dict(accent=dict(fabric="floral_jacquard", color="#c9a24a"), white=dict(fabric="poplin", color="#f4f1ea", dye=0), cord=dict(fabric="satin", color="#2f5d4a", dye=3)),
     info=dict(tags=["kimono", "japanese", "geisha", "traditional", "tea ceremony", "obi", "japan", "festival"], pattern="floral", cut="female"), **KIMONO)


def _yukata_belt(f, y):
    X, N = girdle(f, "obi", y, .085, t=.0036, region="accent", tight=4, front=np.pi, stitch=(.004, .081))
    knot(f, "knot", X, N, .072, .0034, "accent", (.10, .08), spread=.8)


robe("yukata", "Yukata", who="male", cloth="linen", wrap=.180, vee=.50, ease=.15, length=1.46, hem_width=1.20, waist=-.075, waist_ease=.070, belt=_yukata_belt, thick=.0010, main=dict(fabric="linen", color="#28364f"),
     more=dict(accent=dict(fabric="twill", color="#b9ad97"), white=dict(fabric="poplin", color="#e9e6de", dye=0)), info=dict(tags=["yukata", "kimono", "japanese", "samurai", "ronin", "summer festival", "onsen", "traditional", "japan"]), **KIMONO)


# ---------------------------------------------------------------- kilt
def _highland(f):
    k, W = f.G.notes["kilt"], f.G.panels["skirt"].Q
    mid = lambda y: float(np.interp(-y, k["dd"], k["front"]))
    # leather belt with a plate buckle
    X, N = girdle(f, "belt", k["top"] + .020, .056, t=.0040, region="belt", tight=4, stitch=(.004, .052), panels=("skirt", "waistband"))
    from ..details import box, put

    p, n = X[X.shape[0] // 2, 0], N[0]
    fr = (p + n * .003, geom.normalize(np.cross([0, 1.0, 0], n)), np.array([0, 1.0, 0]), n)
    f.solid("buckle", *put(box(.040, .032, .0040), fr), "metal", "button")
    f.solid("buckle_in", *put(box(.030, .022, .0016), (fr[0] + n * .0040, *fr[1:])), "metal", "button")
    # pouch: body, flap, three tassels
    f.patch("sporran", "skirt", shape_grid(.165, .185, corner=.050) + [mid(-.16), -.120], t=.010, puff=.020, region="belt")
    f.patch("sporran_flap", "skirt", shape_grid(.160, .085, corner=.055) + [mid(-.14), -.116], t=.004, lift=.024, puff=.012, region="belt")
    f.around("sporran", .005, "top"), f.around("sporran_flap", .005, "top")
    for i, x in enumerate((-.042, 0, .042)):
        A, M = f.spot("skirt", np.array([[mid(-.22) + x, -.215 - .012 * (x == 0)]]), .034)
        d = np.array([0, -1.0, 0])
        z = np.linspace(0, 1, 6)
        f.solid(f"cone{i}", *D.tube(A[0] + np.outer(z * .018, d), .001 * np.array([2.2, 3.5, 4.6, 5.4, 6.0, 6.2]), 10), "metal", "button")
        f.solid(f"tassel{i}", *D.tube(A[0] + np.outer(.016 + z * .048, d), .001 * np.array([5.0, 6.0, 6.6, 7.2, 7.4, 6.4]), 9), "belt", "cord")
    # the pin near the lower edge of the apron
    q = np.array([[.045, W[0, 0, 1] + .145], [.045, W[0, 0, 1] + .055]])
    A, M = f.spot("skirt", np.linspace(q[0], q[1], 9), .0040)
    f.solid("pin", *D.tube(A, .0011, 6), "metal", "button")
    f.solid("pin2", *D.tube(A[:, :] + M * .0035, .0016 * np.array([1.6, 1, 1, 1, 1, 1, 1, 1, 1.6]), 7), "metal", "button")


kilt("kilt", "Kilt with sporran", extra_finish=_highland, main=dict(fabric="twill", color="#8e1b20"), more=dict(belt=dict(fabric="leather", color="#231a15", dye=2), metal=dict(fabric="steel", color="#b4b4ae"), thread=dict(fabric="poplin", color="#51141a")),
     info=dict(tags=["kilt", "tartan", "scottish", "highlander", "scotland", "bagpiper", "celtic", "clan"], pattern="tartan", layer=31))  # over the shirt: the belt holds it


def _tied(f):
    X, N = girdle(f, "belt", f.G.notes["kilt"]["top"] + .022, .040, t=.0030, region="belt", tight=4, folds=.0016, panels=("skirt", "waistband"))
    knot(f, "knot", X, N, .040, .0030, region="belt", ends=(.27, .22))


kilt("wrap_hide", "Wrap of hide or linen", extra_finish=_tied, main=dict(fabric="suede", color="#6b4a2f"), more=dict(belt=dict(fabric="burlap", color="#8a744e", dye=2), thread=dict(fabric="poplin", color="#4a3220")),
     info=dict(tags=["wrap", "loincloth", "hide", "linen", "primitive", "barbarian", "tribal", "ancient", "golem", "mummy", "stone age", "caveman", "savage"], layer=31, cut="any"))


# ---------------------------------------------------------------- hooded robe
def _drawn_in(G, q):
    top = float(G.who.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
    G.notes["belt_y"] = G.who.waist_y - .050
    G.notes["belt_up"] = -.050
    cinch(G, G.notes["belt_y"] - top, .075)


sweat("robe_hooded", "Hooded robe", slot="one_piece", cloth="flannel", hood=dict(height=.375, corner=.09, ridge=.055), cuff=0, hem_band=0, cords=False, fit="relaxed", ease=.24, length=1.475, hem=2.30, bicep=.46, cuff_width=.58, sleeve_slack=.020, thick=.0013, grid=.0200, sim=dict(under=None),
      extra_build=_drawn_in, extra_finish=lambda f: rope_belt(f, f.G.notes["belt_y"]), seams={"hood": [], "armhole": [(0.0, "ridge", "b")], "plain": []}, main=dict(fabric="flannel", color="#2a2628"), more=dict(belt=dict(fabric="burlap", color="#a58f68", dye=2)),
      info=dict(tags=["robe", "hooded robe", "cultist", "dark mage", "monk", "necromancer", "cloak", "acolyte", "druid", "warlock", "ritual"], gap=.0025))


# ---------------------------------------------------------------- overalls in one piece
jumpsuit("jumpsuit", "Jumpsuit", info=dict(tags=["jumpsuit", "coverall", "boiler suit", "overall", "mechanic", "engineer", "prison inmate", "prisoner", "janitor", "painter", "worker", "flight suit", "pilot", "astronaut"]))


# ---------------------------------------------------------------- kitchen, bed and hospital, kurta
shirt("chef_jacket", "Chef's jacket", cloth="twill", ext=.074, rows=(-.052, .052), buttons=6, collar=False, stand=.042, cuff=.070, cuff_ratio=.92, tail=.0, yoke=0, pocket=False, fit="relaxed", length=.70, thick=.0010, first=.045, last=.17, button=dict(d=.0165, t=.0042, lift=.0012), stitch="top",
      main=dict(fabric="twill", color="#f3f3f0"), more=dict(buttons=dict(fabric="plastic", color="#1c1c1e"), thread=dict(fabric="poplin", color="#dcdcd6")), info=dict(tags=["chef", "chef jacket", "cook", "kitchen", "restaurant", "baker", "double-breasted", "white jacket"]))


def _piping(f):
    s = Seg("front_l", "left", 0, -1)
    facing(f, "piping", [([s], ("front_l",))], .0042, t=.0030, region="accent", step=.0021)
    for n in ("cuff_l", "cuff_r"):
        f.along(n, .040, "ridge")


STRIPES = dict(pattern="shirt_stripes", pattern_color="#7f9cc6")
shirt("pyjama_top", "Pyjama shirt", cloth="flannel", fit="relaxed", cuff=0, tail=.0, buttons=6, first=.085, last=.12, ext=.019, placket_stiff=40, crumple=.5, length=.745, thick=.0008, pocket=True, collar=dict(stand=.030, leaf=.047, point=.070, spread=-.042), extra_finish=_piping,
      main=dict(fabric="poplin", color="#eef1f5"), more=dict(accent=dict(fabric="satin", color="#2f4a78")), info=dict(tags=["pyjamas", "pajamas", "sleepwear", "nightwear", "bed", "striped", "sleepover"]) | STRIPES)
joggers("pyjama_trousers", "Pyjama trousers", cloth="flannel", ankle=0, fit="relaxed", hem=.026, thick=.0008, cords=True, main=dict(fabric="poplin", color="#eef1f5"), more=dict(cord=dict(fabric="satin", color="#2f4a78")), info=dict(tags=["pyjamas", "pajamas", "sleepwear", "nightwear", "bed", "striped", "loungewear"]) | STRIPES)

def _ties(f):
    """The gown is open behind: one half laps over the other, two pairs of tapes tied in bows hold it."""
    B = f.grids["back"].Q
    y1, y0 = -f.G.notes["p"]["neck_back"] - .001, B[0, :, 1].min() + .001
    f.lip("opening", "back", np.stack([np.full(90, .030), np.linspace(y0, y1 + .002, 90)], 1), .016, .0026, side=1)
    f.stitch("back", np.stack([np.full(90, .012), np.linspace(y0, y1, 90)], 1), "top")
    for i, y in enumerate((y1 - .012, y1 - .250)):
        A, N = f.spot("back", np.array([[.030, y]]))
        p, n = A[0] + N[0] * .0022, N[0]
        side = geom.normalize(np.cross([0, 1.0, 0], n))
        for s, L in ((1, .150), (-1, .125)):
            hanging(f, f"tie{i}{s}", p, s * .55 * side[0], L, .011, .0012, region="rib", lift=.0012)
            k = np.linspace(0, 1, 15)
            out = np.sin(np.pi * k) ** .8
            P = p + n * .0012 + np.outer(out * .034 * s, side) + np.outer(.010 * np.sin(2 * np.pi * k) - .006 * out, [0, 1.0, 0]) + np.outer(.0045 * out, n)
            f.strap(f"bow{i}{s}", P, np.cross(np.gradient(P, axis=0), n), .009, .0010, region="rib")
        f.strap(f"knot{i}", p + np.outer(np.linspace(-.006, .006, 7), [0, 1.0, 0]) + np.outer(.0030 + .0030 * (1 - np.linspace(-1, 1, 7) ** 2), n), np.repeat(n[None], 7, 0), .010, .0016, region="rib")


top("hospital_gown", "Hospital gown", slot="one_piece", cloth="poplin", band_cloth="poplin", rib="poplin", band=.012, band_ratio=.97, neck_open=.026, neck_front=.105, fit="oversized", sleeve="elbow", length=1.10, hem_width=1.66, hem=.024, sleeve_hem=.020, thick=.0007, grid=.0170, sim=dict(under=None),
    seams={"armhole": [(.0030, "top", "b")]}, main=dict(fabric="poplin", color="#cfe3e6"), extra_finish=_ties, info=dict(tags=["hospital gown", "patient", "hospital", "sick", "clinic", "surgery", "asylum"], pattern="pin_dots", pattern_color="#5f93a3"))
top("kurta", "Kurta", slot="top", cloth="linen", band_cloth="stiff", rib="linen", band=.034, band_ratio=.97, collar=None, placket=.250, neck_open=.008, collar_ease=.030, fit="relaxed", sleeve="long", cuff=.29, length=1.03, hem_width=1.24, hem=.026, sleeve_hem=.024, thick=.0008, grid=.0165, sim=dict(under="trousers"),
    seams={"armhole": [(.0030, "top", "b")]}, main=dict(fabric="linen", color="#e8dcc0"), info=dict(tags=["kurta", "indian", "pakistani", "tunic", "traditional", "wedding", "eid", "diwali", "south asian"]))


# ---------------------------------------------------------------- frilled half apron
half_apron("apron_frilled", "Frilled half apron", info=dict(tags=["apron", "half apron", "waitress", "maid", "frilled", "white", "diner", "cafe", "housekeeper", "victorian"]))


# ---------------------------------------------------------------- doublet
def _doublet(at, waist):
    def finish(f):
        q = f.G.notes["p"]
        facing(f, "front_trim", [([Seg("front_l", "left", 0, -1)], ("front_l",))], .0130, t=.0022, region="accent", step=.0045)
        facing(f, "hem_trim", [([Seg("front_l", "bottom", 0, -1), Seg("back", "bottom", 0, -1), Seg("front_r", "bottom", 0, -1)], ("front_l", "front_r", "back"))], .0130, t=.0022, region="accent", step=.0045)
        girdle(f, "waist_trim", f.G.notes["waist_at"], .0150, t=.0024, region="accent", tight=3, gap=.0006)
        for s in "lr":
            n = (f.G.panels["sleeve_" + s].ids.shape[1] - 1) // 2 ** f.G.level
            facing(f, "cuff_trim_" + s, [([Seg("sleeve_" + s, "bottom", 0, -1)], ("sleeve_" + s,))], .0500, t=.0030, region="accent", roll=.0020, roll_width=.03)
            a, b = int(round(n * .17)), int(round(n * .83))  # padded wings over the shoulder seam
            facing(f, "wing_" + s, [([Seg("sleeve_" + s, "top", a, b)], ("sleeve_" + s,))], lambda x, L: .006 + .034 * np.sin(np.pi * np.clip(x / L, 0, 1)) ** .7, t=.0052, region="accent", roll=.0085, roll_width=.030, smooth=6)
        m = lambda p, s: p if s == "l" else p * [-1, 1]
        for s in "lr":  # laid-on cords from the shoulder to the waist
            for x0, x1 in ((.078, .044), (.112, .082)):
                y = np.linspace(-.060, waist + .012, 60)
                c = np.stack([np.interp(y, [waist, -.060], [x1, x0]), y], 1)
                A, N = f.spot("front_" + s, m(c, s))
                f.strap(f"cord{s}{x0}", A + N * .0003, N, .0055, .0020, region="accent")

    return finish


def _waisted(G, q):
    top_ = float(G.who.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
    G.notes["waist_at"] = G.who.waist_y + .004
    cinch(G, G.notes["waist_at"] - top_, .060, reach=.022)


shirt("doublet", "Doublet", slot="mid", cloth="suiting", ext=.013, buttons=11, collar=False, stand=.046, cuff=0, tail=.0, yoke=0, pocket=False, fit="slim", ease=.105, length=.640, hem=1.20, shape=[(.455, .955)], cuff_size=.27, cuff_ratio=1.0, thick=.0013, first=.030, last=.20, gap=.0060, least=.008,
      button=dict(d=.0125, t=.0062, lift=.0012), stitch="blind", extra_build=_waisted, extra_finish=_doublet(None, -.455), sim=dict(under=(.008, 1.02)), main=dict(fabric="velvet", color="#5a1524"),
      more=dict(accent=dict(fabric="floral_jacquard", color="#b08d3c"), buttons=dict(fabric="brushed_gold", color="#c9a24a"), thread=dict(fabric="poplin", color="#4a101c")),
      info=dict(tags=["doublet", "noble", "king", "prince", "royal", "renaissance", "medieval", "tudor", "jacket", "nobleman", "lord", "courtier", "fantasy"]))


# ---------------------------------------------------------------- waistcoats
def _lining(G, q):
    G.panels["back"].region = "accent"


def _waistcoat(at, pockets=((.118, -.415, .105), (.112, -.255, .085)), kind="fine", panel="front_l"):
    def finish(f):
        for y in at:  # worn open the buttons are seen on the right front, the holes stay on the left one
            D.button(f, panel, (0, y), d=.0150, t=.0032, lift=.0012)
            f.stitch("front_l", np.array([[-.012, y], [.007, y]]), "hole")
        for l in ("edge_l", "edge_r", "neck", "hem", "arm_l", "arm_r"):
            f.along(l, .0045, kind)
        k = f.who.H / 1.803
        for i, (x, y, w) in enumerate(pockets):
            fronts(f, lambda m, s: (f.patch(f"welt{i}_{s}", "front_" + s, turned(shape_grid(w, .019), (x, y * k), 6) if s == "l" else m(turned(shape_grid(w, .019), (x, y * k), 6))[:, ::-1], t=.0022, puff=.0003), f.around(f"welt{i}_{s}", .0018, kind, ("bottom", "right", "top", "left"))))
        fronts(f, lambda m, s: f.stitch("front_" + s, m(np.linspace((.092, -.275 * k), (.098, -.405 * k), 40)), "groove"))
        # strap with a buckle behind
        y = -.445 * k
        f.patch("strap", "back", shape_grid(.250, .024) + [0, y], t=.0016, puff=.0003, region="accent")
        f.around("strap", .0020, kind, ("bottom", "right", "top", "left"))
        for a, b, w, h in ((-.016, 0, .0022, .032), (.016, 0, .0022, .032), (0, .015, .034, .0022), (0, -.015, .034, .0022)):
            fr = f.frame("strap", np.array([a, y - .012 + b]), lift=.0006)
            f.solid(f"buckle{w}{h}", *D.put(D.box(w / 2, h / 2, .0020), fr), "metal", "button")

    return finish


WAISTCOAT = dict(slot="mid", wrap=.017, vee=.300, waist_ease=None, belt=None, sleeve="none", shoulder=.330, neck_open=.016, fit="slim", length=.675, tail=.105, tail_back=0.0, back_longer=-.105, front_point=(.062, .050), armhole_low=.040, gap=.0070, least=.010, hem=None, grid=.0150, thick=.0011, placket_stiff=6)
_AT = tuple(-.316 - .062 * i for i in range(5))
robe("waistcoat", "Waistcoat", cloth="suiting", ease=.085, hem_width=1.045, shape=[(.480, .960)], fasten=_AT, extra_build=_lining, extra_finish=_waistcoat(_AT), sim=dict(under=(.010, 1.10)), main=dict(fabric="twill", color="#33363d"),
     more=dict(accent=dict(fabric="satin", color="#24262c"), buttons=dict(fabric="plastic", color="#17181b"), metal=dict(fabric="steel", color="#a5a8ac"), thread=dict(fabric="poplin", color="#24262b")),
     info=dict(tags=["waistcoat", "vest", "suit vest", "gentleman", "bartender", "waiter", "butler", "victorian", "steampunk", "formal", "three-piece"]), **WAISTCOAT)
robe("waistcoat_open", "Leather waistcoat, open", cloth="leather", ease=.085, hem_width=1.050, shape=[(.480, 1.000)], part=(.010, .030, .30), extra_finish=_waistcoat(_AT, kind="top", panel="front_r"), sim=dict(under=(.010, 1.10), coarse=[(.7, 2, .1, 0, .25), (.5, 4, .05, 0, .5), (.4, 12, 0, 0, 1)]), main=dict(fabric="leather_worn", color="#5a3c28"),
     more=dict(accent=dict(fabric="leather_worn", color="#5a3c28"), buttons=dict(fabric="brass", color="#8a6f3e"), metal=dict(fabric="brass", color="#8a6f3e"), thread=dict(fabric="poplin", color="#c0a070")),
     info=dict(tags=["leather vest", "waistcoat", "vest", "cowboy", "western", "pirate", "biker", "medieval", "smuggler", "open"]), **(WAISTCOAT | dict(placket_stiff=60, crumple=.4)))
