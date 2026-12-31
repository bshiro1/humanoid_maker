"""Garment families. Every function returns a Recipe; tools/sew/make.py turns it into an item. All sizes are finished sizes in metres. See docs/SEWING.md."""
from __future__ import annotations

import dataclasses

import numpy as np

from . import blocks, body as body_, cloth as cloth_, details as D, drape, shapes
from .finish import shape_grid, turned
from .garment import Garment, Seg

RECIPES: dict = {}
FOLD = .005  # metres of cloth that turn back on the inside of hems and bands. More would show through the outside where the fitting code lifts cloth off a layer below


@dataclasses.dataclass
class Recipe:
    id: str
    label: str
    slot: str
    who: str
    build: object  # Garment -> None
    finish: object  # Finish -> None
    info: dict  # fields of item.json
    sim: dict = dataclasses.field(default_factory=dict)  # arguments of drape.fall
    thick: float = .0011
    size: dict = dataclasses.field(default_factory=dict)  # all numbers, for the key of the cache
    relief: object = None  # (panel name, its grid of table places) -> metres outwards, added to the draped cloth before finishing: quilting, see outerwear.quilt

    def __post_init__(self):
        RECIPES[self.id] = self


SECOND = {"accent": 2, "stripe": 2, "cord": 2, "buttons": 3}  # parts with a colour control of their own


def regions(main, **more):
    """regions(dict(fabric=..., dye=1), rib=dict(...)) -> list for item.json, main first."""
    # dye: which of the three colour controls changes the part, 0 none: zips, buttons and threads keep their own colour
    return [{"name": "main", "dye": 1} | main] + [{"name": k, "dye": SECOND.get(k, 0)} | v for k, v in more.items()]


def cached(who, key, fn):
    return fn()


# ---------------------------------------------------------------- upper body
FIT = {  # ease of the chest, hem compared with the body, sleeve width compared with the arm
    "tight": dict(ease=-.02, hem=.0, arm=.015), "slim": dict(ease=.05, hem=.03, arm=.035), "regular": dict(ease=.11, hem=.09, arm=.075), "relaxed": dict(ease=.18, hem=.16, arm=.11), "oversized": dict(ease=.30, hem=.26, arm=.17),
}
FIT_WOVEN = {  # the same for cloth that does not stretch
    "tight": dict(ease=.04, hem=.035, arm=.03), "slim": dict(ease=.085, hem=.065, arm=.05), "regular": dict(ease=.135, hem=.10, arm=.075), "relaxed": dict(ease=.20, hem=.16, arm=.11), "oversized": dict(ease=.32, hem=.27, arm=.17),
}
SEAMS_KNIT = {"plain": [], "armhole": [(.0045, "cover", "a")], "band": [(.0032, "cover", "b")], "hidden": None}


UNDER = .0050  # metres that trousers and their waistband make the hips thicker, for tops that hang over them


def measured(who, p):
    """Sizes that were not given, from the body and the fit. neck_open: distance of the neckline from the neck at the side; sleeve: metres from the shoulder point
    to the end (cuff included) or short, elbow, three_quarter, long; cuff_size: finished width of the wrist."""
    c = p.get("cloth", "jersey")
    woven = (c if isinstance(c, dict) else cloth_.CLOTH[c])["stretch"][0] > 800
    f = (FIT_WOVEN if woven else FIT)[p.get("fit", "regular")] | {k: p[k] for k in ("ease",) if k in p}
    q = dict(p)
    H = who.H / 1.75
    q.setdefault("length", "hip")
    if isinstance(q["length"], str):  # from the point where neck and shoulder meet down to the hem, as a share of the height
        q["length"] = who.H * {"crop": .275, "waist": .315, "hip": .400, "shirt": .428, "seat": .455, "thigh": .52, "knee": .68, "calf": .77, "floor": .845}[q["length"]] * (1.0 if who.name == "male" else .955)
    q.setdefault("neck", who.neck_w + q.get("neck_open", .011))
    q["neck"] = max(q["neck"], who.neck_w + .002)
    top = float(who.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
    low = top - q["length"]
    q["length"] -= q.get("hem_band") or 0.0  # height of a band that is sewn on below
    q.setdefault("chest", who.chest + f["ease"])
    under = max(low, who.crotch + .01)
    if "fitted" in q:  # waisted dresses: follows the body from below the bust to the hips with this much ease
        y = np.linspace(who.waist_y + .07, who.hip_y - .01, 9)
        q["shape"] = [(float(top - v), max(who.girth(v), 0) + q["fitted"] + .02 * float(np.clip((who.waist_y - v) / .2, 0, 1))) for v in y]
    q.setdefault("hem", max(who.girth(under), who.hip if low < who.hip_y + .05 else 0) + f["hem"] + 2 * np.pi * UNDER)
    if "strap" in q:  # vests: width of the shoulder
        q["shoulder"] = 2 * (q["neck"] + q["strap"])
    q.setdefault("shoulder", 2 * (who.shoulder_x + .030) + .25 * max(f["ease"] - .08, 0) + 2 * q.get("shoulder_drop", 0.0))
    q["shoulder"] = max(q["shoulder"], 2 * q["neck"] + .05)
    q.setdefault("drop", .036 * min(1, (q["shoulder"] / 2 - q["neck"]) / .12))
    q.setdefault("neck_front", .092), q.setdefault("neck_back", .022)
    # the neckline is never shorter than the neck is round, or the garment climbs up the neck. collar_ease: a collar needs exactly this much more
    ln = lambda front: blocks.neck_length(q["neck"], front, q["neck_back"], q.get("neck_shape", "crew"), q.get("neck_back_shape", 2.6))
    need = who.neck + q.get("collar_ease", .022)
    if "collar_ease" in q or ln(q["neck_front"]) < need:
        q["neck_front"] = float(min(np.linspace(.03, .20, 171), key=lambda d: abs(ln(d) - need)))
    reach = who.l_arm + .012 - (q["shoulder"] / 2 - who.shoulder_x)  # from the shoulder point to the base of the thumb
    cuff = q.get("cuff_band") or 0.0  # height of a cuff that is sewn on
    q.setdefault("sleeve", "short")
    if isinstance(q["sleeve"], str):
        q["sleeve"] = {"cap": .10, "short": .215 * H, "elbow": who.l_upper + .01, "three_quarter": .74 * reach, "long": reach + q.get("sleeve_slack", .028), "none": 0}[q["sleeve"]]
    if q["sleeve"]:
        end = min(q["sleeve"] + q["shoulder"] / 2 - who.shoulder_x, who.l_arm)  # where on the arm the sleeve ends
        long = q["sleeve"] > .4
        arm = body_.length(who.arm(.12), True)
        q.setdefault("bicep", arm + f["arm"] + .02)
        # the arms of the reference pose hang at 45 degrees: a sleeve cap of about 10 cm lets the sleeve point there, lower ones fold over on top of the arm
        q.setdefault("cap", .105 if q["sleeve"] > .15 else .06)
        want = body_.length(blocks.cap_curve(q["bicep"], q["cap"]))
        q.setdefault("armhole", max(q["drop"] + .42 * want, top - who.armpit + .020))
        girth = body_.length(who.arm(max(end - .02, .10)), True)
        if "cuff_size" in q or (long and cuff):
            q.setdefault("cuff_size", girth + q.get("cuff_ease", .050))
            q.setdefault("cuff", q["cuff_size"] / q.get("cuff_ratio", 1.0))
        q.setdefault("cuff", girth + .06 if long else max(q["bicep"] - .035, girth + .02))
        q["sleeve"] -= cuff
        q.setdefault("arm_reach", min(q["sleeve"] + q["shoulder"] / 2 - who.shoulder_x - .004, who.l_arm + .012 - cuff))
    else:
        q.setdefault("armhole", top - who.armpit + q.get("armhole_low", .012))
    return q


def shell(G, p, s):
    """Front, back and sleeves."""
    q = measured(G.who, p)
    blocks.trunk(G, q, s)
    if q["sleeve"]:
        blocks.sleeve(G, q, s, "l"), blocks.sleeve(G, q, s, "r")
    G.notes["p"] = q
    return q


def over_trousers(who):
    """Tops hang over trousers: metres and height for cloth.Sim(under=...)."""
    return UNDER, who.crotch + (.215 if who.name == "male" else .250)


def resolve(sim, who):
    """Arguments of drape.fall with the words in them turned into numbers (under="trousers")."""
    return {k: over_trousers(who) if k == "under" and isinstance(v, str) else v for k, v in sim.items()}


def cuffs(G, q, width, s, cloth, region="main", **kw):
    """Bands at the ends of long sleeves, built along the arm."""
    c, d = G.who.arm_axis(G.who.l_arm - .02)
    for k, m in (("l", 1), ("r", -1)):
        blocks.band(G, f"cuffband_{k}", f"cuff_{k}", width, s, up=False, ratio=q.get("cuff_ratio", .80), cloth=cloth, region=region, lean=(.9, d * [m, 1, 1]), **kw)


def top(id, label, who="male", slot="top", cloth="jersey", main=None, rib="rib_fine", grid=.0125, band=.019, band_ratio=.86, hem=.022, sleeve_hem=.020, band_cloth="rib", thick=.0010, arm_band=.013, collar=None, placket=0, more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, **p):
    """T-shirts, vests and other simple knitted tops: neckband, coverstitched hems. sleeve="none": bands of arm_band metres around the armholes (0: a plain hem).
    collar: {} or arguments of blocks.fold_collar for a soft collar instead of the neckband, placket: length of a button strip (polo shirts)."""

    if "hem_width" in p:
        p["hem"] = p.pop("hem_width")

    def build(G):
        q = shell(G, p | {"cloth": cloth}, grid)
        if collar is None:
            blocks.band(G, "collar", "neck", band, grid * .75, ratio=band_ratio, rank=1, stiff=7, cloth=band_cloth, region="rib")
        if not q["sleeve"] and arm_band:
            for k in "lr":
                blocks.band(G, f"armband_{k}", f"arm_{k}", arm_band, grid * .75, ratio=.90, stiff=5, cloth=band_cloth, region="rib")
        if collar is not None:
            closed_collar(G, grid, collar)
        if extra_build:
            extra_build(G, q)

    def finish(f):
        if collar is None:
            f.hem("collar", FOLD, t=2.0 * thick)
        else:
            f.slab("collar", 2.0 * thick), f.slab("collar_stand", 2.0 * thick, free=("left", "right"))
        if placket:
            short_placket(f, placket, thick)
        f.hem("hem", FOLD)
        if f.G.notes["p"]["sleeve"]:
            f.hem("cuff_l", FOLD), f.hem("cuff_r", FOLD)
            lines = [("hem", hem), ("cuff_l", sleeve_hem), ("cuff_r", sleeve_hem)]
        else:
            lines = [("hem", hem)]
            for k in "lr":
                f.hem(f"armband_{k}" if arm_band else f"arm_{k}", FOLD, t=2.0 * thick)
        for l, h in lines:
            if h:
                f.along(l, h - .002, "cover"), f.along(l, h - .0075, "cover")
        f.seams(SEAMS_KNIT | (seams or {}))
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "jersey", "color": "#e8e6e1"} | (main or {}), rib={"fabric": rib, "dye": 1} | ({"color": (main or {}).get("color", "#e8e6e1")}), **((dict(buttons=dict(fabric="pearl", color="#efeae0"), thread=dict(fabric="poplin", color="#e9e6df")) if placket else {}) | (more or {})))
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0018) | (info or {}), dict(under="trousers") | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, band=band, band_ratio=band_ratio))


# ---------------------------------------------------------------- legs
SEAMS_JEANS = {"plain": [], "outseam": [], "inseam": [(.0018, "heavy", "a"), (.0085, "heavy", "a"), (0.0, "fell", "a")], "seat": [(.0018, "heavy", "a"), (.0085, "heavy", "a")], "front_middle": [], "band": [(.0022, "heavy", "b")], "hidden": None}
SEAMS_TROUSERS = {"plain": [], "outseam": [], "inseam": [], "seat": [], "front_middle": [], "band": [], "hidden": None}


def legs(G, p, s):
    """Sizes from the body for everything with two legs."""
    who = G.who
    q = dict(p)
    f = {"skinny": (-.01, .015, .02, .03), "slim": (.03, .045, .055, .075), "regular": (.055, .075, .09, .13), "relaxed": (.08, .11, .14, .18), "wide": (.09, .16, .26, .32)}[p.get("fit", "regular")]
    q.setdefault("low", .012)
    q.setdefault("rise", .19 if who.name == "male" else .225)
    y = who.crotch - q["low"] + q["rise"]
    q.setdefault("waist", who.girth(y) + .012)
    air = 2 * np.pi * q.get("gap", .0025)  # the cloth does not lie on the skin itself: a tight ring around the hips would push itself up to the waist
    q.setdefault("hip", who.hip + f[0] + air)
    q.setdefault("inseam", who.crotch - q["low"] - q.get("above_floor", {"skinny": .085, "slim": .070, "regular": .058, "relaxed": .048, "wide": .035}[p.get("fit", "regular")]) - (q.get("ankle") or 0))
    q.setdefault("thigh", max(body_.length(who.leg(who.crotch - .02), True) + f[1] + .6 * air, q["hip"] / 2 + .06))
    if q["inseam"] > .6:
        q.setdefault("hem", {"skinny": .175, "slim": .200, "regular": .224, "relaxed": .246, "wide": .31}[p.get("fit", "regular")] * who.H * (1.0 if who.name == "male" else .97))
    else:
        q.setdefault("hem", body_.length(who.leg(who.crotch - q["low"] - q["inseam"]), True) + f[3])
        q.setdefault("knee", .5 * (q["thigh"] + q["hem"]))  # shorts end above it: no waist in the middle of the leg
    q.setdefault("knee", body_.length(who.leg(.29 * who.H), True) + f[2])
    G.notes["p"] = q
    blocks.trousers(G, q, s)
    return q


def trousers(id, label, who="male", slot="bottom", cloth="denim", main=None, grid=.0145, waistband=.040, hem=.028, thick=.0013, heavy=True, ankle=0, ankle_ratio=.74, more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, shoes=None, **p):
    """Trousers of every kind: panels, seams, waistband and hems. The details (pockets, fly, loops) come from extra_finish, see jeans().
    shoes: the hem falls on a low shoe (default for regular and wider legs; narrow ones end above it). ankle: height of ribbed bands at the ankles."""
    shoes = p.get("fit", "regular") not in ("slim", "skinny") if shoes is None else shoes
    p["shoes"] = shoes
    if "hem_width" in p:
        p["hem"] = p.pop("hem_width")

    def build(G):
        legs(G, {"side_seam": "outseam", "inseam_seam": "inseam", "seat_seam": "seat", "mu": .35, "gap": .0044, "least": .0065, "thick": 2 * thick} | p | {"cloth": cloth, "ankle": ankle}, grid)
        if waistband:
            blocks.band(G, "waistband", "waist", waistband, grid * .8, ratio=p.get("band_ratio", .985), cloth=cloth, region="main", rank=1, stiff=6, mu=.8, gap=.0046, thick=2.2 * thick)
            G.pins.append("waistband")
        else:
            G.pins.append("waist")
        if ankle:
            for k in "lr":
                blocks.band(G, f"ankle_{k}", f"hem_{k}", ankle, grid * .85, up=False, ratio=ankle_ratio, cloth="rib", region="rib", stiff=2, gap=.003, thick=2 * thick)
        if extra_build:
            extra_build(G, G.notes["p"])

    def finish(f):
        if waistband:
            f.hem("waistband", FOLD, t=2.0 * thick)
        for l in ("ankle_l", "ankle_r") if ankle else ("hem_l", "hem_r"):
            f.hem(l, FOLD, **({"t": 2.0 * thick} if ankle else {}))
            if not ankle:
                f.along(l, hem * (.55 if heavy else .95), "heavy" if heavy else "blind")
        f.seams((SEAMS_JEANS if heavy else SEAMS_TROUSERS) | (seams or {}))
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "denim", "color": "#33475f"} | (main or {}), **(({"rib": {"fabric": "rib_knit", "dye": 1, "color": (main or {}).get("color", "#33475f")}} if ankle else {}) | (more or {})))
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0018) | (info or {}), dict(shoes=shoes, coarse=[(.35, 2.5, .3, 0, .15), (.35, 4, .1, 0, .6), (.35, 12, 0, 0, 1)]) | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, waistband=waistband))


def table(f, name, side, k=0):
    """Table places along a whole side of a panel."""
    return f.G.inside(Seg(name, side), k)[1]


def at_height(q, y):
    """Point of a line (from bottom to top) at a height on the table."""
    return np.array([np.interp(y, q[:, 1], q[:, 0]), y])


def flip_x(q):
    return np.asarray(q, float) * [-1, 1]


def both(f, name, fn):
    """Call fn(panel name, function that turns table places of the left panel into places of this one, 'l' or 'r') for left and right."""
    for s in ("l", "r"):
        fn(f"{name}_{s}", (lambda q: np.asarray(q, float)) if s == "l" else flip_x, s)


def scoop_pocket(f, width=.105, depth=.072, lift=.0021, kind="heavy", rivets=True, coin=True, slant=False, sink=.0012, rows=(.0018, .0080)):
    """Curved front pockets of jeans, or straight slanted ones (slant=True) of chinos and suit trousers."""
    side = table(f, "front_l", "right")
    top = table(f, "front_l", "top")
    P1 = np.array([side[-1, 0] - width, np.interp(side[-1, 0] - width, top[:, 0], top[:, 1])])
    P2 = at_height(side, side[-1, 1] - depth)
    if slant:
        c = np.linspace(P1, P2, 40)
    else:
        c = blocks.bezier(P1 + [0, .001], P1 + [.004, -.62 * depth], P2 + [-.55 * width, -.004], P2 + [.0005, 0], 60)
    from scipy.spatial import cKDTree

    tr = cKDTree(c)

    def inside(q):  # towards the corner of waist and side
        d, i = tr.query(q)
        i = np.clip(i, 0, len(c) - 2)
        t = c[i + 1] - c[i]
        s = t[:, 0] * (q - c[i])[:, 1] - t[:, 1] * (q - c[i])[:, 0]
        return np.where(s > 0, d, -d)

    def one(name, m, s):
        f.sink(name, lambda q: inside(m(q)), sink)
        if coin and s == "r":
            w, h = .072, .060
            q = blocks_grid(w, h, c)
            g = f.patch("coin_pocket", name, m(q)[:, ::-1] if s == "r" else q, t=.0009, mouth="top", fold=.008, smooth=1)
            f.around("coin_pocket", .0016, kind), f.around("coin_pocket", .0066, kind)
            for d in (.006, .0115):
                f.stitch("coin_pocket", m(np.array([[q[-1, 0, 0] + .001, q[-1, 0, 1] - d], [q[-1, -1, 0] - .001, q[-1, -1, 1] - d]])), kind)
            if rivets:
                for x in (q[-1, 0] + [.005, -.006], q[-1, -1] + [-.005, -.006]):
                    D.rivet(f, "coin_pocket", m(x))
        cc = m(c)
        f.lip(f"pocket_{s}", name, cc, .013, lift, side=-1 if s == "l" else 1)
        n = np.gradient(c, axis=0)
        n = np.stack([n[:, 1], -n[:, 0]], 1) / np.linalg.norm(n, axis=1)[:, None]
        for d in rows:
            f.stitch(name, m(c + n * d), kind)
        if rivets:
            for i, k in ((3, .0055), (-4, .0055)):
                D.rivet(f, name, m(c[i] + n[i] * k), lift=.0012)
        else:
            for i in (1, -2):
                f.stitch(name, m(np.stack([c[i] + n[i] * .001, c[i] + n[i] * .011])), "bartack")

    def blocks_grid(w, h, c):
        x1 = side[-1, 0] - .012
        y = side[-1, 1] - .030
        u, v = np.linspace(0, 1, 13), np.linspace(0, 1, 11)
        return np.stack([np.broadcast_to(x1 - w + w * u[None], (11, 13)), np.broadcast_to(y - h + h * v[:, None], (11, 13))], -1)

    both(f, "front", one)


def fly(f, length=.155, width=.036, kind="heavy", lift=.0019, double=True, bartack=True):
    """Covered zip at the front middle: the left front laps over the right one, with the curved line of stitches."""
    q = table(f, "front_l", "left")
    top = q[-1, 1]
    y = np.linspace(top - length, top, 40)
    c = np.stack([np.interp(y, q[:, 1], q[:, 0]), y], 1)
    f.lip("fly", "front_l", c, .012, lift, side=-1)
    k = np.linspace(0, 1, 30)
    for w in ([width, width - .0062] if double else [width]):
        x0 = np.interp(top, q[:, 1], q[:, 0])
        a = np.array([[x0 + w, top], [np.interp(top - length * .55, q[:, 1], q[:, 0]) + w, top - length * .55]])
        e = np.array([np.interp(top - length + (width - w), q[:, 1], q[:, 0]) + .0015, top - length + (width - w)])
        J = np.vstack([np.linspace(a[0], a[1], 20), blocks.bezier(a[1], a[1] - [0, length * .30], e + [w * .72, .002], e, 30)[1:]])
        f.stitch("front_l", J, kind)
    if bartack:
        f.stitch("front_l", np.array([[c[0, 0] + .001, c[0, 1] + .004], [c[0, 0] + .010, c[0, 1] + .001]]), "bartack")


def yoke_lines(f, middle=.070, side=.032, kind="heavy"):
    """The V-shaped seam above the seat of jeans."""

    def one(name, m, s):
        mid, out = (table(f, "back_l", "right"), table(f, "back_l", "left"))
        A, B = at_height(out, out[-1, 1] - side), at_height(mid, mid[-1, 1] - middle)
        q = np.linspace(A, B, 40)
        f.stitch(name, m(q)[::-1] if s == "l" else m(q), "fell")
        for d in (.0018, .0082):
            f.stitch(name, m(q + [0, d]), kind)

    both(f, "back", one)


def back_pockets(f, w=.150, h=.158, point=.020, taper=.016, drop=.088, middle=.052, turn=3.0, kind="heavy", t=.0019, rows=(.0018, .0080), mouth=(.011, .014), puff=.0010, corner=0.0):
    """Patch pockets on the seat. drop: below the waist seam, middle: distance from the centre back seam."""

    def one(name, m, s):
        mid = table(f, "back_l", "right")
        y = mid[-1, 1] - .018 - drop
        x = np.interp(y - h / 2, mid[:, 1], mid[:, 0]) - middle - w / 2
        q = turned(shape_grid(w, h, point=point, taper=taper, corner=corner), (x, y), turn)
        q = q if s == "l" else flip_x(q)[:, ::-1]
        n = f"back_pocket_{s}"
        f.patch(n, name, q, t=t, mouth="top", puff=puff, mouth_open=.0008)
        for d in rows:
            f.around(n, d, kind)
        for d in mouth:
            f.stitch(n, q[-1] * (1 - d / h) + q[0] * (d / h), kind)
        for i, k in ((0, 1), (-1, -2)):
            a, b = q[-1, i], q[-1, k]
            e = (b - a) / np.linalg.norm(b - a)
            f.stitch(n, np.stack([a + e * .001 + (q[-2, i] - a) * .5, a + e * .009 + (q[-2, i] - a) * .5]), "bartack")

    both(f, "back", one)


def belt_loops(f, places=None, width=.0115, kind="heavy", stand=.0030, extend=.009):
    """Loops on the waistband. places: distance from the front middle as a share of half the waist, for one side; 1 is the centre back."""
    q = f.grids["waistband"].Q
    x0, x1, h = q[0, 0, 0], q[0, -1, 0], q[-1, 0, 1]
    half = (x1 - x0) / 2
    for a in places or (.20, .53, .80, 1.0):
        for x in ({x0 + a * half, x1 - a * half} if a < 1 else {x0 + half}):
            D.loop(f, [("waistband", (x, h + .0004)), ("waistband", (x, h * .5)), ("waistband", (x, .0012))], width, stand=stand, stitch=kind, extend=extend)


def waist_front(f, kind="heavy", metal=True, lift=.0024):
    """End of the waistband over the fly with its button."""
    q = f.grids["waistband"].Q
    x, h = q[0, 0, 0], q[-1, 0, 1]
    y = np.linspace(.0002, h - .0004, 12)
    f.lip("waist_end", "waistband", np.stack([np.full(12, x), y], 1), .012, lift, side=-1)
    f.stitch("waistband", np.stack([np.full(12, x + .002), y], 1), kind)
    f.stitch("waistband", np.array([[x + .0075, h / 2], [x + .0285, h / 2]]), "hole")
    if metal:
        D.tack(f, "waistband", (x + .018, h / 2), lift=.0005)
    else:
        D.button(f, "waistband", (x + .018, h / 2), .0150, .0030, lift=.0012)


def jeans(id="jeans", label="Jeans", extra_finish=None, info=None, main=None, loops=None, coin=True, label_patch=True, more=None, **p):
    """Five-pocket jeans: trousers() with everything that belongs to them."""

    def finish(f):
        scoop_pocket(f, coin=coin)
        fly(f), yoke_lines(f), back_pockets(f)
        f.along("waistband", .0022, "heavy")
        waist_front(f)
        belt_loops(f, loops)
        if label_patch:
            q = f.grids["waistband"].Q
            g = shape_grid(.062, .034, .004)
            f.patch("label", "waistband", g + [.055, .0372], t=.0013, region="label")
            f.around("label", .0022, "top", ("bottom", "right", "top", "left"))
        if extra_finish:
            extra_finish(f)

    r = dict(metal=dict(fabric="brass", color="#8a6a3f"), rivets=dict(fabric="copper", color="#a8693f"), label=dict(fabric="leather_worn", color="#7a4a2a")) | (more or {})
    return trousers(id, label, main={"fabric": "denim", "color": "#3b5068"} | (main or {}), extra_finish=finish, more=r, info={"thread": "#b5762f"} | (info or {}), **p)


# ---------------------------------------------------------------- shirts
HOLD = [(.45, 2.5, .15, 0, .9), (.45, 5, .08, 0, 1), (.35, 12, 0, 0, 1)]  # as drape.COARSE, but collars and shoulders do not slip
SEAMS_SHIRT = {"plain": [(.0016, "fine", "a"), (.0066, "fine", "a")], "armhole": [(.0070, "fine", "b"), (0.0, "ridge", "b")], "band": [], "hidden": None}


def shirt(id, label, who="male", slot="top", cloth="poplin", main=None, grid=.0152, ext=.016, buttons=7, collar=None, cuff=.062, cuff_ratio=.80, tail=.055, yoke=.090, pocket=True, thick=.0007, button=None, snap=None, cuff_cloth="stiff", stitch="fine", first=.075, more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, last=.13, part=None, rows=(0.0,), stand=.040, **p):
    """Woven shirts, blouses and denim jackets (snap: function (f, panel, place) for metal buttons): buttoned front, collar with stand and leaf, yoke, cuffs, curved hem. collar: arguments of blocks.fold_collar, or False for a plain stand (stand: its height) that ends in the middle. rows: places of the buttons across (two rows: double-breasted, ext is half the overlap).
    part=(metres at the neck, metres at the hem): the shirt hangs open that far on each side of the middle."""
    col = {"trim": 2 * ext - .002, "closed": 2 * ext} | (collar if isinstance(collar, dict) else {})
    p = {"neck_open": .005, "collar_ease": .026, "neck_back": .020, "sleeve": "long", "fit": "regular", "neck_shape": "round", "cap": .115, "length": "shirt", "cuff_band": cuff, "cuff_ratio": cuff_ratio} | p
    if p["sleeve"] != "long":
        p["cuff_band"] = 0

    def places(q):
        a, b = -q["neck_front"] - first, -q["length"] + last
        return np.linspace(a, b, buttons - 1)

    def build(G):
        q = shell(G, {"cloth": cloth, "open": ext, "tail": tail, "tail_back": 1.0, "back_longer": .012, "side_seam": "plain", "crumple": 1.0} | p, grid)
        if part:
            blocks.open_front(G, part[:2], *part[2:])
        else:
            blocks.overlap(G, ext, places(q))
        drape.presettle(G)
        if collar is False:
            t = G.notes["trunk"]
            C, ne, nn, ns = t["C"], t["ne"], t["nn"], t["ns"]
            G.lines["stand_line"] = [Seg("front_l", "top", ne, ne + nn), Seg("back", "top", ns, 2 * C - ns), Seg("front_r", "top", ns, C)], False
            blocks.band(G, "collar", "stand_line", stand, min(grid * .72, .0095), ratio=.97, cloth="stiff", region="main", stiff=4, thick=2.4 * thick)
        else:
            blocks.fold_collar(G, min(grid * .72, .0095), **col)
        if q["cuff_band"]:
            cuffs(G, q, cuff, grid * .8, cuff_cloth, mu=.25, thick=.002, gap=.003)
        if extra_build:
            extra_build(G, q)

    def fasten(f, name, at, **kw):
        if snap:
            snap(f, name, at)
        else:
            D.button(f, name, at, **kw)

    def finish(f):
        q = f.G.notes["p"]
        f.slab("collar", 2.6 * thick)
        f.hem("hem", FOLD, t=2.6 * thick), f.along("hem", .0065, stitch)
        if q["cuff_band"]:
            for s in ("l", "r"):
                n = f"cuffband_{s}"
                f.hem(n, FOLD, t=2.6 * thick)
                f.along(n, .0048, stitch), f.stitch(n, table(f, n, "top") - [0, .0048], stitch)
                w = f.grids[n].Q
                x = .5 * (w[0, 0, 0] + w[0, -1, 0]) + (.31 if s == "l" else -.31) * np.ptp(w[0, :, 0])
                sg = 1 if s == "l" else -1
                y = np.linspace(.0003, cuff - .0003, 12) * -1
                f.lip(f"cuff_end_{s}", n, np.stack([np.full(12, x), y], 1), .012, .0019, side=1 if s == "l" else -1)
                f.stitch(n, np.stack([np.full(12, x - sg * .0045), y], 1), stitch)
                fasten(f, n, (x - sg * .012, -cuff * .5), **({"d": .0098, "t": .0022} | (button or {})))
                f.stitch(n, np.array([[x - sg * .006, -cuff * .5], [x - sg * .019, -cuff * .5]]), "hole")
        else:
            for l in ("cuff_l", "cuff_r"):
                f.hem(l, FOLD, t=2.4 * thick), f.along(l, .020, stitch)
        # front: strip with buttons
        f.hem("edge_l", FOLD, t=2.4 * thick), f.hem("edge_r", FOLD, t=2.0 * thick)
        L = f.grids["front_l"].Q
        for x in (-ext + .0048, ext - .0048):
            f.stitch("front_l", np.stack([np.full(60, x), np.linspace(L[0, 0, 1], -q["neck_front"], 60)], 1), stitch)
        f.stitch("front_l", np.stack([np.full(60, ext), np.linspace(L[0, 0, 1], -q["neck_front"], 60)], 1), "ridge")
        for y in places(q):
            for x in rows:
                fasten(f, "front_l", (x, y), **({"d": .0112, "t": .0024, "lift": .0010} | (button or {})))
                f.stitch("front_l", np.array([[x, y - .0078], [x, y + .0078]]), "hole")
        # collar: topstitching, button of the stand
        f.around("collar", .0055, stitch, ("left", "top" if collar is False else "bottom", "right"))
        if collar is False:
            for s in "lr":  # the overlap beside the collar
                g = f.G.lines["stand_line"][0][0 if s == "l" else 2]
                f.hem(Seg("front_l", "top", 0, g.a) if s == "l" else Seg("front_r", "top", g.b, -1), FOLD, t=2.4 * thick, name="neck_" + s)
        else:
            st = f.grids["collar_stand"].Q
            f.stitch("collar_stand", st[0] + [0, .0016], stitch), f.stitch("collar_stand", st[-1] - [0, .0025], stitch)
            f.slab("collar_stand", 2.4 * thick, free=("left", "right"))
            fasten(f, "collar_stand", (st[0, 0, 0] + ext, st[-1, 0, 1] * .52), **({"d": .0100, "t": .0022, "lift": .0010} | (button or {})))
            f.stitch("collar_stand", np.array([[st[0, 0, 0] + ext - .007, st[-1, 0, 1] * .52], [st[0, 0, 0] + ext + .0075, st[-1, 0, 1] * .52]]), "hole")
        if yoke:
            B = f.grids["back"].Q
            x = np.linspace(-.6 * np.ptp(B[..., 0]), .6 * np.ptp(B[..., 0]), 90)
            y = np.full(90, -yoke)
            k = np.array([np.interp(-yoke, B[:, i, 1], B[:, i, 0]) for i in (0, -1)])
            x = np.linspace(k[0], k[1], 90)
            f.stitch("back", np.stack([x, y], 1), "ridge"), f.stitch("back", np.stack([x, y + .0016], 1), stitch)
            c = q["shoulder"] / 2 - q["neck"]
            for s in ("l", "r"):  # the yoke comes 3 cm over the shoulder to the front
                m = (lambda z: z) if s == "l" else flip_x
                a = np.array([[q["neck"] + .001, -.030 - .02], [q["shoulder"] / 2 - .004, -q["drop"] - .030]])
                f.stitch(f"front_{s}", m(np.linspace(a[0], a[1], 40)), "groove"), f.stitch(f"front_{s}", m(np.linspace(a[0], a[1], 40) + [0, .0016]), stitch)
        if pocket:
            chest_pocket(f, thick=thick)
        f.seams(SEAMS_SHIRT | (seams or {}))
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "oxford", "color": "#dfe6ee"} | (main or {}), **(dict(buttons=dict(fabric="pearl", color="#efeae0"), thread=dict(fabric="poplin", color="#e9e6df")) | (more or {})))
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0018) | (info or {}), dict(under="trousers", coarse=HOLD) | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, collar=collar))


def chest_pocket(f, x=.098, y=-.205, w=.112, h=.128, point=.016, panel="front_l", kind="fine", thick=.0007, t=None, turn=0.0, name="chest_pocket", puff=.0008, corner=0.0, hem=.028, mouth_open=.0006):
    q = turned(shape_grid(w, h, point=point, corner=corner), (x, y), turn)
    f.patch(name, panel, q, t=t or 1.8 * thick, mouth="top", puff=puff, mouth_open=mouth_open)
    f.around(name, .0014, kind)
    if hem:
        f.stitch(name, q[-1] * (1 - hem / h) + q[0] * (hem / h), kind)
    for i, k in ((0, 1), (-1, -2)):
        a, b = q[-1, i], q[-1, k]
        e = (b - a) / np.linalg.norm(b - a)
        f.stitch(name, np.stack([a + e * .001 - [0, .002], a + e * .006 - [0, .002]]), "bartack")


# ---------------------------------------------------------------- sweatshirts, hoodies, sweaters
def kangaroo(f, w=.345, h=.205, side=.060, top=.215, t=.0030, kind="cover", up=.004):
    """Front pocket of hoodies, open at the slanted sides. side: height of the short upright edges."""
    y, u = np.linspace(0, h, 19), np.linspace(-1, 1, 29)
    half = .5 * (w + (top - w) * np.clip((y - side) / (h - side), 0, 1) ** .85)
    q = np.stack([half[:, None] * u[None], np.broadcast_to((up - f.G.notes["p"]["length"] + y)[:, None], (19, 29))], -1)
    f.patch("pocket", "front", q, t=t, puff=.0030)
    f.around("pocket", .0030, kind, ("bottom", "right", "top", "left"))
    for i, d in ((0, .020), (-1, -.020)):
        f.stitch("pocket", q[y >= side - .001, i] + [d, 0], kind)
    return q


def drawstrings(f, places=(("hood_l", (.022, .024), 1), ("hood_r", (-.022, .024), -1)), long=.20, r=.0024, tip=.018):
    """Cords that come out of metal eyelets and hang down over the cloth. places: (panel, place on its table, which way they swing)."""
    for name, q, m in places:
        q = np.array(q, float)
        D.eyelet(f, name, q)
        x, n = f.spot(name, q[None])
        P = [x[0] + n[0] * .0005, x[0] + n[0] * 2.2 * r]
        for i in range(int(long / .009)):
            c, k = f.drop(P[-1], np.array([m * .25 * (i < 4), -1.0, .1 * (i < 3)]), .009)
            P.append(c + k * 1.25 * r)
        D.cord(f, np.array(P), r=r, tip=tip)


def sweat(id, label, who="male", slot="mid", cloth="fleece", main=None, rib="rib_knit", grid=.0150, band=.024, band_ratio=.84, cuff=.060, hem_band=.062, hem_ratio=.88, thick=.0020, hood=None, pocket=False, cords=True, band_cloth="rib", trim_cloth="rib", bands="rib", relief=None, cuff_width=None, more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, **p):
    """Sweatshirts, hoodies (hood=True or arguments of shapes.hood) and sweaters (cloth="knit"): ribbed cuffs and hem. cuff=0, hem_band=0: plain stitched hems, cuff_width: how wide the sleeve is there."""
    p = {"fit": "relaxed", "sleeve": "long", "sleeve_slack": .035, "cuff_band": cuff, "cuff_ease": .022, "cuff_ratio": .70, "hem_band": hem_band, "gap": .0035, "least": .008, "thick": 2 * thick} | ({"neck_open": .020, "collar_ease": .075, "neck_back": .026} if hood else {}) | p
    if cuff_width:  # open bell sleeves
        p["cuff"] = cuff_width

    def build(G):
        q = shell(G, p | {"cloth": cloth}, grid)
        if hem_band:
            blocks.band(G, "hemband", "hem", hem_band, grid * .85, up=False, ratio=hem_ratio, cloth=trim_cloth, region=bands, stiff=2, gap=.0035, thick=2 * thick)
        if cuff and q["sleeve"]:
            cuffs(G, q, cuff, grid * .85, trim_cloth, bands, gap=.003, thick=2 * thick)
        if hood:
            drape.presettle(G, under=over_trousers(G.who))
            shapes.hood(G, grid, cloth=cloth, gap=.0035, thick=1.6 * thick, **(hood if isinstance(hood, dict) else {}))
        else:
            blocks.band(G, "collar", "neck", band, grid * .75, ratio=band_ratio, rank=1, stiff=5, cloth=band_cloth, region="rib", thick=2 * thick)
        if extra_build:
            extra_build(G, q)

    def finish(f):
        for l in (["hemband"] if hem_band else []) + (["cuffband_l", "cuffband_r"] if cuff else []) + ([] if hood else ["collar"]):
            f.hem(l, FOLD, t=2 * thick)
        for l in ([] if hem_band else ["hem"]) + ([] if cuff or not f.G.notes["p"]["sleeve"] else ["cuff_l", "cuff_r"]):
            f.hem(l, FOLD), f.along(l, .021, "cover"), f.along(l, .0155, "cover")
        if hood:
            f.hem("hood_edge", .012, t=1.8 * thick), f.along("hood_edge", .024, "cover")
            if cords:
                drawstrings(f)
        if pocket:
            kangaroo(f, t=1.3 * thick)
        f.seams(SEAMS_KNIT | {"hood": [(.0030, "cover", "a"), (.0030, "cover", "b")]} | (seams or {}))
        if extra_finish:
            extra_finish(f)

    col = (main or {}).get("color", "#8d9299")
    r = regions({"fabric": "fleece", "color": "#8d9299"} | (main or {}), rib={"fabric": rib, "dye": 1, "color": col}, **(({"cord": dict(fabric="canvas", color="#e4e1da"), "metal": dict(fabric="steel", color="#b9bcc0")} if hood and cords else {}) | (more or {})))
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0025) | (info or {}), dict(under="trousers") | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, hood=hood), relief)


# ---------------------------------------------------------------- skirts
ENDS = {"mini": .385, "short": .345, "knee": .285, "midi": .19, "maxi": .055}  # height of the hem as a share of the body height
CUTS = {"pencil": -.18, "straight": .12, "a_line": .75, "half_circle": 3.1, "circle": 6.2}


def skirt(id, label, who="female", slot="bottom", cloth="twill", main=None, grid=.0140, waistband=.036, hem=.025, thick=.0009, pleats=0, heavy=False, zip=True, more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, **p):
    """Skirts. cut: pencil straight a_line half_circle circle, or flare = metres the hem grows per metre of length; length: mini short knee midi maxi or metres below the waist seam;
    low: metres below the natural waist; pleats: number of pressed knife pleats (0: none), see shapes.pleats; gather: 1.6 gathers that much cloth into the waistband."""

    def build(G):
        w = G.who
        q = {"cloth": cloth, "gap": .0035, "thick": 1.6 * thick, "cut": "a_line", "low": 0.0} | p
        q.setdefault("top", w.waist_y - .012 - q["low"])
        q.setdefault("waist", max(w.girth(z) for z in np.linspace(q["top"] - .01, q["top"] + max(waistband, .01), 6)) + .008 + 2 * np.pi * q["gap"])
        q.setdefault("flare", CUTS[q["cut"]])
        q.setdefault("length", "knee")
        if isinstance(q["length"], str):
            q["length"] = 1.02 * (q["top"] - ENDS[q["length"]] * w.H)
        G.notes["p"] = q
        if pleats:
            q["pleats"] = pleats
            shapes.pleats(G, q, grid)
            shapes.waist_ring(G, waistband, grid * .8, q["waist"] + 2 * np.pi * .0062, q["top"], cloth=cloth, thick=2 * thick, gap=.004)
            G.pins += ["waistband", "waist"]
        else:
            shapes.skirt(G, q, grid)
            blocks.band(G, "waistband", "waist", waistband, grid * .8, ratio=.985 / q.get("gather", 1), cloth=cloth, region="main", rank=1, stiff=6, mu=.8, gap=.0040, thick=2.2 * thick)
            G.pins.append("waistband")
        if extra_build:
            extra_build(G, q)

    def finish(f):
        if pleats:
            f.slab("waistband", 2.4 * thick, free=("bottom", "top"))
        else:
            f.hem("waistband", FOLD, t=2.0 * thick)
        f.hem("hem", FOLD, t=2.0 * thick)
        f.along("hem", hem, "heavy" if heavy else "blind")
        b = f.grids["waistband"].Q
        for h in (.0022, waistband - .0022) if heavy else (.0016,):
            f.stitch("waistband", np.stack([np.linspace(b[0, 0, 0], b[0, -1, 0], 200), np.full(200, h)], 1), "heavy" if heavy else "fine")
        if zip and not pleats:
            y = np.linspace(-.002, -.18, 40)
            f.stitch("back", np.stack([0 * y, y], 1), "groove")
        f.seams((SEAMS_JEANS if heavy else SEAMS_TROUSERS) | (seams or {}))
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "twill", "color": "#3a4358"} | (main or {}), **(more or {}))
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0018) | (info or {}), dict(coarse=[(.4, 2.5, .2, 0, .5), (.4, 5, .1, 0, .8), (.35, 12, 0, 0, 1)]) | ({"wrinkles": False, "coarse": [(.45, 8, 0, 0, 1), (.4, 14, 0, 0, 1)], "fine": [(.25, 12, 0, 0, 1)]} if pleats else {}) | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, waistband=waistband, pleats=pleats))


# ---------------------------------------------------------------- jackets
def jacket(id, label, who="male", slot="outer", cloth="suiting", main=None, grid=.0150, across=.0105, ext=.020, roll=.405, lapel=.085, gorge=.062, collar=None, buttons=2, fasten=1, part=(.02, .05), rank=False, button_gap=.105, waisted=.10, flaps=True, welt=True, sleeve_buttons=3, thick=.0013, button=None, settle=None, room=None, more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, **p):
    """Tailored jackets and coats with lapels. roll: metres from the neck point down to where the lapels begin (for a body of 1.80 m), lapel: their width, gorge: height of the seam between collar and lapel below the neck point,
    fasten: how many of the buttons are closed, waisted: metres the waist is narrower than the chest. Coats: cloth="coat_wool", length="thigh" or "knee", ease about .20.
    settle: other steps for the first fall (see drape.COARSE); open coats of thin cloth need some that slip, or their edges ripple.
    room: metres the coat stays away from belly and hips, for the shirt that hangs loose below it."""
    p = {"fit": "slim", "ease": .135, "neck_open": .014, "neck_back": .044, "sleeve": "long", "sleeve_slack": .0, "length": "hip", "gap": .006, "least": .010, "neck_shape": 1.03, "front_curve": (.055, .075), "thick": 1.25 * thick, "placket_stiff": 3, "side_seam": "plain"} | p

    def build(G):
        w = G.who
        nw, b = w.neck_w + p["neck_open"], roll * w.H / 1.80
        q = p | {"cloth": cloth, "open": ext, "across": across, "neck_front": b * nw / (nw + ext)}
        q["open_rise"] = q["neck_front"] - b
        q.setdefault("shape", [(float(w.ridge(np.array([nw, nw + .05]))[0, 1]) - w.waist_y, measured(w, q)["chest"] - waisted)])
        q = shell(G, q, grid)
        at = [-b - .014 - i * button_gap for i in range(buttons)]
        G.notes["buttons"] = at
        if fasten:
            blocks.overlap(G, ext, at[:fasten])
            if not rank:  # they start in the right order, a rank can push them apart until the jacket climbs (long coats of thin cloth are fine with it)
                G.panels["front_l"].rank = 0
        else:
            blocks.open_front(G, part[:2], *part[2:])  # a third number: how far to the side the cloth is pushed together
        # body and sleeves hang first; lapels and collar are pressed, stiffened pieces: they are laid on the result and keep their shape
        G.ready()
        drape.fall(G, coarse=settle or HOLD, levels=1, under=over_trousers(w) if room is None else (room, min(w.waist_y + .02, w.arm_axis(w.l_arm)[0][1] - .02)), log=None)
        G.rebase()
        if fasten:
            blocks.lay_over(G, ext, 2.4 * thick + .0040)
        shapes.lapels(G, grid * .8, width=lapel, gorge=gorge, notch=-.004)
        blocks.fold_collar(G, grid * .65, line="collar_line", **({"stand": .030, "stand_front": .010, "leaf": .045, "point": .045, "spread": .0015, "rank": 3, "lie": .0058, "across": True, "profile": (.052, .066, .063, .058, .053, .050, .047, .046, .045)} | (collar or {})))
        if extra_build:
            extra_build(G, q)
        G.pins += list(G.panels)

    def finish(f):
        q, t2 = f.G.notes["p"], 2.4 * thick
        for n in ("lapel_l", "lapel_r", "collar"):
            f.slab(n, t2)
        f.slab("collar_stand", t2, free=("left", "right"))
        for l in ("hem", "edge_l", "edge_r", "cuff_l", "cuff_r"):
            f.hem(l, FOLD, t=t2)
        at = f.G.notes["buttons"]
        for y in at:
            D.button(f, "front_l", (0, y), **({"d": .0205, "t": .0036, "lift": .0016} | (button or {})))
            f.stitch("front_l", np.array([[-.017, y], [.009, y]]), "hole")
        for s, m in (("l", 1), ("r", -1)):
            c = f.G.inside(f.G.lines["cuff_" + s][0][0], 0)[1]
            c = c[np.argsort(c[:, 0])]
            x = .5 * (c[0, 0] + c[-1, 0]) + m * .30 * (c[-1, 0] - c[0, 0])
            y = np.interp(x, c[:, 0], c[:, 1])
            for i in range(sleeve_buttons):
                D.button(f, "sleeve_" + s, (x, y + .030 + i * .0165), d=.0150, t=.0030, lift=.0010)
            f.stitch("sleeve_" + s, np.array([[x - m * .010, y + .001], [x - m * .010, y + .105]]), "groove")
            side = lambda g: g if s == "l" else flip_x(g)[:, ::-1]
            fl = lambda a: a if s == "l" else flip_x(a)
            yp = at[0] - .070
            if flaps:
                f.patch("flap_" + s, "front_" + s, side(turned(shape_grid(.150, .052, corner=.016), (.140, yp), 3)), t=2.2 * thick, puff=.0005)
            if waisted:
                f.stitch("front_" + s, fl(np.linspace((.108, -.29), (.112, yp + .004), 40)), "groove")
        if welt:
            f.patch("welt", "front_l", turned(shape_grid(.100, .024), (.118, -.225), 7), t=2.0 * thick, puff=.0003)
        b = f.grids["back"].Q
        f.stitch("back", np.stack([np.zeros(120), np.linspace(b[0, :, 1].min() + .001, -q["neck_back"] - .001, 120)], 1), "groove")
        f.seams(SEAMS_TROUSERS | {"armhole": [(0.0, "ridge", "b")]} | (seams or {}))
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "twill", "color": "#2b3346"} | (main or {}), **(dict(buttons=dict(fabric="plastic", color="#2a2420"), thread=dict(fabric="poplin", color="#1d2230")) | (more or {})))
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0035) | (info or {}), dict(under="trousers", relax=0, coarse=[], levels=0, wrinkles=False) | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, lapel=lapel))


# ---------------------------------------------------------------- variants with their own details
def closed_collar(G, grid, kw):
    """Soft collar with a fold on a garment that does not open all the way (polo shirts, blouses): its ends meet at the front middle."""
    drape.presettle(G, under=over_trousers(G.who))
    t = G.notes["trunk"]
    C, ns, nn = t["C"], t["ns"], t["nn"]
    G.lines["collar_line"] = [Seg("front", "top", C, C + nn), Seg("back", "top", ns, 2 * C - ns), Seg("front", "top", ns, C)], False
    blocks.fold_collar(G, min(grid * .72, .0095), line="collar_line", **({"stand": .026, "stand_front": .018, "leaf": .042, "point": .064, "spread": -.022, "region": "rib", "keep": .7} | kw))


def short_placket(f, length, thick, width=.030, buttons=3, kind="fine"):
    """Button strip of polo shirts at the front middle, from the neckline down."""
    y = -f.G.notes["p"]["neck_front"]
    f.patch("placket", "front", shape_grid(width, length) + [0, y - .0005], t=1.8 * thick, puff=.0002)
    f.around("placket", .0018, kind)
    for i in range(buttons):
        D.button(f, "placket", (0, y - .014 - i * (length - .040) / max(buttons - 1, 1)), d=.0105, t=.0022)


def welts(f, w=.130, h=.011, drop=.072, middle=.045, button=True, t=.0014):
    """Slit pockets on the seat of chinos and suit trousers."""

    def one(name, m, s):
        mid = table(f, "back_l", "right")
        y = mid[-1, 1] - .018 - drop
        x = np.interp(y, mid[:, 1], mid[:, 0]) - middle - w / 2
        q = turned(shape_grid(w, h), (x, y), 2)
        f.patch(f"welt_{s}", name, q if s == "l" else flip_x(q)[:, ::-1], t=t, puff=.0002)
        if button:
            D.button(f, name, m(np.array([x, y - h - .013])), d=.0115, t=.0024)

    both(f, "back", one)


def creases(f, up=.05):
    """Ironed folds down the middle of the legs."""
    for part in ("front", "back"):
        a, b = table(f, part + "_l", "left"), table(f, part + "_l", "right")
        y = np.linspace(max(a[0, 1], b[0, 1]) + .001, up, 150)
        lo = y < -.05
        x = .5 * (np.interp(y, a[:, 1], a[:, 0]) + np.interp(y, b[:, 1], b[:, 0]))
        x[~lo] = x[lo][-1] + (y[~lo] - y[lo][-1]) * (x[lo][-1] - x[lo][-20]) / (y[lo][-1] - y[lo][-20])
        both(f, part, lambda name, m, s: f.stitch(name, m(np.stack([x, y], 1)), "crease"))


def chinos(id="chinos", label="Chinos", crease=False, extra_finish=None, main=None, more=None, loops=None, **p):
    """Chinos and suit trousers (cloth="suiting", crease=True): slanted pockets, covered zip, slit pockets behind, fine stitches."""

    def finish(f):
        scoop_pocket(f, width=.050, depth=.165, slant=True, rivets=False, coin=False, kind="fine", rows=(.0055,))
        fly(f, kind="fine", double=False), welts(f), waist_front(f, kind="fine", metal=False), belt_loops(f, loops, kind="fine")
        f.along("waistband", .0018, "fine")
        if crease:
            creases(f)
        if extra_finish:
            extra_finish(f)

    r = dict(buttons=dict(fabric="plastic", color="#6b5a45"), thread=dict(fabric="poplin", color="#cbb894")) | (more or {})
    return trousers(id, label, main={"fabric": "twill", "color": "#b59f7e"} | (main or {}), extra_finish=finish, more=r, **({"cloth": "twill", "heavy": False, "fit": "slim", "hem": .034, "thick": .0010} | p))


def joggers(id="joggers", label="Joggers", ankle=.060, cords=True, pockets=True, extra_finish=None, main=None, more=None, **p):
    """Sweatpants: elastic waistband with a cord, slanted pockets, ribbed ankles (ankle=0: open legs)."""

    def finish(f):
        q = f.grids["waistband"].Q
        x, h = np.linspace(q[0, 0, 0], q[0, -1, 0], 240), q[-1, 0, 1]
        for k in (.3, .7):
            f.stitch("waistband", np.stack([x, np.full(240, k * h)], 1), "cover")
        if pockets:
            scoop_pocket(f, width=.045, depth=.165, slant=True, rivets=False, coin=False, kind="cover", rows=(.0060,))
        if cords:
            drawstrings(f, [("waistband", (x[0] + .020, h * .5), 0), ("waistband", (x[-1] - .020, h * .5), 0)], long=.15, r=.0028, tip=0)
        if extra_finish:
            extra_finish(f)

    r = (dict(cord=dict(fabric="canvas", color="#e4e1da"), metal=dict(fabric="steel", color="#b9bcc0")) if cords else {}) | (more or {})
    return trousers(id, label, main={"fabric": "fleece", "color": "#6f757c"} | (main or {}), extra_finish=finish, more=r, ankle=ankle, **({"cloth": "fleece", "heavy": False, "fit": "relaxed", "waistband": .045, "band_ratio": .95, "thick": .0018, "shoes": False} | p))
