"""Everything life leaves on skin: freckles, moles, spots, acne, veins, scars, bruises, sunburn, sweat, dirt, blood.

Three moments of the painting process call into this module:
    before(ch, cv)    soft things that change pigment regions (dark circles, birthmarks, vitiligo, bruises, veins)
    spots(ch, cv)     things with their own small shape, drawn at full size on relief and pigment
    over(ch, cv)      things that lie on top of the skin (sweat, water, dirt, blood)
"""
from __future__ import annotations

import numpy as np

from ..noise import fbm
from . import draw
from .draw import Lines, places, smooth, taper, wobble


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _near(cv, p, r, squash=(1, 1, 1), rough=.35, mm=9, seed=0):
    """Soft irregular patch around a template point (mm). r: radius in mm."""
    d = (cv.A["P"] * 1000 - np.asarray(p, np.float32)) / np.asarray(squash, np.float32)
    d = np.sqrt((d * d).sum(-1)) / r
    if rough:
        d = d + rough * fbm(cv.A["P"] * 1000, 1 / mm, 4, seed=seed) / .33 * .45
    return d


BEAUTY = {"left_cheek": (30, 1556), "right_cheek": (-30, 1556), "above_lip_left": (15.5, 1546.5), "above_lip_right": (-15.5, 1546.5), "under_eye_left": (32, 1586), "under_eye_right": (-32, 1586), "chin_left": (9, 1508),
          "chin_right": (-9, 1508), "nose": (6.5, 1572), "temple_left": (56, 1606), "forehead": (14, 1650), "between_brows": (.5, 1618), "jaw_left": (45, 1523), "jaw_right": (-45, 1523)}
BRUISES = {"eye_left": ((30, 1594, 122), 20, (1.25, .9, 1.5)), "eye_right": ((-30, 1594, 122), 20, (1.25, .9, 1.5)), "cheek": ((44, 1564, 108), 19, (1, 1, 1.4)), "jaw": ((-42, 1520, 105), 20, (1.1, .8, 1.4)), "lip": ((14, 1530, 140), 9, (1.2, .8, 1.5))}


def before(ch, cv):
    v, s, A = ch.values, cv.seed, cv.A
    P = A["P"] * 1000
    old = max(ch.aging, 0)
    if cv.part == "head":
        # dark circles: thin skin along the inner lower lid
        k = v["marks.dark_circles"] + .55 * old
        S, c, n = A["eye_s"], A["eye_c"], A["eye_n"]
        low = step(.15, -.35, n) * step(1.05, .1, c)
        w = low * step(-.5, 3.0, S) * step(17, 6.5, S) * (.75 + .25 * step(.4, -.6, c))
        if k:
            cv.lm += w * .24 * k
            cv.lb += w * .22 * k
            cv.glaze(w * max(k, 0), (.90, .915, .985))
        hole = np.exp(-(((P[..., 1] - 1573.5) / 3.0) ** 2 + ((P[..., 2] - 41.8) / 2.5) ** 2)) * (np.abs(P[..., 0]) > 62) * (np.abs(P[..., 0]) < 74.5)
        cv.glaze(np.clip(1.35 * hole, 0, 1), (.36, .23, .20))  # the ear canal goes on into the head: no light comes back out of it
        r = v["marks.rosacea"]
        if r > 0:
            z = np.maximum.reduce([A["r_cheek"], .9 * A["r_nose_side"], .9 * A["r_nose_tip"], .55 * A["r_chin"], .35 * A["r_glabella"]])
            cv.lb += r * z * (.75 + .5 * np.clip(fbm(P, 1 / 7.0, 4, seed=s + 60) / .33, -1, 1))
            cv.wave += r * z * 34 * np.maximum(fbm(P, 1 / 2.6, 2, seed=s + 61) / .33, 0)
        b = v["marks.sunburn"]
        if b > 0:
            z = np.maximum.reduce([A["r_cheek"], A["r_nose_tip"], A["r_nose_side"], A["r_nose_ridge"], .85 * A["r_forehead"], .7 * A["r_cheekbone"], .6 * A["r_chin"], .6 * A["r_ear"]])
            cv.lb += b * z * (.95 + .2 * np.clip(fbm(P, 1 / 12.0, 3, seed=s + 62) / .33, -1, 1))
        q = v["marks.blackheads"]
        if q > 0:
            cv.poreness += 13 * q * np.maximum.reduce([A["r_nose_tip"], A["r_nose_side"], .55 * A["r_chin"], .6 * A["r_nose_ridge"]])
        for name, (p, rad, sq) in BRUISES.items():
            k = v["bruise." + name]
            if k > 0:
                bruise(ch, cv, 1 - step(.35, 1.25, _near(cv, p, rad, sq, .45, 15, s + 70 + int(abs(p[0])))), k)
        kind = v["marks.birthmark"]
        if kind != "none":
            size = np.exp(.8 * v["marks.birthmark_size"])
            where = {"port_wine_left": ((44, 1572, 95), 34), "port_wine_right": ((-44, 1572, 95), 34), "forehead": ((16, 1652, 128), 17), "eye": ((34, 1606, 118), 21), "neck": ((-46, 1478, 55), 24), "cafe_au_lait": ((52, 1540, 70), 15)}[kind]
            m = 1 - step(.80, .92, _near(cv, where[0], where[1] * size, (1, 1.1, 1.3), .8, 14, s + 80))
            if kind == "cafe_au_lait":
                cv.lm += m * .62
            else:
                cv.lb += m * (.95 + .25 * fbm(P, 1 / 3.0, 3, seed=s + 81) / .33)
                cv.glaze(m, (.90, .90, 1.0))
        k = v["marks.veins"]
        if k > 0:  # temple veins
            for sd in (1, -1):
                L = Lines()
                r = ch.rng("temple vein", sd)
                q = places("head")
                c = smooth(np.array([[62, 1597, 80], [64, 1612, 82], [62, 1626, 84], [59, 1641, 82], [57, 1655, 72]]) * [sd, 1, 1])
                uv, _, _ = q.at(c + np.stack([wobble(len(c), r, [(12, .8)]), wobble(len(c), r, [(9, 1.0)]), wobble(len(c), r, [(12, 1.6)])], 1))
                L.add(uv, 1.1, taper(len(uv), .3, .4))
                C = np.zeros((cv.C, cv.C), np.float32)
                draw.ribbons(C, A["J"], A.mask, *L.arrays(), 1.6)
                cv.glaze(C * k, (.90, .965, 1.0))
                cv.fold += 190 * k * C
    else:
        k = v["marks.veins"] + .25 * old
        if k > 0:
            C = arm_veins(ch, cv)
            cv.glaze(C * min(1.6 * k, 1.5) * (1 - .5 * cv.dark), (.80, .94, 1.0))
            cv.wave += 480 * k * C
        b = v["marks.sunburn"]
        if b > 0:
            cv.lb += b * (.85 * np.maximum.reduce([step(1330, 1420, P[..., 1]), A["r_neck"], .7 * A["r_hand"]])) * step(-140, 20, P[..., 2] + 60)
        k = v["bruise.knuckles"]
        if k > 0:
            bruise(ch, cv, A["r_knuckle"] * step(-.2, .5, fbm(P, 1 / 6.0, 3, seed=s + 75) / .33), k)
        k = v["bruise.body"]
        if k > 0:
            n = step(.55, 1.0, fbm(P, 1 / 60.0, 4, seed=s + 76) / .33)
            bruise(ch, cv, n, k)
    k = v["marks.vitiligo"]
    if k > 0:
        Q = P.copy()
        Q[..., 0] = np.abs(Q[..., 0])  # it is nearly always symmetrical
        f = fbm(Q, 1 / 42.0, 5, seed=s + 90) / .33 + .25 * fbm(P, 1 / 9.0, 3, seed=s + 91) / .33
        if cv.part == "head":
            f += .55 * step(16, 3, A["eye_s"]) + .55 * step(-13, -2, A["lip_s"]) + .3 * A["r_nostril"]
        else:
            f += .9 * np.maximum.reduce([A["r_hand"], A["r_knuckle"], A["r_foot"], A["r_elbow"], A["r_knee"]])
        t = 1.55 - 2.3 * k
        m = step(t - .05, t + .05, f)
        cv.lm = cv.lm * (1 - m) + m * np.log(.0038)
        cv.lb += .10 * m


def bruise(ch, cv, m, k):
    """Fresh bruises are red and purple, later blue, at the end green and yellow at the rim."""
    a = ch.values["bruise.age"]
    P = cv.A["P"] * 1000
    n = np.clip(.5 + .5 * fbm(P, 1 / 5.0, 4, seed=cv.seed + 71) / .33, 0, 1)
    red, blue, green = np.array([.72, .40, .46]), np.array([.46, .42, .60]), np.array([.80, .76, .44])
    core = (red ** (1 - min(2 * a, 1))) * (blue ** min(2 * a, 1)) if a < .5 else (blue ** (2 - 2 * a)) * (green ** (2 * a - 1))
    rim = red ** (1 - a) * green ** a
    k = min(k, 1.0) * (1 - .25 * cv.dark)
    inner = np.clip(m * 1.6 - .5 + .35 * (n - .5), 0, 1)
    cv.glaze(k * inner, core)
    cv.glaze(k * np.clip(m - inner, 0, 1) * (.5 + .5 * n), rim)
    cv.lb += .25 * k * m * n
    import cv2

    cv.fold += 330 * k * cv2.GaussianBlur(np.asarray(m, np.float32), (0, 0), cv.C / 130) * (1 - a) * .5


def arm_veins(ch, cv):
    """Branching veins on forearms and the backs of the hands, 0..1 on the control map."""
    from .. import model

    def make():
        b, q, r = model.base(), places("body"), ch.rng("veins")
        J = {n: b.joints[i].astype(float) * 1000 for i, n in enumerate(b.joint_names)}
        L = Lines()
        for sn, sd in (("left", 1), ("right", -1)):
            elbow = J.get(f"{sn}_forearm", J.get(f"{sn}_elbow", None))
            hand = J[f"{sn}_hand"]
            if elbow is None:
                elbow = hand + np.array([-sd * 150, 190, -20])
            palm = q.field("r_palm") > .6
            near = np.linalg.norm(q.P - J[f"{sn}_hand_middle_1"], axis=1) < 60
            front = q.N[near & palm].mean(0)
            front /= np.linalg.norm(front)
            kn = [J[f"{sn}_hand_{f}_1"] for f in ("index", "middle", "ring", "pinky")]
            hub = hand * .72 + .28 * np.mean(kn, 0)
            for i in range(3):  # back of the hand: from between the knuckles to the wrist
                a = .5 * (kn[i] + kn[i + 1])
                c = smooth(np.array([a, a * .6 + hub * .4 + r.normal(0, 3, 3), hub + r.normal(0, 5, 3), hand + (kn[i + 1] - kn[1]) * .3]), 2.0)
                uv, _, _ = q.at(c - front * 14 + np.stack([wobble(len(c), r, [(18, 1.6), (7, .7)], 2.0) for _ in range(3)], 1))
                L.add(uv, r.uniform(.8, 1.25), taper(len(uv), .25, .12) * r.uniform(.7, 1))
            ax = hand - elbow
            side = np.cross(ax, front)
            side /= np.linalg.norm(side)
            for i in range(5):  # forearm
                ph0, ph1 = r.uniform(-1.9, 1.9), r.uniform(-1.3, 1.3)
                t = np.linspace(.12 + .1 * r.random(), .98, 60)
                ph = ph0 + (ph1 - ph0) * t + wobble(60, r, [(60, .20), (22, .08)], 4.0)
                R = 46 - 18 * t
                P = elbow + np.outer(t, ax) + np.outer(np.sin(ph) * R, side) + np.outer(np.cos(ph) * R, front) * (1 if i < 3 else -1)
                uv, _, _ = q.at(P)
                L.add(uv, r.uniform(.8, 1.5), taper(60, .3, .15) * r.uniform(.5, 1))
        C = np.zeros((cv.C, cv.C), np.float32)
        draw.ribbons(C, cv.A["J"], cv.A.mask, *L.arrays(), 2.6)
        return cv.A.fill(C)

    return ch.cached("arm_veins", make, ch.face_seed, cv.C)


def _stamp(cv, uv, r, val, rough, soft, rng, aspect=None, cap=.6):
    """val columns: height um, dome power, ln melanin, ln blood, smoothing of the micro-relief."""
    n = len(r)
    if n:
        draw.spots(cv.h, cv.M, cv.B, cv.A["J"], cv.mask, uv, r.astype(float), (np.ones(n) if aspect is None else aspect).astype(float), rng.uniform(0, 3.14, n), np.broadcast_to(np.asarray(rough, float), n).copy(),
                   np.maximum(np.broadcast_to(np.asarray(soft, float), n), .03).copy(), rng.random((n, 4)), np.stack([np.broadcast_to(np.asarray(x, float), n) for x in val], 1), float(cap))


def spots(ch, cv):
    """Draws on cv.h, cv.M and cv.B at full size (after the pigments exist)."""
    v, q = ch.values, places(cv.part)
    head = cv.part == "head"
    f = q.field
    old = max(ch.aging, 0)
    dark = cv.dark
    clump = lambda mm, sd: np.clip(.75 + fbm(q.P.astype(np.float32), 1 / mm, 3, seed=cv.seed + sd) / .33 * .42, .12, 1.5)
    if head:
        sun = np.maximum.reduce([1.0 * f("r_cheek"), 1.05 * f("r_nose_side"), 1.05 * f("r_nose_ridge") * np.clip((1597 - q.P[:, 1]) / 16, 0, 1), .8 * f("r_nose_tip"), .9 * f("r_cheekbone"), .42 * f("r_forehead"), .45 * f("r_temple"), .35 * f("r_chin"), .4 * f("r_upperlip"), .3 * f("r_upperlid"), .5 * f("r_undereye"), .22 * f("r_ear"), .2 * f("r_jaw"), .1 * f("r_neck")])
        bare = (1 - f("r_scalp")) * (f("lip_s") < -.6) * (1 - np.clip(f("r_cavity") * 2, 0, 1)) * (f("eye_s") > .8)
    else:
        y, z = q.P[:, 1], q.P[:, 2]
        arms = step(230, 330, np.abs(q.P[:, 0]))
        sun = np.maximum.reduce([.9 * step(1290, 1400, y), .65 * arms, .30 * (y < 900), np.full(len(y), .12)]) * (1 - f("r_palm")) * (1 - f("r_sole"))
        bare = (1 - f("r_palm")) * (1 - f("r_sole"))

    # freckles
    k = v["freckles.amount"]
    if k > 0:
        r = ch.rng("freckles", cv.part)
        w = v["freckles.spread"]
        d = (sun ** (1.7 - 1.3 * w)) * bare * (.60 + .40 * clump(9, 1)) if head else sun * bare * clump(30, 1) * np.clip(w * 1.5 - .15, 0, 1)
        n = int((7600 if head else 18000) * k ** 1.15 * (.5 + .5 * w))
        uv, i = q.scatter(d, n, r)
        n = len(uv)
        R = np.clip(.52 * np.exp(.50 * r.standard_normal(n) + .55 * v["freckles.size"]), .2, 2.6) * (1 if head else 1.4)
        a = (1.75 - 1.1 * dark) * (.50 + .50 * k) * np.exp(.7 * v["freckles.contrast"]) * (.22 + .78 * r.random(n) ** 1.7) * np.clip(d[i] * 1.6, .45, 1)  # most are faint, a few are strong: equally strong ones look like a rash
        _stamp(cv, uv, R, (0, 1, a, -.10 * a, 0), .16, R * 1.15, r, r.uniform(1, 1.35, n), cap=(.062 + .085 * dark) * np.exp(.5 * v["freckles.contrast"]))  # brown, also on tanned skin: black ones are crumbs
    # moles
    k = v["moles.amount"]
    r = ch.rng("moles", cv.part)
    n = int(r.poisson((13 if head else 120) * k ** 1.35)) if k > 0 else 0
    if n:
        uv, i = q.scatter(bare * np.where(sun > .2, 1.0, .75), n, r)
        big = np.exp(.5 * v["moles.size"])
        R = np.clip(.62 * np.exp(.42 * r.standard_normal(len(uv))), .3, 1.9) * big
        h = np.where(r.random(len(uv)) < .30, r.uniform(120, 420, len(uv)) * R, r.uniform(0, 25, len(uv))) * (1 + v["moles.raised"])
        _stamp(cv, uv, R, (h, .55, r.uniform(.7, 1.8, len(uv)) * (1 - .35 * dark), .15, .5), .04, R * 1.15, r, cap=.13 + .24 * dark)  # soft and round: with a hard crooked edge they were chips of bark
    if head and v["marks.beauty"] != "none":
        uv, _, _ = q.front(np.array([BEAUTY[v["marks.beauty"]]], float))
        R = np.array([1.05 * np.exp(.6 * v["moles.size"])])
        _stamp(cv, uv, R, (150 * R * (1 + v["moles.raised"]), .6, 2.4, .2, .5), .05, R * .95, ch.rng("beauty"), cap=.19 + .20 * dark)
    # age spots
    late = old ** 1.7  # they come after fifty, not with the first lines
    k = float(np.clip(1.05 * late + v["marks.age_spots"] * (1 if v["marks.age_spots"] > 0 else 1.05 * late), 0, 1.6))
    if k > .04:
        r = ch.rng("age spots", cv.part)
        d = bare * (np.maximum.reduce([.9 * f("r_temple"), .8 * f("r_forehead"), .8 * f("r_cheekbone"), .6 * f("r_cheek"), .6 * f("r_scalp"), .3 * f("r_jaw")]) if head else np.maximum.reduce([2.2 * f("r_hand"), 1.0 * step(230, 330, np.abs(q.P[:, 0])), .35 * step(1290, 1400, q.P[:, 1]), np.full(len(sun), .05)]))
        uv, i = q.scatter(d if not head else (1 - np.clip(f("r_cavity") * 2, 0, 1)) * (f("eye_s") > 3) * (f("lip_s") < -2) * np.maximum.reduce([.9 * f("r_temple"), .8 * f("r_forehead"), .8 * f("r_cheekbone"), .6 * f("r_cheek"), .7 * f("r_scalp")]), int((78 if head else 260) * k ** 1.3), r)
        R = np.clip(1.5 * np.exp(.50 * r.standard_normal(len(uv))), .6, 5.0)
        _stamp(cv, uv, R, (0, 1, r.uniform(.22, .72, len(uv)) * (1 - .45 * dark), .05, 0), .50, .6 + R * .45, r, cap=.17 + .22 * dark)
    # acne, its marks and its scars
    k = v["marks.acne"]
    zone = np.maximum.reduce([.9 * f("r_cheek"), .9 * f("r_chin"), .75 * f("r_forehead"), .6 * f("r_nose_side"), .7 * f("r_jaw"), .6 * f("r_temple"), .3 * f("r_nose_tip")]) * bare if head else step(1250, 1400, q.P[:, 1]) * np.where(q.P[:, 2] < 20, 1.0, .5) * bare * (np.abs(q.P[:, 0]) < 230)
    if k > 0:
        r = ch.rng("acne", cv.part)
        uv, i = q.scatter(zone * clump(16, 2), int(95 * k ** 1.2), r)
        n = len(uv)
        R = r.uniform(.75, 1.75, n) * (.8 + .4 * k)
        _stamp(cv, uv, R * 2.1, (18, 1, .10 + .25 * dark, r.uniform(.35, .80, n), 0), .30, R * 2.2, r)
        up = r.random(n) < .62
        _stamp(cv, uv[up], R[up], (r.uniform(170, 480, up.sum()) * R[up], 1.1, .05, r.uniform(.30, .65, up.sum()), .55), .12, R[up] * .7, r)
        w = up & (r.random(n) < .30)
        _stamp(cv, uv[w], R[w] * .40, (60, .9, -.35, -1.1, .8), .10, R[w] * .45, r)
        uv, i = q.scatter(zone, int(130 * k), r)
        _stamp(cv, uv, r.uniform(.6, 1.6, len(uv)), (0, 1, .12 + .5 * dark, r.uniform(.15, .45, len(uv)), 0), .30, .9, r)
    k = v["marks.acne_scars"]
    if k > 0 and head:
        r = ch.rng("acne scars")
        d = np.maximum.reduce([f("r_cheek"), .8 * f("r_temple"), .5 * f("r_chin"), .5 * f("r_jaw"), .25 * f("r_forehead")]) * bare
        uv, i = q.scatter(d * clump(12, 3), int(420 * k), r)
        R = np.clip(.62 * np.exp(.45 * r.standard_normal(len(uv))), .3, 1.9)
        _stamp(cv, uv, R, (-r.uniform(90, 330, len(uv)) * np.sqrt(R), .5, .06, .12, .5), .22, R * .5, r, r.uniform(1, 1.7, len(uv)))
        uv, i = q.scatter(d, int(70 * k), r)
        _stamp(cv, uv, r.uniform(2.2, 4.8, len(uv)), (-r.uniform(110, 320, len(uv)), 1.5, 0, .05, 0), .30, 2.5, r)
    # broken capillaries
    k = v["marks.capillaries"] + .42 * old + .5 * v["marks.rosacea"]
    if head and k > .03:
        r = ch.rng("capillaries")
        uv, i = q.scatter(np.maximum.reduce([.9 * f("r_cheek"), 1.0 * f("r_nose_side"), 1.3 * f("r_alar_crease"), .3 * f("r_chin")]) * bare * clump(9, 4), int(150 * min(k, 1.3)), r)
        L = Lines()
        for j in range(len(uv)):
            p = q.walk(q.P[i[j]], r.uniform(-3.1, 3.1), r.uniform(1.6, 6.5), r.normal(0, 1.3), step=.45)
            p = p + r.normal(0, .10, p.shape)
            L.add(q.at(p)[0], r.uniform(.022, .055), r.uniform(.3, 1) * taper(len(p), .3, .5))
        C = np.zeros((cv.size, cv.size), np.float32)
        draw.ribbons(C, cv.A["J"], cv.mask, *L.arrays(), .09)
        cv.B *= np.exp((.80 - .4 * dark) * C)
    if head:
        scars(ch, cv)


SCARS = {  # front-view points in mm for the left side, half width mm, depth um
    "brow": ([(37, 1634), (39.5, 1626), (41, 1617), (41.5, 1611)], .75, 1.0), "eye": ([(30, 1643), (33, 1628), (34.5, 1612), (35.5, 1590), (38, 1573), (41, 1560)], .85, 1.0), "cheek": ([(60, 1583), (50, 1568), (40, 1556), (33, 1547)], .95, 1.2),
    "lip": ([(10.5, 1551), (11.5, 1543), (12.5, 1535), (13.2, 1530)], .70, .9), "nose": ([(-9, 1590), (0, 1587), (9, 1589), (17, 1584)], .70, .8), "forehead": ([(4, 1660), (12, 1648), (23, 1640), (31, 1637)], .85, 1.0),
    "chin": ([(-2, 1505), (6, 1501), (15, 1502)], .80, 1.0), "jaw": ([(58, 1532), (47, 1519), (35, 1510)], .95, 1.1),
}


def scars(ch, cv):
    v = ch.values
    fresh = v["scars.freshness"]
    q = places("head")
    side = -1 if v["scars.side"] == "right" else 1
    for name, (pts, w, d) in SCARS.items():
        k = v["scar." + name]
        if k <= 0:
            continue
        if fresh < .5:
            k = k ** .6  # a healed scar of medium size still shows from two steps away
        r = ch.rng("scar", name)
        L = Lines()
        c = smooth(np.array(pts, float) * [side, 1])
        c = c + np.stack([wobble(len(c), r, [(9, .7), (3, .25)]), wobble(len(c), r, [(9, .5), (3, .2)])], 1)
        uv, p, _ = q.front(c)
        width = w * (.55 + .65 * k) * (1.7 if fresh < .5 else 1.0) * np.clip(1 + wobble(len(uv), r, [(7, .35), (2.5, .2)]), .4, 1.8) * (.35 + .65 * taper(len(uv), .3, .3))
        L.add(uv, width, 1.0)
        if fresh < .5 and k > .55 and name in ("cheek", "jaw", "forehead"):  # stitches left their marks
            t = np.gradient(p, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            for i in range(6, len(p) - 6, 7):
                n = np.cross(t[i], [0, 0, 1.0])
                x = p[i] + np.outer(np.linspace(-3.2, 3.2, 10), n)
                L.add(q.at(x)[0], .22, .55 * taper(10, .2, .2))
        C = np.zeros((cv.size, cv.size), np.float32)
        draw.ribbons(C, cv.A["J"], cv.mask, *L.arrays(), .5 + .4 * (1 - fresh))
        H = np.zeros((cv.C, cv.C), np.float32)
        wide = Lines()
        wide.add(uv, width * 1.9, 1.0)
        draw.ribbons(H, cv.A["J"], cv.A.mask, *wide.arrays(), 2.0)
        H = cv.big(H)
        n = fbm(cv.A["P"] * 1000, 1 / 1.3, 2, seed=cv.seed + 33) / .33
        cv.h *= 1 - .85 * C
        cv.h += k * ((120 - 330 * fresh) * C + 95 * H * (1 - C) + 26 * C * cv.big(n))
        if fresh > .5:
            cv.M *= np.exp(k * .5 * C)
            cv.B *= np.exp(k * (1.7 * C + .75 * H * (1 - C)))
        else:
            cv.M *= np.exp(k * C * (-1.5 + .5 * cv.dark))  # new skin has little colour of its own ...
            cv.B *= np.exp(k * (C * (-.5 + 4.2 * fresh - 13 * max(0.0, .3 - fresh) * (1 - cv.dark)) + (.2 + .8 * fresh) * H * (1 - C)))  # ... and stays pink for years; an old one is a white line
            cv.glaze_rgb(np.clip(cv.small(C) * k * min(1.0, .35 + 1.6 * fresh) * (1 - .8 * cv.dark), 0, 1), (.98, .72, .74))
        cv.rough -= .10 * cv.small(C) * k
    k = v["scar.burn"]
    if k > 0:
        s, P = cv.seed, cv.A["P"] * 1000
        x = P[..., 0] * side
        f = fbm(P, 1 / 26.0, 4, seed=s + 95) / .33
        m = step(.0, .22, (x - 30 + 40 * (k - .5)) / 45 + .55 * f - .3 * step(8, 0, cv.A["eye_s"])) * step(-4, -1.5, -np.maximum(cv.A["lip_s"], -8) - 4)
        m = m * (1 - .8 * cv.A["r_scalp"])
        a, b = fbm(P, 1 / 5.5, 3, seed=s + 96) / .33, fbm(P * [1, 2.2, 1], 1 / 2.4, 3, seed=s + 97) / .33
        M = cv.big(m.astype(np.float32))
        ridges = (1 - np.abs(a)) * 260 + 110 * b
        cv.h = cv.h * (1 - .85 * M) + M * cv.big(ridges.astype(np.float32))
        cv.M *= np.exp(M * cv.big((-.45 + .5 * b * (.4 + cv.dark)).astype(np.float32)))
        cv.B *= np.exp(M * cv.big((.55 + .45 * a).astype(np.float32)))
        cv.rough -= .12 * m
        cv.glaze_rgb(m, (1.03, .97, .97))


def _grime(cv, q, k, s, r):
    """Dust lies everywhere and gathers on what stands out, and a hand has wiped streaks through it. Patches with round edges would look like an illness."""
    A, P = cv.A, cv.A["P"] * 1000
    low, mid, grain = (fbm(P, 1 / w, o, seed=s + i) / .33 for w, o, i in ((70.0, 3, 100), (17.0, 4, 101), (1.3, 2, 102)))
    wipes = []
    if cv.part == "head":
        x, y = np.abs(P[..., 0]), P[..., 1]
        g = lambda x0, y0, rx, ry: np.exp(-((x - x0) / rx) ** 2 - ((y - y0) / ry) ** 2)
        high = np.maximum.reduce([g(0, 1650, 42, 16), .9 * g(48, 1578, 17, 13), .8 * g(0, 1578, 8, 18), .75 * g(0, 1500, 20, 10), .8 * g(55, 1520, 18, 20)])
        clean = (1 - .75 * step(9, 2, A["eye_s"])) * (1 - .7 * step(-4, 0, A["lip_s"]))
        spots = ((18, 1652, 6, 72, 25), (47, 1572, 38, 62, 24), (44, 1524, 42, 66, 26), (30, 1556, 60, 42, 18), (6, 1501, 5, 36, 16), (3, 1580, 80, 30, 11))  # x, y, angle, length, width on the template
        for i in r.permutation(len(spots) * 2)[:int(round(2 + 6 * k))]:
            wipes.append((spots[i // 2], 1 if i % 2 else -1))
    else:
        high, clean = .9 * np.maximum.reduce([A["r_hand"], A["r_knee"], A["r_elbow"], A["r_foot"]]), 1.0
    film = np.clip(.30 + .55 * high + .22 * low + .16 * mid, 0, 1) * (.86 + .14 * np.clip(grain, -1, 1))
    wipe = np.zeros(film.shape, np.float32)
    for (x0, y0, an, ln, wd), sd in wipes:
        c = np.asarray(q.front(np.array([[sd * (x0 + r.normal(0, 4)), y0 + r.normal(0, 4)]]))[1], float).reshape(-1, 3)[0]
        n = np.array([c[0], 0, c[2] - 20.0])
        n /= np.linalg.norm(n)
        an = np.radians(an + r.normal(0, 10))
        d = np.array([sd * np.cos(an), np.sin(an), 0.0])
        d -= n * (d @ n)
        d /= np.linalg.norm(d)
        i = np.nonzero(A.mask & (((P - c) ** 2).sum(-1) < (.62 * ln) ** 2))
        rel = P[i] - c
        u, w = rel @ d, rel @ np.cross(n, d)
        streaks = fbm(np.stack([u * .07, w, np.zeros_like(u)], 1).astype(np.float32), 1 / 2.6, 3, seed=s + 103 + int(an * 50)) / .33  # the lines of the fingers
        shape = step(1.0, .30, np.abs(w) / (.5 * wd) + .30 * mid[i]) * step(1.0, .15, np.abs(u) / (.5 * ln) + .30 * low[i])
        wipe[i] = np.maximum(wipe[i], shape * np.clip(.62 + .45 * streaks, .08, 1.1) * r.uniform(.6, 1))
    return (np.clip(film * (.20 + .72 * k) + wipe * (.36 + .60 * k), 0, .94) * clean).astype(np.float32)


def over(ch, cv):
    """Sweat, water, dirt and blood on top of the skin colour."""
    v, s = ch.values, cv.seed
    A, P = cv.A, cv.A["P"] * 1000
    head = cv.part == "head"
    q, f = places(cv.part), places(cv.part).field
    k = v["marks.dirt"]
    if k > 0:
        pale = 1 + .30 * cv.dark  # on dark skin dust is as bright as the skin and greyer
        cv.paint_over(_grime(cv, q, k, s, ch.rng("dirt", cv.part)), (.095 * pale, .066 * pale, .046 * pale), .82, rough=.78, cavity=.55, geo=.45)
    k = v["marks.mud"]
    if k > 0:
        n = fbm(P, 1 / 22.0, 5, seed=s + 104) / .33 + .35 * fbm(P, 1 / 3.0, 3, seed=s + 105) / .33
        t = 1.35 - 1.9 * k
        m = step(t, t + .10, n) * (step(6, 9, A["eye_s"]) * step(-1, -4, A["lip_s"]) if head else 1)
        m = m.astype(np.float32)
        cv.h += cv.big(m * (260 + 160 * fbm(P, 1 / 1.6, 3, seed=s + 106) / .33).astype(np.float32))
        cv.paint_over(m * .97, (.11, .070, .042), .97, rough=.72, cavity=0, geo=0)
    r = ch.rng("blood", cv.part)
    red, dry = np.array([.150, .0062, .0050]), np.array([.060, .0085, .0060])
    b = v["blood.dry"]
    col, ro = red * (1 - b) + dry * b, .16 + .42 * b
    k = v["blood.splatter"]
    if k > 0:
        z = np.ones(len(q.P)) if head else (.35 + step(1150, 1420, q.P[:, 1]) + f("r_hand"))
        uv, i = q.scatter(z * np.clip(fbm(q.P.astype(np.float32), 1 / 40.0, 3, seed=s + 110) / .33 + .5, .02, 2), int((340 if head else 900) * k ** 1.3), r)
        R = np.clip(.42 * np.exp(.75 * r.standard_normal(len(uv))), .12, 4.5)
        C = np.zeros((cv.size, cv.size, 1), np.float32)
        draw.blobs(C, A["J"], cv.mask, uv, R, r.uniform(1, 1.8, len(uv)), r.uniform(0, 3.1, len(uv)), np.full(len(uv), .10), np.maximum(R * .15, .06), r.random((len(uv), 4)), np.ones((len(uv), 1)), 0.0)
        _wet_layer(cv, np.minimum(C[..., 0], 1), col, ro, 70 * (1 - .6 * b))
    if head:
        drips = []
        if v["blood.nose"] > 0:
            for x in (6.5, -6.2) if v["blood.nose"] > .5 else (6.5,):
                drips.append(([(x, 1557.5), (x + r.normal(0, .6), 1551), (x + r.normal(0, 1), 1545), (x + r.normal(0, 1.2), 1538.5)],   .6 + .9 * v["blood.nose"], v["blood.nose"]))
        k = v["blood.mouth"]
        if 0 < k <= .3:  # a split lip: one drop ran from the corner
            drips.append(([(21, 1531), (21.8, 1524), (21 + r.normal(1, .8), 1514), (21 + r.normal(.5, 1.6), 1504)], .5 + 1.2 * k, k))
        elif k > .3:
            _mouthful(cv, k, col, ro, b, s)
        if v["blood.head"] > 0:
            for _ in range(int(2 + 4 * v["blood.head"])):
                x, y1 = r.uniform(-42, 42), r.uniform(1545, 1610) + 45 * (1 - v["blood.head"])
                ys = np.linspace(1690, max(y1, 1636) if abs(abs(x) - 31) < 15 else y1, 7)
                drips.append((np.stack([x + np.cumsum(r.normal(.25 * np.sign(x), .75, 7)), ys], 1), r.uniform(.45, 1.7), v["blood.head"]))
        if drips:
            L = Lines()
            for pts, w, k in drips:
                c = smooth(np.array(pts, float))
                uv, _, _ = q.front(c + np.stack([wobble(len(c), r, [(15, .35), (4, .08)]), np.zeros(len(c))], 1))
                ww = w * np.clip(1 + wobble(len(uv), r, [(11, .15), (3, .05)]), .55, 1.5)
                ww *= np.interp(np.linspace(0, 1, len(ww)), [0, .12, .75, .93, 1], [.75, 1.05, .72, 1.05, .85])
                L.add(uv, ww, 1.0)
            C = np.zeros((cv.size, cv.size), np.float32)
            draw.ribbons(C, A["J"], cv.mask, *L.arrays(), .45)
            C *= cv.big(np.clip(.86 + .16 * fbm(P, 1 / 2.2, 3, seed=s + 111) / .33, .55, 1).astype(np.float32))
            _wet_layer(cv, C, col, ro, 130 * (1 - .6 * b))
    elif v["blood.hands"] > 0:
        z = np.maximum(A["r_hand"], A["r_palm"])
        t = .9 - 1.8 * v["blood.hands"]
        m = step(t, t + .25, fbm(P, 1 / 16.0, 5, seed=s + 112) / .33) * step(.05, .4, z)
        cv.paint_over(m.astype(np.float32), col, .93, rough=ro, cavity=.3, geo=.2)
    # sweat and water
    k, w = v["marks.sweat"], v["marks.wet"]
    if k > 0 or w > 0:
        z = np.maximum.reduce([A["r_forehead"], .9 * A["r_nose_ridge"], .8 * A["r_nose_tip"], .9 * A["r_upperlip"], .7 * A["r_temple"], .6 * A["r_chin"], .55 * A["r_neck"], .45 * A["r_cheek"]]) if head else np.maximum.reduce([.9 * A["r_chest"], .8 * A["r_back"], .7 * A["r_neck"], np.full_like(P[..., 0], .4)])
        g = np.clip(k * z * 1.1 + w, 0, 1)
        cv.rough = cv.rough * (1 - .72 * g) + .15 * .72 * g
        cv.spec += .15 * g
        cv.film = max(getattr(cv, "film", 0), .35 * k + .8 * w)
        r = ch.rng("drops", cv.part)
        zz = f("r_scalp") * 0 + 1 if w > k else np.maximum.reduce([f("r_forehead"), f("r_nose_ridge"), .9 * f("r_upperlip"), .8 * f("r_temple"), .35 * f("r_cheek"), .5 * f("r_chin")]) if head else np.maximum(f("r_chest"), .3)
        amount = max(k, w)
        uv, i = q.scatter(zz, int((1500 if head else 4200) * amount ** 1.4), r)
        R = np.clip(.26 * np.exp(.55 * r.standard_normal(len(uv))), .10, 1.7) * (1 + .5 * w)
        C = np.zeros((cv.size, cv.size, 1), np.float32)
        draw.blobs(C, A["J"], cv.mask, uv, R, r.uniform(1, 1.35, len(uv)), r.normal(1.57, .4, len(uv)), np.full(len(uv), .07), np.full(len(uv), .05), r.random((len(uv), 4)), (R * 520)[:, None], .5)
        cv.h = cv.h * (1 - .8 * np.minimum(C[..., 0] / 60, 1)) + C[..., 0]
        cv.rough *= 1 - .75 * np.clip(cv.small(C[..., 0]) / 50, 0, 1)


def _mouthful(cv, k, col, ro, dry, s):
    """Blood that welled out of the mouth: a wiped film around the lips, and runs down the chin that thin out on their way."""
    P, lip = cv.A["P"] * 1000, -cv.A["lip_s"]  # millimetres outside the lips
    x, y, low = P[..., 0], P[..., 1], 1531 - P[..., 1]
    n = fbm(P * np.array([1 / 2.6, 1 / 21.0, 1 / 6.0], np.float32), 1.0, 4, seed=s + 113) / .33
    m = fbm(P, 1 / 7.0, 4, seed=s + 114) / .33
    wide, far = 12 + 15 * k, 10 + 40 * k
    front = step(30, 60, P[..., 2])
    film = step(-.25, 1.0, .75 * m + 1.05 - np.maximum(lip, 0) / (3 + 7 * k) - .5 * (low < 0) * np.maximum(lip, 0) / 3) * front
    runs = step(.25, .75, .62 * n + .25 * m + 1.05 - 1.25 * np.maximum(low, 0) / far - (np.abs(x - 2) / wide) ** 2.4) * step(-7, 1, low) * front
    cv.paint_over((film * (.38 + .25 * k)).astype(np.float32), tuple(np.array(col) * 1.25), .9, rough=ro + .1, cavity=.45, geo=.3)
    _wet_layer(cv, cv.big((runs * (.62 + .3 * np.clip(m, -1, 1))).clip(0, 1).astype(np.float32)), col, ro, 90 * (1 - .5 * dry))


def _wet_layer(cv, C, colour, rough, thick):
    cv.h = cv.h * (1 - .55 * C) + thick * C
    cv.paint_full(C * .96, colour, geo=.15)
    c = np.clip(cv.small(C), 0, 1)
    cv.rough = cv.rough * (1 - c) + rough * c
    cv.spec = cv.spec * (1 - c) + .6 * c
