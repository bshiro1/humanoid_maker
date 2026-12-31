"""Lines and folds: where faces, necks and hands crease, how deep at which age, and how an expression deepens them.

Every group is a set of curves that is a little different on every person (count, position, breaks, waviness). Depth comes
from age, the wrinkle controls and the current expression. Wide folds go to a separate coarse layer that also moves the
geometry, so a smile line casts a real shadow.
"""
from __future__ import annotations

import functools

import numpy as np

from . import lipline
from .draw import Lines, grooves, places, ribbons, smooth, taper, wobble

# group: depth in micrometres at age 25, extra by age 85, power of the ageing curve, extra from a full expression, man / woman factor. Judged in film quality: at 52 these lines are
# still shallow (the shape of the face tells the age first, see AGE_SHAPE in hm/character.py), after 65 they get deep
GROUPS = {
    "forehead": (20, 1150, 1.50, 330, 1.18, .92),
    "frown": (10, 780, 1.30, 420, 1.15, .95),
    "nose": (4, 300, 1.3, 380, 1.0, 1.0),
    "crow": (14, 1350, 1.50, 540, 1.0, 1.05),
    "undereye": (18, 400, 1.60, 270, .95, 1.05),
    "smile": (55, 1150, 1.15, 420, 1.05, 1.0),
    "marionette": (0, 1050, 1.50, 420, 1.0, 1.0),
    "lips": (5, 380, 2.00, 260, .60, 1.20),
    "chin": (0, 380, 1.30, 380, 1.05, 1.0),
    "cheek": (0, 640, 1.90, 260, 1.0, 1.0),
    "neck": (125, 1000, 1.20, 0, .9, 1.1),
    "hands": (62, 190, .9, 0, 1.0, .95),
    "lid": (105, 120, .9, 0, 1.0, 1.0),  # these three are anatomy, everybody has them at every age
    "wing": (120, 150, .8, 160, 1.1, .95),
    "corner": (60, 230, .9, 130, 1.05, 1.0),
}
ANATOMY = ("lid", "wing", "corner")
# where the grooves of the sculpted face run, in millimetres on the template (left side): traced on the average of many characters
WING = np.array([[12.0, 1574.6], [14.9, 1573.7], [17.0, 1571.6], [18.4, 1569.6], [19.2, 1566.4], [19.6, 1563.2], [19.5, 1560.4], [18.6, 1558.1], [16.9, 1557.0]])
SMILE = np.array([[18.6, 1570.2], [22.8, 1564.4], [27.4, 1556.0], [31.0, 1546.4], [33.6, 1537.0], [34.6, 1528.5], [34.2, 1522.0]])
CORNER = np.array([[24.0, 1532.4], [25.9, 1531.2], [27.3, 1529.0], [28.0, 1526.2]])
FOLD_TINT = (.72, .50, .45)  # light bounces between two walls of skin and comes out darker and redder
# expression -> group, share. "L"/"R" in a name acts on that side only
DRIVES = {
    "forehead": {"browInnerUp": .75, "browOuterUp": .9},
    "frown": {"browDown": 1.0, "noseSneer": .25},
    "nose": {"noseSneer": 1.0, "browDown": .2},
    "crow": {"eyeSquint": .75, "cheekSquint": .75, "mouthSmile": .55, "eyeBlink": .10},
    "undereye": {"eyeSquint": .8, "cheekSquint": .7, "mouthSmile": .3},
    "smile": {"mouthSmile": .9, "mouthDimple": .5, "cheekSquint": .3, "mouthUpperUp": .4, "noseSneer": .5, "mouthStretch": .4},
    "marionette": {"mouthFrown": 1.0, "mouthLowerDown": .3},
    "lips": {"mouthPucker": 1.0, "mouthFunnel": .4, "mouthPress": .4, "lipTightener": .6},
    "chin": {"mouthShrugLower": 1.0, "mouthFrown": .3, "mouthPucker": .4},
    "cheek": {"mouthSmile": .9, "mouthDimple": .6},
    "wing": {"noseSneer": 1.0, "mouthSmile": .5, "mouthUpperUp": .5},
    "corner": {"mouthSmile": .6, "mouthDimple": .8, "mouthFrown": .7, "mouthPress": .4},
}


@functools.lru_cache(maxsize=1)
def _lid_rows():
    """Rows of the upper and lower lids on the template: {"l": (points mm (17, n, 3), texture places (17, n, 2)), "low_l": ...}. hm/sculpt.py keeps the crease on row 9."""
    from .. import model, sculpt

    b, R = model.base(), sculpt.rows()
    f = b.faces_of("head")
    uv = np.zeros((b.nv, 2))
    uv[b.F[f].ravel()] = b.uv[b.uv_faces[f].ravel()]
    uv[:, 1] = 1 - uv[:, 1]
    return {k: (b.V[R[k]].astype(float) * 1000, uv[R[k]]) for k in ("l", "r", "low_l", "low_r")}


def lid_line(key, row, a=1, z=20):
    """A line along a lid at a (broken) row number: texture places, points and the column number of every point."""
    P, U = _lid_rows()[key]
    i = min(int(row), len(P) - 2)
    t = row - i
    p, u = P[i] * (1 - t) + P[i + 1] * t, U[i] * (1 - t) + U[i + 1] * t
    k = np.arange(a, min(z, p.shape[0]))
    c = smooth(np.concatenate([p[k], u[k] * 1e-3, k[:, None] * 1e-6], 1))
    return c[:, 3:5] * 1e3, c[:, :3], c[:, 5] * 1e6


def fold_of(ch, key):
    """Strength (0..1.3) of the crease of the upper lid for every column, 0 where this person has none."""
    from .. import sculpt, traits

    p = traits.lids(ch)
    p = {**sculpt.REST, **p, **p.get(key, {})}
    return sculpt.crease_line(p)[1] * float(np.clip(p["depth"] / 2.4, 0, 1.3))


def strengths(ch, expression=None):
    """Depth in micrometres of every group: {group: (left, right)}."""
    v = ch.values
    a, s = ch.aging * v["face.age_effect"] if "face.age_effect" in v else ch.aging, ch.sex
    e = ch.expression() if expression is None else expression
    g = v["wrinkles.amount"]
    k = 1 + g if g < 0 else 1 + .55 * g  # age has already drawn its lines: with 1.4 old presets (.5-1.0) wore every line two or three times
    out = {}
    for n, (base, old, p, act, man, woman) in GROUPS.items():
        z = v.get("wrinkles." + n, 0.0)
        kz = 1 + z if z < 0 else 1 + 1.2 * z
        d = (base + old * max(a, 0) ** p) * k * kz * (woman + (man - woman) * s) + .45 * old * max(z, 0) + .15 * old * max(g, 0)
        side = []
        for sd in ("Left", "Right"):
            x = 0.0
            for name, w in DRIVES.get(n, {}).items():
                x += w * (e.get(name, 0) + e.get(name + sd, 0))
            if n in ANATOMY:  # not a wrinkle: smooth skin keeps most of it
                y = (base + old * max(a, 0) ** p) * (woman + (man - woman) * s) * float(np.clip(k * kz, .7, 1.4))
                y += act * v["wrinkles.expression"] * np.clip(x, 0, 1.25)
                if n == "lid":  # the fold opens when the eye closes
                    y *= 1 - .8 * float(np.clip(e.get("eyeBlink" + sd, 0) + .4 * e.get("eyeLookDown" + sd, 0), 0, 1))
                side.append(y)
                continue
            side.append(d + act * v["wrinkles.expression"] * np.clip(x, 0, 1.25) * (.55 + .75 * max(a, 0)) * max(kz, .3))
        out[n] = tuple(side)
    x = sum(w * e.get(n, 0) for n, w in {"mouthPucker": 1.0, "mouthFunnel": .5, "mouthPressLeft": .2, "mouthPressRight": .2}.items())
    flat = .25 * (e.get("mouthSmileLeft", 0) + e.get("mouthSmileRight", 0))  # a smile stretches them
    out["red"] = (86 * np.exp(1.0 * v["lips.lines"]) * (1 + .45 * max(a, 0)) * (1 + .8 * max(v["lips.dry"] - .15, 0)) * (1 - flat) + 70 * np.clip(x, 0, 1.2),) * 2
    return out


def _sided(p, lr):
    """Depth per point from the left and right strength, blending over the middle of the face."""
    t = np.clip(p[:, 0] / 6 * .5 + .5, 0, 1)
    return lr[1] + (lr[0] - lr[1]) * t


def crows_feet(q, r, a):
    """Three to five soft folds that fan out from a place about 8 mm outside the corner of the eye. They spread, never cross, and end in nothing.
    Yields (side, texture places, points, strength 0..1, 0 for a fold or 1 for a faint short line between two folds). a: ageing 0..1."""
    for sd in (1, -1):
        nk = int(np.clip(round(3.1 + 1.6 * a + r.normal(0, .45)), 3, 5))
        f = np.linspace(-1, 1, nk) + r.uniform(-.22, .22, nk) / (nk - 1) * 2  # -1 lowest, 1 highest; always in this order
        tilt, spread = r.normal(0, .06), r.uniform(.62, .78)
        best = int(r.integers(1, nk - 1)) if nk > 3 else 1  # one of the middle ones is the deepest
        apex = np.array([46.0 * sd, 1601.6, 119.0])  # the outer corner of the eye
        for j in range(nk):
            for part, g in ((0, f[j]), (1, f[j] + .5 * (f[min(j + 1, nk - 1)] - f[j]))):
                if part and (j == nk - 1 or a < .25 or r.random() > .7):
                    continue
                start = q.walk(apex, spread * g + tilt, (r.uniform(6.0, 8.5) if not part else r.uniform(12, 15)) + 1.5 * abs(g))[-1]
                ln = (r.uniform(17, 25) if not part else r.uniform(6, 10)) * (1 - .28 * abs(g))
                p = q.walk(start, spread * g + tilt, ln, bend=np.radians(9 * g + r.normal(0, 2.5)))
                uv, p, _ = q.at(p + np.stack([np.zeros(len(p)), wobble(len(p), r, [(9, .22), (3.5, .06)], .7), np.zeros(len(p))], 1))
                yield sd, uv, p, (1.0 if j == best else r.uniform(.62, .92)) * (1 - .25 * abs(g)) * (.40 if part else 1), part


def head_lines(ch, D, least=0.0):
    """(fine lines, wide folds) for the strengths D. least: thinnest line in mm that the texture can show without breaking up."""
    q = places("head")
    r = ch.rng("wrinkles")
    a = min(ch.aging, 1.0)
    fine, wide = Lines(), Lines()

    def put(L, uv, p, width, depth, rel=1.0, ends=(.25, .25), breaks=0.0):
        n = len(uv)
        k = rel * taper(n, *ends) * np.clip(1 + wobble(n, r, [(26, .16)] if L is wide else [(9, .28), (3, .16)]), .15, 1.6)
        if breaks > 0:
            k *= np.clip(1.15 - breaks * 2.2 * np.maximum(wobble(n, r, [(11, 1.0)]) - .15, 0), 0, 1)
        d = depth * k
        if L is fine:  # skin creases, it does not crack: a line more than half as deep as it is wide looks scratched in with a needle
            d = 620 * width * (1 - np.exp(-d / (620 * width)))
        L.add(uv, width * np.clip(.62 + .5 * k, .4, 1.3), d)

    # forehead: wavy lines that follow the brows
    n = int(r.integers(4, 7))
    levels = np.sort(np.linspace(1633, 1665, n) + r.normal(0, 2.1, n))  # as even as before they were a ruled page
    main = r.uniform(.45, 1.0, n)
    main[int(r.integers(1, max(n - 2, 2)))] = 1.0
    dip, arch = r.uniform(-1.2, 2.6), r.uniform(.6, 2.8)
    for i, y0 in enumerate(levels):
        half = np.interp(y0, [1633, 1650, 1666], [40, 43, 34]) * r.uniform(.72, 1.05)
        off = r.normal(0, 4)
        x = np.arange(-half + off, half + off, .7)
        y = y0 + arch * np.exp(-((np.abs(x) - 24) / 13) ** 2) - dip * np.exp(-(x / 10) ** 2) - 3.2 * (np.abs(x) / 42) ** 3 + wobble(len(x), r, [(17, .9), (6, .24), (2.2, .05)], .7)
        uv, p, _ = q.front(np.stack([x, y], 1))
        put(fine, uv, p, .40 + .30 * a, _sided(p, D["forehead"]) * .36, main[i], (.3, .3), .5 * (1 - .5 * a) + .2)  # a fold with a soft floor, not a scratch
        put(wide, uv, p, 2.1, _sided(p, D["forehead"]) * 1.05, main[i], (.3, .3))
        for _ in range(int(r.integers(1, 3)) if a > .08 else 0):  # short side branches
            c, l = r.uniform(-half * .8, half * .5), r.uniform(9, 20)
            x2 = np.arange(c, c + l, .7)
            y2 = np.interp(x2, x, y) + r.choice([-1, 1]) * np.linspace(.6, r.uniform(1.6, 3.6), len(x2)) + wobble(len(x2), r, [(9, .3)], .7)
            uv, p, _ = q.front(np.stack([x2, y2], 1))
            put(fine, uv, p, .22 + .14 * a, _sided(p, D["forehead"]), .30, (.35, .4), .4)

    # frown lines between the brows
    for sd in (1, -1):
        for j in range(1 if r.random() < .35 else 2):
            x0 = sd * (r.uniform(6.0, 8.5) + 5.2 * j) + r.normal(0, .5)
            top = r.uniform(1625, 1633) - 4 * j
            y = np.arange(1604 + 2 * j + r.normal(0, 1), top, .7)
            t = (y - y[0]) / (y[-1] - y[0])
            x = x0 + sd * r.uniform(.5, 3.2) * t ** 1.4 + wobble(len(y), r, [(9, .45), (3, .15)], .7)
            uv, p, _ = q.front(np.stack([x, y], 1))
            put(fine, uv, p, .30 + .22 * a, _sided(p, D["frown"]) * .34, 1.0 if j == 0 else .5, (.35, .5), .25)
            put(wide, uv, p, 2.0, _sided(p, D["frown"]) * .95, 1.0 if j == 0 else .5, (.35, .5))
    # across the root of the nose, and bunny lines down its sides
    for y0 in (1604.5, 1600.5, 1608):
        x = np.arange(-9, 9.1, .6)
        y = y0 + 1.1 * (np.abs(x) / 9) ** 2 + wobble(len(x), r, [(7, .5), (2.5, .15)])
        uv, p, _ = q.front(np.stack([x, y], 1))
        put(fine, uv, p, .2 + .16 * a, _sided(p, D["nose"]), r.uniform(.4, 1), (.35, .35), .4)
    for sd in (1, -1):
        for j in range(3):
            P0, P1 = np.array([5.0 + 1.4 * j, 1597 - 4.6 * j]), np.array([13.5 + 1.2 * j, 1588 - 6.2 * j])
            c = smooth(np.array([P0, .5 * (P0 + P1) + [.4, 1.3], P1]) * [sd, 1])
            c = c + np.stack([wobble(len(c), r, [(5, .3)]), wobble(len(c), r, [(5, .3)])], 1)
            uv, p, _ = q.front(c)
            put(fine, uv, p, .2 + .12 * a, _sided(p, D["nose"]), r.uniform(.45, 1), (.35, .4))

    for sd, uv, p, rel, part in crows_feet(q, ch.rng("crow's feet"), a):
        d = 780 * (1 - np.exp(-D["crow"][0 if sd > 0 else 1] / 560))  # even a very old face has folds here, no cuts
        put(fine, uv, p, .24 + .14 * a, d * .58, rel, (.30, .75), .15)
        put(wide, uv, p, 1.05 - .3 * part, d * .72, rel, (.35, .75))
    for sd in (1, -1):
        # under the eye: long shallow curves along the lid, and slanting crinkles
        d = D["undereye"][0 if sd > 0 else 1]
        for s0, rel, a0, a1 in ((3.4, .8, -2.75, -.35), (5.6, 1.0, -2.6, -.42), (8.2, .85, -2.45, -.55), (11.5, .65, -2.3, -.8), (15.5, .45, -2.1, -.95)):
            t = np.linspace(a0 + r.normal(0, .12), a1 + r.normal(0, .12), 48)
            s = s0 + r.normal(0, .5) + 1.2 * np.sin(np.linspace(0, np.pi, 48)) + wobble(48, r, [(8, .4), (3, .14)])
            uv, p, _ = q.eye(sd, s, t)
            rel *= r.uniform(.7, 1.1)
            put(fine, uv, p, .17 + .10 * a, d, rel, (.3, .3), .5)
            put(wide, uv, p, .95, d * .5, rel, (.3, .3))  # in a laugh the skin under the eye is pushed into soft folds, not only scratched
        for _ in range(int(10 + 16 * a)):
            t0, s0 = r.uniform(-2.4, -.35), r.uniform(3, 12)
            k = np.linspace(0, 1, 12)
            uv, p, _ = q.eye(sd, s0 + k * r.uniform(2, 5), t0 - .45 * max(t0 + 1.2, 0) + k * r.uniform(.12, .42))  # not into the crow's feet
            put(fine, uv, p, .13 + .05 * a, d, r.uniform(.15, .5), (.4, .4))
        # the upper lid: its crease lies exactly in the sculpted fold, faint lines run beside it on the platform and above
        key, dl = "l" if sd > 0 else "r", D["lid"][0 if sd > 0 else 1]
        fold = fold_of(ch, key)
        uv, p, k = lid_line(key, 9.0)
        f = np.interp(k, np.arange(len(fold)), fold)
        n = len(uv)
        fine.add(uv, (.20 + .16 * a) * np.clip(.6 + .5 * f, .5, 1.2), dl * (1 - .55 * a) * f * np.clip(1 + wobble(n, r, [(7, .16), (2.5, .10)]), .5, 1.4))
        wide.add(uv, .95 * np.ones(n), 1.1 * dl * f)
        for row, rel in ((8.35 + r.normal(0, .12), r.uniform(.15, .5)), (9.75 + r.normal(0, .12), r.uniform(.05, .45))):  # a second, weaker crease on many lids
            uv, p, k = lid_line(key, row, 3, 18)
            f2 = np.interp(k, np.arange(len(fold)), fold) * taper(len(uv), .3, .4)
            fine.add(uv, .16 * np.ones(len(uv)), dl * rel * f2 * np.clip(1 + wobble(len(uv), r, [(6, .3), (2, .15)]), .2, 1.5))
        for row in (4.6, 6.0, 7.2, 10.6, 11.7):
            uv, p, k = lid_line(key, row + r.normal(0, .2), 3 if row < 10 else 7, 18)  # above the fold they end before the nose: there they were worms
            put(fine, uv, p, .15 + .08 * a, d, r.uniform(.2, .55) * (1 if row < 10 else .6), (.35, .35), .5)

    # smile lines, marionette lines, cheek creases
    for sd in (1, -1):
        j = 0 if sd > 0 else 1
        o = r.normal(0, .7, 2)
        # the groove round the nose wing, and the little tuck at the corner of the mouth
        dw, dc = D["wing"][j], D["corner"][j]
        uv, p, _ = q.front(smooth(WING * [sd, 1]))
        n = len(uv)
        t = np.linspace(0, 1, n)
        k = np.interp(t, [0, .18, .45, .85, 1], [0, .35, .85, 1.0, .35])
        fine.add(uv, .24 * np.ones(n), dw * k * np.clip(1 + wobble(n, r, [(6, .15), (2, .08)]), .5, 1.4))
        wide.add(uv, 1.35 * np.ones(n), 2.5 * dw * k)
        uv, p, _ = q.front(smooth((CORNER + [0, r.normal(0, .3)]) * [sd, 1]))
        k = taper(len(uv), .25, .6)
        fine.add(uv, (.20 + .08 * a) * np.ones(len(uv)), dc * k)
        wide.add(uv, 1.2 * np.ones(len(uv)), 2.2 * dc * k)
        c = smooth((SMILE + np.array([[0, 0], [0, 0], [.2 * o[0], 0], [o[0], 0], [o[0], 0], [o[1], 0], [o[1], o[1]]])) * [sd, 1])
        c = c + np.stack([wobble(len(c), r, [(22, .5)]), np.zeros(len(c))], 1)
        uv, p, _ = q.front(c)
        put(wide, uv, p, 1.7, D["smile"][j] * .85, 1.0, (.22, .5))  # a crease: 2.6 mm wide it was a ditch
        c = c + np.stack([wobble(len(c), r, [(9, .25), (4, .12)]), np.zeros(len(c))], 1)
        uv, p, _ = q.front(c)
        put(fine, uv, p, .48 + .30 * a, D["smile"][j] * (.05 + .17 * a), 1.0, (.2, .5), .20)  # wide and shallow: a thin one reads as a scratch
        c = smooth(np.array([[26.8, 1529.5], [29.6, 1523], [31.0 + o[1], 1514], [30.2 + o[1], 1505.5]]) * [sd, 1])
        uv, p, _ = q.front(c + np.stack([wobble(len(c), r, [(7, .4)]), np.zeros(len(c))], 1))
        put(wide, uv, p, 1.7, D["marionette"][j] * .8, 1.0, (.12, .6))
        put(fine, uv, p, .28 + .2 * a, D["marionette"][j] * .28, 1.0, (.1, .55), .3)
        for i in range(3):
            x0 = 38.5 + 5.2 * i + r.normal(0, .8)
            c = smooth(np.array([[x0 - 1.8, 1552 - 1.5 * i], [x0 + .8, 1541], [x0 + .6, 1530], [x0 - 2.6, 1519 + 2 * i]]) * [sd, 1])
            uv, p, _ = q.front(c + np.stack([wobble(len(c), r, [(9, .6), (3, .15)]), np.zeros(len(c))], 1))
            rel = (.9, .7, .5)[i] * r.uniform(.6, 1)
            put(fine, uv, p, .22 + .1 * a, D["cheek"][j] * .55, rel, (.35, .45), .3)
            put(wide, uv, p, 1.9, D["cheek"][j] * .55, rel, (.35, .45))

    # lines around the lips
    d, edge = D["lips"], lipline.edge(ch)
    for up, n, reach in ((True, 17, 7.5), (False, 13, 5.0)):
        for u in np.linspace(-.84, .84, n) + r.normal(0, .042, n):  # not as even as the teeth of a comb
            ln = reach * r.uniform(.35, 1.10) * (1 - .35 * abs(u))
            s = np.arange(.9, -ln, -.5)
            lean = u + np.linspace(0, .10 * u + r.normal(0, .02), len(s))
            uv, p, _ = q.lip(up, lean + wobble(len(s), r, [(5, .008)], .5), s + float(edge(u, up)))
            put(fine, uv, p, .16 + .13 * a, _sided(p, d), r.uniform(.12, 1) ** 1.2, (.15, .5), .3)
    if "red" in D:
        lip_lines(fine, q, ch.rng("lip lines"), D["red"][0], least, edge)
    # chin crease and dimpled chin
    c = smooth(np.array([[-15, 1512.6], [-8, 1515.0], [0, 1515.6], [8, 1515.0], [15, 1512.6]]))
    uv, p, _ = q.front(c + np.stack([np.zeros(len(c)), wobble(len(c), r, [(8, .4), (3, .12)])], 1))
    put(fine, uv, p, .24 + .1 * a, _sided(p, D["chin"]) * .6, 1.0, (.3, .3), .3)
    # rings of the neck
    for i, y0 in enumerate((1474.0, 1460.5, 1450.5)):
        t = np.radians(np.arange(-78, 78, 1.0))
        y = y0 + r.normal(0, 1.2) - 3.0 * np.cos(t) + wobble(len(t), r, [(24, 1.0), (8, .35), (3, .1)], 1.0)
        uv, p, dist = q.at(np.stack([62 * np.sin(t), y, 22 + 62 * np.cos(t)], 1))
        ok = np.abs(p[:, 1] - y) < 5
        rel = (.75, 1.0, .5)[i] * r.uniform(.7, 1.1)
        if ok.sum() > 20:
            uv, p = uv[ok], p[ok]
            put(fine, uv, p, .42 + .32 * a, _sided(p, D["neck"]) * .48, rel, (.35, .35), .55)
            put(wide, uv, p, 1.7 + .8 * a, _sided(p, D["neck"]) * .95, rel, (.35, .35))  # a soft fold more than a line
    return fine, wide


def lip_lines(L, q, r, depth, least=0.0, edge=None):
    """The furrows on the red of the lips: grooves that fan out from the mouth to the border, slanted side branches, and fine
    lines on the cushions between them. No two lips have the same pattern. depth: micrometres of a normal groove; least: thinnest line in mm.
    edge(u, upper): where this person's red begins, see lipline."""
    mm = 25.0  # u runs from -1 to 1 over about twice this length
    narrow = lambda u: 1 - .88 * abs(u) ** 2.2  # the lips get narrower toward the corners

    def line(up, u, s, width, d, ends):
        w = max(width, least)
        if edge is not None:
            e, deep = edge(u, up), 6.8 if up else 7.6
            s = e + s * np.where(s > 0, 1 - e / deep, 1)
        uv, p, dist = q.lip(up, u, s)
        k = taper(len(s), *ends) * np.clip(1 + wobble(len(s), r, [(2.6, .30), (1.0, .12)], .35), .25, 1.7)
        L.add(uv, w * np.clip(.55 + .55 * k, .4, 1.3), d * k * (width / w) ** .8)

    for up, inner in ((True, 6.8), (False, 7.6)):  # millimetres from the border to where the lips touch
        x = -23.5 + r.uniform(0, 1.2)
        while x < 23.5:
            u0 = x / mm
            thin = narrow(u0)
            rel = float(np.exp(.42 * np.clip(r.standard_normal(), -1.7, 1.5)))
            s0, s1 = inner * thin * r.uniform(.72, 1.0), r.choice([r.uniform(-.5, .5), r.uniform(.3, 2.2)], p=[.5, .5]) * thin
            n = max(8, int((s0 - s1) / .35))
            t = np.linspace(0, 1, n)
            s = s0 + (s1 - s0) * t
            u = u0 * (1 + .05 * (t - .4)) + (r.normal(0, .55) * (t - .3) + wobble(n, r, [(4.5, .30), (1.6, .10)], .35)) / mm
            line(up, u, s, r.uniform(.19, .31), depth * rel, (.18, .42))  # deeper than half their width they were ink
            line(up, u, s, r.uniform(.50, .80), depth * rel * .80, (.25, .50))  # its soft shoulders: the lip bulges between the grooves
            for _ in range(int(r.integers(0, 3))):  # branches
                i = int(r.integers(int(n * .15), max(int(n * .75), int(n * .15) + 1)))
                sd, l = r.choice([-1, 1]), r.uniform(1.1, 3.4)
                m = max(6, int(l / .3))
                tt = np.linspace(0, 1, m)
                line(up, u[i] + sd * (l * r.uniform(.30, .75) * tt ** .85 + wobble(m, r, [(1.5, .07)], .3)) / mm, np.maximum(s[i] - l * r.uniform(.6, .95) * tt, -.4), r.uniform(.09, .14), depth * rel * r.uniform(.35, .65), (.02, .6))
            x += r.uniform(.75, 1.95) * (1 - .22 * abs(u0))
        for _ in range(240 if up else 300):  # fine lines
            u0 = r.uniform(-.95, .95)
            top = inner * narrow(u0)
            l = min(r.uniform(1.0, 4.2), top)
            s0 = r.uniform(l * .5, top)
            m = max(6, int(l / .3))
            tt = np.linspace(0, 1, m)
            slant = r.normal(0, .20) if r.random() < .92 else r.choice([-1, 1]) * r.uniform(.8, 1.9)  # a few run across
            line(up, u0 + (slant * l * tt + wobble(m, r, [(2.0, .10)], .3)) / mm, np.maximum(s0 - l * tt / np.hypot(1, slant), -.35), r.uniform(.06, .11), depth * r.uniform(.10, .30), (.3, .4))


def shade(ch, cv, D):
    """Soft colour of the folds of the face, for the control maps: darker and redder in the crease of the lids, round the nose wings, in the corners
    of the mouth and along the roots of the lashes. Also puts the red of the nose where it belongs, on the wings and into the groove beside them."""
    from . import paint

    q, near, far = places("head"), Lines(), Lines()
    for sd, key in ((1, "l"), (-1, "r")):
        j = 0 if sd > 0 else 1
        fold = fold_of(ch, key) * min(D["lid"][j] / 105, 1.2)
        uv, p, k = lid_line(key, 9.0)
        f = np.interp(k, np.arange(len(fold)), fold)
        near.add(uv, .30 * np.ones(len(uv)), .42 * f * (1 - .5 * min(ch.aging, 1)))  # old lids hang over the crease, which is dark by itself: with this much paint an ink line ran over the eye
        far.add(uv, 1.0 * np.ones(len(uv)), .20 * f)
        for part, row, w in ((key, 3.1, .34), ("low_" + key, 3.0, .16)):
            uv, p, k = lid_line(part, row, 1, 20)
            near.add(uv, .30 * np.ones(len(uv)), w * taper(len(uv), .15, .10))
        uv, p, _ = q.front(smooth(WING * [sd, 1]))
        k = np.interp(np.linspace(0, 1, len(uv)), [0, .2, .5, .85, 1], [0, .25, .75, 1.0, .4])
        near.add(uv, .30 * np.ones(len(uv)), .27 * k ** 1.3)
        far.add(uv, .9 * np.ones(len(uv)), .17 * k)
        uv, p, _ = q.front(smooth(CORNER * [sd, 1]))
        far.add(uv, .7 * np.ones(len(uv)), .26 * taper(len(uv), .2, .7))
    for L, soft in ((near, .55), (far, 2.2)):
        C = np.zeros((cv.C, cv.C), np.float32)
        ribbons(C, cv.A["J"], cv.A.mask, *L.arrays(), soft)
        cv.glaze(cv.A.fill(C), FOLD_TINT)
    # the regions of the skin atlas carry the red of the nose a centimetre into the cheek, where it reads as a dirty blotch
    P = cv.A["P"] * 1000
    x, y = np.abs(P[..., 0]) - 13.8, P[..., 1] - 1564.5
    a, r = np.degrees(np.arctan2(y, x)), np.hypot(x, y)
    g = WING - [13.8, 1564.5]
    ga, gr = np.degrees(np.arctan2(g[:, 1], g[:, 0])), np.hypot(g[:, 0], g[:, 1])
    o = np.argsort(ga)
    edge = np.interp(a, ga[o], gr[o])
    s = lambda lo, hi, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - lo) / (hi - lo), 0, 1))
    face = s(95, 110, P[..., 2])
    beside = s(.2, 2.6, r - edge) * s(-88, -66, a) * (1 - s(88, 112, a)) * face
    (m1, b1), (m2, b2) = paint.HEAD["nose_side"], paint.HEAD["alar_crease"]
    n1, n2 = cv.r("nose_side"), cv.r("alar_crease")
    cv.lb -= (beside * (n1 * np.log(b1) + n2 * np.log(b2))).astype(np.float32)
    cv.lm -= (beside * (n1 * np.log(m1) + n2 * np.log(m2)) * (1 - .8 * cv.dark)).astype(np.float32)
    cv.lb += (.20 * (1 - s(-2.2, .4, r - edge)) * s(7, 10, np.abs(P[..., 0])) * face).astype(np.float32)


def body_lines(ch, D):
    """Creases of the fingers and palms."""
    from .. import model

    b, q = model.base(), places("body")
    r = ch.rng("hand lines")
    fine = Lines()
    J = {n: b.joints[i].astype(float) * 1000 for i, n in enumerate(b.joint_names)}
    palm_px = q.field("r_palm") > .6
    for sn, sd in (("left", 1), ("right", -1)):
        g = lambda f, i: J[f"{sn}_hand_{f}_{i}"]
        wrist = J[f"{sn}_hand"]
        near = np.linalg.norm(q.P - g("middle", 1), axis=1) < 60
        pal = near & palm_px
        front = q.N[pal].mean(0)
        front /= np.linalg.norm(front)  # out of the palm
        d = D["hands"][0 if sd > 0 else 1]
        tree_p = np.nonzero(pal | (palm_px & (np.linalg.norm(q.P - wrist, axis=1) < 90)))[0]
        for f in ("index", "middle", "ring", "pinky", "thumb"):
            for i in (1, 2, 3):
                p0, p1 = g(f, i), g(f, i + 1)
                prev = g(f, i - 1) if i > 1 else wrist
                ax = p1 - prev
                ax /= np.linalg.norm(ax)
                fr = front if f != "thumb" else np.cross(ax, np.cross(front + 2.5 * (g("pinky", 1) - g("index", 1)) / 60, ax))
                fr = fr - ax * (fr @ ax)
                fr /= np.linalg.norm(fr) + 1e-9
                side = np.cross(ax, fr)
                rad = (11.5, 8.5, 7.5)[i - 1]
                back = {1: (-4.2, -1.6, 1.4, 4.0), 2: (-4.4, -2.7, -1.2, .3, 1.8, 3.4), 3: (-2.4, -.9, .7, 2.2)}[i]
                for t0 in back:
                    phi = np.radians(np.linspace(-62, 62, 30) * r.uniform(.75, 1.05)) + r.normal(0, .06)
                    along = t0 * (1.12 - .45 * (np.abs(phi) / 1.1) ** 2) + wobble(30, r, [(5, .35), (2, .12)])
                    P = p0 - np.outer(np.cos(phi), fr) * rad + np.outer(np.sin(phi), side) * rad + np.outer(along, ax)
                    uv, p, dist = q.at(P)
                    fine.add(uv, (.34 if i > 1 else .42) * np.ones(30), d * (1.0 if i == 2 else .75 if i == 3 else .15) * r.uniform(.6, 1.1) * taper(30, .35, .35) * np.clip(1 + wobble(30, r, [(3, .25)]), .3, 1.5))
                if i > 1 or f == "thumb":
                    for t0, k in ((-.8, 1.0), (1.1, .75)) if i == 2 else ((0, .9),):
                        phi = np.radians(np.linspace(-72, 72, 30)) * (.6 if f == "thumb" else 1)
                        P = p0 + np.outer(np.cos(phi), fr) * rad + np.outer(np.sin(phi), side) * rad + np.outer(t0 + wobble(30, r, [(6, .3), (2, .1)]), ax)
                        uv, _, dist = q.at(P)
                        fine.add(uv, .30 * np.ones(30), d * 1.8 * k * taper(30, .2, .2) * np.clip((3.0 - dist) / 1.5, 0, 1))
            if f != "thumb":  # crease at the root of the finger
                p0, p1 = g(f, 1), g(f, 2)
                ax = (p1 - p0) / np.linalg.norm(p1 - p0)
                side = np.cross(ax, front)
                phi = np.radians(np.linspace(-50, 50, 30))
                P = p0 + ax * np.linalg.norm(p1 - p0) * .55 + np.outer(np.cos(phi), front) * 10 + np.outer(np.sin(phi), side) * 10 + np.outer(wobble(30, r, [(6, .4)]), ax)
                uv, _, dist = q.at(P)
                fine.add(uv, .32 * np.ones(30), d * 1.7 * taper(30, .15, .15) * np.clip((3.0 - dist) / 1.5, 0, 1))
        # the three big lines of the palm in palm coordinates: along 0 wrist .. 1 knuckles, across 0 little finger .. 1 index finger
        kn = .5 * (g("index", 1) + g("pinky", 1))
        al, ac = kn - wrist, g("index", 1) - g("pinky", 1)
        from scipy.spatial import cKDTree

        T = cKDTree(q.P[tree_p])
        for c, w, k in (([(-.28, .80), (.15, .76), (.55, .84), (.92, 1.02)], .42, 3.0), ([(1.18, .74), (1.0, .72), (.55, .60), (.12, .44)], .40, 2.8), ([(1.18, .74), (1.08, .66), (.80, .46), (.68, .24), (.72, .06)], .46, 3.2), ([(.42, .22), (.40, .48), (.45, .80)], .30, 1.3)):
            s = smooth(np.array(c) * [55, 85], 1.0) / [55, 85]
            P = wrist + np.outer(s[:, 1], al) + np.outer(s[:, 0] - .5, ac) + front * 14
            _, i = T.query(P)
            fine.add(q.uv[tree_p[i]] + 0, w * np.ones(len(s)), d * k * taper(len(s), .12, .25) * np.clip(1 + wobble(len(s), r, [(9, .25)], 1.0), .4, 1.5))
        for _ in range(26):  # small random creases
            c, l, an = np.array([r.uniform(-.1, 1.2), r.uniform(.15, .95)]), r.uniform(.12, .35), r.uniform(-1.2, 1.2)
            s = c + np.outer(np.linspace(-.5, .5, 14), [np.cos(an) * l * 1.4, np.sin(an) * l])
            _, i = T.query(wrist + np.outer(s[:, 1], al) + np.outer(s[:, 0] - .5, ac) + front * 14)
            fine.add(q.uv[tree_p[i]] + 0, .24 * np.ones(14), d * r.uniform(.4, 1.1) * taper(14, .35, .35))
        for y in (0, 3.2):  # wrist
            t = np.linspace(-.72, .72, 26)
            P = wrist - al * .04 - al / np.linalg.norm(al) * y + np.outer(t, ac) * .8 + front * 16
            fine.add(q.at(P)[0], .38 * np.ones(26), d * 1.6 * taper(26, .2, .2))
    return fine


def crepe(ch, cv):
    """Where old skin crinkles like thin paper: strength of the extra net of fine wrinkles in micrometre units of its recipe."""
    v = ch.values
    a = max(ch.aging, 0) * (v["face.age_effect"] if cv.part == "head" else v["body.age_effect"])
    g = v["wrinkles.amount"]
    a = a * (1 + g if g < 0 else 1 + .45 * g) + .22 * max(g, 0)
    c = v["wrinkles.crepe"]
    a = a * (1 + c if c < 0 else 1 + 1.5 * c) + .5 * max(c, 0)
    if a < .05:
        return None
    if cv.part == "head":
        w = np.maximum.reduce([.95 * cv.r("undereye"), .8 * cv.r("upperlid"), 1.0 * cv.r("cheek"), 1.0 * cv.r("neck"), .90 * cv.r("jaw"), .85 * cv.r("temple"), .50 * cv.r("forehead"), .7 * cv.r("chin"), .9 * cv.r("upperlip")])
    else:
        w = np.maximum.reduce([.9 * cv.r("hand") * (1 - cv.r("palm")), .9 * cv.r("elbow"), .7 * cv.r("knee"), .7 * cv.r("neck"), .45 * cv.r("chest"), .32 * np.ones((cv.C, cv.C), np.float32)])
    return (a ** 1.6 * 1.5 * w).astype(np.float32)


def draw(ch, cv, expression=None):
    """Adds all lines to a Canvas: `cv.lines_g`, `cv.lines_b` at full size and the coarse layer `cv.fold` (control size), all in micrometres."""
    D = strengths(ch, expression)
    J = cv.A["J"]
    if cv.part == "head":
        if expression is None:  # part of the skin's own colour, not of the wrinkle maps for engines
            shade(ch, cv, D)
        fine, wide = head_lines(ch, D, 1.05 * float(np.sqrt(np.median(np.abs(J[..., 0] * J[..., 3] - J[..., 1] * J[..., 2])[cv.A.mask]))) / cv.size)
    else:
        fine, wide = body_lines(ch, D), Lines()
    S = cv.size
    G, B = np.zeros((S, S), np.float32), np.zeros((S, S), np.float32)
    grooves(G, B, J, cv.mask, *fine.arrays(), 1.2)
    F = np.zeros((cv.C, cv.C), np.float32)
    if len(wide):
        g, b = np.zeros_like(F), np.zeros_like(F)
        grooves(g, b, J, cv.A.mask, *wide.arrays(), 1.9)
        F = -g + .45 * b * (1 - g / (g + b + 1))
    return G, B, cv.A.fill(F)
