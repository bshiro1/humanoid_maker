"""Lines tailors use again and again, in template coordinates (metres on the base model: crotch .775, hip bone .95, waist 1.10, under the bust 1.19, armpit 1.30, shoulder 1.43)."""
from __future__ import annotations

import numpy as np


def body_(ref):
    from .surface import body

    return body(ref)


def ring(bd, *pts):
    """Closed line around the trunk through (height, degrees) with 0 = front, 90 = side, 180 = back; the right side is mirrored."""
    return [bd.path("torso", pts, sym=True)]


def level(bd, front, side=None, back=None):
    side = front if side is None else side
    back = side if back is None else back
    return ring(bd, (front, 0), (front * .55 + side * .45, 45), (side, 90), (back * .55 + side * .45, 135), (back, 180))


def leg(bd, front, out=None, back=None, inside=None):
    """Closed line around the left leg."""
    out = front if out is None else out
    back = out if back is None else back
    inside = (front + back) / 2 if inside is None else inside
    return [bd.path("leg", [(front, 0), (out, 90), (back, 180), (inside, 270)], closed=True)]


def brief(bd, side=.935, front=(.075, .838), mid=(.115, .888), back=(.150, .880), seat=(.112, .818), low=(.068, .786), gusset=.034):
    """Leg opening of briefs: from the gusset up the groin to `side` and back over the seat. Left leg, closed."""
    return [bd.through([("p", gusset, .779, .040), ("f", *front), ("f", *mid), ("torso", side, 90), ("b", *back), ("b", *seat), ("b", *low), ("p", gusset, .776, -.030)], closed=True)]


SIDE_Z = ([.05, .10, .25, .47, .70, .80, .90, 1.0, 1.10, 1.20, 1.30], [-.045, -.045, -.030, -.012, -.002, .000, .006, .022, .036, .030, .012])  # depth of the side seam by height


def side_seam(bd, top, bottom, shift=0.0):
    """Straight down the side of trunk and leg."""
    y = np.linspace(top, bottom, max(4, int(abs(top - bottom) / .035)))
    return bd.through([("s", v, float(np.interp(v, *SIDE_Z)) + shift) for v in y])


def inseam(bd, bottom, deg=268):
    """From the inside of the right leg over the crotch down the inside of the left leg: one line, do not mirror it."""
    y = list(np.arange(.72, bottom - .001, -.09))
    if y[-1] > bottom + 1e-3:
        y.append(bottom)
    left = np.array([bd.spot("leg", v, deg) for v in y])
    p = np.concatenate([(left * [-1, 1, 1])[::-1], [[-.016, .768, -.005], [0, .771, -.005], [.016, .768, -.005]], left])
    return bd.through([("p", *q) for q in p])


MIDDLE = dict(g=lambda Q: Q[:, 0])  # the middle of the body is a line of the base model itself


def seat(bd, top):
    """Middle of the back from `top` down to the crotch, a little past the start of the inseams."""
    n = max(4, int((top - .80) / .05))
    return bd.through([("b", 0.0, y) for y in np.linspace(top, .80, n)] + [("p", 0, .7765, -.035), ("p", 0, .771, -.004), ("p", 0, .7725, .012)])


def front(bd, top):
    """Middle of the front from `top` down to the crotch, a little past the start of the inseams."""
    n = max(4, int((top - .83) / .05))
    return bd.through([("f", 0.0, y) for y in np.linspace(top, .83, n)] + [("p", 0, .785, .055), ("p", 0, .772, .012), ("p", 0, .771, -.012)])


def middle(bd, side, top, bottom):
    """Straight up and down the middle of the front or the back."""
    return bd.through([(side, 0.0, y) for y in np.linspace(top, bottom, max(4, int((top - bottom) / .05)))])


def lower(lo, hi, arm=.45):
    """Skin faces of trunk and legs between two heights."""
    return lambda c, w: (c[:, 1] > lo) & (c[:, 1] < hi) & (w["arm"] < arm)


# ---------------------------------------------------------------- tops
def arm_u(bd, Q):
    """Place along the arm for template points of either side: 0 shoulder joint, 1 elbow, 2 wrist, 3 about the knuckles."""
    P = np.asarray(Q, float) * [1, 1, 1]
    P = np.where(P[:, :1] < 0, P * [-1, 1, 1], P)
    a, e, h, k = bd.J["left_arm"], bd.J["left_elbow"], bd.J["left_hand"], bd.J["left_hand_middle_2"]
    best, out = np.full(len(P), np.inf), np.zeros(len(P))
    for i, (p, q) in enumerate(((a, e), (e, h), (h, k))):
        d = q - p
        t = (P - p) @ d / (d @ d)
        c = np.clip(t, 0 if i else -9, 1 if i < 2 else 9)
        r = np.linalg.norm(P - p - c[:, None] * d, axis=1)
        m = r < best
        best[m], out[m] = r[m], i + c[m]
    return out


def sym(bd, spots, step=.0025):
    """Closed line from notes for the left half only, from the middle of the front to the middle of the back."""
    p = np.array([bd.spot(*s) for s in spots])
    q = [x for x in p[::-1] if abs(x[0]) > 1e-4]
    return [bd.through([("p", *x) for x in p] + [("p", -x[0], x[1], x[2]) for x in q], closed=True, step=step)]


def loop(bd, spots):
    """Closed line around something on the left side."""
    p = np.array([bd.spot(*s) for s in spots])
    return [bd.through([("p", *x) for x in p], closed=True)]


NECK = {  # from the middle of the front over the shoulder to the middle of the back
    "crew": [("f", 0, 1.404), ("f", .034, 1.414), ("f", .056, 1.440), ("t", .066, -.012), ("b", .050, 1.450), ("b", 0, 1.440)],
    "low_crew": [("f", 0, 1.392), ("f", .038, 1.404), ("f", .062, 1.436), ("t", .073, -.012), ("b", .056, 1.440), ("b", 0, 1.428)],
    "scoop": [("f", 0, 1.338), ("f", .044, 1.352), ("f", .070, 1.400), ("t", .082, -.010), ("b", .070, 1.420), ("b", .038, 1.392), ("b", 0, 1.384)],
    "deep_scoop": [("f", 0, 1.315), ("f", .045, 1.330), ("f", .080, 1.390), ("t", .092, -.010), ("b", .080, 1.410), ("b", .045, 1.350), ("b", 0, 1.335)],
    "wide": [("f", 0, 1.385), ("f", .050, 1.396), ("f", .085, 1.425), ("t", .100, -.010), ("b", .075, 1.432), ("b", 0, 1.420)],
    "square": [("f", 0, 1.335), ("f", .055, 1.337), ("f", .073, 1.345), ("f", .080, 1.395), ("t", .086, -.010), ("b", .080, 1.410), ("b", .070, 1.365), ("b", .04, 1.355), ("b", 0, 1.355)],
    "vee": [("f", 0, 1.335), ("f", .012, 1.350), ("f", .055, 1.418), ("t", .072, -.012), ("b", .052, 1.444), ("b", 0, 1.434)],
}
HOLE = {  # armholes, once around the left arm
    "sleeve": [("t", .165, -.014), ("f", .160, 1.400), ("f", .150, 1.350), ("f", .160, 1.305), ("p", .180, 1.272, -.002), ("b", .168, 1.300), ("b", .155, 1.350), ("b", .160, 1.400)],
    "vest": [("t", .150, -.014), ("f", .145, 1.405), ("f", .136, 1.352), ("f", .148, 1.300), ("p", .170, 1.262, -.002), ("b", .155, 1.298), ("b", .140, 1.350), ("b", .146, 1.405)],
    "tank": [("t", .118, -.012), ("f", .116, 1.400), ("f", .121, 1.345), ("f", .143, 1.290), ("p", .166, 1.250, .000), ("b", .150, 1.290), ("b", .126, 1.340), ("b", .116, 1.400)],
    "strap": [("t", .106, -.012), ("f", .104, 1.400), ("f", .112, 1.342), ("f", .143, 1.288), ("p", .166, 1.255, .000), ("b", .148, 1.275), ("b", .112, 1.320), ("b", .100, 1.395)],
    "racer": [("t", .104, -.012), ("f", .106, 1.395), ("f", .118, 1.340), ("f", .145, 1.288), ("p", .166, 1.250, .000), ("b", .140, 1.268), ("b", .072, 1.315), ("b", .060, 1.370), ("b", .085, 1.425)],
}


def neckline(bd, kind, lower=0.0):
    pts = NECK[kind] if isinstance(kind, str) else kind
    if lower:
        pts = [(p[0], p[1], p[2] - lower * (1 - min(abs(p[1]) / .08, 1))) if p[0] == "f" else p for p in pts]
    return sym(bd, pts)


def armhole(bd, kind="sleeve"):
    return loop(bd, HOLE[kind] if isinstance(kind, str) else kind)


def cuff(bd, u, tilt=0.0):
    """Line around the left arm at a place along it."""
    return [bd.path("arm", [(u + tilt, 0), (u, 90), (u - tilt, 180), (u, 270)], closed=True)]


def shoulder(bd, inner=.03, outer=.19):
    """Seam along the top of the shoulder."""
    x = np.linspace(inner, outer, 6)
    return bd.through([("t", v, float(np.interp(v, [.05, .19], [-.018, -.016]))) for v in x])


def side_and_arm(bd, bottom, u=None, top=1.235):
    """From the hem up the side to the armpit and, if u is given, along the underside of the sleeve."""
    y = np.linspace(bottom, top, max(4, int((top - bottom) / .035)))
    p = [("s", v, float(np.interp(v, *SIDE_Z))) for v in y]
    if u is None:
        return bd.through(p + [("p", .172, 1.262, .0), ("p", .186, 1.288, -.002)])
    p += [("p", .174, 1.264, -.002)] + [("arm", v, 184) for v in np.arange(.14, u + .06, .16)] + [("arm", u + .08, 184)]
    return bd.through(p)


def wide(lo, hi, u=0.0, head=False):
    """Skin faces of the trunk between two heights and of the arms down to u."""
    from .surface import body

    bd = body("template")

    def f(c, w):
        a = arm_u(bd, c)
        arm = w["arm"] > .45
        side = np.abs(c[:, 0]) > .12
        return np.where(arm & side, a < u, (c[:, 1] > lo) & (c[:, 1] < hi))

    return f


def neck_ring(bd, front, side, back):
    """Closed line around the neck at a height."""
    return [bd.path("head", [(front, 0), (side, 90), (back, 180)], sym=True)]
