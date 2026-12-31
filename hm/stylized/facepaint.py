"""Everything that is painted: the skin of the face (blush, lips, lids, freckles, stubble, lines, scars, face paint) and the eyes.

Places are metres on the simplified face, so a painter works with the same points as the mesh."""
from __future__ import annotations

import cv2
import numpy as np

from .. import geom
from ..registry import linear
from . import palette as PL

HALF, LOW, TALL = .098, -.128, .2613  # the face area: x -98..98 mm, y from 128 mm below the eyes, 261 mm high


def skin_rgb(ch):
    from ..skin import paint, pigment

    m, b, k = paint.tone(ch)
    return np.asarray(pigment.rgb(m, b) * np.asarray(k, float), float).reshape(3)


def place(P, E):
    """Head points -> 0..1 coordinates in the face area."""
    return np.clip((P[..., 0] + HALF) / (2 * HALF), .004, .996), np.clip((P[..., 1] - E[1] - LOW) / TALL, .004, .996)  # a long chin must not reach into the pictures beside the face


class Canvas:
    def __init__(self, pic, E):
        _, _, w, h = pic.box(PL.FACE)
        self.ss = max(1, int(np.ceil(384 / w)))  # drawn larger, then reduced: smooth edges
        self.w, self.h, self.E = w * self.ss, h * self.ss, E
        y, x = np.mgrid[0:self.h, 0:self.w]
        self.x = ((x + .5) / self.w * 2 - 1) * HALF
        self.y = E[1] + LOW + (1 - (y + .5) / self.h) * TALL
        self.im = None

    def px(self, P):
        P = np.atleast_2d(P)
        return np.stack([(P[:, 0] + HALF) / (2 * HALF) * self.w, (1 - (P[:, 1] - self.E[1] - LOW) / TALL) * self.h], 1)

    def field(self, uv, faces, values):
        """Interpolated value per pixel from values at the corners of faces."""
        R = geom.UVRaster(uv, faces, self.w, self.h)
        out = R.interpolate(np.asarray(values, np.float32).reshape(-1, 1), faces)
        return out[..., 0] if out.ndim == 3 else out, R

    def _window(self, x0, x1, y0, y1):
        """Slices of the picture around a box in metres."""
        a, b = self.px(np.array([[x0, y1], [x1, y0]]))
        i0, i1 = (int(np.clip(np.floor(v), 0, self.w)) for v in (a[0] - 1, b[0] + 2))
        j0, j1 = (int(np.clip(np.floor(v), 0, self.h)) for v in (a[1] - 1, b[1] + 2))
        return slice(j0, max(j1, j0)), slice(i0, max(i1, i0))

    def blob(self, x, y, rx, ry, power=2.0, turn=0.0, whole=False):
        r = 5.5 ** (1 / power)
        gx, gy = (rx * r, ry * r) if not turn else (max(rx, ry) * r,) * 2
        win = (slice(None), slice(None)) if whole else self._window(x - gx, x + gx, y - gy, y + gy)
        dx, dy = self.x[win] - x, self.y[win] - y
        if turn:
            c, s = np.cos(turn), np.sin(turn)
            dx, dy = c * dx + s * dy, -s * dx + c * dy
        m = np.exp(-((np.abs(dx) / rx) ** power + (np.abs(dy) / ry) ** power))
        return m if whole else Spot(m, win)

    def line(self, pts, width, taper=True, n=24):
        """Smooth stroke through points (metres), as a 0..1 mask."""
        p = np.asarray(pts, float)
        t = np.linspace(0, len(p) - 1, n)
        q = np.stack([np.interp(t, np.arange(len(p)), p[:, k]) for k in (0, 1)], 1)
        for _ in range(3):
            q[1:-1] = .5 * q[1:-1] + .25 * (q[2:] + q[:-2])
        e = width + .003
        win = self._window(q[:, 0].min() - e, q[:, 0].max() + e, q[:, 1].min() - e, q[:, 1].max() + e)
        s = self.px(q) - [win[1].start, win[0].start]
        w = width / (2 * HALF) * self.w
        m = np.zeros((win[0].stop - win[0].start, win[1].stop - win[1].start), np.float32)
        if not m.size:
            return Spot(m, win)
        for a in range(n - 1):
            k = np.sin(np.pi * (a + .8) / (n + .6)) ** .6 if taper else 1.0
            cv2.line(m, tuple(int(v) for v in np.round(s[a] * 8)), tuple(int(v) for v in np.round(s[a + 1] * 8)), 1.0, max(1, int(round(w * k))), cv2.LINE_AA, 3)
        return Spot(np.clip(cv2.GaussianBlur(m, (0, 0), max(.5, self.ss * .45)), 0, 1), win)

    def mix(self, colour, mask):
        win, m = (mask.win, mask.m) if isinstance(mask, Spot) else ((slice(None), slice(None)), mask)
        a = np.clip(m, 0, 1)[..., None]
        self.im[win] = self.im[win] * (1 - a) + np.asarray(colour, np.float32) * a

    def tint(self, colour, mask):
        """Glaze: multiplies with a colour that keeps white as it is."""
        win, m = (mask.win, mask.m) if isinstance(mask, Spot) else ((slice(None), slice(None)), mask)
        a = np.clip(m, 0, 1)[..., None]
        self.im[win] = self.im[win] * (1 - a + a * np.asarray(colour, np.float32))


class Spot:
    """A mask and the window of the picture it belongs to."""

    __array_ufunc__ = None  # numbers of numpy ask us how to multiply

    def __init__(self, m, win):
        self.m, self.win = m, win

    def __mul__(self, k):
        return Spot(self.m * k, self.win)

    __rmul__ = __mul__


def face(pic, fig, uv, faces, shade, regions):
    """Paints the face area. uv: 0..1 inside the area per point, faces: quads over them, shade: light per point, regions: name -> 0..1 per point."""
    from . import beings

    ch, F = fig.ch, fig.face
    v = ch.values
    cv = Canvas(pic, F.E)
    s, R = cv.field(uv, faces, shade)
    hit = R.mask
    s = np.where(hit, s, 0).astype(np.float32)
    s = geom.dilate(s[..., None], hit, 24)[..., 0] if (~hit).any() else s
    s = cv2.GaussianBlur(s, (0, 0), cv.ss * 2.2) if not pic.tones else s
    skin = pic.color(fig.skin)
    dark = PL.lch(skin)[0]
    cv.im = PL.ramp(skin, PL.steps(np.clip(s, 0, 1), pic.tones), "skin").astype(np.float32)
    beings.face(cv, fig, P=lambda n: F.P[F.row[n]], shade=s)
    area = lambda name: np.clip(cv.field(uv, faces, regions[name])[0], 0, 1) * hit
    from ..skin import makeup

    m = makeup.chosen(ch)
    P = lambda n: F.P[F.row[n]]
    detail = float(v["low_poly.face_detail"])
    warm = np.array([.93, .36, .30]) if dark > .55 else np.array([.80, .42, .34])
    # life: cheeks, nose, ears
    rosy = (.34 + .30 * v["skin.blush"] + .20 * v["skin.redness"]) * detail
    for q in ("", "R."):
        k = P(q + "k2")
        cv.tint(np.array([1.0, .62, .58]) if dark > .5 else np.array([1.0, .72, .66]), rosy * cv.blob(k[0] * 1.02, k[1] + .006, .017, .013))
    cv.tint([1.0, .70, .64], .55 * rosy * cv.blob(0, P("c_tip")[1], .013, .010))
    # beard shadow
    b = fig.beard
    if b is not None and b["stubble"] > 0:
        c = PL.ramp(pic.color(fig.beard_key), np.array(.55), "hair")
        n = _noise(cv, 3, .0011)
        cv.mix(c * .75 + skin * .25, b["stubble"] * area("beard") ** 1.2 * (.86 + .28 * n))
    # freckles and moles
    if v["freckles.amount"] > 0:
        r = ch.rng("low poly", "freckles")
        for _ in range(int(16 + 46 * v["freckles.amount"])):
            x, y = r.normal(0, .026), F.E[1] - .022 - .008 * r.random() + r.normal(0, .007)
            cv.tint([.62, .42, .30], (.5 + .4 * r.random()) * min(1, .5 + v["freckles.amount"]) * cv.blob(x, y, .0014 + .0008 * r.random(), .0013, 4))
    spot = v["marks.beauty"]
    if spot not in (None, "", "none"):
        side = "" if str(spot).endswith("_left") or str(spot).startswith("left") else "R."
        k = 1 if side == "" else -1
        a, d = {"cheek": ("k2", (0, -.012)), "lip": ("l0", (.010, .005)), "chin": ("l3", (.006, -.014)), "jaw": ("k4", (0, 0)), "eye": ("o6", (.004, -.006))}[next((x for x in ("cheek", "lip", "chin", "jaw", "eye") if x in str(spot)), "cheek")]
        p = P(side + a)
        cv.mix(skin * .16, cv.blob(p[0] + k * d[0], p[1] + d[1], .0014, .0014, 4))
    # make-up: eyelids, cheeks, lips
    if m["eyeshadow"] != "none" and m["shadow"] > 0:
        lid = area("lid")
        a = np.clip(m["shadow"] * 1.15, 0, 1)
        cv.mix(PL.mood(np.array(linear(m["crease"])), pic.mood, "lip"), a * .75 * PL_step(.05, .5, lid))
        cv.mix(PL.mood(np.array(linear(m["lid"])), pic.mood, "lip"), a * PL_step(.35, .85, lid))
    else:
        cv.tint([.93, .76, .70], .55 * detail * PL_step(.2, 1.0, area("lid")))
    if m["blush"] > 0:
        for q, k in (("", 1), ("R.", -1)):
            p = P(q + "k2")
            cv.mix(PL.mood(np.array(linear(m["blush_color"])), pic.mood, "lip"), .62 * m["blush"] * cv.blob(p[0] + k * .008, p[1] + .010, .020, .011, 2, k * .45))
    lips = area("lips")
    natural = skin * np.array([.92, .56, .54]) if dark > .5 else skin * np.array([.86, .62, .64])
    natural = natural * (1 - .35 * v["lips.dark"])
    if v.get("fantasy.skin", "none") != "none":  # no blood in linen, stone or bark
        natural = natural + (skin * .84 - natural) * max(0.0, -float(v["lips.redness"]))
    show = (.55 + .35 * (1 - ch.sex)) * detail
    cv.mix(PL.ramp(natural, np.clip(s, 0, 1), "lip"), show * PL_step(.35, .65, lips))
    if m["lipstick"] > 0:
        cv.mix(PL.ramp(PL.mood(np.array(linear(m["lip_color"])), pic.mood, "lip"), np.clip(s + .03, 0, 1), "lip"), np.clip(m["lipstick"] * 1.2, 0, 1) * PL_step(.35, .65, lips))
    # the line between the lips
    a, b, c_ = P("mc"), .5 * (P("l1") + P("l2")), .5 * (P("c_ul1") + P("c_ll0"))
    a2, b2 = P("R.mc"), .5 * (P("R.l1") + P("R.l2"))
    line = PL.ramp(natural if m["lipstick"] <= .1 else PL.mood(np.array(linear(m["lip_color"])), pic.mood, "lip"), np.array(.02), "lip") * .62
    cv.mix(line, .92 * cv.line([a[:2] + [.0012, .0004], a[:2], b[:2], c_[:2], b2[:2], a2[:2], a2[:2] + [-.0012, .0004]], .0019 * max(1.0, 1.25 - .25 * detail), taper=False, n=30))
    # lines of age
    old = float(np.clip((ch.age - 42) / 34, 0, 1)) * (.45 + .55 * np.clip(v["wrinkles.amount"] + .5, 0, 1.6)) * detail
    if old > .03:
        deep = PL.ramp(skin, np.array(.18), "skin")
        w = .0017
        for q, k in (("", 1), ("R.", -1)):
            a, c = P(q + "n_ala"), P(q + "mc")
            cv.mix(deep, .80 * old * cv.line([a[:2] + [k * .004, .000], .5 * (a[:2] + c[:2]) + [k * .0095, .002], c[:2] + [k * .0075, -.004]], w * 1.2))
            e = F.eye[q[:1] or "L"]
            low = e["c"][:2] + [k * .002, -e["h"] * .86 - .0065]
            cv.mix(deep, .55 * old * cv.line([low + [-k * e["w"] * .7, .0015], low + [0, -.0028], low + [k * e["w"] * .75, .0010]], w))
            out = e["c"][:2] + [k * (e["w"] + .0045), .001]
            for dy in (.004, -.004):
                cv.mix(deep, .60 * max(old - .2, 0) * cv.line([out, out + [k * .008, dy]], w * .8))
        top = P("c_fh1")[1]
        for i in range(2 if old < .6 else 3):
            y = top - .008 + i * .0085
            cv.mix(deep, .55 * max(old - .1, 0) * cv.line([[-.028, y + .002], [-.012, y - .0008], [.012, y - .0008], [.028, y + .002]], w))
    if v["marks.dark_circles"] > 0:
        for q, k in (("L", 1), ("R", -1)):
            e = F.eye[q]
            cv.tint([.66, .58, .72], .7 * v["marks.dark_circles"] * cv.blob(e["c"][0], e["c"][1] - e["h"] - .005, e["w"], .006))
    _marks(cv, fig, skin, P)
    _paint(cv, fig, m, pic, uv, faces, hit)
    img = cv.im
    if cv.ss > 1:
        img = cv2.resize(img, (cv.w // cv.ss, cv.h // cv.ss), interpolation=cv2.INTER_AREA)
    pic.put(PL.FACE, np.clip(img, 0, 1))


def PL_step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _noise(cv, seed, size):
    r = np.random.default_rng(seed)
    n = max(2, int(2 * HALF / size))
    return cv2.resize(r.random((int(n * TALL / (2 * HALF)), n)).astype(np.float32), (cv.w, cv.h), interpolation=cv2.INTER_LINEAR) * 2 - 1


def _marks(cv, fig, skin, P):
    """Scars, bruises and birthmarks: one simple, readable mark each."""
    v, F = fig.ch.values, fig.face
    k = {"left": 1, "right": -1}.get(v["scars.side"], 1)
    q = "" if k > 0 else "R."
    light = PL.rgb(PL.lch(skin) * [1, .75, 1] + [.09 if PL.lch(skin)[0] < .75 else .05, 0, 0])
    fresh = skin * np.array([.85, .40, .36])
    c = light * (1 - v["scars.freshness"]) + fresh * v["scars.freshness"]
    edge = PL.ramp(skin, np.array(.30), "skin")

    def scar(pts, w=.0030, amount=1.0):
        if amount > .02:
            a = min(1.0, .55 + amount * .6)
            cv.mix(edge, a * .75 * cv.line(pts, w * 1.9))
            cv.mix(c, a * cv.line(pts, w))

    e = F.eye["L" if k > 0 else "R"]
    x, y = e["c"][0], e["c"][1]
    scar([[x - k * .003, y + e["h"] + .021], [x + k * .001, y + e["h"] + .004], [x + k * .002, y - e["h"] - .003], [x + k * .005, y - e["h"] - .017]], .0032, v["scar.eye"])
    if v["scar.eye"] <= .02:
        scar([[x + k * .004, y + e["h"] + .022], [x + k * .008, y + e["h"] + .006]], .0034, v["scar.brow"])
    p = P(q + "k2")
    scar([[p[0] + k * .014, p[1] + .012], [p[0], p[1] + .001], [p[0] - k * .010, p[1] - .013]], .0034, v["scar.cheek"])
    p = P(q + "l0")
    scar([[p[0] + k * .003, p[1] + .010], [p[0] + k * .001, p[1] - .012]], .0026, v["scar.lip"])
    p = P("c_bri")
    scar([[-.015, p[1] - .002], [.015, p[1] + .003]], .0028, v["scar.nose"])
    p = P("c_fh1")
    scar([[k * .008, p[1] + .010], [k * .024, p[1] - .012]], .0032, v["scar.forehead"])
    p = P("c_men")
    scar([[k * .002, p[1] - .002], [k * .012, p[1] - .013]], .0028, v["scar.chin"])
    p = P(q + "k4")
    scar([[p[0] + k * .004, p[1] + .016], [p[0] - k * .012, p[1] - .014]], .0034, v["scar.jaw"])
    if v["scar.burn"] > 0:
        cv.mix(skin * [.80, .48, .42], .75 * v["scar.burn"] * np.clip(cv.blob(k * .058, F.E[1] - .02, .030, .055, 3, whole=True) * (1 + .3 * _noise(cv, 5, .006)), 0, 1))
    for n, pt in (("bruise.eye_left", F.eye["L"]["c"]), ("bruise.eye_right", F.eye["R"]["c"]), ("bruise.cheek", P(q + "k2")), ("bruise.jaw", P(q + "k4"))):
        if v[n] > 0:
            cv.tint([.55, .36, .58], .85 * v[n] * cv.blob(pt[0], pt[1] - .004, .018, .015))
    if v["marks.birthmark"] not in (None, "", "none", 0, False):
        p = P(q + "k1")
        cv.mix(skin * [.62, .30, .30], .8 * cv.blob(p[0] - k * .004, p[1], .011, .014, 4) * (1 if isinstance(v["marks.birthmark"], str) else float(v["marks.birthmark"])))
    if max(v["marks.dirt"], v["marks.mud"]) > 0:
        n = _noise(cv, 8, .016) * .6 + _noise(cv, 9, .007) * .4
        cv.mix(np.array([.10, .07, .045]), .70 * max(v["marks.dirt"], v["marks.mud"]) * PL_step(.05, .45, n))
    if max(v["blood.nose"], v["blood.mouth"], v["blood.head"]) > 0:
        r = np.array([.30, .012, .012])
        if v["blood.nose"] > 0:
            cv.mix(r, cv.line([P(q + "l0")[:2] + [0, .012], P(q + "l0")[:2] + [k * .001, -.004]], .0045))
        if v["blood.mouth"] > 0:
            cv.mix(r, cv.line([P(q + "mc")[:2], P(q + "mc")[:2] + [k * .002, -.022]], .0045))
        if v["blood.head"] > 0:
            cv.mix(r, cv.line([[k * .030, F.E[1] + .075], [k * .034, F.E[1] + .040], [k * .046, F.E[1] - .010], [k * .044, F.E[1] - .045]], .0060))


def _paint(cv, fig, m, pic, uv, faces, hit):
    """Face paint designs of the skin module, taken over at the place of the real face."""
    if m["face_paint"] == "none" or m["paint_amount"] <= 0:
        return
    from ..skin import facepaint as FP

    F = fig.face
    T0 = F.real  # the same points on the base model, where the designs are drawn
    x = cv.field(uv, faces, FP.unroll(T0[:, 0] * 1000, T0[:, 2] * 1000))[0]
    y = cv.field(uv, faces, T0[:, 1] * 1000)[0]
    s = FP.Sheet(fig.ch.face_seed % 100003)
    small = (.5, .5)

    class Flat:  # the few things a design asks the real face for
        def noise(self, *a, **k):
            return np.zeros((8, 8), np.float32)

        def __getattr__(self, n):
            return np.zeros((8, 8), np.float32)

    try:
        layers = list(FP.DESIGNS[m["face_paint"]](s, Flat()))
    except Exception:  # a design that needs the full face: a plain coat instead
        layers = [(np.full(s.shape, 255, np.uint8), 1, "matte")]
    mx, my = ((x - FP.X0) * FP.PX).astype(np.float32), ((FP.Y1 - y) * FP.PX).astype(np.float32)
    for mask, slot, _ in layers:
        C = cv2.remap(cv2.GaussianBlur(mask, (0, 0), 6), mx, my, cv2.INTER_LINEAR).astype(np.float32) / 255 if mask.shape == s.shape else np.ones_like(mx)
        c = PL.mood(np.array(linear(m["paint_color" + ("" if slot == 1 else str(slot))])), pic.mood, "lip")
        cv.mix(c, C * hit * min(1, m["paint_amount"] * 1.1))


# ---------------------------------------------------------------- eyes
def eye(pic, fig, q):
    """One eye as it is seen from the front; the picture sits on the eyeball and turns with it."""
    ch, F = fig.ch, fig.face
    e, kind = F.eye[q], F.es["paint"]
    v = ch.values
    n = max(192, pic.box(PL.EYES[q])[2] * 2)
    g = (np.arange(n) + .5) / n * 2 - 1
    R = eye_reach(e)
    x, y = np.meshgrid(g * R, -g * R)
    soft = 2.2 * R / n
    disc = lambda d: np.clip(.5 - d / soft, 0, 1)[..., None]  # d: metres outside the shape
    from .. import eyes

    c = np.array(eyes.iris_colour(ch)[0 if q == "L" else 1], float)
    a = PL.lch(c)
    c = PL.mood(PL.rgb([np.clip(a[0] * 1.25 + .06, .34, .80), min(a[1] * 1.45 + .012, .24), a[2]]), pic.mood, "eye")
    from . import beings

    white = beings.sclera(ch, PL.mood(np.array([.86, .85, .83]), "natural", "eye"))
    if v["eyes.yellowing"] > .2 or v["eyes.redness"] > .4:
        white = white * [1, .88, .74]
    black = np.array([.016, .012, .018])
    contact = v["eyes.contact"]
    if contact in ("black_out", "vampire", "mesh"):
        white = black * 1.5
    if contact == "white_out" or v["eyes.blind"]:
        c = np.array([.72, .76, .80])
    im = np.ones((n, n, 3)) * white
    look = np.array(iris_place(fig, e))
    dark_all = kind == "dark"
    if dark_all:
        b = black + .10 * c
        im[:] = b
        r = e["h"]
        im = im + (np.array([.98, .98, .98]) - im) * disc(np.hypot(x + .30 * e["w"], y - .40 * r) - .26 * e["w"])
        im = im + (c * .8 + .1 - im) * disc(np.hypot((x - .10 * e["w"]) / 1.5, y + .62 * r) - .20 * e["w"]) * .55
    elif kind == "pixel":
        half = iris_size(fig, e)[0] / 1.10
        box = lambda cx, cy, a_: np.maximum(np.abs(x - cx), np.abs(y - cy)) - a_
        cx = look[0]
        im = im + (c - im) * disc(np.maximum(np.abs(x - cx) - half, np.abs(y) - e["h"] * .80))
        im = im + (black - im) * disc(np.maximum(np.abs(x - cx) - half * .56, np.abs(y) - e["h"] * .48))
        im = im + (1 - im) * disc(box(cx - half * .45, e["h"] * .42, half * .30))
    else:
        tall = 1.0 if kind == "iris" else 1.12
        ri = iris_size(fig, e)[0] / 1.10
        d = np.hypot(x - look[0], (y - look[1]) / tall)
        t = np.clip((y - look[1]) / ri * .5 + .5, 0, 1)[..., None]  # dark under the lid, light below
        body = c * (1.35 - .85 * t) + .05 * (1 - t)
        if kind == "anime":
            body = c * (1.65 - 1.35 * t) + .10 * (1 - t) ** 2
        im = im + (c * .16 - im) * disc(d - ri)
        im = im + (np.clip(body, 0, 1) - im) * disc(d - ri * .86)
        rp = ri * (.46 if kind == "iris" else .46) * (1 + .5 * (v["eyes.pupil_size"] if "eyes.pupil_size" in v else 0) * .5)
        shape = v["eyes.pupil_shape"]
        slit = shape in ("cat", "snake") or contact in ("cat", "reptile")
        dp = np.hypot((x - look[0]) / (.42 if slit else 1), (y - look[1]) / (1.7 if slit else tall)) - rp
        im = im + (black - im) * disc(dp)
        im = im + (1 - im) * disc(np.hypot(x - look[0] + .36 * ri, y - look[1] - .42 * ri) - .27 * ri)
        im = im + (1 - im) * disc(np.hypot(x - look[0] - .34 * ri, y - look[1] + .40 * ri) - .12 * ri) * .8
    if v["eyes.glow"] > 0:
        g_ = np.array(linear(v["eyes.glow_color"])) if v["eyes.glow_color"] else c
        im = im + (np.clip(g_ * 1.6 + .25, 0, 1) - im) * .75 * min(1, v["eyes.glow"])
    # the white has a place of its own at the edge: shaded by the lid above, light below
    k, down = max(3, int(n * .05)), np.linspace(0, 1, n)
    im[:, :k] = ((b if dark_all else white) * (.62 + .38 * PL_step(.06, .52, down))[:, None])[:, None]
    pic.put(PL.EYES[q], np.clip(im, 0, 1))


def eye_reach(e):
    """Half the width of the eye picture in metres."""
    return 1.36 * max(e["w"], e["h"])


def iris_place(fig, e):
    """Middle of the iris relative to the middle of the eye opening."""
    kind = fig.face.es["paint"]
    if kind == "dark":
        return 0.0, 0.0
    if kind == "pixel":
        return -e["k"] * .12 * e["w"], 0.0
    return 0.0, .05 * e["h"]


def iris_size(fig, e):
    """Half width and height of the disc that carries the iris, with a thin rim of white."""
    es, kind = fig.face.es, fig.face.es["paint"]
    if kind == "dark":
        return .92 * e["w"], .92 * e["h"]
    if kind == "pixel":
        return es["iris"] * e["w"] * 1.10, e["h"] * .88
    k = 1 + .18 * float(np.clip(fig.ch.values.get("eyes.iris_size", 0), -1, .8))
    if kind == "iris":
        r = min(es["iris"] * e["h"] * 1.25 * k, .86 * e["h"], .80 * e["w"])
        return r * 1.10, r * 1.10
    r = min(es["iris"] * e["w"] * 1.04 * k, e["h"] * .95, e["w"] * .84)
    return r * 1.10, r * 1.12 * 1.10
