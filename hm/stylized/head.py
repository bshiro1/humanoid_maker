"""The face: the person's own features on a simplified head, eyes, lids, brows and mouth as small geometry, and the shapes that move them.

Everything here is made in the size of the real head and scaled up at the end (`move.head`)."""
from __future__ import annotations

import numpy as np

from .. import geom, model
from ..fantasy.sculpt import HEADS
from . import template as T

# width / height: half the eye opening relative to real eyes and to its width. lower: length of the lower face.
FACES = {
    "adventure": dict(eye=1.30, high=.71, lower=.87, upper=1.0, nose=.78, mouth=.82, lips=1.0, jaw=-.05, chin=.20, cheek=.0025, skull=1.05, ears=1.0, brow=1.25, own=.62, ball=.10),
    "heroic": dict(eye=1.18, high=.60, lower=.95, upper=.98, nose=.92, mouth=.88, lips=.95, jaw=-.09, chin=.26, cheek=-.001, skull=1.03, ears=.95, brow=1.3, own=.62, ball=.0),
    "slim": dict(eye=1.32, high=.66, lower=.90, upper=1.0, nose=.72, mouth=.86, lips=1.05, jaw=.03, chin=.08, cheek=.001, skull=1.05, ears=.92, brow=1.05, own=.55, ball=.05),
    "chibi": dict(eye=1.68, high=1.06, lower=.70, upper=1.06, nose=.40, mouth=.66, lips=.62, jaw=.02, chin=.16, cheek=.006, skull=1.10, ears=.88, brow=1.0, own=.42, ball=.32),
    "blocky": dict(eye=.92, high=1.05, lower=.90, upper=1.0, nose=.80, mouth=.90, lips=.7, jaw=-.12, chin=.20, cheek=.0, skull=1.02, ears=.85, brow=1.25, own=.42, ball=.0),
    "toy": dict(eye=.62, high=1.55, lower=.80, upper=1.02, nose=.50, mouth=.84, lips=.40, jaw=-.02, chin=.12, cheek=.005, skull=1.06, ears=.85, brow=1.0, own=.42, ball=.45),
}
EYE_STYLES = {  # width, height (factors on the style), roundness of the outline (2 = ellipse), iris size, how it is painted
    "iris": dict(w=1, h=1, n=1.9, iris=.76, paint="iris"),
    "anime": dict(w=1.0, h=1.0, n=2.5, iris=.76, paint="anime"),
    "dot": dict(w=.62, h=1.0, n=2.0, iris=2, paint="dark", round=1.0),
    "oval": dict(w=.66, h=1.0, n=2.0, iris=2, paint="dark", round=1.5),
    "half": dict(w=1.05, h=1.0, n=1.8, iris=.78, paint="iris", lid=.46),
    "pixel": dict(w=.86, h=1.0, n=9.0, iris=.62, paint="pixel"),
}
NOSE = ("c_bri", "c_tip", "n_side", "n_ala")
# How much more a feeling moves this face than a real one: a few planes have no wrinkles that tell the rest
GAIN = {"mouthSmile": 1.55, "mouthFrown": 1.7, "browDown": 1.8, "browInnerUp": 1.8, "browOuterUp": 1.7, "noseSneer": 1.6, "mouthUpperUp": 2.0, "mouthPress": 1.8, "mouthStretch": 1.2, "cheekPuff": 1.35}
MORPHS = ("eyeBlinkLeft", "eyeBlinkRight", "eyeWideLeft", "eyeWideRight", "eyeSquintLeft", "eyeSquintRight", "browInnerUp", "browDownLeft", "browDownRight", "browOuterUpLeft", "browOuterUpRight", "jawOpen", "jawLeft", "jawRight",
          "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthPucker", "mouthFunnel", "mouthStretchLeft", "mouthStretchRight", "mouthLeft", "mouthRight", "mouthUpperUpLeft", "mouthUpperUpRight",
          "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "cheekPuff", "noseSneerLeft", "noseSneerRight")


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def recipe(ch, style_id):
    """Numbers of the face for this style with the sliders on top."""
    v = ch.group("low_poly")
    f = dict(FACES[style_id])
    e = lambda x, k: (1 + k) ** float(v.get(x, 0))
    f["eye"] *= e("eye_size", .40)
    f["nose"] *= e("nose", .8)
    f["brow"] *= e("brow_size", .6)
    f["own"] = float(np.clip(f["own"] * (1 + float(v.get("likeness", 0))), 0, 1.4))
    return f


class Face:
    """Points of the head in the size of the real head. `pt` maps names to rows: "c_tip", "k2" (left), "R.k2"."""

    def __init__(self, skin, ch, move, eye_style="iris"):
        self.ch, self.skin, self.move = ch, skin, move
        b = model.base()
        st = move.style
        self.f = f = recipe(ch, st["id"])
        self.es = EYE_STYLES[eye_style]
        self.boxy = st["boxy"]
        names = list(skin.head)
        rows = np.array([skin.head[n] for n in names])
        self.names, self.rows, self.row = names, rows, {n: i for i, n in enumerate(names)}
        V = ch.shape.V.astype(np.float64)
        H, M = np.asarray(skin.B[rows] @ V, float), np.asarray(skin.B[rows] @ b.V, float)
        L, LM = b.landmarks(V).astype(float), b.landmarks(b.V).astype(float)
        E, EM = L[36:48].mean(0), LM[36:48].mean(0)  # between the eyes
        size = np.linalg.norm(L[27:28] - L[8:9]) / np.linalg.norm(LM[27:28] - LM[8:9])
        own = lambda P, Pm, g: P + g * ((P - E) - (Pm - EM) * (.5 + .5 * size))
        front = np.array([n.split(".")[-1] not in ("c_thr", "m1", "m2", "m3", "c_bk4", "c_bk3", "c_bk2", "c_bk1", "c_bk0", "b0", "b1", "b2", "b3", "b4", "b6", "s0", "s1", "s5", "c_top") for n in names])
        calm = 1 - .97 * float(np.clip(ch.values.get("fantasy.croc_face", 0) or 0, 0, 1))  # jaws that are long already do not get longer still
        P = np.where(front[:, None], own(H, M, f["own"] * calm), H)
        # a big or a broad nose must be read from across a room: its own size and shape three times as strong as in life
        nose = np.array([n.split(".")[-1] in NOSE for n in names])
        D = own(H, M, 1.0) - H  # what this nose has more or less than the average one
        D = D - D[names.index("c_nas")]  # its root stays where the face has it
        beast = max(float(ch.values.get("fantasy." + n, 0) or 0) for n in ("muzzle", "fox_face", "cat_face", "bull_face", "snout", "beast_nose", "mer_face", "newt_face", "shell_face", "troll_face", "goblin_face", *(k + "_face" for k in HEADS)))  # their faces are big enough
        P[nose] += np.clip((1.1 + .9 * f["own"]) * D[nose], [-.011, -.010, -.010], [.011, .008, .020]) * smooth(0, .5, min(f["nose"], .5)) * np.clip(1 - beast, 0, 1)
        self.L = own(L, LM, f["own"] * calm)
        self.E = E
        self.real_eye = {q: self._opening(L[i], LM[i]) for q, i in (("L", [42, 43, 44, 45, 46, 47]), ("R", [39, 38, 37, 36, 41, 40]))}
        # openings
        w = .0136 * f["eye"] * self.es["w"]
        self.eye = {}
        for q, k in (("L", 1), ("R", -1)):
            rw, rh, tilt = self.real_eye[q]
            ew = w * np.clip(1 + .8 * (rw - 1), .82, 1.2)
            eh = ew / self.es["w"] * f["high"] * self.es["h"] * np.clip(1 + .55 * (rh - 1), .62, 1.3)
            if "round" in self.es:
                ew *= 1.0
                eh = ew * self.es["round"]
            c = self.L[[42, 45] if q == "L" else [39, 36]].mean(0)
            c = np.array([k * max(abs(c[0]), ew + .0085), E[1] + (c[1] - E[1]) * .8 - .0012 * f["eye"], c[2]])
            self.eye[q] = dict(c=c, w=ew, h=eh, tilt=np.clip(tilt * 1.35, -.32, .32) * (0 if self.es["paint"] in ("dark", "pixel") else 1), k=k)
        self.P = self._style(P, names)
        self.L = self._style(self.L, None)
        self._place_eyes()
        self._mouth()

    def _opening(self, l, m):
        """Width, height and tilt of a real eye opening compared with the average."""
        W, Wm = np.linalg.norm(l[0] - l[3]), np.linalg.norm(m[0] - m[3])
        h, hm = (l[1:3, 1].mean() - l[4:6, 1].mean()), (m[1:3, 1].mean() - m[4:6, 1].mean())
        t = np.arctan2(l[3, 1] - l[0, 1], abs(l[3, 0] - l[0, 0])) - np.arctan2(m[3, 1] - m[0, 1], abs(m[3, 0] - m[0, 0])) * .3
        return W / Wm, h / hm, float(t)

    # ---- the simplification itself
    def _style(self, P, names):
        f, E = self.f, self.E
        P = P.copy()
        y = P[:, 1] - E[1]
        down = np.clip(-y, 0, None)
        back = smooth(.055, .0, P[:, 2])  # 1 at the back of the head
        P[:, 1] = E[1] + np.where(y < 0, y * (f["lower"] + (1 - f["lower"]) * np.maximum(back, smooth(.075, .105, down))), y * f["upper"])
        # skull a little fuller, jaw narrower or wider
        c = np.array([0, E[1] + .02, .035])
        s = 1 + (f["skull"] - 1) * smooth(-.03, .05, y)
        P = np.where((y > -.03)[:, None], c + (P - c) * s[:, None], P)
        jaw = smooth(.03, .085, down) * smooth(.0, .05, P[:, 2])
        P[:, 0] *= 1 - f["jaw"] * jaw
        P[:, 0] *= 1 + f["chin"] * (.55 + .45 * self.ch.sex) * smooth(.058, .090, down) * smooth(.05, .10, P[:, 2])  # a chin with some width
        # room for the bigger eyes: everything near an eye moves away from it
        for q in ("L", "R"):
            e = self.eye[q]
            o = np.array([e["c"][0], e["c"][1]])
            d = (P[:, :2] - [abs(o[0]) * e["k"], o[1]])
            r = np.linalg.norm(d, axis=1)
            on = (P[:, 2] > .07) & (P[:, 0] * e["k"] > -.004)
            need = max(e["w"], e["h"]) / .0145
            g = np.clip(need - 1, 0, 1.2) * np.exp(-(r / .030) ** 2) * .85
            mv = d * g[:, None]
            mid = np.abs(P[:, 0]) < .004
            mv[mid, 0] = 0
            P[:, :2] += np.where(on[:, None], mv, 0)
        if names is None:
            return P
        i = self.row
        # nose: about the plane of the face behind it
        nose = f["nose"]
        base = {n: P[i[n]].copy() for n in ("c_nas", "c_sub")}
        for n in ("c_bri", "c_tip", "n_side", "R.n_side", "n_ala", "R.n_ala", "c_sub"):
            p = P[i[n]]
            t = (p[1] - base["c_sub"][1]) / max(base["c_nas"][1] - base["c_sub"][1], 1e-6)
            plane = base["c_sub"][2] * (1 - t) + base["c_nas"][2] * t - .007
            if n != "c_sub":
                p[2] = plane + (p[2] - plane) * nose ** .85
                p[0] *= .55 + .45 * nose
            mid = .5 * (base["c_sub"][1] + self.E[1])
            p[1] = p[1] + (mid - p[1]) * (1 - nose) * .45
        P[i["c_tip"], 2] += .002 * nose
        # cheeks
        for n in ("k2", "k1", "k3", "k4"):
            for q, k in (("", 1), ("R.", -1)):
                P[i[q + n]] += np.array([k * f["cheek"], 0, f["cheek"] * .6])
        # rounder (toy) or square (blocks)
        c = np.array([0, E[1] - .012, .040])
        d = P - c
        if f["ball"] > 0:
            m = np.array([n.split(".")[-1] not in ("c_bri", "c_tip", "n_side", "n_ala", "c_thr", "m1", "m2", "m3", "c_bk4") for n in names])
            r = np.linalg.norm(d / [.082, .108, .098], axis=1)
            P[m] = c + d[m] * (1 + f["ball"] * (1 / np.maximum(r[m], .2) - 1))[:, None]
        if self.boxy > .5:
            u = d / [.074, .104, .096]
            m = np.abs(u).max(1)
            r = np.linalg.norm(u, axis=1)
            keep = np.array([n.split(".")[-1] in ("c_bri", "c_tip", "n_side", "n_ala", "c_thr", "m1", "m2", "m3", "c_bk4", "c_sub") for n in names])
            k = 1 + (self.boxy * .75) * (np.minimum(r / np.maximum(m, .5), 1.32) / np.maximum(r, .35) * .98 - 1)
            P[~keep] = c + d[~keep] * k[~keep, None]
        return P

    def outline(self, e, a, scale=1.0, lid=0.0):
        """Points of an eye opening for angles a (0 = outer corner, 90 = top), relative to its middle."""
        n = self.es["n"]
        c, s = np.cos(a), np.sin(a)
        r = (np.abs(c) ** n + np.abs(s) ** n) ** (-1 / n)
        x, y = r * c * e["w"], r * s * e["h"] * np.where(s > 0, .95, .86)
        if lid:
            y = np.minimum(y, e["h"] * (1 - 2 * lid * .72))
        y = y + x * np.tan(e["tilt"])
        return x * scale * e["k"], y * scale

    def on_ball(self, e, x, y, lift=0.0):
        """Points on the eyeball in front of the place (x, y) relative to the middle of the eye."""
        R = e["R"] + lift
        return np.stack([e["o"][0] + x, e["o"][1] + y, e["o"][2] + np.sqrt(np.maximum(R * R - x * x - y * y, 1e-9))], -1)

    def _place_eyes(self):
        P, i = self.P, self.row
        A = np.radians([180, 128, 90, 50, 0, -48, -90, -130])  # e0 .. e7
        for q, pre in (("L", ""), ("R", "R.")):
            e = self.eye[q]
            m = max(e["w"], e["h"])
            e["R"] = max(1.55 * m, .0150)
            around = np.array([P[i[pre + n]] for n in ("o0", "o2", "o4", "o6")])
            z = np.average(around[:, 2], weights=[1, 1.6, .5, 1.5]) + .0005
            e["o"] = np.array([e["c"][0], e["c"][1], z - e["R"] + (.0035 if self.es["paint"] != "dark" else .0050)])
            x, y = self.outline(e, A, lid=self.es.get("lid", 0))
            e["x"], e["y"] = x, y
            for n, p in zip(T.EYE, self.on_ball(e, x, y, .0014)):
                P[i[pre + n]] = p
            # the ring around the eye keeps a distance from it
            for n, a in (("o0", 180), ("o1", 128), ("o2", 90), ("o3", 50), ("o4", 0), ("o5", -48), ("o6", -90), ("o7", -130)):
                x, y = self.outline(e, np.radians(np.array([a])), 1.0)
                x, y = x + e["k"] * np.cos(np.radians(a)) * .0062, y + np.sin(np.radians(a)) * .0062
                p = P[i[pre + n]]
                q0 = np.array([e["c"][0] + x[0], e["c"][1] + y[0]])
                d0, d1 = np.linalg.norm(p[:2] - e["c"][:2]), np.linalg.norm(q0 - e["c"][:2])
                if d0 < d1:
                    p[:2] = q0
                ball = self.on_ball(e, p[:1] - e["o"][0], p[1:2] - e["o"][1], .0022)[0, 2]
                p[2] = max(p[2], ball)
            for n in ("o0",):  # never over the bridge of the nose
                p = P[i[pre + n]]
                p[0] = e["k"] * max(e["k"] * p[0], .0085)
        for q in ("", "R."):
            for n in T.EYE[:1] + T.EYE[1:2] + T.EYE[7:]:
                p = P[i[q + n]]
                k = 1 if q == "" else -1
                p[0] = k * max(k * p[0], .0098)

    def _mouth(self):
        P, i, f = self.P, self.row, self.f
        names = ["c_ul0", "c_ul1", "c_ll0", "c_ll1"] + [q + n for q in ("", "R.") for n in ("l0", "l1", "mc", "l2", "l3")]
        m = np.array([i[n] for n in names])
        c = np.array([0, .5 * (P[i["c_ul1"], 1] + P[i["c_ll0"], 1]), 0])
        P[m, 0] *= f["mouth"]
        P[m, 1] = c[1] + (P[m, 1] - c[1]) * f["lips"]
        gap = .00015
        up = P[i["c_ul1"], 1]
        for a, d in (("c_ul1", "c_ll0"), ("l1", "l2"), ("R.l1", "R.l2")):
            y, z = .5 * (P[i[a], 1] + P[i[d], 1]), .5 * (P[i[a], 2] + P[i[d], 2])
            P[i[a], 1], P[i[d], 1], P[i[a], 2], P[i[d], 2] = y + gap, y - gap, z, z - .0006
        self.mouth_y = up
        for q in ("", "R."):  # a neutral face that is not in a bad mood
            P[i[q + "mc"], 1] += .0013
        for q in ("", "R."):  # the cheek points stay outside the mouth
            k = 1 if q == "" else -1
            p, mc = P[i[q + "k3"]], P[i[q + "mc"]]
            p[0] = k * max(k * p[0], k * mc[0] + .0075)
            if self.f["nose"] < .7:
                P[i[q + "mc"], 2] += .001

    # ---- shapes that move
    def shapes_(self):
        """The same, kept"""
        if getattr(self, "_kept", None) is None:
            self._kept = self.shapes()
        return self._kept

    def shapes(self):
        """name -> (points of the head, 3) in metres of the real head."""
        P, i, f = self.P, self.row, self.f
        n = len(P)
        out = {}
        z = lambda: np.zeros((n, 3))
        m = f["mouth"]

        def put(d, name, v, q="LR", mirror=True):
            for s in q:
                a = name if name.startswith("c_") else (name if s == "L" else "R." + name)
                w = np.array(v, float)
                if s == "R" and mirror:
                    w = w * [-1, 1, 1]
                d[i[a]] += w * (.5 if name.startswith("c_") and len(q) == 2 else 1)

        for q, S in (("L", "Left"), ("R", "Right")):
            e, pre = self.eye[q], "" if q == "L" else "R."
            x, y = e["x"], e["y"]
            low = np.interp(e["k"] * x, *self._sorted(e["k"] * x[[0, 7, 6, 5, 4]], y[[0, 7, 6, 5, 4]]))
            shut = low + .24 * (np.interp(e["k"] * x, *self._sorted(e["k"] * x[[0, 1, 2, 3, 4]], y[[0, 1, 2, 3, 4]])) - low)
            for name, up, dn in (("eyeBlink", 1.0, 1.0), ("eyeWide", -.0, 0), ("eyeSquint", .30, 1.25)):
                d = z()
                for j in range(8):
                    if j in (0, 4):
                        continue
                    if name == "eyeWide":
                        ny = y[j] + (e["h"] * .36 if j in (1, 2, 3) else -e["h"] * .16)
                    else:
                        ny = y[j] + (shut[j] - y[j]) * (up if j in (1, 2, 3) else dn)
                    p = self.on_ball(e, x[j:j + 1], np.array([ny]), .0044 if name == "eyeBlink" else .0030 if name == "eyeSquint" and j in (1, 2, 3) else .0016)[0]  # a lid moves in a straight line: half way it must still pass in front of the iris
                    d[i[pre + T.EYE[j]]] = p - P[i[pre + T.EYE[j]]]
                if name == "eyeWide":
                    put(d, "o2", (0, .002, 0), q)
                if name == "eyeSquint":
                    put(d, "o6", (0, .003, .0015), q), put(d, "k2", (0, .002, .001), q)
                out[name + S] = d
            d = z()
            put(d, "o1", (-.0015, -.0040, .001), q), put(d, "o2", (0, -.0025, .0005), q), put(d, "c_gla", (0, -.001, .0005), q)
            for j, g in ((1, .20), (2, .11)):  # the lid follows the brow: a slanted eye is what anger looks like
                p = self.on_ball(e, x[j:j + 1], y[j:j + 1] + (shut[j] - y[j]) * g, .0016)[0]
                d[i[pre + T.EYE[j]]] = (p - P[i[pre + T.EYE[j]]]) / GAIN["browDown"]
            out["browDown" + S] = d
            d = z()
            put(d, "o3", (0, .0035, 0), q), put(d, "o2", (0, .002, 0), q)
            out["browOuterUp" + S] = d
            for name, L in {
                "mouthSmile": (("mc", (.0065, .0080, -.0025)), ("l1", (.0025, .0026, 0)), ("l2", (.0025, .0010, 0)), ("l0", (.0012, .0012, 0)), ("l3", (.0015, .0004, 0)), ("c_ul1", (0, .0007, 0)), ("c_ul0", (0, .0005, 0)), ("c_ll0", (0, -.0009, 0)), ("c_ll1", (0, -.0008, 0)), ("k3", (.0045, .0050, .002)), ("k2", (.001, .0040, .0028)), ("k4", (.002, .001, 0)), ("o6", (0, .0012, .0005))),
                "mouthFrown": (("mc", (.0020, -.0085, -.001)), ("l1", (.0005, -.0025, 0)), ("l2", (.0005, -.0025, 0)), ("l3", (0, -.001, 0)), ("k3", (.001, -.0035, 0)), ("ch1", (0, .001, .0008))),
                "mouthStretch": (("mc", (.0090, -.0035, -.003)), ("l1", (.003, -.0005, 0)), ("l2", (.003, -.0005, 0)), ("k3", (.004, -.001, 0))),
                "mouthUpperUp": (("l1", (0, .0045, 0)), ("l0", (0, .0040, .001)), ("c_ul1", (0, .0042, 0)), ("c_ul0", (0, .0036, .001)), ("mc", (.001, .0012, 0))),
                "mouthLowerDown": (("l2", (0, -.0050, 0)), ("l3", (0, -.0045, 0)), ("c_ll0", (0, -.0048, 0)), ("c_ll1", (0, -.0042, 0))),
                "mouthPress": (("mc", (.002, .0005, -.001)), ("l1", (0, -.0006, -.001)), ("l2", (0, .0006, -.001))),
                "noseSneer": (("n_ala", (.0008, .0028, .0005)), ("o7", (0, .002, .001)), ("l0", (0, .0015, 0))),
            }.items():
                d = z()
                for a, v in L:
                    put(d, a, v, q)
                out[name + S] = d
        d = z()
        put(d, "o1", (0, .0045, 0)), put(d, "c_gla", (0, .0035, 0)), put(d, "o2", (0, .0015, 0))
        out["browInnerUp"] = d
        d = z()
        for a, v in (("mc", (-.0120 * m, 0, .0060)), ("l1", (-.0045, .0006, .0070)), ("l2", (-.0045, -.0006, .0070)), ("l0", (-.0030, .0010, .0075)), ("l3", (-.0040, -.0010, .0070)), ("c_ul0", (0, .001, .0080)), ("c_ul1", (0, .0006, .0080)), ("c_ll0", (0, -.0006, .0075)), ("c_ll1", (0, -.001, .0075)), ("k3", (-.004, 0, .002))):
            put(d, a, v)
        out["mouthPucker"] = d
        d = z()
        for a, v in (("mc", (-.0095 * m, -.001, .0045)), ("l1", (-.0030, .0040, .0060)), ("l2", (-.0030, -.0060, .0055)), ("l0", (-.0020, .0042, .0062)), ("l3", (-.0028, -.0064, .0055)), ("c_ul0", (0, .0040, .0070)), ("c_ul1", (0, .0042, .0068)), ("c_ll0", (0, -.0068, .006)), ("c_ll1", (0, -.0068, .006)), ("c_men", (0, -.004, .001)), ("k3", (-.003, -.001, .001))):
            put(d, a, v)
        out["mouthFunnel"] = d
        d = z()
        for a, v in (("k2", (.004, 0, .004)), ("k3", (.007, 0, .005)), ("k4", (.007, 0, .002)), ("k1", (.003, 0, 0))):
            put(d, a, v)
        out["cheekPuff"] = d
        jaw = dict(c_ll0=1, c_ll1=1, l2=1, l3=1, c_men=1, ch1=.98, c_chin=1, j3=.98, c_chb=1, j2=.78, k3=.36, k4=.32, mc=.50, c_thr=.30, m1=.22, j1=.16, l1=.06)
        o = np.array([0, self.E[1] - .040, .045])
        a = np.radians(17.5)
        R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        d = z()
        for a_, w in jaw.items():
            for q in ("L",) if a_.startswith("c_") else ("L", "R"):
                r = i[a_ if q == "L" else "R." + a_]
                d[r] = w * ((P[r] - o) @ R.T - (P[r] - o))
        for q in ("", "R."):
            d[i[q + "mc"], 0] *= .4
            d[i[q + "mc"], 0] -= (.0030 if q == "" else -.0030)
        out["jawOpen"] = d
        for S, k in (("Left", 1), ("Right", -1)):
            d = z()
            for a_, w in jaw.items():
                for q in ("L",) if a_.startswith("c_") else ("L", "R"):
                    d[i[a_ if q == "L" else "R." + a_], 0] = k * .0075 * w
            out["jaw" + S] = d
            d = z()
            for a_ in ("c_ul0", "c_ul1", "c_ll0", "c_ll1", "l0", "l1", "l2", "l3", "mc"):
                for q in ("L",) if a_.startswith("c_") else ("L", "R"):
                    d[i[a_ if q == "L" else "R." + a_], 0] = k * .0080
            for q in ("", "R."):
                d[i[q + "k3"], 0] = k * .004
            out["mouth" + S] = d
        self.jaw = jaw
        for name in out:
            out[name] = out[name] * GAIN.get(name.removesuffix("Left").removesuffix("Right"), 1.0)
        return out

    @staticmethod
    def _sorted(x, y):
        o = np.argsort(x)
        return x[o], y[o]
