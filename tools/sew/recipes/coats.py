"""Coats with lapels (families.jacket)."""
import numpy as np

from .. import details as D
from ..families import flip_x, jacket
from ..finish import shape_grid, turned
from ..garment import Seg
from ..outerwear import fronts, slit
from ..robes import facing, girdle

jacket("overcoat", "Overcoat", cloth="coat_wool", rank=False, fit="regular", ease=.20, length="knee", roll=.30, lapel=.100, buttons=3, fasten=2, button_gap=.140, waisted=.06, hem=1.34, thick=.0022, grid=.0165, across=.0130, flaps=True, welt=True, front_curve=None,
       main=dict(fabric="coat_wool", color="#8b6f50"), more=dict(buttons=dict(fabric="plastic", color="#3a2c20")), info=dict(tags=["overcoat", "coat", "camel coat", "winter", "wool", "formal", "business"]))


def _trench(f):
    q = f.G.notes["p"]
    waist = -.47 * f.who.H / 1.80
    # storm flap on the right shoulder and a cape seam behind
    for n, d in (("back", -.215),):
        Q = f.G.panels[n].Q
        k = np.array([np.interp(d, Q[:, i, 1], Q[:, i, 0]) for i in (0, -1)])
        z = np.stack([np.linspace(*k, 90), np.full(90, d)], 1)
        f.stitch(n, z, "ridge"), f.stitch(n, z + [0, .004], "top")
    # second row of buttons
    for y in f.G.notes["buttons"]:
        D.button(f, "front_l", (.125, y), d=.0230, t=.0040, lift=.0016)
    fronts(f, lambda m, s: slit(f, "welt", m, s, (.185, waist - .11), w=.170, h=.034, turn=74, t=.0036, panel="front_" + s))
    # shoulder straps
    c = q["shoulder"] / 2
    for s, m in (("l", 1), ("r", -1)):
        z = np.array([[c - .012, -.034], [c - .050, -.027], [c - .095, -.012]])
        x, n = f.spot("front_" + s, z * [m, 1])
        t = np.linspace(0, 1, 16)
        g = lambda A: np.stack([np.interp(t, np.linspace(0, 1, 3), A[:, k]) for k in range(3)], 1)
        f.strap("epaulette", g(x) + g(n) * .0022, g(n), .034, .0020)
        D.button(f, "front_" + s, z[2] * [m, 1] + [m * .008, 0], d=.0150, t=.0030, lift=.0040)
    # belt with a buckle: a strap around the waist, a little outside the folds
    X = f.base
    y0 = float(f.spot("front_l", np.array([[.05, waist]]))[0][0, 1])
    from hm import geom

    ring = []
    I = np.unique(np.concatenate([f.G.panels[k].ids.ravel() for k in ("front_l", "front_r", "back")]))
    P = X[I]
    c0 = np.array([0, P[np.abs(P[:, 1] - y0) < .02][:, 2].mean()])
    for h in (-.016, .016):
        B = P[np.abs(P[:, 1] - y0 - h) < .010][:, [0, 2]] - c0
        a = np.arctan2(B[:, 0], B[:, 1])
        r = np.hypot(*B.T)
        th = np.linspace(-np.pi, np.pi, 145)[:-1]
        ring.append(np.array([r[np.abs((a - k + np.pi) % (2 * np.pi) - np.pi) < .09].max() for k in th]))
    from scipy.ndimage import gaussian_filter1d

    r = gaussian_filter1d(np.maximum(*ring), 2.0, mode="wrap") + .0045
    th = np.r_[th, th[0]]
    r = np.r_[r, r[0]]
    P = np.stack([np.sin(th) * r, np.full(145, y0), np.cos(th) * r + c0[1]], 1)
    N = np.stack([np.sin(th), 0 * th, np.cos(th)], 1)
    X, N = girdle(f, "belt", y0, .042, t=.0026, region="main", gap=.0030, tight=3, stitch=(.004, .038), panels=("front_l", "front_r", "back"))  # (a strap was lost in the coarsest version)
    P, k = X[X.shape[0] // 2], 0
    from ..details import box, put

    fr = (P[k] + N[k] * .0032, np.array([N[k][2], 0, -N[k][0]]), np.array([0, 1.0, 0]), N[k])
    for a, b, w, h in ((-.024, 0, .0045, .058), (.024, 0, .0045, .058), (0, .0265, .048, .0045), (0, -.0265, .048, .0045)):
        V, F, uv, uF = box(w / 2, h / 2, .0022)
        f.solid("buckle", *put((V + [a, b, 0], F, uv, uF), fr), "buttons", "button")


jacket("trench_coat", "Trench coat", cloth="twill", rank=True, fit="regular", ease=.20, length="knee", roll=.26, lapel=.105, gorge=.070, buttons=3, fasten=2, button_gap=.135, waisted=.12, hem=1.42, ext=.045, thick=.0016, grid=.0180, across=.0145, flaps=False, welt=False, front_curve=None, sleeve_buttons=0,
       extra_finish=_trench, main=dict(fabric="twill", color="#b8a27e"), more=dict(buttons=dict(fabric="plastic", color="#4a3828"), thread=dict(fabric="poplin", color="#8f7a58")), info=dict(tags=["trench coat", "coat", "detective", "belted", "raincoat", "spy", "classic"]))

jacket("long_coat", "Long coat", cloth="coat_wool", rank=False, fit="regular", ease=.17, length="calf", roll=.24, lapel=.110, buttons=5, fasten=3, button_gap=.115, waisted=.14, hem=1.66, thick=.0022, grid=.0175, across=.0140, flaps=True, welt=False, front_curve=None,
       main=dict(fabric="coat_wool", color="#22242a"), more=dict(buttons=dict(fabric="brass", color="#8d7440")), info=dict(tags=["long coat", "greatcoat", "duster", "detective", "fantasy", "gothic", "victorian", "winter"]))

jacket("blazer_open", "Open blazer", fasten=0, part=(.012, .045), front_curve=(.055, .075), main=dict(fabric="houndstooth_wool", color="#6a6257"), more=dict(buttons=dict(fabric="wood", color="#4b3524")), info=dict(tags=["blazer", "open jacket", "sport coat", "smart casual", "tweed", "unbuttoned"]))


def _frock(f):
    """Turned-back cuffs, large pocket flaps and rows of metal buttons: the open coat of the 17th and 18th century (pirates, redcoats, highwaymen)."""
    big = dict(d=.0230, t=.0044, lift=.0016, holes=0)
    k = f.who.H / 1.803
    for s, m in (("l", 1), ("r", -1)):
        n = f"sleeve_{s}"
        facing(f, "turnback_" + s, [([Seg(n, "bottom", 0, -1)], (n,))], .118, t=.0042, region="facing", roll=.0030, roll_width=.04, lift=.0034)  # it stands off, or the coarse sleeve of the light versions comes through
        c = f.G.inside(f.G.lines["cuff_" + s][0][0], 0)[1]
        c = c[np.argsort(c[:, 0])]
        for i in range(3):  # on the back of the forearm, across the upper edge of the cuff
            x = c[0, 0] + (c[-1, 0] - c[0, 0]) * (.5 + m * (.17 + .11 * i))
            D.button(f, n, (x, np.interp(x, c[:, 0], c[:, 1]) + .094), **(big | dict(lift=.0112)))
        q = turned(shape_grid(.190, .078, corner=.020, point=.012), (.172, -.560 * k), 3)
        g = q if s == "l" else flip_x(q)[:, ::-1]
        f.patch("flap_" + s, "front_" + s, g, t=.0036, puff=.0010)
        f.around("flap_" + s, .0040, "top", ("bottom", "right", "left"))
        for i in range(3):
            D.button(f, "front_" + s, ((.172 + (i - 1) * .066) * m, -.560 * k - .100), **big)
        # buttons on the turned-back lapel, small ones that go on below it to the waist
        L = f.grids["lapel_" + s].Q
        for i, v in enumerate((.18, .42, .66)):
            j = int(v * (L.shape[1] - 1)) if s == "l" else int((1 - v) * (L.shape[1] - 1))
            D.button(f, "lapel_" + s, L[int(.36 * (L.shape[0] - 1)), j], **(big | dict(lift=.0030)))
        e = f.grids["front_" + s].Q
        for i in range(5):
            D.button(f, "front_" + s, (m * .012, -(.36 * k) - .030 - i * .068), **big)
    # behind: two buttons at the waist, a pressed pleat below each, a slit between them
    y0 = f.grids["back"].Q[0, :, 1].min() + .001
    f.lip("slit", "back", np.stack([np.zeros(80), np.linspace(y0, -.500 * k, 80)], 1), .014, .0030, side=1)
    for x in (-.058, .058):
        D.button(f, "back", (x, -.455 * k), **big)
        f.lip(f"pleat_{x > 0}", "back", np.stack([np.linspace(x * 1.9, x, 80), np.linspace(y0, -.468 * k, 80)], 1), .014, .0032, side=-1 if x > 0 else 1)


jacket("coat_frock", "Frock coat, open", cloth="coat_wool", rank=False, fasten=0, part=(.014, .085, .30), placket_stiff=70, fit="regular", ease=.16, length=1.06, roll=.36, lapel=.105, gorge=.070, buttons=1, button_gap=.115, waisted=.13, hem=1.54, front_curve=(.13, .17), thick=.0022, grid=.0175, across=.0140,
       flaps=False, welt=False, sleeve_buttons=0, bicep=.42, cuff=.36, sleeve_slack=-.020, extra_finish=_frock, button=dict(d=.0230, t=.0044, holes=0), settle=[(.7, 2, .1, 0, .25), (.5, 4, .05, 0, .5), (.4, 12, 0, 0, 1)],
       main=dict(fabric="coat_wool", color="#6a1b1d"), more=dict(facing=dict(fabric="coat_wool", color="#2a2320", dye=2), buttons=dict(fabric="brass", color="#b08a3e", dye=3)),
       info=dict(tags=["frock coat", "open coat", "pirate coat", "captain's coat", "redcoat", "colonial", "tricorn", "napoleonic", "18th century", "17th century", "highwayman", "musketeer", "historical", "victorian", "long coat"]))
