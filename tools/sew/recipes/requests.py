"""Garments people typed and did not get: raincoat, nightgown, cassock, judge's gown."""
import numpy as np

from .. import details as D
from ..families import flip_x, shirt, sweat, top
from ..finish import shape_grid, turned
from ..garment import Seg
from ..outerwear import flap_pocket, fronts, zipped
from ..robes import facing, robe
from .wanted import _border, _sash


# ---------------------------------------------------------------- raincoat
def _rain(f):
    L = f.G.notes["p"]["length"]
    snap = lambda f, n, at: D.button(f, n, at, d=.0165, t=.0036, lift=.0010, holes=0)
    for s, m in (("l", lambda q: np.asarray(q, float)), ("r", flip_x)):
        flap_pocket(f, "pocket_" + s, "front", (.150, -L + .420), w=.180, h=.200, flap=.070, t=.0026, puff=.0030, m=m, corner=.014, button=snap)
    # storm flap over the zip with press studs
    h = L - f.G.notes["p"]["neck_front"] - .020
    f.patch("storm", "front", shape_grid(.062, h, corner=.006) + [.004, -f.G.notes["p"]["neck_front"] - .004], t=.0032, puff=.0006)
    f.around("storm", .0040, "top", ("bottom", "right", "left"))
    for i in range(6):
        snap(f, "storm", (.016, -f.G.notes["p"]["neck_front"] - .040 - i * (h - .080) / 5))
    # cape seam behind with air holes below it
    Q = f.G.panels["back"].Q
    k = np.array([np.interp(-.205, Q[:, i, 1], Q[:, i, 0]) for i in (0, -1)])
    z = np.stack([np.linspace(*k, 90), np.full(90, -.205)], 1)
    f.stitch("back", z, "ridge"), f.stitch("back", z + [0, .004], "top")


zipped("raincoat", "Raincoat", who="male", cloth="nylon", fit="relaxed", ease=.24, length=.985, hood=True, zip=False, details=_rain, rib="vinyl", cuff=0, hem_band=0, hem=1.42, shape=[(.47, 1.20)], thick=.0013, gap=.006, least=.010, grid=.0185, trim_cloth="nylon",
       main=dict(fabric="vinyl", color="#d9a514"), more=dict(cord=dict(fabric="canvas", color="#2c2b26"), metal=dict(fabric="steel", color="#b9bcc0"), buttons=dict(fabric="steel", color="#9ea2a6"), thread=dict(fabric="poplin", color="#a87e10")),
       info=dict(tags=["raincoat", "rain jacket", "rain coat", "yellow raincoat", "slicker", "mackintosh", "fisherman", "waterproof", "oilskin", "poncho", "rain", "storm", "hooded"]))


# ---------------------------------------------------------------- nightgown
def _night(f):
    q = f.G.notes["p"]
    y = -q["neck_front"]
    for s in (-1, 1):  # fine tucks on the chest, both sides of the small button strip
        for i in range(5):
            x = s * (.026 + i * .0085)
            f.stitch("front", np.stack([np.full(50, x), np.linspace(y - .185, y - .003 + min(.05, abs(x)) * .35, 50)], 1), "groove")
    f.stitch("front", np.stack([np.linspace(-.066, .066, 40), np.full(40, y - .186)], 1), "top")


top("nightgown", "Nightgown", who="female", slot="one_piece", cloth="poplin", band_cloth="poplin", rib="poplin", band=.014, band_ratio=.98, placket=.180, neck_open=.020, neck_front=.080, fit="relaxed", ease=.20, sleeve="long", bicep=.42, cuff=.34, length=1.24, hem_width=1.90, hem=.024, sleeve_hem=.018,
    thick=.0006, grid=.0170, extra_finish=_night, sim=dict(under=None), seams={"armhole": [(.0030, "top", "b")]}, main=dict(fabric="poplin", color="#eeeae0"),
    info=dict(tags=["nightgown", "nightdress", "nightie", "sleepwear", "bedtime", "ghost", "victorian", "sleepwalker", "asylum", "pyjamas", "night shirt"]))


# ---------------------------------------------------------------- cassock
def _cassock(f):
    q = f.grids["collar"].Q  # the white band of a clerical collar shows in front, where the stand is open
    y = .5 * (q[0, 0, 1] + q[-1, 0, 1])
    w = np.ptp(q[..., 1])
    f.patch("tab", "collar", shape_grid(.036, .80 * w) + [q[0, 0, 0] + .0205, y + .40 * w], t=.0022, region="tab")


shirt("cassock", "Cassock", slot="one_piece", cloth="suiting", ext=.016, buttons=23, collar=False, stand=.036, cuff=0, tail=.0, back_longer=0, yoke=0, pocket=False, fit="regular", ease=.13, length=1.38, hem=1.86, shape=[(.44, .99)], bicep=.40, cuff_size=.27, first=.040, last=.10, thick=.0011, grid=.0185,
      button=dict(d=.0112, t=.0036, holes=0, lift=.0012), stitch="fine", extra_finish=_cassock, sim=dict(under=None), main=dict(fabric="twill", color="#17171b"), more=dict(buttons=dict(fabric="twill", color="#17171b"), tab=dict(fabric="poplin", color="#f2f1ec"), thread=dict(fabric="poplin", color="#101013")),
      info=dict(tags=["cassock", "soutane", "priest", "clergy", "vicar", "bishop", "church", "minister", "exorcist", "catholic", "choir"]))


# ---------------------------------------------------------------- gown of judges, graduates and choirs
def _gown(f):
    for l in ("cuff_l", "cuff_r"):
        f.along(l, .030, "top")
    q = f.G.notes["p"]
    L = q["length"]
    Q = f.G.panels["front"].Q
    for s in (-1, 1):  # two wide velvet strips down the front, closed between them with a hidden zip
        x = np.array([s * .030, s * .098])
        U, V = np.meshgrid(np.linspace(x.min(), x.max(), 9), np.linspace(-L + .003, -.190, 130))
        f.patch(f"strip_{s > 0}", "front", np.stack([U, V], -1), t=.0024, region="facing")
    f.stitch("front", np.stack([np.zeros(140), np.linspace(-L + .003, -q["neck_front"] - .002, 140)], 1), "ridge")


sweat("gown_judge", "Judge's gown", slot="outer", cloth="flannel", hood=None, band=.016, band_ratio=.97, band_cloth="stiff", rib="flannel", neck_shape="v", neck_front=.150, neck_open=.020, cuff=0, hem_band=0, cords=False, fit="relaxed", ease=.25, length=1.24, hem=2.20, bicep=.48, cuff_width=.62, sleeve_slack=-.010,
      thick=.0012, grid=.0200, extra_finish=_gown, sim=dict(under=None), main=dict(fabric="flannel", color="#151518"), more=dict(facing=dict(fabric="velvet", color="#151518", dye=2)),
      info=dict(tags=["judge", "judge robe", "court", "lawyer", "barrister", "graduation gown", "academic gown", "graduate", "professor", "choir robe", "magistrate"]))


# ---------------------------------------------------------------- jacket of judo and karate with its belt
def _gi(f):
    q = f.G.notes["p"]
    for l in ("cuff_l", "cuff_r"):
        if l in f.G.lines:
            for d in (.012, .022, .032):
                f.along(l, d, "top")


robe("gi_jacket", "Martial arts jacket with belt", who="male", slot="top", cloth="canvas", wrap=.150, vee=.43, fit="relaxed", ease=.20, length=.86, hem_width=1.17, bicep=.47, cuff=.40, sleeve_slack=-.075, waist=-.060, waist_ease=.060, belt=_sash(.043, t=.0048, ends=(.27, .24), region="accent", folds=.0004),
     trim=_border(.050, region="main"), stitch="top", extra_finish=_gi, thick=.0015, grid=.0180, main=dict(fabric="canvas", color="#efede5"), more=dict(accent=dict(fabric="twill", color="#17171a")),
     info=dict(tags=["gi", "karate", "judo", "martial arts", "martial artist", "dojo", "black belt", "sensei", "jiu jitsu", "aikido", "taekwondo", "kung fu", "keikogi", "fighter"]))


# ---------------------------------------------------------------- jersey of basketball players: loose, long, wide armholes
from ..families import top  # noqa: E402

top("jersey_basketball", "Basketball jersey", cloth="heavy_jersey", fit="relaxed", length="shirt", sleeve="none", strap=.070, neck_shape="v", neck_open=.020, neck_front=.115, neck_back=.030, band=.018, arm_band=.018, main=dict(fabric="jersey", color="#2b4a86"),
    info=dict(tags=["basketball", "jersey", "sport", "sleeveless", "team", "singlet", "player", "loose"]))
