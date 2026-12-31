"""Jackets with zips (outerwear.zipped)."""
import numpy as np

from .. import blocks, details as D
from ..families import FOLD, flip_x, kangaroo, drawstrings
from ..finish import shape_grid, turned
from ..outerwear import flap_pocket, fronts, lay_zip, middle, pocket_line, quilt, quilt_lines, slit, zip_pocket, zipped


# ---- hoodie with a zip
def _split_pocket(f):
    L = f.G.notes["p"]["length"]

    def one(m, s):
        y, v = np.linspace(0, .175, 17), np.linspace(0, 1, 15)
        out = .165 + (.105 - .165) * np.clip((y - .050) / .125, 0, 1) ** .85
        q = np.stack([.016 + (out[:, None] - .016) * v[None], np.broadcast_to((-L + .004 + y)[:, None], (17, 15))], -1)
        q = m(q) if s == "l" else m(q)[:, ::-1]
        n = f"pocket_{s}"
        f.patch(n, "front", q, t=.0026, puff=.0026)
        f.around(n, .0030, "cover", ("bottom", "right", "top", "left"))
        o = q[:, -1 if s == "l" else 0]
        f.stitch(n, o[y >= .049] + [-.018 if s == "l" else .018, 0], "cover")

    fronts(f, one)
    drawstrings(f)


zipped("hoodie_zip", "Zip hoodie", who="male", cloth="fleece", slot="mid", hood=True, zip_kind="cover", details=_split_pocket, main=dict(fabric="fleece", color="#3d4a3c"), more=dict(cord=dict(fabric="canvas", color="#d9d4c8"), metal=dict(fabric="steel", color="#b9bcc0")), info=dict(tags=["hoodie", "zip hoodie", "sweat jacket", "casual", "hooded", "streetwear", "zipper"]))


# ---- bomber
def _bomber(f):
    x, y = pocket_line(f)
    fronts(f, lambda m, s: slit(f, "welt", m, s, (x, y), w=.155, h=.024, turn=66, t=.0030))
    q = f.G.panels["sleeve_l"].Q
    a = np.array([.045, q[..., 1].max() - .205])
    f.patch("arm_pocket", "sleeve_l", shape_grid(.105, .120, corner=.006) + a - [0, .03], t=.0026, puff=.0014)
    f.around("arm_pocket", .0022, "top", ("bottom", "right", "left", "top"))
    zip_pocket(f, "arm_pocket", a + [-.034, -.050], a + [.036, -.050])


zipped("bomber_jacket", "Bomber jacket", who="male", cloth="padded", fit="relaxed", ease=.20, length="hip", collar=.048, band_ratio=.90, details=_bomber, rib="rib_knit", cuff=.065, hem_band=.065, hem_ratio=.84, thick=.0022, gap=.006, least=.010,
       main=dict(fabric="nylon", color="#4a5140"), more=dict(thread=dict(fabric="poplin", color="#3d4335")), info=dict(tags=["bomber", "flight jacket", "aviator", "jacket", "streetwear", "casual", "zip"]))


# ---- track jacket
def _track(f):
    for s, m in (("l", 1), ("r", -1)):
        q = f.G.panels["sleeve_" + s].Q
        top, low = q[..., 1].max() - .012, q[..., 1].min() + .004
        for k, (c, w) in enumerate(((0.0, .030), (.030, .008))):
            y = np.linspace(low, top - (.004 * k), 70)
            g = np.stack([(c * m + np.array([-w / 2, 0, w / 2]))[None].repeat(70, 0), y[:, None].repeat(3, 1)], -1)
            f.patch(f"stripe{k}_{s}", "sleeve_" + s, g, t=.0019, region="stripe")
            f.around(f"stripe{k}_{s}", .0014, "fine", ("right", "left"))
    x, y = pocket_line(f)
    fronts(f, lambda m, s: zip_pocket(f, "front", m([x - .030, y - .065]), m([x + .012, y + .070])))


zipped("track_jacket", "Track jacket", who="male", cloth="heavy_jersey", fit="regular", ease=.13, length="hip", collar=.055, band_ratio=.97, details=_track, rib="rib_fine", cuff=.045, hem_band=.045, hem_ratio=.90, thick=.0014,
       main=dict(fabric="stretch", color="#27365a"), more=dict(stripe=dict(fabric="jersey", color="#e9e7e0")), info=dict(tags=["track jacket", "tracksuit", "sport", "training", "retro", "gym", "zip"]))


# ---- windbreaker
def _wind(f):
    x, y = pocket_line(f)
    fronts(f, lambda m, s: zip_pocket(f, "front", m([x - .022, y - .070]), m([x + .012, y + .070])))
    for n, d in (("front", -.155), ("back", -.155)):  # yoke seam
        Q = f.G.panels[n].Q
        k = np.array([np.interp(d, Q[:, i, 1], Q[:, i, 0]) for i in (0, -1)])
        z = np.stack([np.linspace(*k, 90), np.full(90, d)], 1)
        f.stitch(n, z, "ridge"), f.stitch(n, z - [0, .003], "fine")
    drawstrings(f, long=.13)


def _wind_colours(G, q):
    for s in "lr":
        G.panels["sleeve_" + s].region = "accent"
        G.panels["hood_" + s].region = "accent"


zipped("windbreaker", "Windbreaker", who="male", cloth="nylon", fit="relaxed", ease=.21, length="hip", hood=True, extra_build=_wind_colours, details=_wind, rib="ripstop", trim_cloth="nylon", cuff=.030, hem_band=.032, cuff_ratio=.62, hem_ratio=.86, thick=.0008,
       main=dict(fabric="ripstop", color="#c9cdc9"), more=dict(accent=dict(fabric="ripstop", color="#27565c", dye=2), cord=dict(fabric="canvas", color="#23262b"), metal=dict(fabric="steel", color="#50555b")), info=dict(tags=["windbreaker", "rain jacket", "outdoor", "running", "hooded", "nylon", "sport"]))


# ---- puffer
_Q = quilt(pitch=.092, height=.020)


def _puffer(f):
    quilt_lines(f, _Q)
    x, y = pocket_line(f)
    fronts(f, lambda m, s: zip_pocket(f, "front", m([x - .010, y - .060]), m([x + .010, y + .070])))


zipped("puffer_jacket", "Puffer jacket", who="male", cloth="padded", fit="relaxed", ease=.20, length="hip", collar=.066, band_ratio=1.0, relief=_Q, details=_puffer, rib="nylon", trim_cloth="padded", cuff=.030, hem_band=.032, cuff_ratio=.80, hem_ratio=.88, thick=.0012, gap=.007, least=.011,
       main=dict(fabric="nylon", color="#23282f"), info=dict(tags=["puffer", "down jacket", "quilted", "winter", "padded", "warm", "streetwear"]))


# ---- puffer vest: the same quilt without sleeves, the armholes bound with a narrow elastic edge
_QV = quilt(pitch=.088, height=.018, skip=("hemband", "armband_l", "armband_r"), seed=8)


def _arm_bands(G, q):
    for k in "lr":
        blocks.band(G, f"armband_{k}", f"arm_{k}", .015, .0110, ratio=.93, stiff=5, cloth="nylon", region="rib", thick=.0024)


def _puffer_vest(f):
    for k in "lr":
        f.hem(f"armband_{k}", FOLD, t=.0024)
    quilt_lines(f, _QV, ("front", "back"))
    x, y = pocket_line(f)
    fronts(f, lambda m, s: zip_pocket(f, "front", m([x - .010, y - .060]), m([x + .010, y + .065])))


zipped("vest_puffer", "Puffer vest", who="male", slot="mid", cloth="padded", fit="regular", ease=.16, sleeve="none", cuff=0, length="hip", collar=.062, band_ratio=1.0, relief=_QV, extra_build=_arm_bands, details=_puffer_vest, rib="nylon", trim_cloth="padded", hem_band=.030,
       hem_ratio=.92, thick=.0012, gap=.007, least=.010, main=dict(fabric="nylon", color="#2f3a4a"), info=dict(tags=["puffer vest", "body warmer", "gilet", "down vest", "quilted", "winter", "padded", "warm", "outdoor", "streetwear", "casual"]))


# ---- biker jacket: the zip runs at an angle from the hem to the collar
def _biker_path(f):
    q = f.G.notes["p"]
    L, n = q["length"], q["neck_front"]
    t = np.linspace(0, 1, 70)
    x = -.012 + (.105 + .012) * np.clip((t - .10) / .72, 0, 1) ** 1.25
    y = -L + .004 + t * (L - .045 - .004)
    x = np.minimum(x, .105)
    return [("front", np.stack([x, y], 1))]


def _biker(f):
    L = f.G.notes["p"]["length"]
    fronts(f, lambda m, s: zip_pocket(f, "front", m([.100, -L + .070]), m([.150, -L + .190])))
    zip_pocket(f, "front", [-.150, -.285], [-.055, -.262])
    for s, m in (("l", 1), ("r", -1)):  # shoulder panels with ridges, zip at the wrist
        Q = f.G.panels["sleeve_" + s].Q
        lo, hi = Q[..., 1].min(), Q[..., 1].max()
        zip_pocket(f, "sleeve_" + s, [-m * .055, lo + .012], [-m * .055, lo + .115])
        for k in range(7):
            y = hi - .055 - .011 * k
            f.stitch("sleeve_" + s, np.stack([np.linspace(-.060, .060, 40), np.full(40, y)], 1), "ridge")
    for n, d in (("back", -.135),):
        Q = f.G.panels[n].Q
        k = np.array([np.interp(d, Q[:, i, 1], Q[:, i, 0]) for i in (0, -1)])
        z = np.stack([np.linspace(*k, 90), np.full(90, d)], 1)
        f.stitch(n, z, "ridge"), f.stitch(n, z - [0, .003], "top")
        for x in (-.105, .105):
            y = np.linspace(-L + .004, d - .002, 80)
            f.stitch(n, np.stack([x + np.sign(x) * .035 * ((y - y[0]) / (y[-1] - y[0])) ** 2, y], 1), "ridge")
    D.tack(f, "collar", (f.G.panels["collar"].Q[0, 0, 0] * 0 + f.G.panels["collar"].Q[0, f.G.panels["collar"].Q.shape[1] // 4 - 2, 0], .020), d=.013, lift=.0004)


zipped("leather_jacket", "Biker jacket", who="male", cloth="leather", fit="regular", ease=.15, length="waist", collar=.045, band_ratio=.98, path=_biker_path, details=_biker, rib="leather_grain", band_cloth="leather", cuff=0, hem_band=0, hem=.985, thick=.0016, gap=.006, least=.010, cap=.110,
       main=dict(fabric="leather_grain", color="#1d1b1b"), more=dict(metal=dict(fabric="steel", color="#b4b8bd")), info=dict(tags=["leather jacket", "biker jacket", "motorcycle", "rock", "punk", "zip", "jacket"]))


# ---- parka
def _parka(f):
    L = f.G.notes["p"]["length"]
    snap = lambda f, n, at: D.button(f, n, at, d=.0170, t=.0034, lift=.0010)
    for s, m in (("l", lambda q: np.asarray(q, float)), ("r", flip_x)):
        flap_pocket(f, "pocket_" + s, "front", (.150, -L + .335), w=.180, h=.200, flap=.066, t=.0030, puff=.0050, m=m, corner=.012, button=snap)
        flap_pocket(f, "chest_" + s, "front", (.115, -.225), w=.125, h=.135, flap=.050, t=.0026, puff=.0020, m=m, corner=.010, button=snap)
    for n in ("front", "back"):  # tunnel of the cord at the waist
        Q = f.G.panels[n].Q
        for d in (-.455, -.480):
            k = np.array([np.interp(d, Q[:, i, 1], Q[:, i, 0]) for i in (0, -1)])
            f.stitch(n, np.stack([np.linspace(*k, 110), np.full(110, d)], 1), "top")
    drawstrings(f, long=.16)


zipped("parka", "Parka", who="male", cloth="canvas", fit="relaxed", ease=.20, length="thigh", hood=True, details=_parka, rib="twill", cuff=0, hem_band=0, hem=1.26, shape=[(.47, 1.13)], thick=.0016, gap=.006, least=.010, grid=.0178,
       main=dict(fabric="twill", color="#5a5a45"), more=dict(cord=dict(fabric="canvas", color="#2c2b26"), metal=dict(fabric="brass", color="#7d6a45"), buttons=dict(fabric="plastic", color="#2e2c25"), thread=dict(fabric="poplin", color="#45432f")),
       info=dict(tags=["parka", "winter coat", "hooded", "military", "outdoor", "warm", "coat", "pockets"]))
