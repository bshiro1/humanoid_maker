"""Jackets with a zip: hoodies, bombers, track jackets, windbreakers, puffers, biker jackets, parkas. All are families.sweat() with a closed zip on the front and other bands.

The front stays one panel: the zip lies on it as real geometry between two raised edges, so it can also run at an angle."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import blocks, details as D
from .families import RECIPES, both, flip_x, sweat, table
from .finish import shape_grid, turned


# ---------------------------------------------------------------- zips
def middle(f, n=60, collar=True, bottom=.004, x=0.0):
    """Places down the front middle, from the hem band over the front to the top of the collar: list of (panel, table places from low to high)."""
    q, out = f.G.notes["p"], []
    if "hemband" in f.grids:
        b = f.grids["hemband"].Q
        h, c = f.G.panels["hemband"].Q, b.shape[1] - 1
        a = b[0, c // 4, 0] if len(f.G.lines["hem"][0]) == 2 else 0  # the band starts at a side seam, the front is its first half
        out.append(("hemband", np.stack([np.full(12, a + x), np.linspace(h[..., 1].min() + bottom, -.0005, 12)], 1)))
    out.append(("front", np.stack([np.full(n, x), np.linspace(-q["length"] + (.0005 if "hemband" in f.grids else bottom), -q["neck_front"] - .0005, n)], 1)))
    if collar and "collar" in f.grids:
        b = f.G.panels["collar"].Q
        i = f.G.notes["trunk"]["nn"]
        k = (b.shape[1] - 1) / (4 * f.G.notes["trunk"]["nn"])
        out.append(("collar", np.stack([np.full(10, b[0, int(round(i * k)), 0] + x), np.linspace(.0005, b[-1, 0, 1] - bottom, 10)], 1)))
    return out


def lay_zip(f, parts, gap=.0052, width=.0150, lift=.0024, slider=1.0, stitch=.0085, kind="top", lips=.013, pull=.030, teeth=.0052, pitch=.0024):
    """A closed zip on the cloth along parts = [(panel, table places)]: teeth and slider between two folded edges that stand `lift` high."""
    P, N = [], []
    for name, q in parts:
        q = np.asarray(q, float)
        x, n = f.spot(name, q, .0004)
        P.append(x), N.append(n)
        t = np.gradient(q, axis=0)
        t = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]  # to the left of the direction
        for k, s in (("a", 1), ("b", -1)):
            f.lip(f"zip_{k}_{name}_{len(f.grids)}", name, q + s * gap * t, lips, lift, side=s)
            f.stitch(name, q + s * (gap + stitch) * t, kind)
    from scipy.ndimage import gaussian_filter1d

    P, N = np.concatenate(P), np.concatenate(N)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(20, int(s[-1] / .004)))
    P, N = (np.stack([np.interp(u, s, A[:, k]) for k in range(3)], 1) for A in (P, N))
    P, N = gaussian_filter1d(P, 1.5, axis=0, mode="nearest"), gaussian_filter1d(N, 3, axis=0, mode="nearest")
    D.zipper(f, P, N, width=width, slider=slider, pull=pull, teeth=teeth, pitch=pitch)


ZIP = dict(zip=dict(fabric="steel", color="#a9adb2"), zip_tape=dict(fabric="canvas", color="#22252a"))


def zip_pocket(f, panel, a, b, **kw):
    """A pocket closed with a zip from table place a to b (the slider is at b)."""
    lay_zip(f, [(panel, np.linspace(a, b, 24))], **({"gap": .0040, "width": .0110, "lift": .0016, "slider": .97, "stitch": .0050, "kind": "fine", "lips": .008, "pull": .022, "teeth": .0044} | kw))


def fronts(f, fn):
    """Call fn(table places of the wearer's left -> places of this side, 'l' or 'r')."""
    fn(lambda q: np.asarray(q, float), "l"), fn(flip_x, "r")


def slit(f, name, m, s, at, w=.150, h=.022, turn=62, t=.0026, kind="top", panel="front"):
    """Slanted welt pocket. at: middle on the wearer's left."""
    q = turned(shape_grid(w, h), at, turn)
    f.patch(f"{name}_{s}", panel, q if s == "l" else flip_x(q)[:, ::-1], t=t, puff=.0004)
    f.around(f"{name}_{s}", .0022, kind, ("bottom", "right", "left", "top"))


def flap_pocket(f, name, panel, at, w=.150, h=.165, flap=.055, t=.0030, puff=.004, kind="top", button=None, m=None, corner=.010, turn=0.0, pleat=False):
    """Patch pocket with a flap. at: middle of its upper edge. button: function (f, grid name, place)."""
    m = m or (lambda q: q)
    mir = m(np.array([[1.0, 0]]))[0, 0] < 0
    g = lambda q: m(q)[:, ::-1] if mir else m(q)
    x, y = at
    f.patch(name, panel, g(turned(shape_grid(w, h, corner=corner), (x, y), turn)), t=t, mouth="top", puff=puff)
    f.around(name, .0022, kind), f.around(name, .0080, kind)
    if pleat:
        for d in (-.012, .012):
            f.stitch(name, m(np.linspace((x + d, y - h + .002), (x + d, y - .004), 30)), "groove")
    f.patch(name + "_flap", panel, g(turned(shape_grid(w + .008, flap, corner=corner), (x, y + .012), turn)), t=1.1 * t, puff=.0012, lift=puff * .75 + t)
    f.around(name + "_flap", .0022, kind, ("bottom", "right", "left", "top"))
    if button:
        button(f, name + "_flap", m(np.array([x, y - flap + .028])))


# ---------------------------------------------------------------- quilting
def quilt(pitch=.085, height=.017, border=.030, skip=("hemband", "cuffband_l", "cuffband_r"), seed=3, vertical=(), pucker=.0016, phase=.5):
    """Relief of a down jacket for sweat(relief=...): rolls between horizontal seams. height: of one roll, pitch: distance of the seams, border: how far from a seam the filling reaches its full height."""
    seen = {}

    def relief(name, Q):
        if name in skip:
            return None
        Q = np.asarray(Q, float)
        p = pitch * (.62 if name == "collar" else 1)
        b = np.concatenate([Q[0], Q[-1], Q[:, 0], Q[:, -1]])
        if name.startswith("collar"):
            b = np.concatenate([Q[0], Q[-1]])
        d = cKDTree(b).query(Q.reshape(-1, 2))[0].reshape(Q.shape[:2])
        x, y = Q[..., 0], Q[..., 1]
        if name not in seen:
            r = np.random.default_rng(seed + len(seen))
            seen[name] = r.uniform(0, 6.28, (3, 4)), r.uniform(.6, 1.4, (3, 4))
        a, c = seen[name]
        w = sum(np.sin(x * k * c[0, i] + a[0, i] + 3 * y) for i, k in enumerate((14, 31, 57, 90))) / 4  # the filling is not even
        k = np.sin(np.pi * ((y / p + phase) % 1))
        roll = np.maximum(k, 0) ** .55
        t = np.clip(d / border, 0, 1)
        edge = np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1))
        near = np.exp(-(k / .45) ** 2)  # small puckers across the seams, where the thread pulls the cloth together
        wr = sum(np.sin(x * k2 * c[1, i] + a[1, i]) for i, k2 in enumerate((180, 260, 390, 520))) / 2
        return edge * (height * (.12 + roll * (1 + .16 * w)) + pucker * near * wr * roll ** .5) * (.8 if name.startswith("collar") else 1)

    relief.pitch, relief.phase = pitch, phase
    return relief


def quilt_lines(f, relief, panels=("front", "back", "sleeve_l", "sleeve_r"), kind="fine"):
    """The stitches in the seams of quilt()."""
    for n in panels:
        Q = f.G.panels[n].Q
        lo, hi, p = Q[..., 1].min(), Q[..., 1].max(), relief.pitch
        for k in range(int(np.floor(lo / p)) - 1, int(np.ceil(hi / p)) + 2):
            y = (k - relief.phase) * p
            r = np.nonzero((Q[..., 1].min(1) < y - .004) & (Q[..., 1].max(1) > y + .004))[0]
            if lo + .02 < y < hi - .02 and len(r):
                xs = []
                for c in range(Q.shape[1]):
                    a = Q[:, c]
                    if a[:, 1].min() < y < a[:, 1].max():
                        xs.append(np.interp(y, a[:, 1], a[:, 0]))
                if len(xs) > 5 and np.ptp(xs) > .05:
                    x = np.linspace(min(xs) + .003, max(xs) - .003, 120)
                    f.stitch(n, np.stack([x, np.full(120, y)], 1), kind)


# ---------------------------------------------------------------- the family
def zipped(id, label, zip=True, slider=1.0, path=None, zip_kind="top", collar=.045, details=None, more=None, **p):
    """Jackets with a zip. collar: height of a stand collar (ignored with hood=True); path: function (f) -> parts for lay_zip when the zip does not run down the middle; details(f): everything else."""

    def finish(f):
        if zip:
            lay_zip(f, path(f) if path else middle(f), slider=slider, kind=zip_kind)
        if details:
            details(f)

    q = {"slot": "outer", "band": collar, "band_ratio": .96, "cords": False} | p
    return sweat(id, label, extra_finish=finish, more=(ZIP if zip else {}) | (more or {}), **q)


def pocket_line(f):
    """Table place of the usual slanted hand pocket on the wearer's left."""
    return .142, -f.G.notes["p"]["length"] + .115
