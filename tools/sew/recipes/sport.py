"""Working and sports clothes: the high-visibility vest, the skater skirt."""
from __future__ import annotations

import numpy as np

from .. import details as D
from ..families import skirt
from ..outerwear import fronts
from ..robes import robe


# ---------------------------------------------------------------- high-visibility vest
def _across(f, panel, y, h, n=0):
    """Table grid of a band that reaches from side to side of a panel, its lower edge at the height y."""
    Q = f.grids[panel].Q
    rows = np.linspace(y + h, y, 9)
    v = Q[:, Q.shape[1] // 2, 1]
    o = np.argsort(v)
    lo = np.interp(rows, v[o], Q[o, 0, 0]) + (.0114 if panel == "front_l" else .0008)  # the band ends at the tape of the zip
    hi = np.interp(rows, v[o], Q[o, -1, 0]) - (.0114 if panel == "front_r" else .0008)
    n = n or max(8, int((hi - lo).max() / .007))
    k = np.linspace(0, 1, n + 1)
    return np.stack([lo[:, None] * (1 - k) + hi[:, None] * k, np.repeat(rows[:, None], n + 1, 1)], -1)


def _hivis(f):
    k = f.who.H / 1.803
    for l in ("neck", "arm_l", "arm_r", "hem"):
        f.along(l, .0075, "top")
    at = (-.395 * k, -.545 * k)  # two bands all round
    for i, y in enumerate(at):
        for p in ("front_l", "front_r", "back"):
            f.patch(f"band{i}_{p}", p, _across(f, p, y, .050), t=.0011, puff=.0002, region="reflective")
            f.around(f"band{i}_{p}", .0022, "fine", ("bottom", "top"))
    top = {"front": -.090 * k, "back": -.045 * k}
    x0, w = .150 * k, .050  # and over both shoulders
    def braces(m, s):
        for p in ("front_" + s, "back"):
            y1, y0 = top["back" if p == "back" else "front"], at[0] + .050
            n = max(10, int((y1 - y0) / .008))
            K, U = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(-.5, .5, 9), indexing="ij")
            q = np.stack([x0 + U * w, y1 + (y0 - y1) * K], -1)
            f.patch(f"brace_{p}_{s}", p, q if s == "l" else m(q)[:, ::-1], t=.0011, puff=.0002, region="reflective")
            f.around(f"brace_{p}_{s}", .0022, "fine", ("left", "right"))
    fronts(f, braces)
    # open zip: a tape with teeth down each front edge
    for s in ("l", "r"):
        Q = f.grids["front_" + s].Q
        e = Q[:, 0 if s == "l" else -1]
        y = np.linspace(e[:, 1].min() + .004, min(e[:, 1].max(), top["front"] - .11 * k), 90)
        o = np.argsort(e[:, 1])
        x = np.interp(y, e[o, 1], e[o, 0])
        q = np.stack([x + (.0055 if s == "l" else -.0055), y], -1)
        X, N = f.spot("front_" + s, q[:, None])
        X, N = X[:, 0], N[:, 0]
        f.strap("zip_" + s, X + N * .0004, N, .0110, .0009, region="zip")
        f.along("edge_" + s, .0125, "top")


robe("vest_hivis", "High-visibility vest", slot="outer", cloth="poplin", fit="relaxed", ease=.24, wrap=.004, vee=.185, waist_ease=None, belt=None, sleeve="none", shoulder=.415, neck_open=.020, neck_back=.022, length=.690, armhole_low=.045, gap=.0085, least=.014, hem=.016, stitch="top", grid=.0160, thick=.0009,
     placket_stiff=5, part=(.022, .050, .10), sim=dict(under=(.018, 1.10)), extra_finish=_hivis, main=dict(fabric="poplin", color="#e4571b"),
     more=dict(reflective=dict(fabric="satin", color="#b9bdc0"), zip=dict(fabric="plastic", color="#2a2b2e"), thread=dict(fabric="poplin", color="#c9481a")),
     info=dict(gap=.0060, tags=["high visibility vest", "hi-vis vest", "safety vest", "reflective vest", "warning vest", "worker", "road worker", "construction", "builder", "warehouse", "orange", "yellow", "steward", "marshal"]))


# ---------------------------------------------------------------- short flared skirt
skirt("skirt_skater", "Skater skirt", cloth="satin", flare=1.7, length=.330, waistband=.032, hem=.010, thick=.0006, grid=.0140, zip=False, main=dict(fabric="jersey", color="#22242b"),
      info=dict(tags=["skater skirt", "circle skirt", "flared skirt", "short skirt", "mini", "figure skating", "ice skating", "dance", "cheerleader", "tennis", "sport"]))
