"""What the skin needs to know about the hair: where follicles sit and which colour they show."""
from __future__ import annotations

import functools

import numpy as np

from .. import model
from . import color as C
from . import engine as E
from . import facial as X
from . import facial_styles as FS
from . import field as FD
from . import options as O
from . import space as S

sstep = S.sstep


class Points:
    """Points on the skin, with what the hairline and beard functions read. h: template head centimetres."""

    def __init__(self, h, nt=None):
        self.h = np.asarray(h, float)
        self.n = len(self.h)
        self.nt = nt

    @functools.cached_property
    def uv(self):
        return S.chart(self.h)


@functools.lru_cache(maxsize=1)
def _base():
    b = model.base()
    H = S.template()["H"]
    head = np.zeros(b.nv, bool)
    head[np.unique(b.F[b.faces_of("head")])] = True
    head &= (H[:, 1] > -9) & ~b.group("eye_sockets") & ~b.group("mouth_sock")
    i = np.nonzero(head)[0]
    return i, Points(H[i], S.template()["N"][i])


def _scalp(ch, pts):
    """Density of scalp follicles, 0..1. A shaved head keeps the follicles of the person's own hairline."""
    so = O.scalp(ch)
    shaved = so is None
    if shaved:
        so = O.scalp(ch, 1, "shaved")
    st, o = so
    e = FD.edge_distance(FD.hairline(rng=ch.rng("hairline"), lopsided=o["lopsided"], **o["line"]), pts)
    e = e + .24 * S.vnoise(pts.h, .9, 11) + .13 * S.vnoise(pts.h, .28, 12)
    az = np.degrees(np.arctan2(pts.h[:, 0], pts.h[:, 2] - 4.0))
    rho = E.edge_density(e, az, o.get("crisp", 0.0))
    loss, mini = o["loss"](pts)
    rho = rho * (1 - loss) * (.35 + .65 * mini)
    ears = (pts.h[:, 0] ** 2 > 7.3 ** 2) & (pts.h[:, 1] < 10.6) & (pts.h[:, 1] > 3) & (pts.h[:, 2] > -1.5) & (pts.h[:, 2] < 5.2)
    return np.where(ears, 0, rho) * (.55 if shaved else 1.0) * min(o["count"] / 102000, 1.15)


def _brow(ch, pts):
    """How dark the brow is at each point (follicles and hair together)."""
    b = X.brow_params(ch)
    out = np.zeros(pts.n)
    if b["n"] <= 0:
        return out
    t = np.linspace(-.05, 1.0, 60)
    w = np.interp(t, [0, .15, .5, .75, 1], np.array(b["w"]) * .1)
    for side in (1, -1):
        c = X.brow_line(b, t, side)
        near = (np.abs(pts.h[:, 1] - 11.8) < 3) & (pts.h[:, 2] > 8) & (pts.h[:, 0] * side > -.4)
        i = np.nonzero(near)[0]
        d = np.linalg.norm(pts.h[i, None, :2] - c[None, :, :2], axis=2)
        j = d.argmin(1)
        v = d[np.arange(len(i)), j] / np.maximum(w[j], .05)
        out[i] = np.maximum(out[i], sstep(.72, .30, v) * sstep(-.05, .10, t[j]))
    return out * np.clip(b["n"] / 480, .15, 1.2)


def _beard(ch, pts):
    """Beard follicles: the style itself, plus the shadow of what was shaved off."""
    male = float(sstep(.45, .85, ch.sex))
    sp = X.beard_space(pts)
    b = X.beard_params(ch)
    rho = np.zeros(pts.n)
    if b["any"]:
        L, r = X.beard_length(b, sp)
        rho = r * np.clip(b["cover"], 0, 1.1) * (1 - .75 * sstep(.004, .014, L))  # stubble darkens the skin; under a grown beard a dark band would look airbrushed
    if male > 0:
        g = ch.rng("beard", "person").normal(size=4).clip(-1.6, 1.6)
        grow = float(ch.ancestry @ [1.08, .55, 1.0, .85]) * (1 - .55 * np.clip((25 - ch.age) / 7, 0, 1)) * (1 + .10 * g[0]) * male
        sd, n = X.beard_regions(.1 + .25 * g[1], .15 * g[2], 0.0, sp)
        full = X.growth(sd, sp)[0]
        rho = np.maximum(rho, full * grow * (.40 + .38 * ch["beard.shadow"]))
    return np.clip(rho, 0, 1)


def skin_masks(ch, points=None):
    """Per base vertex (or per given surface point (tri vertex ids (n, 3), bary (n, 3))): follicle density 0..1 of scalp, brow and beard."""
    b = model.base()
    if points is None:
        i, pts = _base()
        put = lambda v: np.bincount(i, v, b.nv).astype(np.float32)
    else:
        tri, bary = points
        pts = Points(np.einsum("nk,nkd->nd", bary, S.template()["H"][tri]))
        put = lambda v: np.asarray(v, np.float32)
    return {"scalp": put(np.clip(_scalp(ch, pts), 0, 1)), "brow": put(np.clip(_brow(ch, pts), 0, 1)), "beard": put(_beard(ch, pts))}


def brow_strokes(ch):
    """The eyebrow hairs as lines on the skin, for painting them into a texture: uv (S, K, 2), width in metres (S, K), linear RGB."""
    b = model.base()
    d = X.get(ch, "brows")
    if d is None:
        return np.zeros((0, 2, 2)), np.zeros((0, 2)), seen_mix(X.brow_tones(ch))
    F = E_field(ch)
    P = d["P"][:, ::2]
    tri, bary, _, _ = F.surf.closest(P.reshape(-1, 3).astype(np.float64))
    f = b.faces_of("head", "body")[F.surf.face_of_tri[tri]]
    uvq = b.level(0)["uv_faces"][f]
    q = b.F[f]
    T = F.surf.T[tri]
    k = (q[:, None, :] == T[:, :, None]).argmax(2)
    uv = np.einsum("nk,nkd->nd", bary, b.uv[np.take_along_axis(uvq, k, 1)])
    return uv.reshape(P.shape[0], P.shape[1], 2), 2 * d["R"][:, ::2], seen_mix(X.brow_tones(ch))


def E_field(ch):
    from .build import body

    return body(ch, False)


def seen_mix(t):
    """Average linear RGB of a head of hair with its share of white hairs."""
    g = float(np.clip(t.get("grey", 0), 0, 1))
    return (1 - g) * C.seen(np.asarray(t["sigma"], float)) + g * C.seen(np.array([.012, .018, .034]))


def shade(ch, all=False):
    """Linear RGB of the hair as it shows on skin (follicles, stubble, painted brows)."""
    out = {k: seen_mix(O.tones(ch, p)) for k, p in (("scalp", "hair"), ("beard", "beard"), ("lashes", "lashes"), ("bodyhair", "bodyhair"))}
    out["brow"], out["beard"], out["lashes"] = seen_mix(X.brow_tones(ch)), seen_mix(X.beard_tones(ch)), seen_mix(X.lash_tones(ch))
    return out if all else out["scalp"]
