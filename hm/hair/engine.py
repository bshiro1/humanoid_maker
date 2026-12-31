"""Turns a style description into strands. See styles.py for the table and what each word means."""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from . import field as FD
from . import kernels as K
from . import space as S
from . import tuck

sstep = S.sstep

# ---------------------------------------------------------------- named places on the scalp: azimuth from the front, elevation
PLACES = dict(front=(0, 40), front2=(26, 40), corner=(47, 34), temple=(62, 18), burn=(76, -10), side=(92, 24), side_hi=(86, 50), ear=(100, 6), behind=(125, -8), mid=(0, 66), top=(0, 88), crown=(180, 60), back_hi=(140, 42), back_side=(132, 14),
              back=(180, 22), occ=(180, -8), nape=(180, -36), nape_side=(150, -30))
GROUP = dict(front="front", front2="front", corner="corner", temple="side", burn="burn", side="side", side_hi="upper", ear="side", behind="nape", mid="top", top="top", crown="crown", back_hi="upper", back_side="back", back="back", occ="back", nape="nape", nape_side="nape")
FALLBACK = dict(corner="front", upper="top", crown="top", burn="side", nape="back")
_AZ = np.array(list(PLACES.values()), float)
_X = S.direction(_AZ[:, 0], _AZ[:, 1]) * 9.5  # as points on a sphere of head size
_XM = np.concatenate([_X, _X[_AZ[:, 0] % 180 != 0] * [-1, 1, 1]])
_MIRROR = np.r_[np.arange(len(_X)), np.nonzero(_AZ[:, 0] % 180 != 0)[0]]


def _sphere(h):
    return S.nrm(np.asarray(h) - S.CENTRE) * 9.5


def place_values(m):
    """{'all': 60, 'front': 90, 'crown': 30} -> one value per named place."""
    if not isinstance(m, dict):
        m = {"all": m}
    out = []
    for n in PLACES:
        g = GROUP[n]
        v = m.get(n, m.get(g))
        while v is None and g in FALLBACK:
            g = FALLBACK[g]
            v = m.get(g)
        out.append(m.get("all", 0) if v is None else v)
    return np.array(out, float)


def scalp_map(m, h, radius=3.2):
    """Smooth value for each root from values at named places."""
    v = place_values(m)
    if np.ptp(v) < 1e-9:
        return np.full(len(h), v[0])
    return S.blend(_XM, v[_MIRROR], _sphere(h), radius)


# ---------------------------------------------------------------- combing directions at the named places (left half; x points away from the centre)
_D = lambda **k: k
FLOWS = {
    "natural": _D(front=(.1, -.1, 1), front2=(.25, -.15, 1), corner=(.3, -.55, .75), temple=(0, -.8, .5), burn=(0, -1, .05), side=(0, -.9, .35), side_hi=(.55, -.5, .6), ear=(0, -1, -.15), behind=(0, -1, -.3), mid=(.05, 0, 1), top=(.1, 0, 1), crown=(.2, -.6, -.5),
                  back_hi=(.3, -1, -.2), back_side=(0, -1, -.1), back=(0, -1, 0), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(-.12, -1, 0)),
    "back": _D(front=(.03, .35, -1), front2=(.06, .2, -1), corner=(0, .05, -1), temple=(0, -.15, -1), burn=(0, -.7, -.7), side=(0, -.35, -1), side_hi=(0, -.1, -1), ear=(0, -.45, -1), behind=(-.2, -.9, -.5), mid=(0, 0, -1), top=(0, 0, -1), crown=(0, -.6, -1),
               back_hi=(-.25, -.8, -.5), back_side=(-.4, -.8, -.4), back=(0, -1, -.1), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(-.3, -1, 0)),
    "fall": _D(front=(1, .0, -.10), front2=(.75, -.55, -.12), corner=(.16, -1, -.18), temple=(.05, -1, -.22), burn=(0, -1, -.15), side=(.05, -1, -.1), side_hi=(.32, -1, -.08), ear=(0, -1, 0), behind=(0, -1, 0), mid=(1, -.05, -.18), top=(1, -.05, -.32), crown=(.55, -.5, -.8),
               back_hi=(.4, -1, -.3), back_side=(.08, -1, 0), back=(.05, -1, 0), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(0, -1, 0)),
    "side": _D(front=(.95, .25, -.45), front2=(.8, .05, -.65), corner=(.35, -.35, -.85), temple=(.05, -.6, -.8), burn=(0, -1, -.3), side=(.05, -.75, -.7), side_hi=(.35, -.60, -.55), ear=(0, -.8, -.7), behind=(-.1, -1, -.3), mid=(.95, 0, -.45), top=(.8, 0, -.6),
               crown=(.35, -.6, -.75), back_hi=(.15, -1, -.35), back_side=(-.1, -1, -.15), back=(0, -1, 0), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(-.15, -1, 0)),
    "up": _D(front=(-.05, 1, -.15), front2=(-.35, 1, -.2), corner=(-.5, .8, -.3), temple=(-.2, .7, -.6), burn=(0, -.6, -.6), side=(-.1, .7, -.6), side_hi=(-.8, .6, -.35), ear=(0, -.2, -1), behind=(0, -.8, -.6), mid=(-.1, .5, -.5), top=(-.1, .5, -.5), crown=(-.1, .2, -1),
             back_hi=(-.6, .3, -.7), back_side=(-.5, -.3, -.6), back=(0, -.6, -.5), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(-.2, -1, 0)),
    "out": _D(front=(0, .6, .8), front2=(.3, .55, .75), corner=(.6, .4, .6), temple=(1, .2, .3), burn=(1, -.4, 0), side=(1, .15, 0), side_hi=(.7, .7, 0), ear=(1, -.1, -.1), behind=(.8, -.3, -.5), mid=(0, 1, .2), top=(0, 1, 0), crown=(0, .7, -.7), back_hi=(.45, .5, -.7),
              back_side=(.6, .1, -.8), back=(0, .2, -1), occ=(0, -.1, -1), nape=(0, -.5, -1), nape_side=(.3, -.5, -.8)),
    "fringe": _D(front=(.05, -.25, 1), front2=(.18, -.3, 1), corner=(.3, -.7, .6), temple=(0, -1, .3), mid=(.02, 0, 1), top=(.02, 0, 1), side_hi=(.3, -.5, .8), side=(0, -1, .2), crown=(0, 0, 1), burn=(0, -1, .1), ear=(0, -1, 0), behind=(0, -1, 0), back_hi=(0, -1, 0),
                 back_side=(0, -1, 0), back=(0, -1, 0), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(0, -1, 0)),
    "curtain": _D(front=(.75, -.10, .75), front2=(.62, -.70, .38), corner=(.15, -1, .12), temple=(.15, -1, 0), mid=(.55, 0, .9), top=(.5, 0, .9), side_hi=(.30, -1, .10), side=(.1, -1, 0), crown=(.3, 0, .9), burn=(0, -1, 0), ear=(0, -1, 0), behind=(0, -1, 0),
                  back_hi=(.1, -1, 0), back_side=(0, -1, 0), back=(0, -1, 0), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(0, -1, 0)),
    "sweep": _D(front=(1, -.30, .55), front2=(.85, -.62, .3), corner=(.22, -1, .05), temple=(.1, -1, -.1), mid=(.9, 0, .6), top=(.85, 0, .6), side_hi=(.40, -.9, .1), side=(.1, -1, 0), crown=(.6, 0, .5), burn=(0, -1, 0), ear=(0, -1, 0), behind=(0, -1, 0),
                back_hi=(.1, -1, 0), back_side=(0, -1, 0), back=(0, -1, 0), occ=(0, -1, 0), nape=(0, -1, 0), nape_side=(0, -1, 0)),
}
CROSSING = {"fall", "side", "curtain", "sweep"}  # hair keeps going the same way when it crosses the middle of the head
GO, GI, GN = np.array([-15.0, -14.0, -15.0]), 1 / .9, (34, 45, 39)  # combing grid: origin in head centimetres, 1 / step, size


def comb_grid(flow, edits=None, whorl=1.0, radius=3.4, spin=1.0):
    """The combing directions of a flow as a grid over the head. Written for hair on the left of the parting."""
    base = FLOWS[flow]
    v = S.nrm(np.array([(edits or {}).get(n, base[n]) for n in PLACES], float))
    side = _MIRROR[len(_X):]
    vm = v[side] * [-1, 1, 1]
    if flow in CROSSING:
        up = _AZ[side, 1] > 33
        vm[up] = v[side][up] * [1, 0, 1] - [0, .35, 0] * (_AZ[side, 1][up, None] < 60)
    vv = np.concatenate([v, vm])
    ax = [GO[k] + np.arange(GN[k]) / GI for k in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    q = _sphere(X)
    g = S.nrm(S.blend(_XM, vv, q, radius))
    if flow == "out":  # straight away from the head
        g = S.nrm(X - [0, 11.5, 2.5])
    if whorl:
        c = S.direction(184, 63) * 9.5
        d = q - c
        w = (.92 * whorl * np.exp(-(d ** 2).sum(1) / (2 * 2.3 ** 2)))[:, None]
        n = q / 9.5
        t = S.nrm(d - (d * n).sum(1, keepdims=True) * n)
        g = S.nrm(g * (1 - w) + w * (.55 * t + spin * .85 * np.cross(n, t)))
    low = sstep(-4, -10, X[:, 1])[:, None]  # below the head everything just hangs
    g = S.nrm(g * (1 - low) + low * [0, -1, 0])
    return np.concatenate([g, np.ones((len(g), 1))], 1).reshape(*GN, 4).astype(np.float32)


@dataclasses.dataclass
class Hair:
    """Strands plus what later steps want to know about them."""

    P: np.ndarray  # (N, K, 3)
    R: np.ndarray  # (N, K) metres
    L: np.ndarray  # (N,) length in metres
    unit: np.ndarray  # (N,) index into the scalp pool
    lock: np.ndarray  # (N,) which big lock it belongs to
    kind: np.ndarray  # (N,) 0 normal, 1 baby hair, 2 flyaway
    side: np.ndarray  # (N,) -1 / 1 which side of the parting
    order: np.ndarray  # (N,) 0..1 depth order: 1 = lies on top
    meta: dict


# ---------------------------------------------------------------- roots
def pick_roots(ch, F, st, o, rng):
    """Choose follicles: density, hairline, thinning, parting. Returns one row per hair."""
    pl = FD.pool("scalp")
    hl = dict(o["line"])
    e = FD.edge_distance(FD.hairline(rng=ch.rng("hairline"), lopsided=o["lopsided"], **hl), pl)
    crisp = o.get("crisp", 0.0)  # 1 = lined up by a barber
    e = e + (1 - .6 * crisp) * (.24 * S.vnoise(pl.h, .9, 11) + .15 * S.vnoise(pl.h, .28, 12) + .09 * S.vnoise(pl.h, .1, 13))
    az = np.degrees(np.arctan2(pl.h[:, 0], pl.h[:, 2] - 4.0))
    rho = edge_density(e, az, max(crisp, {3: .55, 4: .8}.get(o["tier"], 0.0)))  # few wide cards cannot show single hairs in front: their hairline is closed
    fine = sstep(0, 1.1 - .6 * crisp, e)  # 0 at the very edge: finer, shorter hair
    loss, mini = o["loss"](pl)  # share of hair that fell out, share of thickness that is left
    rho *= 1 - loss
    if o["part"] is not None:  # hair lies away from the parting: a little denser there, as it looks in life
        rho = rho * (1 + (1.3 if o["tier"] == 1 else 2.1) * np.exp(-(part_distance(o["part"], pl.h) / .60) ** 2) * (loss < .3))
    if st.get("half"):  # the same along the line between the two halves
        rho = rho * (1 + 1.7 * np.exp(-((pl.h[:, 1] - 14.4 - .10 * pl.h[:, 2]) / 1.0) ** 2) * (loss < .3))
    rho = rho * (1 + .5 * np.exp(-((pl.h - [0, 19.6, -1.6]) ** 2).sum(1) / 5.0) * (loss < .3))
    n_unit = o["count"] / 2.12 / 600.0  # units per square centimetre inside the hairline (about 600 cm2)
    want = rho * n_unit / pl.per_cm2
    U = rng.random((pl.n, 4))
    keep = pl.rank < want
    for q in range(o.get("lines", 0)):
        y = 14.2 - 1.15 * q + .16 * (pl.h[:, 2] - 4) * (1 if q % 2 == 0 else .4) + .25 * np.sin(pl.h[:, 2] * .5)
        keep &= ~((np.abs(pl.h[:, 1] - y) < .115) & (pl.h[:, 0] > 0) & (pl.h[:, 2] > -2.5) & (pl.h[:, 2] < 7.5 - q))
    fuzz = (e > -1.0) & (e < .5) & (U[:, 3] < .17 * sstep(-1.0, .2, e)) & (np.abs(az) < 100) & ~keep  # tiny hairs in front of the hairline
    if o.get("cells") is None and st.get("part") and o["part"] is not None:
        pd = part_distance(o["part"], pl.h)
        fr = st.get("fringe") if o["fringe"] is None else o["fringe"]
        if fr and fr.get("flow", "fringe") not in CROSSING:
            pd = np.where((e < fr.get("depth", 3.6)) & (pl.h[:, 2] > 4.5), 9.0, pd)
        keep &= pd > o["part"]["gap"] * (.62 if o["tier"] == 1 else 1) * (.25 + .50 * (1 + S.vnoise(pl.h, 1.0, 21)) + .22 * S.vnoise(pl.h, .35, 22)) * (.25 + 1.25 * U[:, 2])  # a millimetre or two, now wider, now narrower
    i = np.nonzero(keep | fuzz)[0]
    c = 1 + np.searchsorted([.18, .72, .96], U[i, 0])
    c = np.where((e[i] < .45) | fuzz[i], 1, c)
    over = np.maximum(want[i], 1)  # denser than the pool allows: more hairs per follicle
    c = np.maximum(1, np.floor(c * over + U[i, 1]).astype(int)) if over.max() > 1 else c
    unit = np.repeat(i, c)
    p, n = pl.on(F.V, F.N, unit)
    r = rng.normal(size=(len(unit), 3))
    r = S.nrm(r - (r * n).sum(1, keepdims=True) * n) * (.00022 * np.sqrt(rng.random(len(unit))) * (np.repeat(c, c) > 1))[:, None]
    return dict(unit=unit, p=p + r - n * .0004, n=n, h=pl.h[unit], e=e[unit], az=az[unit], fine=fine[unit], mini=mini[unit], fuzz=fuzz[unit], rank=pl.rank[unit])


def edge_density(e, az, crisp=0.0):
    """Share of the full density e centimetres inside the hairline. In front single hairs come first and the rest builds up over a centimetre;
    at the sides and the nape it is quicker."""
    front = (1 - sstep(62, 98, np.abs(az))) * (1 - .85 * crisp)
    return sstep(-.13, .62 + .56 * front - .22 * crisp, e) ** (.85 + .80 * front)


def part_line(part, z):
    """x of the parting (cm) at depth z (front 11.5 .. crown -3)."""
    t = np.clip((11.5 - z) / max(11.5 - part["end"], 1e-3), 0, 1)
    x = part["x"] + (part["x2"] - part["x"]) * t
    a = part.get("wander", 0.0)  # a careless hand: the line drifts, without any rhythm
    if a:
        x = x + a * (.62 * np.sin(z * .83 + .6) + .38 * np.sin(z * 1.71 + 2.1) + .22 * np.sin(z * 2.93 + 4.0))
    if part.get("zigzag"):
        x = x + part["zigzag"] * (2 * np.abs(((z / part.get("zig", 1.6)) % 1) * 2 - 1) - 1)
    return x + .07 * np.sin(z * 1.3 + 1.0) + .04 * np.sin(z * 4.1) + .022 * np.sin(z * 9.7 + 2.0)


def part_distance(part, h):
    d = np.abs(h[:, 0] - part_line(part, h[:, 2]))
    return np.where((h[:, 2] > part["end"]) & (h[:, 1] > 13), d, np.maximum(d, 0) + 9 * sstep(part["end"], part["end"] - 1.5, h[:, 2]) + 9 * (h[:, 1] <= 13))


def part_side(part, h, rnd):
    """+1 for hair that goes to the left of the parting, -1 right. Mixed behind its end."""
    d = h[:, 0] - part_line(part, h[:, 2])
    past = sstep(part["end"] + .3, part["end"] - 5, h[:, 2])
    soft = .16 + 4.2 * past  # a few hairs cross over
    go = 1 / (1 + np.exp(np.clip(-d / soft * 3, -40, 40)))
    k = .07 * np.exp(-(d / .35) ** 2)
    return np.where(rnd < go * (1 - 2 * k) + k, 1.0, -1.0)


def locks(h, side, spacing, jitter, seed, first, squash=None):
    """Group hairs into locks of about `spacing` cm. first: index of the first hair of each follicle in pool order. Returns lock index per hair and
    the hair in the middle of each lock."""
    area = 600.0
    m = int(np.clip(area / (spacing ** 2 * .80), 8, len(first)))
    c = first[:m]
    key = h + jitter * spacing * S.vnoise(h, spacing * 1.7, seed, 3)
    if squash is not None:
        key = key * squash
    key = np.c_[key, side * 4.0]
    g = cKDTree(key[c]).query(key, workers=4)[1]
    return g, c[g]


def small_free(own):
    return not own["baby"].all()


# ---------------------------------------------------------------- free hair
def free(ch, F, st, o, rng, r=None, small=None):
    """Loose hair: combed, falling, waved, clumped, cut. r: only these roots; small: which of them are baby hair (default: decided here)."""
    r = pick_roots(ch, F, st, o, rng) if r is None else r
    p, n, h, e = r["p"], r["n"], r["h"], r["e"]
    N = len(p)
    order0 = np.argsort(r["rank"], kind="stable")
    first = order0[np.unique(r["unit"][order0], return_index=True)[1]]
    first = first[np.argsort(r["rank"][first], kind="stable")]
    U = rng.random((N, 8))
    grown = U[:, 2] < st.get("short_hairs", .05)
    baby = (U[:, 4] < .62 * o["baby"] * (1 - sstep(.05, .95, e)) * (np.abs(r["az"]) < 105)) & ~r["fuzz"] if small is None else small & ~r["fuzz"]
    for ok in ((e > .25) & ~r["fuzz"] & ~grown & ~baby, ~r["fuzz"] & ~grown, ~r["fuzz"]):  # locks form around strong, full-length hairs
        if ok[first].sum() > 20:
            first = first[ok[first]]
            break
    part = o["part"]
    side = part_side(part, h, U[:, 0]) if part else np.where(h[:, 0] >= 0, 1.0, -1.0) * 0 + 1.0
    # ---- groups: which combing grid each hair follows
    grids = [comb_grid(st["flow"], st.get("comb"), o["whorl"], spin=o["spin"])]
    gi = np.zeros(N)
    fr = st.get("fringe") if o["fringe"] is None else o["fringe"]
    in_fr = np.zeros(N, bool)
    if fr:
        w = fr.get("width", 4.6)
        x0 = fr.get("x", 0.0)
        square = 1.5 if fr.get("hem") and fr.get("soft", .35) <= .42 else 0.0  # cut along a line: nearly as thick at the temples as in the middle, or the skin shows through its ends
        reach = fr.get("depth", 3.6) * np.sqrt(np.clip(1 - np.abs((h[:, 0] - x0) / w) ** (2 + square), 0, 1))
        in_fr = (e + .25 * S.vnoise(h, 1.2, 31) < reach) & (h[:, 1] > 13.5) & (h[:, 2] > 4.5)
        grids.append(comb_grid(fr.get("flow", "fringe"), fr.get("comb"), 0))
        gi[in_fr] = 1
        fs = fr.get("side", 0) if fr.get("flow", "fringe") in CROSSING else 1
        side = np.where(in_fr, np.where(h[:, 0] > x0 + .6 * (U[:, 1] - .5), 1.0, -1.0) if fs == 0 else float(fs), side)
    if o["tuck"]:  # hair in front of the ear goes back over it
        grids.append(comb_grid(st["flow"], dict(st.get("comb") or {}, corner=(.15, -.30, -1), temple=(0, -.12, -1), burn=(0, .45, -1), side=(0, -.40, -1), ear=(-.10, -.55, -.8), behind=(-.05, -1, .02), side_hi=(.45, -.55, -.8)), o["whorl"], spin=o["spin"]))
        ear_side = side if part else np.where(h[:, 0] >= 0, 1.0, -1.0)
        gi[np.isin(ear_side, o["tuck"]) & ~in_fr & (h[:, 2] > -1)] = len(grids) - 1
    # ---- length
    L = scalp_map(st["len"], h, st.get("len_blend", 3.0)) * .001
    L = np.where(in_fr, fr["len"] * .001 * (1.35 if fr.get("hem") and fr.get("soft", .35) <= .42 else 1.0), L) if fr and fr.get("len") else L  # for a straight cut all hairs have to reach the line, also those from the back: locks that ended above it were steps in the fringe
    fade = o["fade"]
    if fade:
        y = h[:, 1] - fade.get("drop", 0) * sstep(3, -5, h[:, 2]) * -1 - fade.get("rise", 0) * sstep(4, 9, h[:, 2])
        a = sstep(fade["lo"], fade["hi"], y + .25 * S.vnoise(h, 1.5, 33))
        L = fade["mm"] * .001 * (1 - a) + np.where(L > 0, L, 0) * a if not fade.get("hard") else np.where(y > fade["hi"], L, fade["mm"] * .001 + (fade.get("mm2", 3) - fade["mm"]) * .001 * a)
    if st.get("strip"):  # mohawk family: only a strip is long
        s0 = st["strip"]
        a = sstep(s0["w"] + s0.get("soft", .25), s0["w"] - s0.get("soft", .25), np.abs(h[:, 0]) + .12 * S.vnoise(h, .5, 34) + s0.get("taper", 0) * np.maximum(4 - h[:, 2], 0) * .1) * sstep(s0.get("low", 3) - .5, s0.get("low", 3) + .5, h[:, 1])
        L = L * a + s0["mm"] * .001 * (1 - a)
    if st.get("short_side") and part:  # the narrow side of the parting is clipped
        L = np.where(side == (1.0 if part["x"] >= 0 else -1.0), np.minimum(L, st["short_side"] * .001), L)
    L = L * o["length"] ** (.35 + .65 * sstep(.006, .035, L))
    spacing = st["clumps"][0][0] * .1 * o["clump_size"] if st["clumps"] else 1.1
    g1, c1 = locks(h, side + 2 * in_fr, spacing, .45, 41, first)
    UL = rng.random((N, 8))[c1]  # one set of random numbers per lock
    lv, hv = st.get("lock_var", .16), st.get("len_var", .09)
    L = L * (1 + lv * (UL[:, 0] * 2 - 1.15)) * (1 + hv * rng.normal(0, .6, N).clip(-1.6, 1.4))
    L = np.where(grown, L * (.35 + .6 * U[:, 3]), L)  # hairs that broke or are still growing
    who = None
    if o["tuck"]:
        who, wisp, bare = tuck.choose(F, o, ear_side, h, np.where(grown, .3, L), e, in_fr, UL, U)
        who, bare = np.where(baby | r["fuzz"], 0, who), bare & ~baby & ~r["fuzz"]
        L = np.where(wisp, np.minimum(L, .006 + .034 * U[:, 5] ** 1.7), L)
        gi[(who == 0) & ~bare & ~in_fr] = 0
    long_ = L > .02
    pdist = np.where(in_fr, 9.0, part_distance(part, h)) if part else np.full(N, 9.0)
    halo = (U[:, 2] > 1 - .010 * (.3 + 1.7 * o["halo"]) * sstep(.05, .14, L) - .018 * np.exp(-(pdist / .22) ** 2)) & ~baby & ~r["fuzz"] if small is None else np.zeros(N, bool)
    L = np.where(halo, .014 + .062 * U[:, 5] ** 1.3, L)  # new hairs that stick out of the rest
    L = np.where(baby, np.minimum(L, .005 + .026 * U[:, 5] ** 1.6), L)
    L = np.where(r["fuzz"], np.minimum(L, .0015 + .0085 * U[:, 5] ** 2), L)
    L *= .45 + .55 * np.clip(r["mini"], 0, 1)
    if o.get("max_len") is not None:
        L = np.minimum(L, o["max_len"])
    L = np.maximum(L, .0003)
    # ---- how it stands up and falls
    wave = o["wave"]
    vol = o["volume"]
    r0 = np.radians(scalp_map({k: v[0] for k, v in st["rise"].items()}, h, 2.8))
    r1 = np.radians(scalp_map({k: v[1] for k, v in st["rise"].items()}, h, 2.8))
    wob = .16 * S.vnoise(h, 1.1, 51) + .10 * S.vnoise(h, .4, 52) + .06 * rng.normal(size=N)
    r0 = np.clip(r0 * (1 + .55 * vol) + wob * (.4 + .6 * sstep(0, .5, r0)), .04, 1.55) * (.14 + .86 * sstep(.1, 4.2, pdist))  # flat beside the parting, volume two fingers away from it
    r0 = np.where(halo, np.minimum(r0 + .05 + .38 * U[:, 7] ** 3, 1.0), r0)  # nearly all lie down with the others, one in ten really stands off
    r1 = np.where(halo, .08, r1 * (1 + .5 * vol))
    Q = np.zeros((N, len(K.COL)))
    put = lambda k, v: Q.__setitem__((slice(None), K.COL[k]), v)
    stretch = np.ones(N)
    if wave:
        wr, wl = wave["r"] * .001 * (.72 + .56 * UL[:, 1]), wave["wl"] * .001 * (.80 + .40 * UL[:, 2])
        turn_ = 2 * np.pi * wr / wl
        stretch = np.sqrt(1 + turn_ ** 2 * .5 * (1 + wave.get("flat", 1.0) ** 2))
    put("L", L / stretch)
    put("side", side)
    # hair from the top lies over hair from below; whole locks lie higher or lower than their neighbours, or the top would be one smooth sheet
    relief = st.get("relief", .30)
    fine_on = {1: 1.0, 2: .4}.get(o["tier"], 0.0)  # cards of the lower tiers are made of whole locks
    c3, c1_ = locks(h, side + 2 * in_fr, .34, .5, 47, first)[1], locks(h, side + 2 * in_fr, .15, .6, 48, first)[1]
    fine_ = rng.random(N)[c3]  # strands of three millimetres too: their edges and shadows are what the eye reads as hair
    top_rank = (.42 * sstep(-6, 9, h[:, 1] - 12.8 + .2 * h[:, 2]) + .93 * relief * UL[:, 6] + .21 * fine_ + (.37 - .93 * relief) * U[:, 6]) if relief < .36 else .50 * sstep(-6, 9, h[:, 1] - 12.8 + .2 * h[:, 2]) + relief * UL[:, 6] + (.50 - relief) * U[:, 6]
    put("u", np.clip(top_rank, 0, 1))
    put("r0", r0)
    put("r1", r1)
    put("rl", st.get("rise_len", 18) * .001)
    gr = st.get("grav", (.9, 20, 90))
    put("grav", gr[0] * o["gravity"])
    put("g0", gr[1] * .001)
    put("g1", gr[2] * .001)
    Q[halo, K.COL["g0"]], Q[halo, K.COL["g1"]] = 0, .035
    put("hold", st.get("hold", 100) * .001)
    put("floor", st.get("floor", .12))
    put("stiff", st.get("stiff", 20) * .001 * (.8 + .4 * U[:, 7]))
    put("layer", st.get("layer", .055) * (1 + .9 * np.maximum(vol, 0) + .6 * min(vol, 0)))
    put("lmax", st.get("lmax", 9) * .001 * (1 + .9 * np.maximum(vol, 0) + .6 * min(vol, 0)))
    clear = .0005 + (wave["r"] * .001 * .55 if wave else 0) * sstep(.01, .05, L)
    put("clear", clear)
    put("turn", st.get("turn", 0.0) * (.7 + .6 * UL[:, 3]))
    amp = np.maximum(st.get("noise", .10), .15 * long_ * (fine_on == 1)) * (1 + 2.0 * o["messy"]) * np.where(baby | halo, 2.2, 1)
    put("amp", amp)
    put("nsize", st.get("nsize", 26) * .001)
    put("seed", UL[:, 4] * 8 * st.get("lock_noise", .5) + rng.random(N) * (.15 + .5 * baby) + .9 * fine_on * rng.random(N)[c1_] * long_)
    put("grid", gi)
    put("bow", (UL[:, 5] - .5) * (st.get("bow", .10) + .5 * o["messy"]) + .16 * fine_on * rng.normal(size=N)[c3].clip(-1.8, 1.8) * long_ * np.clip(.10 / L, 0, 1))
    front = (h[:, 2] + 2.6 * (UL[:, 6] - .5) * 2) > 2.8 - 6.0 * (o["front_share"] - .5) * 2
    front &= o["front_share"] > .02
    if o["tuck"]:
        front &= ~((who != 0) & (UL[:, 6] > .3))
    sg = np.where(np.abs(h[:, 0]) < 3.0, side, np.sign(h[:, 0])) if part else np.where(np.abs(h[:, 0]) < .8, side, np.sign(h[:, 0]))
    if L.max() > .16:
        k = F.size
        c = F.back(np.array([[0, 12.8, 4.0]]))[0]
        yb = c[1] - .225 * k
        put("fb", np.where(front, 1.0, -1.0))
        put("ww", np.where(L > .13, st.get("steer", .55), 0))
        wide = np.clip(.50 * np.clip(np.abs(h[:, 0]) / 7.5, 0, 1) + .62 * UL[:, 7] - .04, 0, 1)  # hair from the top falls near the neck, hair from the sides over the shoulder
        spread = .30 + .70 * np.sqrt(UL[:, 7])
        put("wx", c[0] + np.where(front, sg * (.040 + .088 * wide), np.clip(h[:, 0] * .0118, -.085, .085)) * k * st.get("spread", 1.0))
        put("wy", yb)
        put("wz", c[2] + np.where(front, .060 + .050 * (UL[:, 1] - .5) + .012 * (U[:, 7] - .5), -.115 - .012 * UL[:, 2]) * k)
        if o["one_side"]:  # everything over one shoulder
            s1 = o["one_side"]
            same = sg == s1
            put("fb", np.where(same, 1.0, -1.0))
            put("wx", c[0] + np.where(same, s1 * (.045 + .06 * spread), s1 * (.03 + .04 * UL[:, 3])) * k)
            put("wz", c[2] + np.where(same, .060 + .018 * (UL[:, 1] - .5), -.112) * k)
            put("ww", np.where(L > .13, np.where(same, .55, .95), 0))
    # ---- walk
    M = int(st.get("march", 40))
    comb = np.stack(grids)
    c0 = _comb_at(comb, gi, F, p, side)
    t = S.nrm(c0 - (c0 * n).sum(1, keepdims=True) * n)
    if part:  # leave the parting straight away from it
        a = (1 - sstep(.2, 1.4, pdist))[:, None] * .5
        t = S.nrm(t * (1 - a) + a * (side[:, None] * [1, 0, 0]))
    lead = None
    if "lead" in r:
        lead = r["lead"][:, None]
        t = S.nrm(t * (1 - lead) + r["dir"] * lead)
        r0 = r0 * (1 - .5 * r["lead"])
    edge = np.clip(1 - e / 1.0, 0, 1) * (np.abs(r["az"]) < 80) * (1 - .8 * o.get("crisp", 0.0))  # at the front hairline every root points its own way
    stray = np.where(baby | r["fuzz"] | halo, .36, .10 + .35 * o["messy"] + .20 * edge)[:, None] * rng.normal(size=(N, 3))
    stray = stray + fine_on * (long_ & ~baby & ~halo)[:, None] * (.13 * rng.normal(size=(N, 3))[c3] + .20 * rng.normal(size=(N, 3))[c1_])  # little strands leave the scalp a few degrees apart: the shine breaks up into streaks
    t = S.nrm(t + stray - ((t + stray) * n).sum(1, keepdims=True) * n)
    d0 = t * np.cos(r0)[:, None] + n * np.sin(r0)[:, None]
    P = np.empty((N, M, 3), np.float32)
    if who is None:
        K.march(p, d0, Q, M, comb, GO, GI, F.A, *F.grids, .0045, P)
    else:
        who = np.where(halo, 0, who)
        tuck.march(F, p, d0, Q, M, comb, GO, GI, .0045, h, who, bare, U, P, None if lead is None else (r["dir"], r["lead"]))
    K.smooth(P, 2 if long_.any() else 1, .5)
    ds = L / stretch / (M - 1)
    own = dict(r=r, side=side, first=first, baby=baby | r["fuzz"], halo=halo, in_fr=in_fr, U=U, UL=UL)
    if who is not None:
        laid = np.nonzero(who != 0)[0]
        flat, w = P[laid].copy(), .85 * tuck.near_ear(F, P[laid], who[laid])[..., None]
    P, ds = shape_locks(P, ds, st, o, own, rng, wave, stretch, F)
    if who is not None:
        P[laid] = P[laid] * (1 - w) + flat * w
    P = trim(P, ds, L, st, o, h, in_fr, fr, U, F, own, Q[:, K.COL["u"]])
    clear = np.full(N, .00035)
    if who is None:
        K.push_out(P, clear, *F.grids, 2, 1)
    else:
        for m, g in ((~bare, F.grids), (bare, F.bare)):
            q = P[m]
            K.push_out(q, clear[m], *g, 2, 1)
            P[m] = q
    kind = np.where(own["baby"], 1, np.where(own["fly"], 2, 0))
    if L.max() > .09 and not o.get("face_hair"):  # only a hair or two hangs over the face
        H = F.h(P[:, ::3].reshape(-1, 3)).reshape(N, -1, 3)
        along = np.concatenate([np.zeros((N, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)[:, ::3]
        over = ((along <= L[:, None]) & (np.abs(H[..., 0]) < 5.2) & (H[..., 1] < (np.where(in_fr, 9.2, 12.6))[:, None]) & (H[..., 1] > -2) & (H[..., 2] > 9.5)).any(1)  # what the scissors took off does not hang there any more
        ok = ~over | (U[:, 5] < .012 + .10 * o["messy"])
        P, L, c1, kind, side, r, Q = P[ok], L[ok], c1[ok], kind[ok], side[ok], {k: v[ok] for k, v in r.items()}, Q[ok]
    H = finish(P, L, r, c1, kind, side, Q[:, K.COL["u"]], st, o, rng, F)
    H.meta["tuck"] = bool(who is not None and (who != 0).any())
    return H


def _comb_at(comb, gi, F, p, side):
    h = F.h(p)
    x = np.stack([h[:, 0] * side, h[:, 1], h[:, 2]], 1)
    f = np.clip((x - GO) * GI, 0, np.array(GN) - 1.001)
    i = f.astype(int)
    f = f - i
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
                out = out + w[:, None] * comb[gi.astype(int), i[:, 0] + a, i[:, 1] + b, i[:, 2] + c, :3]
    return out * np.stack([side, np.ones_like(side), np.ones_like(side)], 1)


def shape_locks(P, ds, st, o, own, rng, wave, stretch, F):
    """Clumps of clumps, waves or curls that a whole lock shares, then personal wander and flyaways."""
    N, M = P.shape[:2]
    r, h, side, first = own["r"], own["r"]["h"], own["side"], own["first"]
    U = rng.random((N, 6))
    fly = ((U[:, 0] < o["fly"]) & ~own["baby"]) | own["halo"]
    cross = U[:, 1] < .05 + .10 * o["messy"]
    ref = np.maximum(ds * (M - 1), 1e-4)
    loose = np.where(own["baby"] | own["halo"], .12, np.where(fly, .15, np.where(cross, .55, 1.0)))
    groups = []
    near = cKDTree(h).query(h + rng.normal(size=h.shape) * .55, workers=4)[1] if cross.any() else None
    for j, (mm, k, shape, vary, tight) in enumerate(st["clumps"]):
        g, c = locks(h, side + 2 * own["in_fr"], mm * .1 * o["clump_size"], .45, 41 + j, first)
        if cross.any():  # some hairs join the neighbour lock
            w = np.nonzero(cross)[0]
            c[w] = c[near[w]]
        cu, ci = np.unique(c, return_inverse=True)
        groups.append((cu, ci, mm))
        C, dc = P[cu].copy(), ds[cu]
        a = np.clip(k * o["clump"], 0, .98) * (1 - vary * rng.random(len(cu)))[ci] * loose
        a[cu] = 0
        far = np.linalg.norm(P[:, 0] - C[ci, 0], axis=1) > mm * .001 * 3.2
        a = np.where(far, 0, a)
        K.clump(P, ds, ci, C, dc, a, shape / max(o["clump"], .5) ** .3, 0.0, np.minimum(ref, .17), np.full(N, tight, float), 0)
        if wave and j == wave.get("lock", 0):
            _curl(P, ds, cu, ci, wave, rng, own, r["n"], stretch)
        if j == 1 and wave and wave.get("fine"):
            _curl(P, ds, cu, ci, wave["fine"], rng, own, r["n"], stretch)
    ds = ds * 1.0
    fz = o["frizz"] * .001
    amp = fz * (.25 + 1.5 * U[:, 2] ** 2) + np.where(fly, (.0015 + .0075 * U[:, 3] ** 2) * o["fly_size"], 0) * np.clip(ref / .10, .15, 1.2)
    amp = np.where(own["baby"], np.maximum(amp, .0016), amp)
    K.frizz(P, ds, amp, np.where(fly, .05 + .05 * U[:, 4], .016 + .030 * U[:, 4]) * np.clip(ref / .08, .35, 1.6), .028, 77)
    own["fly"] = fly
    own["groups"] = groups
    return P, ds


def _curl(P, ds, cu, ci, w, rng, own, n, stretch):
    """One curl pattern for each lock: size, pitch, phase and handedness differ from lock to lock."""
    m = len(cu)
    u = rng.random((m, 6))
    M = P.shape[1]
    C = P[cu].astype(np.float64)
    T, N, B = (np.empty_like(C) for _ in range(3))
    K.frames(C, np.ascontiguousarray(n[cu], np.float64), T, N, B)
    KO = M + max(6, M // 4)
    R = w["r"] * .001 * (.72 + .56 * own["UL"][cu, 1]) if w.get("lock", 0) == 0 else w["r"] * .001 * (.6 + .8 * u[:, 1])
    wl = w["wl"] * .001 * (.80 + .40 * own["UL"][cu, 2]) if w.get("lock", 0) == 0 else w["wl"] * .001 * (.75 + .5 * u[:, 2])
    R = R * np.clip(ds[cu] * (M - 1) / w.get("room", .03), .15, 1)
    near = w.get("nest", .55)  # neighbouring waves tend to lie into each other
    h = own["r"]["h"][cu]
    ph = 2 * np.pi * (near * 1.3 * S.vnoise(h, 5.0, 61) + (1 - near) * u[:, 0])
    hand = np.where(own["side"][cu] > 0, 1.0, -1.0) if w.get("mirror", True) else np.where(u[:, 3] < .5, 1.0, -1.0)
    O = np.zeros((m, KO, 3))
    one = np.ones(m)
    begin, ramp = w.get("start", 15) * .001 * (.6 + .8 * u[:, 4]), w.get("ramp", 40) * .001 * one
    if w.get("room"):  # short coils are round from the scalp on
        begin, ramp = np.minimum(begin, .10 * ds[cu] * (M - 1)), np.minimum(ramp, .30 * ds[cu] * (M - 1))
    K.spiral(ds[cu], KO, R, wl, ph, hand, w.get("flat", 1.0) * one, begin, ramp, w.get("grow", 0) * one, N, B, O)
    nh = len(P)
    amount = (.80 + .36 * rng.random(nh)) * np.where(own["baby"], .5, 1)
    K.add_offsets(P, ds, ci, O, ds[cu], amount, w.get("shift", .05) * w["wl"] * .001 * rng.normal(size=nh).clip(-2, 2))


def _round(H, U, h, o):
    """Afro: a slightly irregular ball, flatter at the sides."""
    c = np.array([0, 13.2, 3.2])
    r = np.array([9.7, 11.6, 10.6]) + o["ball"]
    e = np.linalg.norm((H - c) / r[None, None], axis=2)
    return (e - 1 + (.035 * S.vnoise(h, 1.3, 35) + .035 * U[:, 5])[:, None]) * 10


def _flat_top(H, U, h, o):
    return H[..., 1] - (23.6 + 1.2 * o["ball"] * .5 + .10 * U[:, 5])[:, None] - .10 * np.maximum(H[..., 2] - 4, 0)


def _high_top(H, U, h, o):
    """High-top fade: flat above, straight sides."""
    top = H[..., 1] - (25.2 + o["ball"] + .12 * U[:, 5])[:, None]
    return np.maximum(top, (np.abs(H[..., 0]) - 7.9 - .12 * U[:, 6, None]))


SHAPES = {"round": _round, "flat_top": _flat_top, "high_top": _high_top}


def trim(P, ds, L, st, o, h, in_fr, fr, U, F, own, depth):
    """The barber: cut hair where it leaves the shape of the style. Shortens L (in place)."""
    N, M = P.shape[:2]
    cut = st.get("hem") if small_free(own) else None, SHAPES.get(st.get("shape")), (fr or {}).get("hem")
    if not any(c is not None for c in cut):
        return P
    H = F.h(P.reshape(-1, 3)).reshape(N, M, 3)
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    A = np.concatenate([np.zeros((N, 1)), np.cumsum(seg, 1)], 1)
    out = np.zeros((N, M))  # > 0 where a point is outside the allowed shape
    rag = (U[:, 3] - .5)
    if cut[0] is not None:
        hem = cut[0]
        az = np.abs(np.degrees(np.arctan2(H[..., 0], H[..., 2] - 3.0)))
        k = np.array(sorted(hem["y"].items()), float)
        y = np.interp(az, k[:, 0], k[:, 1]) - o["hem_drop"]
        rough = hem.get("soft", .5) * (rag * 1.6 + 1.1 * S.vnoise(h, 1.1, 71) + .8 * S.vnoise(h, .4, 73)) + hem.get("bevel", .9) * (1 - depth)  # hair underneath is a little shorter
        out = np.where(~in_fr[:, None], (y + rough[:, None]) - H[..., 1], out)
    if cut[2] is not None:
        y = cut[2] - o["fringe_drop"] + (fr.get("soft", .35)) * (rag * 1.6 + .8 * S.vnoise(h, .7, 72)) + fr.get("arc", 0) * (h[:, 0] / 5) ** 2 * -1
        out = np.where(in_fr[:, None], y[:, None] - H[..., 1], out)
    if cut[1] is not None:
        out = np.maximum(out, cut[1](H, U, h, o))
    hit = out > 0
    hit[:, 0] = False
    any_ = hit.any(1)
    j = np.argmax(hit, 1)
    i = np.arange(N)
    a, b = out[i, np.maximum(j - 1, 0)], out[i, j]
    f = np.clip(-a / np.maximum(b - a, 1e-9), 0, 1)
    s = A[i, np.maximum(j - 1, 0)] + f * (A[i, j] - A[i, np.maximum(j - 1, 0)])
    np.minimum(L, np.where(any_, np.maximum(s, .004), L), out=L)
    return P


def finish(P, L, r, lock, kind, side, order, st, o, rng, F=None):
    """Cut to length, set thickness."""
    N = len(P)
    M = int(o["points"] or st.get("points", 28))
    out = np.empty((N, M, 3), np.float32)
    Lc = np.array(L, np.float64)
    if F is not None and o["tier"] == 1:
        K.resample_rooted(P, Lc, M, out, .0010, .00035, *F.grids)
    else:
        K.resample(P, Lc, M, out, st.get("ease", 1.0))
    d = o["micron"] * np.clip(rng.normal(1, .13, N), .6, 1.45) * (.50 + .50 * r["fine"]) * r["mini"]
    d = np.where(kind == 1, d * (.45 + .35 * rng.random(N)), np.where((kind == 2) & (Lc < .08), d * .62, d))
    d = np.where(r["fuzz"], 14 + 10 * rng.random(N), d)
    t = np.linspace(0, 1, M)[None]
    natural = rng.random(N) < st.get("natural_tips", .35)
    tip = np.where(natural | (kind == 1), .18, st.get("tip", .62))[:, None]
    long_taper = np.where(natural | (kind == 1), .45, .80)[:, None]
    R = d[:, None] * .5e-6 * (1 - (1 - tip) * sstep(0, 1, (t - long_taper) / (1 - long_taper)))
    return Hair(out, R.astype(np.float32), Lc, r["unit"], lock, kind, side, np.asarray(order), {"edge": r["e"], "shine": st["look"].get("shine", 0)})
