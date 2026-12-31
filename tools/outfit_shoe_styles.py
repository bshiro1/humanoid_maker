"""The modelled shoes. usage: outfit_shoe_styles.py [id ...] [--look out.jpg] [--only-look]   (no id = all of them)"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from outfit_shoes import *  # noqa: E402, F403
from outfit_shoes import MM, Shoe, biggest, build, columns, cut, cv2, dataclasses, gaussian_filter1d, geom, join, np, oval, painted_laces, shell, smooth_curve, step, tidy, tube  # noqa: E402

STYLES = {}


def style(f):
    STYLES[f.__name__] = f
    return f


# columns of the painter: t along the shoe, s sideways, y above the sole, r q chart of the instep, a around, v up from the sole edge, w down from the opening
T, S, Y, R, Q, A, V, W = range(8)
WHITE, CREAM, BLACK, BROWN, TAN = "#eceae4", "#e4dccb", "#1b1a1a", "#4a2b1a", "#8a5a34"


def slit(s, X, r_v, w0, w1, r1):
    """Signed distance to the lacing gap (negative inside it): starts round at r_v, w0 wide at the bottom and w1 at the top."""
    r, q = X[..., 3 + R], X[..., 3 + Q]
    w = w0 + (w1 - w0) * np.clip((r - r_v) / (r1 - r_v), 0, 1.3)
    x = r - r_v
    return np.where(x < w0, np.hypot(np.minimum(x - w0, 0), q) - w0, np.abs(q) - w)


def trim(p, inner, w_in=.022, lining="jersey", color="#d8d4cc", area=2):
    """Lining: only its upper centimetres can be seen."""
    q = cut(inner, w_in - inner.X[:, 3 + W], "+")
    return dataclasses.replace(q, name="lining", fabric=lining, color=color, area=area, region="lining", keep=3)


def laced(s, X, r_v, r1, w0, w1, n, th=.0022, eye_in=.007, collar=0.0, low=.012, high=.006, **k):
    """Upper with an open lacing gap, its lining and the places of the eyelets."""
    p = s.skin_part(X, **k)
    p = biggest(cut(p, slit(s, p.X, r_v, w0, w1, r1), "+"))
    out, inn = shell(p, padded(s, p, th, collar), 3)
    r_eye = np.linspace(r_v + low, r1 - high, n)
    q_eye = w0 + (w1 - w0) * (r_eye - r_v) / (r1 - r_v) + eye_in
    return out, inn, r_eye, q_eye


def padded(s, p, th, collar):
    """Thickness: more towards the opening at the back."""
    x = p.X
    return th + collar * step(-x[:, 3 + W], -.028, -.004) * step(-x[:, 3 + T], -.62 * s.L.L, -.40 * s.L.L)


def closed(s, X, th=.0018, collar=0.0, cutter=None, **k):
    p = s.skin_part(X, **k)
    if cutter is not None:
        p = biggest(cut(p, cutter(p.X), "+"))
    return shell(p, padded(s, p, th, collar), 3)


def tipdist(s, c):
    """Metres behind the tip of the shoe."""
    return s.T - c.col(T)


def seam(c, f, m, thread="#cfc8ba", rows=1, step_=.0010, off=.0022, gap=.0024, dark=.35):
    """One piece of leather sewn on another where f > 0."""
    c.edge(f, m, step_, dark=dark)
    for i in range(rows):
        c.stitch(f - off - gap * i, m & (f > 0), thread)


def vamp(s, c, m, r0=.79, width=.017, depth=.0006, dark=.16, side=.045):
    """Folds where the toes bend."""
    r, q = c.col(R), c.col(Q)
    c.crease(m * np.exp(-((r - s.r_at(r0)) / width) ** 2) * np.exp(-(q / side) ** 4) * step(c.col(Y), .008, .02), q, r, depth, dark=dark)


def ankle(s, c, m, h=.085, width=.022, depth=.0009, dark=.2):
    """Folds around the ankle of a boot."""
    y = c.col(Y)
    c.crease(m * np.exp(-((y - h) / width) ** 2) * step(-c.col(T), -.17, -.06), c.col(A), y, depth, 48, 9, dark)


def polish(c, m, s, dark=.25):
    """Darker towards the sole and the seams, like cared-for leather."""
    c.shade(1 - m * dark * np.exp(-np.clip(c.col(V), 0, 1) / .010))


def leather_heel(c, tone="#2a1c14"):
    h = c.at("heel") & ~c.at("heel_under")
    v = c.col(V)
    x = (v / .0052) % 1
    c.H -= .0002 * h * np.exp(-((x - .5) / .06) ** 2)
    c.shade(1 - .30 * h * np.exp(-((x - .5) / .07) ** 2))
    c.fill(h & (c.col(W) < .0055), "#161616")
    c.shade(1 + .10 * h * c.noise(60, 3, 3))


def welt_line(c, color="#cbbfa8", at=.0042, spacing=.0042):
    w = c.at("sole") & ~c.at("sole_under")
    c.stitch(c.col(V) - at, w, color, length=spacing * .72, gap=spacing * .28, width=.0008, height=.0004)


def rubber_wall(c, lines=(), dots=None, dirt=0.0):
    w = c.at("sole") & ~c.at("sole_under")
    for x in lines:
        c.groove(c.col(W) - x, w, .0006, .0005, .22)
    if dots:
        lo, hi = dots
        m = w & (c.col(W) > lo) & (c.col(W) < hi)
        z = np.sin(c.col(A) / .0022 * np.pi) * np.sin(c.col(W) / .0022 * np.pi)
        c.H += .0004 * m * np.clip(z, 0, 1)
        c.shade(1 - .10 * m * np.clip(-z, 0, 1))
    if dirt:
        c.shade(1 - dirt * w * np.clip(.5 + c.noise(30, 4, 8), 0, 1) * step(-c.col(W), -.014, 0))
    u = c.at("sole_under", "heel_under")
    z = np.sin(c.col(T) / .008 * np.pi * 2 + 2.2 * np.abs(((c.col(S) / .012) % 2) - 1) * 2)
    c.H += .0012 * u * step(z, -.3, .3)
    c.shade(1 - .3 * u * step(-z, -.1, .4))


# ---------------------------------------------------------------- sneakers

@style
def sneakers_low():
    s = Shoe(sole=.020, toe=dict(extra=.013, height=.046, round=.021, point=2.15, spring=.007), gap=lambda t, y: .0042 + .0035 * step(-t, -.45, -.15) * step(y, .015, .05), top=[(-.1, 74), (.03, 73), (.12, 64), (.22, 56), (.32, 60), (.44, 74), (.50, 84)])
    X = s.upper()
    r_v, r1 = s.r_at(.735), s.r_at(.52)
    up, inn, re, qe = laced(s, X, r_v, r1, .0085, .013, 6, collar=.004, fabric="leather_grain", color=WHITE, area=1)
    parts = [up, trim(up, inn)] + s.sole_part(cup=.007, welt=.0032, bulge=.0004, rows=4, fabric="plastic") + s.tongue(r_v - .006, r1 + .034, .019, .029, .0042, .001, lean=.004, puff=.5, color=WHITE, fabric="leather_grain")
    parts += s.lace(re, qe) + s.eyelets(re, qe, .0030, .0006, fabric="leather_grain", color="#dcd9d2", area=1)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u | c.at("tongue"), .03)
        painted_laces(c, u | c.at("tongue"), re, qe)
        z = np.where(u, np.minimum(.034 - m(T), .040 - m(W)), -1)
        c.fill(z > 0, "#2f4a3c", 2)
        seam(c, z, u, "#3c5a4a")
        stay = np.where(u & (m(R) > s.r_at(.76) - .012), .030 - np.abs(m(Q)), -1)
        seam(c, stay, u, "#d9d6ce", dark=.25)
        vamp(s, c, u, .80)
        w = c.at("sole") & ~c.at("sole_under")
        c.stitch(m(V) - .0085, w, "#dcdad3")
        c.groove(m(V) - .0085, w, .0009, .0005, .12)
        rubber_wall(c, (.004,))
        k = .0055
        x, y = (m(R) - s.r_at(.86)) / k, m(Q) / k
        y = y + .5 * (np.floor(x + .5) % 2)
        d = np.hypot((x + .5) % 1 - .5, (y + .5) % 1 - .5)
        on = u & (np.abs(m(Q)) < .017) & (np.abs(m(R) - s.r_at(.90)) < .0135)
        c.holes((np.where(on, np.clip((.19 - d) * 14, 0, 1), 0) * 255).astype(np.uint8), .0006, "#8a867d")

    return dict(label="Leather sneakers", tags=["everyday", "street", "sport"], sole=s.sole), parts, paint, s


@style
def sneakers_high():
    s = Shoe(sole=.018, toe=dict(extra=.012, height=.044, round=.020, point=2.2, spring=.006), gap=.0040, top=[(-.1, 62), (.05, 64), (.2, 70), (.36, 88)], shaft=dict(top=.128, ease=.006, curve=lambda a: .010 * np.cos(a)))
    X = s.upper()
    r_v, r1 = s.r_at(.74), s.r_height(.122)
    up, inn, re, qe = laced(s, X, r_v, r1, .0080, .013, 8, th=.0016, fabric="canvas", color="#24272e", area=1)
    parts = [up, trim(up, inn, .05, "canvas", CREAM)] + s.sole_part(cup=.011, welt=.0028, bulge=.0, rows=4, fabric="plastic", color="#efece4") + s.tongue(r_v - .006, r1 + .012, .018, .026, .0026, .001, lean=.002, fabric="canvas", color="#24272e")
    parts += s.lace(re, qe) + s.eyelets(re, qe, .0034, .0008, fabric="steel")

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u | c.at("tongue"), .06)
        painted_laces(c, u | c.at("tongue"), re, qe)
        cap_ = np.where(u, .036 - 3 * m(S) ** 2 - tipdist(s, c), -1)  # rubber toe
        c.fill(cap_ > 0, "#efece4", 3)
        c.edge(cap_, u, .0014)
        stay = np.where(u & (m(R) > r_v - .012), .027 - np.abs(m(Q)), -1)
        seam(c, stay, u, "#d8d4c8", 2, .0006)
        back = np.where(u, .011 - np.minimum(np.abs(m(A)), np.abs(s.length - m(A))), -1)
        seam(c, back, u, "#d8d4c8", 1, .0006)
        c.stitch(m(W) - .004, u, "#d8d4c8")
        w = c.at("sole") & ~c.at("sole_under")
        line = np.exp(-((m(V) - .0088) / .0011) ** 2) * w
        c.C += (np.array([.10, .11, .14]) - c.C) * (line * .95)[..., None]
        bump = np.where(w, step(m(T), .205, .225), 0)
        z = np.abs(((m(A) / .005) % 1) - .5) + np.abs(((m(W) / .005) % 1) - .5)
        c.H += .0006 * bump * (z < .5)
        c.shade(1 - .10 * bump * (z > .5))
        rubber_wall(c, (.0045,))
        vamp(s, c, u, .79, depth=.0007, dark=.10)

    return dict(label="Canvas high-tops", tags=["everyday", "street", "punk", "school"], sole=s.sole), parts, paint, s


@style
def sneakers_running():
    s = Shoe(sole=.024, heel_sole=.024, heel=.010, toe=dict(extra=.014, height=.045, round=.021, point=2.0, spring=.016), gap=lambda t, y: .0036 + .004 * step(-t, -.45, -.15) * step(y, .015, .05), top=[(-.1, 82), (.02, 80), (.10, 66), (.20, 54), (.31, 58), (.44, 74), (.50, 84)])
    X = s.upper()
    r_v, r1 = s.r_at(.72), s.r_at(.52)
    up, inn, re, qe = laced(s, X, r_v, r1, .0080, .0125, 6, th=.0018, collar=.006, fabric="athletic_mesh", color="#3b3f46", area=1)
    parts = [up, trim(up, inn, .026, "jersey", "#23252a", 1)]
    parts += s.sole_part(cup=lambda t: .008 + .010 * step(-t, -.30, -.05) + .004 * step(t, .85, 1.0), welt=lambda t: .004 + .004 * step(-t, -.45, -.1), flare=lambda t: .004 * step(-t, -.5, -.1), bulge=.0035, rows=7, bev=.0022, fabric="plastic", color="#f1f0ec")
    parts += s.tongue(r_v - .006, r1 + .034, .019, .028, .0046, .001, lean=.004, puff=.5, fabric="athletic_mesh", color="#3b3f46") + s.lace(re, qe, "round", .0040, .0030, color="#e9e8e4") + s.eyelets(re, qe, .0028, .0006, fabric="plastic", color="#2a2c30", area=1)

    def paint(c):
        u, m = c.at("upper"), c.col
        painted_laces(c, u | c.at("tongue"), re, qe, width=.004)
        acc = "#e2572b"
        z = np.where(u, .016 + .020 * step(-m(T), -.10, -.02) + .010 * step(m(T), .20, .25) - m(V), -1)  # mudguard
        c.fill(z > 0, "#26282d", 1)
        c.edge(z, u, .0009, dark=.25)
        for k in range(3):  # stripes on the side
            x = m(T) - (.098 + .018 * k) - .55 * (m(Y) - .03)
            f = np.where(u & (np.abs(m(Q)) > .024) & (m(V) > .012), .0042 - np.abs(x), -1)
            f = np.minimum(f, .060 - m(Y))
            c.fill(f > 0, acc, 2)
            c.edge(f, u, .0006, dark=.15)
        stay = np.where(u & (m(R) > r_v - .010), .027 - np.abs(m(Q)), -1)
        c.fill(stay > 0, "#2a2c31", 1)
        c.edge(stay, u, .0008, dark=.2)
        heel = np.where(u, np.minimum(.030 - m(T), .024 - np.abs(m(W) - .020)), -1)
        c.fill(heel > 0, acc, 2)
        c.edge(heel, u, .0012, dark=.25)
        w = c.at("sole") & ~c.at("sole_under")
        f = m(W) - .0042
        c.fill(w & (f < 0), "#23252a", 1)
        c.groove(f, w, .0007, .0007, .2)
        wave = m(W) - (.015 + .004 * np.sin(m(T) / .036) + .010 * step(-m(T), -.11, -.02))
        c.fill(w & (wave > -.0012) & (wave < .0008), acc, 2)
        c.groove(wave, w, .0010, .0009, .15)
        for k in range(1, 4):
            c.groove(m(V) - .004 - .0028 * k, w & (m(T) < .085 - .012 * k), .0005, .0005, .10)
        rubber_wall(c)
        vamp(s, c, u, .79, depth=.0005, dark=.08)

    return dict(label="Running shoes", tags=["everyday", "sport", "gym"], sole=s.sole), parts, paint, s


@style
def sneakers_skate():
    s = Shoe(sole=.019, toe=dict(extra=.013, height=.043, round=.021, point=2.3, spring=.004), gap=lambda t, y: .0045 + .0045 * step(-t, -.45, -.15) * step(y, .015, .05), top=[(-.1, 72), (.03, 71), (.12, 63), (.22, 55), (.32, 59), (.44, 73), (.50, 83)])
    X = s.upper()
    r_v, r1 = s.r_at(.72), s.r_at(.52)
    up, inn, re, qe = laced(s, X, r_v, r1, .0085, .013, 6, collar=.005, fabric="suede", color="#27384a", area=1)
    parts = [up, trim(up, inn, color="#1d2833")] + s.sole_part(cup=.010, welt=.0030, bulge=0, rows=4, fabric="plastic", color="#efece4") + s.tongue(r_v - .006, r1 + .034, .020, .030, .0052, .001, lean=.004, puff=.6, color="#27384a", fabric="canvas")
    parts += s.lace(re, qe) + s.eyelets(re, qe, .0030, .0006, fabric="leather", color="#1d2833", area=1)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .10)
        painted_laces(c, u | c.at("tongue"), re, qe)
        toe = np.where(u, .070 - tipdist(s, c) - 3 * m(S) ** 2, -1)
        seam(c, toe, u, "#e6e2d8", 2)
        q = np.where(u, .115 + .5 * (m(Y) - .02) - m(T), -1)  # quarter over the canvas side
        seam(c, np.minimum(q, .2), u, "#e6e2d8", 2)
        f = np.where(u & (np.abs(m(Q)) > .02), .0040 - np.abs(m(Y) - .032 - .012 * np.sin((m(T) - .06) * 28)), -1)
        f = np.minimum(f, np.minimum(m(T) - .040, .165 - m(T)))
        c.fill(f > 0, "#efece4", 2)
        c.edge(f, u, .0007, dark=.2)
        w = c.at("sole") & ~c.at("sole_under")
        line = np.exp(-((m(V) - .0080) / .0009) ** 2) * w
        c.C += (np.array([.55, .12, .10]) - c.C) * (line * .95)[..., None]
        rubber_wall(c, (.004,), (.006, .012))

    return dict(label="Suede skate shoes", tags=["everyday", "street", "hip-hop"], sole=s.sole), parts, paint, s


@style
def sneakers_chunky():
    s = Shoe(sole=.032, heel=.012, heel_sole=.032, toe=dict(extra=.018, height=.050, round=.023, point=2.2, spring=.014), gap=lambda t, y: .0058 + .005 * step(-t, -.45, -.15) * step(y, .015, .05), top=[(-.1, 84), (.02, 82), (.10, 70), (.20, 60), (.31, 64), (.44, 80), (.50, 90)])
    X = s.upper()
    r_v, r1 = s.r_at(.74), s.r_at(.52)
    up, inn, re, qe = laced(s, X, r_v, r1, .0090, .0135, 6, collar=.007, fabric="leather", color="#dedad0", area=1)
    parts = [up, trim(up, inn, color="#b9b3a6")]
    parts += s.sole_part(cup=lambda t: .010 + .012 * step(-t, -.35, -.05) + .005 * step(t, .85, 1.0), welt=lambda t: .006 + .004 * step(-t, -.45, -.1), flare=lambda t: .003 + .003 * step(-t, -.5, -.1), bulge=.005, rows=8, bev=.003, fabric="plastic", color="#efede6", lug=(.004, 2))
    parts += s.tongue(r_v - .006, r1 + .036, .021, .031, .0065, .001, lean=.005, puff=.6, color="#cfc9bc") + s.lace(re, qe, width=.0075) + s.eyelets(re, qe, .0032, .0007, fabric="plastic", color="#8f8a7e", area=2)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .05)
        painted_laces(c, u | c.at("tongue"), re, qe, width=.007)
        g, d = "#9aa0a2", "#3f474d"
        side = np.where(u, np.minimum(.030 + .012 * np.sin(m(T) * 30) - m(V), m(T) - .015), -1)
        c.fill(side > 0, g, 2)
        seam(c, side, u, "#c9c9c4", 1)
        toe = np.where(u, .066 - tipdist(s, c) - 3 * m(S) ** 2, -1)
        c.fill(toe > 0, "#e6e2d8", 1)
        seam(c, toe, u, "#cfcabd", 2)
        stay = np.where(u & (m(R) > r_v - .014), .029 - np.abs(m(Q)), -1)
        c.fill(stay > 0, "#e9e6dd", 1)
        seam(c, stay, u, "#cfcabd", 2)
        x = np.where(u & (np.abs(m(Q)) > .026), .0050 - np.abs(m(T) - .115 - .7 * (m(Y) - .04)), -1)
        x = np.minimum(x, .064 - m(Y))
        c.fill(x > 0, d, 2)
        seam(c, x, u, "#6a7278", 1, .0008)
        heel = np.where(u, np.minimum(.036 - m(T), .030 - np.abs(m(W) - .024)), -1)
        c.fill(heel > 0, d, 2)
        seam(c, heel, u, "#6a7278", 1, .0012)
        w = c.at("sole") & ~c.at("sole_under")
        for k, (o, a) in enumerate(((.012, .003), (.021, .005))):
            c.groove(m(W) - o - a * np.sin(m(T) / .022 + k), w, .0014, .0014, .22)
        c.fill(w & (m(W) < .0065), "#b7a88f", 3)
        rubber_wall(c)

    return dict(label="Chunky sneakers", tags=["everyday", "street", "hip-hop", "1990s"], sole=s.sole), parts, paint, s


# ---------------------------------------------------------------- boots

def heeled(s, block=dict(), welt=.0045, cup=.0022, color="#20150f", wall="leather", thread="#cbbfa8", **k):
    s.arch = True
    return s.sole_part(cup=cup, welt=welt, bulge=0, rows=2, bev=.0008, fabric=wall, color=color, bottom_color="#3a2a1e", bottom_fabric="leather", **k) + s.heel_block(welt=welt - .0008, **(dict(fabric="leather", color=color) | block))


def blade(X, low, front=.150, back=.135, tall=.046, th=.0040, picks=True):
    """The runner of an ice skate under a shoe whose upper is X (left foot) and whose sole ends at height `low`: runner, two posts and the plates that hold them. Steel, area 3."""
    q = X[X[:, 1] < X[:, 1].min() + .035][:, [0, 2]]
    c = .5 * (q.min(0) + q.max(0))
    d = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]
    d = d * np.sign(d[1])
    c = q.mean(0) + d * ((q - q.mean(0)) @ d).mean()
    l = (q - c) @ d
    lo, hi = l.min() - .006, l.max() - .012
    at = lambda s, y: np.stack([c[0] + d[0] * s, np.broadcast_to(y, np.shape(s)), c[1] + d[1] * s], -1)
    k = dict(fabric="steel", color="#c3c7cc", area=3)
    s = np.linspace(lo, hi, 60)
    r = (s - .5 * (lo + hi)) / (.5 * (hi - lo))
    y0 = low - tall + .0045 * np.abs(r) ** 3 + .010 * np.clip((r - .90) / .10, 0, 1) ** 1.5
    parts = [np.stack([at(s, y0 + h) for h in np.linspace(0, .0125, 4)], 1)]
    for m, w0, w1 in ((hi - .072, .030, .018), (lo + .034, .024, .015)):
        v = np.linspace(0, 1, 6)
        parts.append(np.stack([at(m + np.linspace(-1, 1, 9) * (w1 + (w0 - w1) * x ** 1.5), np.interp(m, s, y0) + .010 + x * (tall - .0105)) for x in v], 1))
    out = []
    for P in parts:
        g = grid(P, name="blade", **k)
        o, i = shell(g, th, 2)
        o.X[:, :3] += np.array([d[1], 0, -d[0]]) * th / 2 * np.sign((geom.vertex_normals(g.V, g.F) @ np.array([d[1], 0, -d[0]])).mean())
        i.X[:, :3] += np.array([d[1], 0, -d[0]]) * th / 2 * np.sign((geom.vertex_normals(g.V, g.F) @ np.array([d[1], 0, -d[0]])).mean())
        out += [o, i]
    for m, a, b in ((hi - .072, .044, .026), (lo + .034, .030, .022)):
        e = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        ring = lambda f, y: at(m + np.cos(e) * a * f, y) + np.sin(e)[:, None] * b * f * np.array([d[1], 0, -d[0]])
        g = grid(np.stack([ring(f, low - y) for f, y in ((1, -.0004), (1, .0020), (.6, .0024), (.02, .0024))], 1), loop=True, name="plate", **k)
        out.append(g if (geom.vertex_normals(g.V, g.F)[:, 1]).mean() < 0 else g.flipped())
    return out


@style
def skates_figure():
    s = Shoe(sole=.012, heel_sole=.010, heel=.030, toe=dict(extra=.012, height=.042, round=.020, point=2.15, spring=.004), gap=.0040, top=[(-.1, 72), (.05, 74), (.2, 83), (.40, 105)], shaft=dict(top=.190, ease=.010, folds=.0016, fold_at=.105))
    X = s.upper()
    r_v, r1 = s.r_at(.72), s.r_height(.180)
    up, inn, re, qe = laced(s, X, r_v, r1, .0085, .014, 9, th=.0024, collar=.003, fabric="leather", color=WHITE, area=1)
    parts = [up, trim(up, inn, .05, "canvas", "#e6e2d8")]
    parts += heeled(s, dict(fabric="leather", color="#efece4", breast=.30), welt=.0040, cup=.003, color="#efece4", wall="leather")
    parts += s.tongue(r_v - .006, r1 + .016, .020, .030, .0034, .0012, fabric="felt", color="#e9e6de") + s.lace(re, qe, "round", .0036, .0032, fabric="poplin", color="#f4f2ec", area=2) + s.eyelets(re, qe, .0034, .0010, fabric="steel", color="#b9bcc0", area=3)
    low = min(float(q.X[:, 1].min()) for p in parts for q in (p if isinstance(p, (list, tuple)) else [p]))
    tall = .046
    parts += blade(up.X[:, :3], low, tall=tall)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .06)
        painted_laces(c, u | c.at("tongue"), re, qe, "#f4f2ec", .004)
        stay = np.where(u & (m(R) > r_v - .014), .028 - np.abs(m(Q)), -1)
        seam(c, stay, u, "#cfcabd", 2, .0010)
        back = np.where(u, .012 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#cfcabd", 1, .0010)
        seam(c, np.where(u, .020 - m(W), -1), u, "#cfcabd", 1, .0008)
        ankle(s, c, u, .10, .024)
        vamp(s, c, u, .78, depth=.0006)

    return dict(label="Figure skates", tags=["ice", "skating", "figure skater", "ice skates", "winter", "sport", "rink"], shaft=True, sole=s.sole + tall), parts, paint, s


@style
def boots_combat():
    s = Shoe(sole=.016, heel_sole=.012, heel=.016, toe=dict(extra=.015, height=.047, round=.022, point=2.25, spring=.007), gap=.0045, top=[(-.1, 74), (.05, 76), (.2, 84), (.40, 106)], shaft=dict(top=.205, ease=.014, folds=.0030, fold_at=.105))
    X = s.upper()
    r_v, r1 = s.r_at(.72), s.r_height(.196)
    up, inn, re, qe = laced(s, X, r_v, r1, .0085, .015, 9, th=.0024, collar=0, fabric="leather", color=BLACK, area=1)
    parts = [up, trim(up, inn, .05, "canvas", "#2a2a28")]
    parts += heeled(s, dict(fabric="rubber", color="#161616", breast=.30), welt=.0055, cup=.004, color="#161616", wall="rubber", lug=(.0055, 2))
    parts += s.tongue(r_v - .006, r1 + .016, .020, .032, .0034, .0012, fabric="canvas", color="#1d1d1c") + s.lace(re, qe, "round", .0038, .0034, fabric="twill", color="#17171a", area=2) + s.eyelets(re, qe, .0034, .0010, fabric="black_metal", color="#3a3a3c")
    parts += s.ring(.193, .020, .005, -.0008, "cuff", fabric="padded_leather", color=BLACK, area=1) if False else []

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .10)
        painted_laces(c, u | c.at("tongue"), re, qe, "#17171a", .004)
        toe = np.where(u, .062 - tipdist(s, c) - 2 * m(S) ** 2, -1)
        seam(c, toe, u, "#3c3a38", 2, .0012)
        stay = np.where(u & (m(R) > r_v - .014), .030 - np.abs(m(Q)), -1)
        seam(c, stay, u, "#3c3a38", 2, .0012)
        back = np.where(u, .015 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#3c3a38", 2, .0012)
        q = np.where(u & (m(Y) < .11), .085 + .7 * (m(Y) - .02) - m(T), -1)
        seam(c, q, u, "#3c3a38", 2, .0010)
        top = np.where(u, .024 - m(W), -1)
        c.H += .0016 * u * np.sin(np.clip(m(W) / .024, 0, 1) * np.pi)  # padded collar
        seam(c, top, u, "#3c3a38", 1, .0008)
        ankle(s, c, u, .10, .026)
        vamp(s, c, u, .78, depth=.0008)
        welt_line(c, "#d9b36a", .0045, .0050)
        rubber_wall(c, (.0075,))

    return dict(label="Combat boots", tags=["everyday", "soldier", "punk", "goth", "tactical"], shaft=True, sole=s.sole), parts, paint, s


@style
def boots_chelsea():
    s = Shoe(sole=.007, heel_sole=.006, heel=.016, toe=dict(extra=.018, height=.037, round=.019, point=1.95, spring=.008), gap=.0036, top=[(-.1, 72), (.05, 73), (.2, 80), (.38, 98)], shaft=dict(top=.142, ease=.006, curve=lambda a: .006 * np.cos(2 * a)))
    X = s.upper()
    up, inn = closed(s, X, .0020, fabric="leather", color=BROWN, area=1)
    side = lambda x: .024 + .45 * np.clip(x[..., 3 + Y] - .085, 0, .1)
    mid = lambda x: np.abs(x[..., 3 + T] - .092 + .10 * (x[..., 3 + Y] - .09))
    f = lambda x: np.minimum(side(x) - mid(x), np.minimum(x[..., 3 + Y] - .058 - 9 * mid(x) ** 2, np.abs(x[..., 3 + S]) - .012 if False else 1.0))
    a, b_ = cut(up, f(up.X), "both")
    a = dataclasses.replace(a, name="gore", fabric="rib_knit", color="#1c1613", area=2)
    parts = [dataclasses.replace(b_, name="upper"), a, trim(up, inn, .05, "leather", "#a8835a")] + heeled(s, color="#23160f")
    parts += [tidy(p) for t0, sg in ((.012, 0),) for p in tab(s, X, 0)]

    def paint(c):
        u, m = c.at("upper"), c.col
        x = c.X
        c.worn(u, .14)
        polish(c, u, s)
        z = f(x)
        c.stitch(-z - .0022, u, "#7a5638")
        c.edge(-z, u | c.at("gore"), .0012)
        c.H += .0005 * c.at("gore") * np.sin(m(A) / .0016 * np.pi)
        ankle(s, c, u, .080, .018, .0007)
        vamp(s, c, u, .79)
        welt_line(c, "#a88a63")
        leather_heel(c)

    return dict(label="Chelsea boots", tags=["everyday", "business", "autumn"], sole=s.sole), parts, paint, s


def tab(s, X, col, w=.009, up=.020, down=.018, th=.0014, fabric="webbing", color="#1c1613", area=2):
    """Pull loop at the upper edge of a boot, at net column `col`."""
    E, N = X[col, -1], s.normal(X[col, -1][None])[0]
    D = X[col, -4]
    y = geom.normalize(E - D)
    side = np.cross(N, y)
    path = np.array([E - y * down + N * .0016, E - y * .004 + N * .0024, E + y * up * .6 + N * .0050, E + y * up + N * .0010, E + y * up * .6 - N * .0040, E - y * .004 - N * .0034, E - y * down - N * .0030])
    q = smooth_curve(path, 26)
    # the wide side of the band looks away from the loop
    c = q.mean(0)
    t = geom.normalize(np.gradient(q, axis=0))
    return [tube(columns(q, np.zeros((26, 8))), oval(th, w * 2, 10, 5), side if False else np.cross(t, np.cross(side, t)), name="tab", fabric=fabric, color=color, area=area)]


@style
def boots_hiking():
    s = Shoe(sole=.024, heel_sole=.024, heel=.012, toe=dict(extra=.016, height=.049, round=.023, point=2.1, spring=.014), gap=lambda t, y: .0050 + .003 * step(-t, -.45, -.15) * step(y, .03, .07), top=[(-.1, 74), (.05, 76), (.2, 84), (.38, 102)], shaft=dict(top=.142, ease=.010, curve=lambda a: .006 * np.cos(a)))
    X = s.upper()
    r_v, r1 = s.r_at(.72), s.r_height(.136)
    up, inn, re, qe = laced(s, X, r_v, r1, .0085, .014, 7, th=.0026, collar=0, fabric="nubuck", color="#6d4c30", area=1)
    y = lambda x: np.minimum(np.minimum(x[..., 3 + Y] - .040, .125 - x[..., 3 + T]), np.minimum(np.abs(x[..., 3 + Q]) - .034, x[..., 3 + T] - .040))
    a, b_ = cut(up, y(up.X), "both")
    a = dataclasses.replace(a, name="side", fabric="cordura", color="#3e4238", area=2)
    parts = [dataclasses.replace(b_, name="upper"), a, trim(up, inn, .05, "jersey", "#33352f")]
    parts += s.sole_part(cup=lambda t: .009 + .008 * step(t, .82, .98) + .006 * step(-t, -.2, -.03), welt=.0050, flare=.002, bulge=.002, rows=6, bev=.002, fabric="rubber", color="#262523", lug=(.006, 2))
    parts += s.tongue(r_v - .006, r1 + .024, .020, .031, .0060, .0012, puff=.5, fabric="cordura", color="#3e4238", area=2) + s.lace(re, qe, "round", .0040, .0036, color="#b5402a") + s.eyelets(re, qe, .0032, .0011, fabric="steel", color="#8d8f92")

    def paint(c):
        u, m = c.at("upper", "side"), c.col
        c.worn(u, .12)
        painted_laces(c, u | c.at("tongue"), re, qe, "#b5402a", .004)
        z = -y(c.X)
        c.edge(z, u, .0014)
        c.stitch(z - .0024, u & (z > 0), "#c9a878"), c.stitch(z - .0050, u & (z > 0), "#c9a878")
        toe = np.where(u, .030 - tipdist(s, c) - .35 * np.clip(m(Y) - .03, 0, 1), -1)  # rubber bumper
        c.fill(toe > 0, "#2a2927", 3)
        c.edge(toe, u, .0018)
        stay = np.where(u & (m(R) > r_v - .014), .027 - np.abs(m(Q)), -1)
        seam(c, stay, u, "#c9a878", 1, .0012)
        c.H += .0020 * u * np.sin(np.clip(m(W) / .026, 0, 1) * np.pi)
        seam(c, np.where(u, .026 - m(W), -1), u, "#c9a878", 1, .0006)
        heel = np.where(u, np.minimum(.034 - m(T), .050 - m(Y)), -1)
        seam(c, heel, u, "#c9a878", 2, .0014)
        vamp(s, c, u, .78, depth=.0006)
        rubber_wall(c, (.012, .016))

    return dict(label="Hiking boots", tags=["everyday", "outdoor", "hiking", "worker"], shaft=False, sole=s.sole), parts, paint, s


@style
def boots_cowboy():
    s = Shoe(sole=.006, heel_sole=.006, heel=.036, toe=dict(extra=.026, height=.035, round=.017, point=1.55, spring=.010, side=-.008), gap=.0036, top=[(-.1, 70), (.05, 72), (.2, 82), (.40, 108)], shaft=dict(top=.300, ease=.020, curve=lambda a: .022 * np.cos(2 * a), folds=.0036, fold_at=.120, fold_width=.045), margin=-.001)
    X = s.upper()
    up, inn = closed(s, X, .0020, fabric="leather_grain", color="#7a4524", area=1)
    y = lambda x: x[..., 3 + Y] - (.098 + .030 * np.cos(np.clip(x[..., 3 + T] / .17, 0, 1) * 2 * np.pi) * .6 + .012 * np.sin(np.clip(x[..., 3 + T], 0, .2) * 40))
    parts = [up, trim(up, inn, .06, "leather", "#b08a5e")] + heeled(s, dict(shrink=(.74, .84), back=.010, curve=.004, breast=.25), color="#2a1a10")
    parts += [p for k in (int(s.M * .27), int(s.M * .73)) for p in tab(s, X, k, .013, .026, .030, .0016, "leather", "#5f3318", 1)]

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .22, 14)
        polish(c, u, s)
        z = y(c.X)
        c.fill(np.where(u, z, -1) > 0, "#8a5530", 2)
        c.edge(np.where(u, -z, -1), u, .0014)
        c.stitch(-z - .0024, u, "#e2c08c"), c.stitch(-z - .0046, u, "#e2c08c")
        # three nested arches in front and behind
        g = np.arctan2(c.P[..., 0] - s.cen(c.P[..., 1])[..., 0], c.P[..., 2] - s.cen(c.P[..., 1])[..., 1])
        x = 1 - np.abs(((g / np.pi + .5) % 1) - .5) * 2  # 1 in the middle of front and back, 0 at the side seams
        lim = u & (m(Y) > .132) & (m(W) > .012)
        for k in range(3):
            h = .150 + .115 * step(x, .10 + .10 * k, .75 + .08 * k) - .010 * k + .012 * np.sin(x * np.pi * 3)
            c.stitch(np.where(lim, h - m(Y), -1), lim, ["#e2c08c", "#b9683c", "#e2c08c"][k], width=.0010)
        sd = np.abs(((m(A) / s.length * 2 + .5) % 1) - .5) * s.length / 2  # side seams
        c.ridge(np.where(u & (z > 0), sd, 1), u, .0016, .0016)
        c.fill(u & (m(W) < .005), "#4a2814", 1)
        c.groove(m(W) - .005, u)
        # stitched wrinkle on the toe
        f_ = tipdist(s, c)
        for k in range(3):
            c.stitch(np.where(u & (m(Y) > .016), .062 + .010 * k + .012 * np.cos(np.clip(m(S) / .026, -1, 1) * np.pi * 1.5) - f_, -1), u & (m(Y) > .016), "#e2c08c", width=.0009)
        ankle(s, c, u, .115, .030, .0012)
        vamp(s, c, u, .78)
        welt_line(c, "#cdb48a")
        leather_heel(c)

    return dict(label="Cowboy boots", tags=["cowboy", "western", "country", "biker"], shaft=True, sole=s.sole), parts, paint, s


@style
def boots_knee():
    s = Shoe(sole=.006, heel_sole=.004, heel=.055, toe=dict(extra=.020, height=.031, round=.016, point=1.75, spring=.006, side=-.006), gap=.0030, top=[(-.1, 66), (.05, 68), (.2, 80), (.42, 108)], shaft=dict(top=.395, ease=.012, curve=lambda a: .010 * np.cos(a), folds=.0034, fold_at=.125, fold_width=.045), margin=-.0015)
    X = s.upper()
    up, inn = closed(s, X, .0016, fabric="leather", color="#241815", area=1)
    parts = [up, trim(up, inn, .06, "suede", "#8a6a52")] + heeled(s, dict(shrink=(.80, .86), breast=.24, cap_h=.004, back=.003), welt=.0016, cup=.0010, color="#19110e")

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .10)
        polish(c, u, s, .15)
        d = np.abs(m(A) - .52 * s.length)
        in_ = np.where(u, m(A) - .76 * s.length, 9)  # zip on the inner side
        zip_ = u & (np.abs(in_) < .0045) & (m(Y) > .035)
        c.fill(zip_, "#120d0b")
        x = (m(Y) / .0022) % 1
        c.fill(zip_ & (np.abs(in_) < .0020) & (x < .55), "#a89a80", 3)
        c.H += .0006 * (zip_ & (np.abs(in_) < .0020) & (x < .55))
        c.edge(np.where(u & (m(Y) > .033), np.abs(in_) - .0045, 1), u & (np.abs(in_) < .02) & (m(Y) > .035), .0010)
        c.stitch(np.where(u, np.abs(in_) - .0075, 1), u & (np.abs(in_) < .02) & (m(Y) > .035), "#4a342b")
        back = np.minimum(m(A), s.length - m(A))
        c.groove(np.where(u, back, 9), u & (m(Y) > .02), .0007, .0006)
        c.stitch(np.where(u, back - .0025, 9), u & (m(Y) > .02), "#4a342b")
        c.stitch(np.where(u, m(W) - .005, 9), u, "#4a342b")
        ankle(s, c, u, .125, .030, .0012)
        ankle(s, c, u, .20, .05, .0005, .1)
        vamp(s, c, u, .78, depth=.0005)
        leather_heel(c)

    return dict(label="Knee-high leather boots", tags=["everyday", "autumn", "elegant"], cut="female", shaft=True, sole=s.sole), parts, paint, s


@style
def boots_riding():
    s = Shoe(sole=.006, heel_sole=.005, heel=.018, toe=dict(extra=.014, height=.038, round=.019, point=2.0, spring=.006), gap=.0034, top=[(-.1, 70), (.05, 72), (.2, 82), (.40, 104)], shaft=dict(top=.420, ease=.010, curve=lambda a: .016 * np.cos(a), folds=.0036, fold_at=.115, fold_width=.045))
    X = s.upper()
    up, inn = closed(s, X, .0020, fabric="leather", color="#17130f", area=1)
    parts = [up, trim(up, inn, .06, "leather", "#8d6a45")] + heeled(s, color="#17100b")
    parts += s.ring(.365, .016, .0022, .0004, "strap", fabric="leather", color="#17130f", area=1, slope=-.004)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .10)
        polish(c, u, s, .15)
        cuff = np.where(u, .060 - m(W), -1)
        c.fill(cuff > 0, "#33231a", 2)  # a light brown top glows orange on every black uniform
        seam(c, cuff, u, "#b98f62", 1, .0014)
        back = np.where(u, .010 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#3a3029", 1)
        ankle(s, c, u, .110, .030, .0013)
        ankle(s, c, u, .19, .05, .0005, .1)
        vamp(s, c, u, .79)
        welt_line(c, "#8f7a5c")
        leather_heel(c)

    return dict(label="Riding boots", tags=["riding", "historic", "pirate", "steampunk"], shaft=True, sole=s.sole), parts, paint, s


@style
def boots_winter():
    s = Shoe(sole=.026, heel_sole=.026, heel=.008, toe=dict(extra=.018, height=.052, round=.024, point=2.2, spring=.010), gap=.0075, top=[(-.1, 76), (.05, 78), (.2, 86), (.40, 108)], shaft=dict(top=.190, ease=.018, folds=.0030, fold_at=.108, fold_width=.026))
    X = s.upper()
    r_v, r1 = s.r_at(.70), s.r_height(.178)
    up, inn, re, qe = laced(s, X, r_v, r1, .0085, .015, 7, th=.0030, fabric="nubuck", color="#8b6844", area=1)
    parts = [up, trim(up, inn, .04, "fleece", "#e7dcc8")]
    parts += s.sole_part(cup=lambda t: .016 + .010 * step(t, .85, .98), welt=.0045, flare=.002, bulge=.003, rows=6, bev=.002, fabric="rubber", color="#3a2c22", lug=(.005, 2))
    parts += s.tongue(r_v - .006, r1 + .010, .021, .034, .0060, .0012, puff=.4, fabric="nubuck", color="#8b6844") + s.lace(re, qe, "round", .0044, .0040, color="#4a3526") + s.eyelets(re, qe, .0036, .0012, fabric="brass", color="#b9924e")
    parts += s.ring(.188, .036, .015, -.002, "fur", rows=7, fabric="fur_short", color="#e3d6bf", area=2)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .14)
        painted_laces(c, u | c.at("tongue"), re, qe, "#4a3526", .0045)
        toe = np.where(u, .042 - tipdist(s, c) - 2 * m(S) ** 2, -1)
        c.fill(toe > 0, "#5a4230", 1)
        seam(c, toe, u, "#d9bd92", 2, .0014)
        stay = np.where(u & (m(R) > r_v - .014), .031 - np.abs(m(Q)), -1)
        seam(c, stay, u, "#d9bd92", 2, .0012)
        heel = np.where(u, np.minimum(.045 - m(T), .068 - m(Y)), -1)
        c.fill(heel > 0, "#5a4230", 1)
        seam(c, heel, u, "#d9bd92", 2, .0014)
        fur = c.at("fur")
        n = c.noise(330, 3, 4)
        c.H += .003 * n * fur
        c.shade(1 + .5 * n * fur)
        ankle(s, c, u, .105, .026, .0010)
        vamp(s, c, u, .78, depth=.0007)
        rubber_wall(c, (.012, .020))

    return dict(label="Lined winter boots", tags=["everyday", "winter", "snow", "outdoor"], shaft=True, sole=s.sole), parts, paint, s


@style
def boots_rain():
    s = Shoe(sole=.018, heel_sole=.014, heel=.014, toe=dict(extra=.018, height=.050, round=.024, point=2.3, spring=.006), gap=.0062, top=[(-.1, 78), (.05, 80), (.2, 88), (.42, 116)], shaft=dict(top=.320, ease=.022, curve=lambda a: .010 * np.cos(a), folds=.0024, fold_at=.118, fold_width=.034))
    X = s.upper()
    up, inn = closed(s, X, .0024, fabric="vinyl", color="#2f4a35", area=1)
    parts = [up, trim(up, inn, .06, "jersey", "#cfc8b8")] + s.sole_part(cup=.012, welt=.0040, bulge=.0005, rows=4, fabric="vinyl", color="#26392b", lug=(.004, 2))

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .04)
        top = np.where(u, .012 - m(W), -1)
        c.fill(top > 0, "#26392b", 2)
        c.edge(top, u, .0012, dark=.2)
        for x in (.030, .034):
            c.ridge(np.where(u, m(V) - x, 1), u, .0010, .0009)
        toe = np.where(u, .036 - tipdist(s, c) - 2 * m(S) ** 2, -1)
        c.edge(toe, u, .0010, dark=.15)
        back = np.minimum(m(A), s.length - m(A))
        c.ridge(np.where(u, back, 1), u, .0016, .0010)
        ankle(s, c, u, .115, .034, .0016, .12)
        vamp(s, c, u, .77, depth=.0009, dark=.08)
        rubber_wall(c, (.010, .013))

    return dict(label="Rain boots", tags=["rain", "farmer", "worker", "outdoor"], shaft=True, sole=s.sole), parts, paint, s


@style
def boots_ankle():
    s = Shoe(sole=.006, heel_sole=.005, heel=.048, toe=dict(extra=.018, height=.034, round=.018, point=1.85, spring=.006, side=-.005), gap=.0032, top=[(-.1, 66), (.05, 68), (.2, 78), (.42, 104)], shaft=dict(top=.142, ease=.006, curve=lambda a: -.008 * np.cos(a)), margin=-.001)
    X = s.upper()
    up, inn = closed(s, X, .0018, fabric="suede", color="#6a4a36", area=1)
    parts = [up, trim(up, inn, .05, "leather", "#c0a07c")] + heeled(s, dict(shrink=(.86, .90), breast=.25, cap_h=.004, back=.002), welt=.0020, cup=.0012, color="#3a261a")

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .16, 30)
        in_ = np.where(u, m(A) - .76 * s.length, 9)
        zip_ = u & (np.abs(in_) < .0045) & (m(Y) > .030)
        c.fill(zip_, "#2a1d15")
        x = (m(Y) / .0022) % 1
        c.fill(zip_ & (np.abs(in_) < .0020) & (x < .55), "#b7a27a", 3)
        c.H += .0006 * (zip_ & (np.abs(in_) < .0020) & (x < .55))
        q = np.where(u, .075 + .8 * (m(Y) - .02) - m(T), -1)
        seam(c, q, u, "#8d6a4e", 1, .0010)
        c.stitch(np.where(u, m(W) - .004, 9), u, "#8d6a4e")
        ankle(s, c, u, .118, .020, .0008, .1)
        vamp(s, c, u, .79, depth=.0005, dark=.1)
        leather_heel(c)

    return dict(label="Suede ankle boots", tags=["everyday", "autumn", "elegant"], cut="female", sole=s.sole), parts, paint, s


@style
def boots_medieval():
    s = Shoe(sole=.005, toe=dict(extra=.014, height=.033, round=.017, point=1.75, spring=.006), gap=.0040, top=[(-.1, 70), (.05, 72), (.2, 82), (.40, 104)], shaft=dict(top=.235, ease=.022, curve=lambda a: .006 * np.cos(3 * a), folds=.0045, fold_at=.130, fold_width=.06))
    X = s.upper()
    up, inn = closed(s, X, .0022, fabric="suede", color="#5b4029", area=1)
    parts = [up, trim(up, inn, .06, "suede", "#7b5a3c", 1)] + s.sole_part(cup=.002, welt=.0018, bulge=0, rows=2, bev=.0008, fabric="leather", color="#2e2015")
    for h in (.112, .150, .188):
        parts += s.ring(h, .013, .0022, .0006, "strap", fabric="leather_worn", color="#3a2616", area=2, slope=.004)
        a = 1.25
        c = s.cen(np.array([h + s.floor(.05)]))[0]
        P = np.array([c[0] + np.sin(a) * .2, h - .004 * np.cos(a), c[1] + np.cos(a) * .2])
        d, _ = s.L.hit(s.U, np.array([[c[0], P[1], c[1]]]), np.array([[np.sin(a), 0, np.cos(a)]]), np.linspace(0, .15, 121))
        O = np.array([c[0], P[1], c[1]]) + np.array([np.sin(a), 0, np.cos(a)]) * (d[0] + .0042)
        sq = oval(.020, .018, 20, 5)
        t = np.array([np.cos(a), 0, -np.sin(a)])
        C = O + sq[:, :1] * t + sq[:, 1:] * np.array([0, 1.0, 0])
        parts.append(tube(columns(C, np.zeros((20, 8))), oval(.0026, .0022, 6), np.array([np.sin(a), 0, np.cos(a)]), closed=True, name="buckle", fabric="brass", color="#a98546", area=3, keep=3))

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .25, 20)
        back = np.where(u, .008 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#2c1d12", 1)
        q = np.where(u, .100 + .8 * (m(Y) - .02) - m(T), -1)
        seam(c, q, u, "#2c1d12", 1, .0014)
        c.stitch(np.where(u, m(W) - .007, 9), u, "#2c1d12", length=.005, gap=.003, width=.0011)
        st = c.at("strap") & (m(Y) > -5)
        c.stitch(m(V) - .0025, st, "#a08258"), c.stitch(m(W) - .0025, st, "#a08258")
        ankle(s, c, u, .095, .024, .0014)
        ankle(s, c, u, .17, .05, .0010, .12)
        vamp(s, c, u, .78, depth=.0009)

    return dict(label="Medieval strapped boots", tags=["medieval", "fantasy", "elf", "assassin", "viking"], shaft=True, sole=s.sole), parts, paint, s


# ---------------------------------------------------------------- town shoes

def town(heel=.014, extra=.022, height=.034, point=1.85, top=None, **k):
    return Shoe(sole=.0065, heel_sole=.006, heel=heel, toe=dict(extra=extra, height=height, round=.017, point=point, spring=.008) | k.pop("toe", {}), gap=lambda t, y: .0030 + .001 * step(-t, -.45, -.15), top=top or [(-.1, 66), (.03, 65), (.12, 57), (.22, 49), (.32, 54), (.42, 68), (.49, 80)], **k)


@style
def shoes_oxford():
    s = town()
    X = s.upper()
    r_v, r1 = s.r_at(.66), s.r_at(.49)
    up, inn, re, qe = laced(s, X, r_v, r1, .0028, .0060, 5, th=.0016, eye_in=.007, fabric="leather", color=BLACK, area=1, low=.008)
    parts = [up, trim(up, inn, .05, "leather", "#b08f66")] + heeled(s, color="#15100d") + s.tongue(r_v - .006, r1 + .012, .018, .026, .0022, .0012, color=BLACK)
    parts += s.lace(re, qe, "round", .0024, .0022, color="#121214", area=2, loops=.85, cross=False, over=.0006)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .08)
        painted_laces(c, u | c.at("tongue"), re, qe, "#121214", .0026, False)
        toe = np.where(u, .062 - tipdist(s, c) - 1.5 * m(S) ** 2, -1)
        seam(c, toe, u, "#3a3532", 2, .0011)
        q = np.where(u, m(R) - (r_v - .006) - 9 * m(Q) ** 2, -1)  # quarters lie under the vamp
        q = np.where(u & (np.abs(m(Q)) < .045), -q, -1)
        seam(c, np.where(u, q, -1), u & (m(Y) > .012), "#3a3532", 2, .0010)
        back = np.where(u, .006 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#3a3532", 1)
        c.stitch(np.where(u, m(W) - .003, 9), u, "#3a3532")
        z = np.zeros(u.shape, np.float32)
        for r, qq in zip(re, qe):
            z = np.maximum(z, np.clip(1.4 - np.hypot(m(R) - r, np.abs(m(Q)) - qq) / .0016, 0, 1))
        c.holes((z * u * 255).astype(np.uint8), .0005)
        vamp(s, c, u, .75, .012, .0005)
        welt_line(c, "#6b5d49")
        leather_heel(c)

    return dict(label="Oxford shoes", tags=["everyday", "business", "formal", "wedding"], sole=s.sole), parts, paint, s


@style
def shoes_brogue():
    s = town(extra=.020, height=.036, point=1.95)
    X = s.upper()
    r_v, r1 = s.r_at(.66), s.r_at(.49)
    up, inn, re, qe = laced(s, X, r_v, r1, .0045, .0085, 5, th=.0018, eye_in=.007, fabric="leather", color="#7b4526", area=1, low=.008)
    parts = [up, trim(up, inn, .05, "leather", "#c2a077")] + heeled(s, color="#3a2214") + s.tongue(r_v - .006, r1 + .012, .018, .027, .0024, .0012, color="#6f3d21")
    parts += s.lace(re, qe, "round", .0026, .0024, color="#3a2214", area=2, loops=.85, over=.0006)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .20, 16)
        polish(c, u, s, .3)
        painted_laces(c, u | c.at("tongue"), re, qe, "#3a2214", .0026)
        dark = (.0013, .0006, .0006)
        aq = np.abs(m(Q))
        wing = np.where(u, .062 + .9 * np.clip(aq - .012, 0, 1) + .010 * np.exp(-(aq / .006) ** 2) - m(R), -1)  # wing tip
        wing = np.where(u & (aq < .06), wing, np.where(u, .110 - (s.T - m(T)), -1))
        seam(c, wing, u, "#c08a58", 1, .0012, .0018)
        c.dots(wing - .0058, u, .0042, every=dark)
        stay = np.where(u & (m(R) > r_v - .008), .024 - aq, -1)
        seam(c, stay, u, "#c08a58", 1, .0010, .0018)
        c.dots(stay - .0050, u & (m(R) > r_v - .004), .0042, every=dark)
        heel = np.where(u, .042 - .25 * m(Y) - m(T), -1)
        seam(c, heel, u, "#c08a58", 1, .0010, .0018)
        c.dots(heel - .0056, u, .0042, every=dark)
        c.stitch(np.where(u, m(W) - .003, 9), u, "#c08a58")
        r = m(R) - .034  # medallion
        for k, (rad, n) in enumerate(((.0045, 6), (.0090, 12))):
            a = np.arctan2(m(Q), r)
            d = np.hypot(np.hypot(m(Q), r) - rad, rad * (((a / (2 * np.pi) * n + .5) % 1) - .5) * 2 * np.pi / n)
            c.holes((np.clip(1.5 - d / (.0010 if k else .0013), 0, 1) * u * 255).astype(np.uint8), .0006)
        c.holes((np.clip(1.5 - np.hypot(m(Q), r) / .0015, 0, 1) * u * 255).astype(np.uint8), .0006)
        vamp(s, c, u, .75, .012, .0005)
        welt_line(c, "#c9a878")
        leather_heel(c)

    return dict(label="Brogues", tags=["everyday", "business", "country", "vintage"], sole=s.sole), parts, paint, s


@style
def shoes_derby():
    s = town(extra=.018, height=.038, point=2.05, heel=.016)
    X = s.upper()
    r_v, r1 = s.r_at(.65), s.r_at(.49)
    up, inn, re, qe = laced(s, X, r_v, r1, .0060, .0100, 4, th=.0020, eye_in=.007, fabric="leather", color="#5a1f1c", area=1, low=.009)
    parts = [up, trim(up, inn, .05, "leather", "#b08f66")] + heeled(s, dict(fabric="rubber", color="#1a1716"), welt=.0055, color="#1a1716", wall="rubber") + s.tongue(r_v - .006, r1 + .012, .019, .027, .0026, .0012, color="#4e1b18")
    parts += s.lace(re, qe, "round", .0030, .0028, color="#2a1110", area=2, loops=.85, over=.0008)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .10)
        painted_laces(c, u | c.at("tongue"), re, qe, "#2a1110", .003)
        q = np.where(u, m(R) - (r_v - .012) - .15 * np.abs(m(Q)) - 5 * m(Q) ** 2, -1)
        seam(c, np.where(u, q, -1), u & (m(Y) > .010), "#d9b54a", 2, .0014)
        c.stitch(np.where(u, m(W) - .003, 9), u, "#d9b54a")
        back = np.where(u, .008 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#d9b54a", 1)
        vamp(s, c, u, .77, .014, .0007)
        welt_line(c, "#e0c050", .0045, .0056)
        rubber_wall(c, (.004,))

    return dict(label="Derby shoes", tags=["everyday", "punk", "school", "vintage"], sole=s.sole), parts, paint, s


def moc(s, m, c, wide=.024, r0=.022):
    """Distance to the moccasin seam: a U around the toes (positive on the top)."""
    x = np.where(m(R) < r0 + wide, np.hypot(m(R) - r0 - wide, m(Q)), np.abs(m(Q)))
    return wide + .002 * step(m(R), .05, .10) - x


def puckered(c, f, m, along, height=.0014):
    c.ridge(np.where(m, f, 1), m, .0016, height)
    c.H += .0005 * np.exp(-(f / .0045) ** 2) * m * np.sin(along / .0017 * np.pi)
    c.shade(1 - .25 * np.exp(-((f + .0026) / .0012) ** 2) * m - .10 * np.exp(-((f - .0026) / .0012) ** 2) * m)
    c.stitch(f - .0004, m, "#3a2a20", .0032, .0016, .0008)


@style
def shoes_loafer():
    s = town(top=[(-.1, 62), (.03, 60), (.12, 50), (.22, 43), (.32, 46), (.44, 58), (.55, 70)], extra=.016, height=.036, point=2.0)
    X = s.upper()
    up, inn = closed(s, X, .0018, fabric="leather", color="#4b2317", area=1)
    r = s.r_at(.655)
    parts = [up, trim(up, inn, .05, "leather", "#c2a077")] + heeled(s, color="#23130c") + s.strap(r, -.047, .047, .017, .0020, .0002, name="strap", fabric="leather", color="#4b2317", area=1, taper=lambda x: 1 + .45 * x ** 2)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u | c.at("strap"), .14, 18)
        polish(c, u, s, .3)
        f = moc(s, m, c)
        on = u & (m(R) < r + .004) & (np.abs(m(Q)) < .05)
        puckered(c, np.where(on, f, 1), on, m(R) + np.abs(m(Q)))
        st = c.at("strap") & (m(Y) > -5)
        c.stitch(m(V) - .002, st, "#8a5a3a"), c.stitch(m(W) - .002, st, "#8a5a3a")
        k = np.minimum(.0030 - np.abs(m(V) - .0085), .011 - np.abs(m(Q)))  # the slot for the coin
        k = np.where(st, np.minimum(k, .0125 - np.abs(m(Q)) - .8 * np.abs(m(V) - .0085)), -1)
        c.H -= .0010 * step(k, 0, .0005)
        c.shade(1 - .6 * step(k, 0, .0004))
        c.stitch(np.where(u, m(W) - .003, 9), u, "#8a5a3a")
        back = np.where(u, .009 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#8a5a3a", 1)
        vamp(s, c, u, .765, .012, .0004)
        welt_line(c, "#a98c66")
        leather_heel(c)

    return dict(label="Penny loafers", tags=["everyday", "business", "school", "smart"], sole=s.sole), parts, paint, s


@style
def shoes_deck():
    s = Shoe(sole=.016, toe=dict(extra=.014, height=.037, round=.018, point=2.1, spring=.006), gap=.0034, top=[(-.1, 62), (.03, 60), (.12, 50), (.22, 44), (.32, 48), (.43, 62), (.50, 72)])
    X = s.upper()
    r_v, r1 = s.r_at(.615), s.r_at(.50)
    up, inn, re, qe = laced(s, X, r_v, r1, .0060, .0100, 3, th=.0020, eye_in=.007, fabric="nubuck", color="#8c5f3a", area=1, low=.008)
    parts = [up, trim(up, inn, .05, "leather", "#d2b48c")] + s.sole_part(cup=.004, welt=.0032, bulge=0, rows=4, fabric="plastic", color="#efece4") + s.tongue(r_v - .008, r1 + .010, .018, .026, .0024, .0012, fabric="nubuck", color="#8c5f3a")
    parts += s.lace(re, qe, "round", .0034, .0030, color="#d9c7a4", area=2, loops=.85, over=.0008) + s.eyelets(re, qe, .0030, .0008, fabric="brass", color="#b9924e")

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .16, 24)
        painted_laces(c, u | c.at("tongue"), re, qe, "#d9c7a4", .0034)
        on = u & (m(R) < r_v + .004) & (np.abs(m(Q)) < .05)
        puckered(c, np.where(on, moc(s, m, c), 1), on, m(R) + np.abs(m(Q)))
        band = np.where(u & (m(T) < .150), .0030 - np.abs(m(W) - .011), -1)  # leather lace around the collar
        dash = (m(A) / .020) % 1 < .62
        c.fill((band > 0) & dash, "#d9c7a4", 2)
        c.edge(np.where(dash, band, -1), u, .0014, dark=.3)
        heel = np.where(u, np.minimum(.022 - m(T), .05 - m(W)), -1)
        seam(c, heel, u, "#e6d3ac", 1)
        c.stitch(np.where(u, m(W) - .003, 9), u, "#e6d3ac")
        welt_line(c, "#d6cfbf", .0040)
        rubber_wall(c, (.004,))
        vamp(s, c, u, .78, .012, .0005)

    return dict(label="Deck shoes", tags=["everyday", "summer", "sailing", "beach"], sole=s.sole), parts, paint, s


@style
def shoes_espadrille():
    s = Shoe(sole=.018, toe=dict(extra=.010, height=.036, round=.018, point=2.2, spring=.004), gap=.0030, top=[(-.1, 58), (.03, 56), (.12, 47), (.22, 41), (.34, 44), (.46, 56), (.56, 66)])
    X = s.upper()
    up, inn = closed(s, X, .0014, fabric="canvas", color="#a4543a", area=1)
    parts = [up, trim(up, inn, .05, "canvas", "#e2d6bd")] + s.sole_part(cup=.004, welt=.0034, bulge=.0018, rows=6, fabric="burlap", color="#cbb084")

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .06)
        w = c.at("sole") & ~c.at("sole_under")
        y = (m(V) - .003) / .0050
        k = np.floor(y)
        z = np.sin(np.pi * (y % 1))
        tw = np.sin((m(A) / .0050 + (y % 1) * .9 + k * .5) * 2 * np.pi)
        c.H += w * (.0016 * z + .0006 * tw * z)
        c.shade(1 - w * (.45 * (1 - z) ** 3 + .12 * np.clip(-tw, 0, 1)))
        toe = np.where(u, .060 - tipdist(s, c) - 3 * m(S) ** 2, -1)
        c.stitch(toe, u, "#d8c8a4"), c.stitch(np.where(u, m(W) - .005, 9), u, "#d8c8a4")
        x = np.where(u & (m(V) < .009), np.abs(((m(A) / .008) % 1) - .5) * .008 - .0006, 1)  # blanket stitch to the sole
        c.fill(x < 0, "#d8c8a4", 3)
        c.H += .0006 * (x < 0)

    return dict(label="Espadrilles", tags=["everyday", "summer", "beach"], sole=s.sole), parts, paint, s


@style
def shoes_flats():
    s = Shoe(sole=.005, heel=.006, heel_sole=.007, toe=dict(extra=.008, height=.027, round=.014, point=2.0, spring=.004, side=-.006), gap=.0022, top=[(-.1, 52), (.03, 50), (.12, 38), (.25, 28), (.45, 25), (.62, 29), (.78, 40)], margin=-.0015)
    X = s.upper(e2=.62)
    up, inn = closed(s, X, .0014, fabric="leather", color="#8e2f35", area=1)
    parts = [up, trim(up, inn, .05, "leather", "#d8bd9c")] + s.sole_part(cup=.0008, welt=.0006, bulge=0, rows=3, bev=.0007, fabric="leather", color="#2a1f1a")
    E = np.concatenate([X[:, -1], X[:1, -1]])[:-1]
    N = s.normal(E)
    parts.append(tube(columns(E + N * .0002, np.zeros((len(E), 8))), oval(.0030, .0026, 8), N, closed=True, name="binding", fabric="leather", color="#7a262c", area=1))
    # small bow
    r = s.r_at(.775) + .002
    P0 = s.chart(np.array([r]), np.array([0.0]), np.array([.0026]))[0]
    for k in (1, -1):
        pts = [(r, 0, .0026), (r + .003, k * .006, .0045), (r + .004, k * .012, .0035), (r, k * .0145, .0030), (r - .004, k * .012, .0032), (r - .003, k * .006, .0036), (r, 0, .0026)]
        q = smooth_curve(np.array(pts), 24)
        P = s.chart(q[:, 0], q[:, 1], q[:, 2])
        nn = geom.normalize(s.chart(q[:, 0], q[:, 1], q[:, 2] + .004) - P)
        parts.append(tube(columns(P, np.zeros((24, 8))), oval(.0044, .0010, 8, 4), nn, name="bow", fabric="satin", color="#7a262c", area=2, keep=3))
    parts.append(tube(columns(s.chart(np.linspace(r - .0035, r + .0035, 7), 0 * np.arange(7.), .0042), np.zeros((7, 8))), oval(.0045, .0034, 8), s.normal(P0[None])[0], name="bow", fabric="satin", color="#7a262c", area=2, keep=3))

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .06)
        back = np.where(u, .006 - np.minimum(m(A), s.length - m(A)), -1)
        seam(c, back, u, "#6a2025", 1, .0006)
        c.stitch(np.where(u, m(W) - .003, 9), u, "#6a2025")
        vamp(s, c, u, .80, .010, .0004)

    return dict(label="Ballet flats", tags=["everyday", "elegant", "summer"], cut="female", sole=s.sole), parts, paint, s


def pump(heel, sole=.004, extra=.016, height=.026, point=1.5, top=None, **k):
    s = Shoe(sole=sole, heel_sole=min(sole, .005), heel=heel, toe=dict(extra=extra, height=height, round=.013, point=point, spring=.004 if sole < .01 else .007, side=-.008) | k.pop("toe", {}), gap=.0020, top=top or [(-.1, 60), (.03, 57), (.12, 43), (.25, 31), (.45, 24), (.62, 26), (.80, 38)], margin=-.0025, **k)
    s.arch = True
    return s


@style
def heels_pump():
    s = pump(.082)
    X = s.upper(e2=.64)
    up, inn = closed(s, X, .0013, fabric="leather", color="#16110f", area=1)
    parts = [up, trim(up, inn, .06, "leather", "#cdb094")] + s.sole_part(cup=.0006, welt=.0004, bulge=0, rows=2, bev=.0006, fabric="leather", color="#16110f", bottom_color="#b08d68", bottom_fabric="leather", area=2)
    parts += s.heel_block(breast=.20, shrink=(.20, .24), back=.006, curve=.004, power=.55, fabric="leather", color="#16110f", area=1, welt=-.0005, bev=.0005)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .04)
        c.stitch(np.where(u, m(W) - .0025, 9), u, "#2c2320", .0022, .0009, .0006)
        c.fill(c.at("heel") & (m(W) < .005) & ~c.at("heel_under"), "#1c1c1c")

    return dict(label="High-heeled pumps", tags=["everyday", "elegant", "business", "party", "formal"], cut="female", sole=s.sole), parts, paint, s


@style
def heels_kitten():
    s = pump(.045, point=1.9, extra=.016, height=.026)
    X = s.upper(e2=.62)
    up, inn = closed(s, X, .0013, fabric="leather", color="#c9ab8e", area=1)
    parts = [up, trim(up, inn, .06, "leather", "#e0cdb4")] + s.sole_part(cup=.0006, welt=.0004, bulge=0, rows=2, bev=.0006, fabric="leather", color="#c9ab8e", bottom_color="#6b4d36", bottom_fabric="leather", area=2)
    parts += s.heel_block(breast=.17, shrink=(.24, .28), back=.004, curve=.003, power=.6, fabric="leather", color="#c9ab8e", area=1, welt=-.0005, bev=.0005)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .04)
        c.stitch(np.where(u, m(W) - .0025, 9), u, "#a98a6d", .0022, .0009, .0006)
        c.fill(c.at("heel") & (m(W) < .005) & ~c.at("heel_under"), "#2a211b")

    return dict(label="Kitten heels", tags=["everyday", "office", "elegant", "business"], cut="female", sole=s.sole), parts, paint, s


@style
def heels_block():
    s = pump(.052, point=1.7, extra=.014, height=.028)
    X = s.upper(e2=.62)
    up, inn = closed(s, X, .0014, fabric="suede", color="#5b2333", area=1)
    parts = [up, trim(up, inn, .06, "leather", "#d8bd9c")] + s.sole_part(cup=.0006, welt=.0004, bulge=0, rows=2, bev=.0006, fabric="leather", color="#3b1721", bottom_color="#2a1c14", bottom_fabric="leather", area=1)
    parts += s.heel_block(breast=.22, shrink=(.78, .84), back=.001, fabric="suede", color="#5b2333", area=1, welt=-.0005, bev=.0008)
    parts += s.ring(.072, .009, .0018, -.0008, "strap", slope=.0, fabric="suede", color="#5b2333", area=1, rows=4)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .10, 40)
        c.stitch(np.where(u, m(W) - .0025, 9), u, "#7d3a4c", .0022, .0009, .0006)

    return dict(label="Block-heel pumps", tags=["everyday", "elegant", "business"], cut="female", sole=s.sole), parts, paint, s


@style
def heels_kitten():
    s = pump(.038, point=1.42, extra=.020, height=.024)
    X = s.upper(e2=.64)
    up, inn = closed(s, X, .0013, fabric="satin", color="#c9b7a2", area=1)
    parts = [up, trim(up, inn, .06, "leather", "#e2ceb4")] + s.sole_part(cup=.0006, welt=.0004, bulge=0, rows=2, bev=.0006, fabric="leather", color="#a8967f", bottom_color="#8a6f52", bottom_fabric="leather", area=1)
    parts += s.heel_block(breast=.18, shrink=(.26, .30), back=.004, curve=.003, power=.6, fabric="leather", color="#a8967f", area=1, welt=-.0005, bev=.0005)

    def paint(c):
        c.worn(c.at("upper"), .03)

    return dict(label="Kitten heels", tags=["elegant", "wedding", "formal", "vintage"], cut="female", sole=s.sole), parts, paint, s


def _maryjane(label, tags, look=("leather", "#17161a"), strap=.011, sole_color="#141214", **k):
    """Round closed toe, low cut, one strap with a buckle over the instep."""
    s = pump(**k)
    fabric, color = look
    X = s.upper(e2=.60)
    up, inn = closed(s, X, .0015, fabric=fabric, color=color, area=1)
    parts = [up, trim(up, inn, .06, "leather", "#c9ad8c")]
    high = s.sole > .015
    if high:
        s.heel_sole = .008
    parts += s.sole_part(cup=.0008, welt=.0016 if high else .0010, bulge=0, rows=5 if high else 3, bev=.0012, fabric="rubber" if high else "leather", color=sole_color, bottom_color="#1a1816", bottom_fabric="rubber", area=1)
    parts += s.heel_block(breast=.25, shrink=(.90, .94), back=.001, power=.8, fabric="rubber" if high else "leather", color=sole_color, area=1, welt=.0004, bev=.0010)
    r = s.r_at(.46)
    parts += s.strap(r, -.066, .066, strap, .0019, .0005, rows=5, name="strap", fabric=fabric, color=color, area=1)
    O = s.chart(np.array([r]), np.array([.040]), np.array([.0040]))[0]  # the buckle sits on the outside
    N = geom.normalize(s.chart(np.array([r]), np.array([.040]), np.array([.01]))[0] - O)
    a = geom.normalize(s.chart(np.array([r + .01]), np.array([.040]), np.array([.0040]))[0] - O)
    b = np.cross(N, a)
    sq = oval(strap + .007, .014, 20, 5)
    parts.append(tube(columns(O + sq[:, :1] * a + sq[:, 1:] * b, np.zeros((20, 8))), oval(.0021, .0017, 6), N, closed=True, name="buckle", fabric="silver", color="#b9bcc2", area=3, keep=3))

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .04)
        c.stitch(np.where(u, m(W) - .0028, 9), u, "#34323a", .0022, .0009, .0006)
        vamp(s, c, u, .80, .012, .0004)
        st = c.at("strap") & (m(Y) > -5)
        c.stitch(m(V) - .0016, st, "#34323a"), c.stitch(m(W) - .0016, st, "#34323a")

    return dict(label=label, tags=tags, cut="female", sole=s.sole), parts, paint, s


@style
def shoes_maryjane_platform():
    return _maryjane("Platform Mary Janes", ["mary janes", "mary jane", "platform", "goth", "punk", "alternative", "party", "strap"], ("vinyl", "#17161a"), .014, heel=.058, sole=.030, point=2.7, extra=.010, height=.037, toe=dict(round=.019, side=-.004))


@style
def shoes_maryjane():
    return _maryjane("Mary Janes", ["mary janes", "mary jane", "everyday", "vintage", "elegant", "1950s", "strap"], heel=.022, sole=.006, point=2.4, extra=.009, height=.031, toe=dict(round=.015, side=-.005))


@style
def heels_platform():
    s = pump(.085, sole=.032, point=2.2, extra=.010, height=.034, toe=dict(round=.017, side=-.004))
    s.arch = True
    X = s.upper(e2=.60)
    up, inn = closed(s, X, .0015, fabric="vinyl", color="#7c1420", area=1)
    parts = [up, trim(up, inn, .06, "leather", "#d8bd9c")]
    s.heel_sole = .006
    parts += s.sole_part(cup=.0006, welt=.0012, bulge=0, rows=5, bev=.0012, fabric="vinyl", color="#5e0f18", bottom_color="#1a1414", bottom_fabric="rubber", area=1)
    parts += s.heel_block(breast=.24, shrink=(.62, .70), back=.004, power=.8, fabric="vinyl", color="#5e0f18", area=1, welt=0, bev=.0010)
    parts += s.strap(s.r_at(.50), -.060, .060, .011, .0018, .0004, name="strap", fabric="vinyl", color="#7c1420", area=1)

    def paint(c):
        u, m = c.at("upper"), c.col
        c.stitch(np.where(u, m(W) - .0025, 9), u, "#a03040", .0022, .0009, .0006)
        c.groove(m(V) - .008, c.at("sole") & ~c.at("sole_under") & (m(T) > .11), .0006, .0004, .2)

    return dict(label="Platform heels", tags=["party", "disco", "1970s", "goth"], cut="female", sole=s.sole), parts, paint, s


# ---------------------------------------------------------------- open shoes

def bare(heel=0.0, sole=.014, extra=.010, point=2.1, gap=.0006, **k):
    return Shoe(sole=sole, heel=heel, toe=dict(extra=extra, height=.006, round=.004, point=point, spring=k.pop("spring", .003), side=k.pop("side", -.008)), gap=gap, top=[(-.1, 62), (.05, 60), (.2, 50), (.35, 62), (.5, 90)], margin=k.pop("margin", .003), **k)


@style
def heels_strap():
    s = bare(.078, .005, .010, 1.75, margin=-.002)
    s.arch, s.heel_sole = True, .005
    parts = s.sole_part(cup=.0004, welt=.0010, bulge=0, rows=2, bev=.0006, fabric="leather", color="#1b1412", bottom_color="#2a1c14", area=1, foot=True, bed_color="#b98d62", top_fabric="leather")
    parts += s.heel_block(breast=.19, shrink=(.22, .26), back=.006, curve=.004, power=.55, fabric="leather", color="#1b1412", area=1, welt=0, bev=.0005)
    k = dict(fabric="leather", color="#1b1412", area=1)
    parts += s.strap(s.r_at(.845), -.056, .056, .015, .0016, .0003, name="strap", slant=-.10, **k)
    parts += s.strap(s.r_at(.745), -.060, .060, .008, .0016, .0003, name="strap", slant=-.06, **k)
    parts += s.ring(.088, .009, .0016, .0003, "strap", slope=.006, rows=4, **k)
    parts += counter(s, .062, .052, **k) + buckle(s, .088 + .002, 1.35, .013, .012)

    def paint(c):
        m = c.col
        st = c.at("strap") & (m(Y) > -5)
        c.stitch(m(V) - .0016, st, "#3b2f2b", .0022, .0009, .0005), c.stitch(m(W) - .0016, st, "#3b2f2b", .0022, .0009, .0005)
        c.shade(1 - .25 * c.at("footbed") * np.clip(.4 + c.noise(26, 4, 2), 0, 1))

    return dict(label="Strappy heels", tags=["elegant", "party", "summer", "evening"], cut="female", see_through=True, sole=s.sole), parts, paint, s


def counter(s, h, reach, th=.0016, name="counter", **k):
    """Heel cup of an open shoe."""
    C = s.C
    m = np.nonzero(C[:, 0] < reach)[0]
    i = np.concatenate([m[m > s.M // 2], m[m <= s.M // 2]])
    n = 14
    f = np.linspace(0, 1, n)
    P = []
    for j in i:
        x = 1 - (C[j, 0] / reach) ** 2.2
        y = .001 + f * h * np.clip(x, .08, 1)
        d = -np.array(s.Cn[j])
        O = s.L.at(C[j, 0] - d[0] * .03, C[j, 1] - d[1] * .03, s.floor(C[j, 0]) + y)
        D = np.tile(d[0] * s.L.a + d[1] * s.L.l, (n, 1))
        r, _ = s.L.hit(s.U, O, D, np.linspace(0, .07, 71), True)
        P.append(O + D * r[:, None])
    P = np.stack(P)
    P = np.stack([gaussian_filter1d(gaussian_filter1d(P[..., a], 1.5, axis=0, mode="nearest"), 1, axis=1, mode="nearest") for a in range(3)], -1)
    P = P + s.normal(P) * .0003
    return s.band(P, th, False, name, **k)


def buckle(s, h, a, w=.016, hh=.014, wire=.0017, fabric="polished_gold", color="#d8b566", area=3, off=.0026):
    """Small frame buckle on a strap around the ankle at angle a (0 = front, + = outside)."""
    Y0 = h + s.floor(.05)
    c = s.cen(np.array([Y0]))[0]
    D = np.array([np.sin(a), 0, np.cos(a)])
    O = np.array([c[0], Y0, c[1]])
    d, _ = s.L.hit(s.U, O[None], D[None], np.linspace(0, .15, 121))
    O = O + D * (d[0] + off)
    sq = oval(w, hh, 20, 5)
    C = O + sq[:, :1] * np.array([np.cos(a), 0, -np.sin(a)]) + sq[:, 1:] * np.array([0, 1.0, 0])
    pin = np.stack([O + np.array([np.cos(a), 0, -np.sin(a)]) * x + D * .0008 for x in np.linspace(-w / 2, w / 2, 5)])
    return [join([tube(columns(C, np.zeros((20, 8))), oval(wire, wire, 6), D, closed=True, name="buckle", fabric=fabric, color=color, area=area, keep=3), tube(columns(pin, np.zeros((5, 8))), oval(wire * .8, wire * .8, 6), D, name="buckle", fabric=fabric, color=color, area=area, keep=3)], "buckle", 0)]


@style
def heels_wedge():
    s = bare(.066, .024, .010, 2.0, margin=.001)
    s.heel_sole = .024
    parts = s.sole_part(cup=.0012, welt=.0018, bulge=.0008, rows=9, bev=.0012, fabric="burlap", color="#c9ab7a", bottom_fabric="rubber", bottom_color="#5b4632", foot=True, bed_color="#caa57a", top_fabric="leather")
    k = dict(fabric="canvas", color="#2c4a63", area=1)
    parts += s.strap(s.r_at(.815), -.060, .060, .042, .0018, .0003, rows=7, name="strap", taper=lambda x: 1 + .25 * x ** 2, **k)
    parts += s.ring(.086, .014, .0018, .0003, "strap", slope=.004, rows=4, **k) + counter(s, .064, .062, **k) + buckle(s, .088, 1.35, .018, .017, .0019)

    def paint(c):
        m = c.col
        w = c.at("sole") & ~c.at("sole_under")
        y = (m(W) - .002) / .0062
        z = np.sin(np.pi * (y % 1))
        tw = np.sin((m(A) / .0056 + (y % 1) * .9 + np.floor(y) * .5) * 2 * np.pi)
        c.H += w * (.0018 * z + .0007 * tw * z)
        c.shade(1 - w * (.45 * (1 - z) ** 3 + .12 * np.clip(-tw, 0, 1)))
        st = c.at("strap") & (m(Y) > -5)
        c.stitch(m(V) - .002, st, "#c8d2da"), c.stitch(m(W) - .002, st, "#c8d2da")
        c.shade(1 - .2 * c.at("footbed") * np.clip(.4 + c.noise(26, 4, 2), 0, 1))

    return dict(label="Rope wedge sandals", tags=["everyday", "summer", "beach", "elegant"], cut="female", see_through=True, sole=s.sole), parts, paint, s


@style
def sandals():
    s = bare(0.0, .022, .010, 2.3, margin=.004)
    parts = s.sole_part(cup=.0030, welt=.0024, bulge=.0010, rows=5, bev=.0014, fabric="burlap", color="#a8855c", bottom_fabric="rubber", bottom_color="#3a2e24", foot=True, bed_color="#8e6c4b", top_fabric="suede")
    k = dict(fabric="leather", color="#4e3323", area=1)
    for r, q in ((.795, .064), (.625, .068)):
        parts += s.strap(s.r_at(r), -q, q, .036, .0026, .0003, rows=6, name="strap", taper=lambda x: 1 + .15 * x ** 2, **k)
        O = s.chart(np.array([s.r_at(r)]), np.array([.026]), np.array([.0044]))[0]
        N = geom.normalize(s.chart(np.array([s.r_at(r)]), np.array([.026]), np.array([.01]))[0] - O)
        a = geom.normalize(s.chart(np.array([s.r_at(r) + .01]), np.array([.026]), np.array([.0044]))[0] - O)
        b2 = np.cross(N, a)
        sq = oval(.030, .021, 22, 5)
        parts.append(tube(columns(O + sq[:, :1] * a + sq[:, 1:] * b2, np.zeros((22, 8))), oval(.0026, .0020, 6), N, closed=True, name="buckle", fabric="brass", color="#b3955a", area=3, keep=3))
        pin = np.stack([O + b2 * x + N * .0010 for x in np.linspace(-.0105, .0105, 5)])
        parts.append(tube(columns(pin, np.zeros((5, 8))), oval(.0022, .0018, 6), N, name="buckle", fabric="brass", color="#b3955a", area=3, keep=3))

    def paint(c):
        m = c.col
        w = c.at("sole") & ~c.at("sole_under")
        n = c.noise(900, 2, 3)
        c.shade(1 - w * .35 * np.clip(n, 0, 1))  # cork
        c.groove(m(W) - .005, w, .0008, .0006, .35)
        c.fill(w & (m(W) < .005), "#3a2e24", 3)
        st = c.at("strap") & (m(Y) > -5)
        c.worn(st, .14, 24)
        c.stitch(m(V) - .0026, st, "#8d6a4c"), c.stitch(m(W) - .0026, st, "#8d6a4c")
        c.shade(1 - .3 * c.at("footbed") * np.clip(.3 + c.noise(26, 4, 2), 0, 1))

    return dict(label="Two-strap sandals", tags=["everyday", "summer", "beach", "medieval"], see_through=True, sole=s.sole), parts, paint, s


@style
def sandals_strappy():
    s = bare(0.0, .009, .008, 2.0, margin=.002)
    parts = s.sole_part(cup=.0006, welt=.0014, bulge=0, rows=3, bev=.0008, fabric="leather", color="#6b4730", bottom_fabric="rubber", bottom_color="#3a2618", foot=True, bed_color="#b98a5c", top_fabric="leather")
    k = dict(fabric="leather", color="#8a5a34", area=1)
    parts += s.strap(s.r_at(.80), -.060, .060, .010, .0018, .0003, slant=.55, rows=4, **k) + s.strap(s.r_at(.80), -.060, .060, .010, .0018, .0014, slant=-.55, rows=4, **k)
    parts += s.strap(s.r_at(.60), -.066, .066, .010, .0018, .0003, rows=4, **k) + s.ring(.080, .010, .0018, .0003, "strap", slope=.004, rows=4, **k) + counter(s, .060, .050, **k) + buckle(s, .081, 1.35, .014, .014, .0017)

    def paint(c):
        m = c.col
        st = c.at("strap") & (m(Y) > -5)
        c.worn(st, .12, 30)
        c.stitch(m(V) - .0018, st, "#d9b184", .0024, .001, .0006), c.stitch(m(W) - .0018, st, "#d9b184", .0024, .001, .0006)
        c.shade(1 - .25 * c.at("footbed") * np.clip(.3 + c.noise(26, 4, 2), 0, 1))

    return dict(label="Leather strap sandals", tags=["everyday", "summer", "beach", "boho", "ancient"], see_through=True, sole=s.sole), parts, paint, s


@style
def flip_flops():
    s = bare(0.0, .016, .010, 2.3, margin=.005)
    parts = s.sole_part(cup=.0004, welt=.0016, bulge=0, rows=4, bev=.0016, fabric="rubber", color="#243a52", foot=True, bed_color="#2f4c6b", top_fabric="rubber")
    r0, q0 = s.r_at(.90), -.0125
    k = dict(fabric="rubber", color="#e4e0d6", area=1)
    for sg, q1, r1 in ((1, .068, s.r_at(.47)), (-1, -.066, s.r_at(.50))):
        q = smooth_curve(np.array([(r0, q0, -.012), (r0 + .001, q0, .0004), (r0 + .008, q0 + sg * .003, .0022), (r0 + .030, q0 + sg * .020, .0022), (r0 + (r1 - r0) * .72, q1 * .78, .0020), (r1, q1, .0016)]), 44)
        P = s.chart(q[:, 0], q[:, 1], q[:, 2])
        N = geom.normalize(s.chart(q[:, 0], q[:, 1], q[:, 2] + .004) - P)
        f = np.linspace(0, 1, 44)
        parts.append(tube(columns(P, np.zeros((44, 8))), oval(.0125, .0042, 12, 2.6), N, scale=np.stack([.42 + .58 * step(f, .06, .35), 1 - .15 * f], 1), name="strap", **k))

    def paint(c):
        m = c.col
        f = c.at("footbed")
        z = np.sin(m(T) / .003 * np.pi) * np.sin(m(S) / .003 * np.pi)
        c.H += .0005 * f * np.clip(z * 2, -1, 1)
        c.shade(1 - .10 * f * np.clip(-z, 0, 1))
        rubber_wall(c, (.0052, .0104))

    return dict(label="Flip-flops", tags=["everyday", "summer", "beach"], see_through=True, sole=s.sole), parts, paint, s


@style
def slippers():
    s = Shoe(sole=.013, toe=dict(extra=.012, height=.048, round=.023, point=2.4, spring=.003), gap=.0062, top=[(-.1, -8), (.36, -8), (.44, 30), (.52, 62), (.58, 80)], margin=.002)
    X = s.upper(e2=.46)
    up, inn = closed(s, X, .0052, fabric="felt", color="#6d7480", area=1)
    parts = [up, trim(up, inn, .09, "teddy", "#efe6d6")] + s.sole_part(cup=.0010, welt=.0010, bulge=.0006, rows=4, fabric="rubber", color="#3a3a3c", foot=True, bed_color="#efe6d6", top_fabric="teddy")

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .05)
        c.stitch(np.where(u, m(W) - .007, 9), u, "#c9ccd2", .0045, .0025, .0010)
        rubber_wall(c, (.004,))

    return dict(label="Felt slippers", tags=["everyday", "home", "night"], see_through=True, sole=s.sole), parts, paint, s


@style
def clogs():
    s = Shoe(sole=.030, heel_sole=.030, heel=.018, toe=dict(extra=.012, height=.050, round=.024, point=2.2, spring=.010), gap=.0052, top=[(-.1, -8), (.34, -8), (.42, 34), (.50, 66), (.57, 84)], margin=.002)
    X = s.upper(e2=.46)
    up, inn = closed(s, X, .0026, fabric="leather", color="#2a2320", area=1)
    parts = [up, trim(up, inn, .08, "suede", "#8f7356")] + s.sole_part(cup=.0014, welt=.0030, bulge=0, rows=5, bev=.0020, fabric="wood", color="#b98a58", bottom_fabric="rubber", bottom_color="#2a2320", foot=True, bed_color="#b98a58", top_fabric="wood")

    def paint(c):
        u, m = c.at("upper"), c.col
        c.worn(u, .10)
        w = c.at("sole") & ~c.at("sole_under")
        x = np.where(u & (m(V) < .016), np.hypot(((m(A) / .018) % 1 - .5) * .018, m(V) - .009), 1)  # nails
        c.fill(x < .0032, "#c8a050", 3)
        c.H += .0012 * np.sqrt(np.clip(1 - (x / .0032) ** 2, 0, 1))
        c.stitch(np.where(u, m(W) - .004, 9), u, "#5a4a40")
        grain = np.sin(m(W) * 1400 + 6 * c.noise(14, 4, 6))
        c.shade(1 - .10 * w * np.clip(grain, 0, 1))
        vamp(s, c, u, .78, depth=.0006)

    return dict(label="Wooden clogs", tags=["everyday", "farmer", "chef", "historic"], see_through=True, sole=s.sole), parts, paint, s


@style
def boots_tactical_scifi():
    s = Shoe(sole=.024, heel_sole=.024, heel=.012, toe=dict(extra=.018, height=.053, round=.024, point=2.4, spring=.012), gap=.0062, top=[(-.1, 78), (.05, 80), (.2, 90), (.40, 112)], shaft=dict(top=.290, ease=.020, curve=lambda a: .020 * np.cos(a)))
    X = s.upper()
    up, inn = closed(s, X, .0032, fabric="neoprene", color="#23272c", area=1)
    parts = [up, trim(up, inn, .06, "neoprene", "#14161a", 1)]
    parts += s.sole_part(cup=lambda t: .014 + .012 * step(-t, -.35, -.05) + .010 * step(t, .85, .98), welt=.0055, flare=.003, bulge=.003, rows=7, bev=.003, fabric="rubber", color="#17191c", lug=(.006, 3))
    base = s.skin_part(X, name="plate", fabric="gloss_plastic", color="#c9ccce", area=2)

    def armour(f, h=.0050, th=.0040):
        p = biggest(cut(base, f(base.X), "+"))
        q = dataclasses.replace(p, X=p.X.copy())
        q.X[:, :3] += geom.vertex_normals(q.V, q.F) * h
        o, i = shell(q, th, 4)
        return [o]

    x = lambda X, k: X[..., 3 + k]
    parts += armour(lambda X: np.minimum(.075 - x(X, R) - 2 * x(X, Q) ** 2, x(X, V) - .006))  # toe
    parts += armour(lambda X: np.minimum(np.minimum(.040 - np.abs(x(X, Q)) + .10 * (x(X, Y) - .20), x(X, Y) - .135 - 6 * x(X, Q) ** 2), x(X, W) - .016) * (x(X, T) < .16) - 1.0 * (x(X, T) >= .16))  # shin
    parts += armour(lambda X: np.minimum(.040 - x(X, T), np.minimum(x(X, Y) - .022, .092 - x(X, Y))), .0045)  # heel
    parts += armour(lambda X: np.minimum(np.minimum(.020 - np.abs(x(X, R) - s.r_at(.60)), .040 - np.abs(x(X, Q))), 1.0))  # instep

    def paint(c):
        u, m = c.at("upper"), c.col
        p = c.at("plate")
        y = m(Y)
        c.H += .0010 * u * np.clip(np.sin(y / .0060 * np.pi) * 1.5, -1, 1) * step(-np.abs(y - .115), -.045, -.030)
        c.shade(1 - .3 * u * (np.sin(y / .0060 * np.pi) < -.5) * (np.abs(y - .115) < .045))
        c.groove(np.abs(m(Q)) - .022, p, .0006, .0008, .5)
        c.groove(y - .215, p & (m(T) < .16), .0006, .0008, .5)
        c.worn(p, .05)
        rim = p & (y > .20) & (np.abs(m(Q)) < .006) & (y < .235)
        c.fill(rim, "#3fc6e8", 3)
        rubber_wall(c, (.008, .018))

    return dict(label="Armoured space boots", tags=["sci-fi", "trooper", "cyberpunk", "astronaut"], shaft=True, sole=s.sole), parts, paint, s


def make(id):
    info, parts, paint, s = STYLES[id]()
    info = {"id": id, "slot": "shoes", "heel": round(float(s.heel), 4), "gap": .0010} | info
    return build(info, parts, paint, heel=s.heel, drop=s.L.drop, mirror=True, body=s.L.V)


def look(ids, out, views=("side", "three", "back"), size=(300, 250), who="man", cols=None):
    import outfit_thumbs as ot
    from hm import softrender as sr
    from hm.outfit import library

    ims = []
    for i in ids:
        it = library.item(i)
        ch, placed, hidden = ot.dress("woman" if it.info.get("cut") == "female" else who, [(it, {})])
        X = placed[0].V[np.unique(it.F)]
        X = X[X[:, 0] > 0]
        c = (X.min(0) + X.max(0)) / 2
        tall = np.ptp(X[:, 1])
        for v in views:
            d = {"side": (1, .12, .1), "three": (.75, .42, .85), "top": (.12, 1.0, .35), "back": (-.75, .35, -.7), "inner": (-1, .1, .1), "front": (.1, .35, 1), "under": (.4, -1, .3)}[v]
            im = ot.render(ch, [placed[0]], hidden, d, c, max(.23, tall * 1.12), size, tex=1024, ss=2)
            ims.append(sr.label(im, i, (4, 12), .4))
    cv2.imwrite(out, sr.sheet(ims, cols or len(views), 3)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = {}
    for k in ("--look", "--views", "--cols", "--size"):
        if k in sys.argv:
            opt[k] = sys.argv[sys.argv.index(k) + 1]
            a.remove(opt[k])
    ids = a or list(STYLES)
    if "--only-look" not in sys.argv:
        for i in ids:
            try:
                make(i)
            except Exception as x:  # noqa: BLE001
                import traceback

                print(f"{i}: FAILED {type(x).__name__}: {x} " + " < ".join(f"{pathlib.Path(q.filename).name}:{q.lineno}" for q in traceback.extract_tb(x.__traceback__)[-3:]), flush=True)
    if "--look" in opt:
        from hm.outfit import library

        ids = [i for i in ids if (library.ITEMS / i / "mesh.npz").exists()]
        look(ids, opt["--look"], tuple(opt.get("--views", "side,three,back").split(",")), tuple(int(x) for x in opt.get("--size", "300x250").split("x")), cols=int(opt["--cols"]) if "--cols" in opt else None)
