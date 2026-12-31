"""Forms that no human face has: snouts, brow shelves, tall skulls, collapsed noses. Each is a field of movements on the base mesh.

Written in template centimetres (Y up, +Z front, +X the character's left) for the left side and repeated on the right. Teeth, gums and tongue
move with the lips; eyeballs and lids move as one piece, so eyes and mouth still close.
"""
from __future__ import annotations

import functools

import numpy as np

from .. import model

EYE = np.array([3.1, 160.4, 11.3])


def step(a, c, x):
    t = np.clip((np.asarray(x, float) - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


@functools.lru_cache(maxsize=1)
def _points():
    b = model.base()
    X = b.V.astype(np.float64) * 100
    ears = b.group("ears")
    inside = np.zeros(b.nv, bool)
    for p in ("mouth", "teeth", "gums", "tongue"):
        inside[np.unique(b.F[b.faces_of(p)])] = True
    head = np.zeros(b.nv, bool)
    head[np.unique(b.F[b.faces_of("head")])] = True
    return X, ears, inside, head


def _ball(X, at, r, flat=0.0):
    """1 at `at`, 0 at the ellipsoid with radii r; `flat` is the share of the radius that moves as one piece."""
    d = np.linalg.norm((X - at) / r, axis=1)
    return 1 - step(flat, 1, d)


def _eyes(X, a=1.55, c=2.5):
    """0 on the eyeballs and lids, 1 away from them"""
    d = np.minimum(*(np.linalg.norm(X - EYE * [s, 1, 1], axis=1) for s in (1, -1)))
    return step(a, c, d)


def _mask(X, ears=False):
    return np.where(_points()[1], 0 if not ears else 1, 1.0)


def _pair(f):
    X = _points()[0]
    M = np.array([-1, 1, 1])
    return f(X) + f(X * M) * M


def _move(at, r, d, flat=0.0, keep_eyes=True, ears=False):
    def f(X):
        w = _ball(X, np.array(at, float), np.array(r, float), flat) * _mask(X, ears)
        if keep_eyes:
            w = w * _eyes(X)
        return w[:, None] * np.array(d, float) * .1

    return _pair(f) if at[0] else f(_points()[0])


def _widen(at, r, s, flat=0.0, keep_eyes=True):
    X = _points()[0]
    w = _ball(X, np.array(at, float), np.array(r, float), flat) * _mask(X)
    if keep_eyes:
        w = w * _eyes(X)
    return w[:, None] * (X - at) * np.array(s, float)


def _line(pts, r, mm, end=None):
    """A bony ridge (mm out of the skin) along a line, on both sides. `end`: height at the far end as a share."""
    b = model.base()
    N = model.vertex_normals(b.V, b).astype(np.float64)
    P = np.array(pts, float)

    def f(X, N):
        best, at = np.full(len(X), 1e9), np.zeros(len(X))
        n = len(P) - 1
        for i in range(n):
            q = P[i + 1] - P[i]
            t = np.clip(((X - P[i]) @ q) / (q @ q), 0, 1)
            d = np.linalg.norm(X - P[i] - t[:, None] * q, axis=1)
            k = d < best
            best[k], at[k] = d[k], (i + t[k]) / n
        h = np.exp(-(best / r) ** 2 * 1.6) * (1 + (0 if end is None else end - 1) * at)
        return (h * _eyes(X, 1.6, 2.2) * _mask(X))[:, None] * N * mm * .1

    M = np.array([-1, 1, 1])
    X = _points()[0]
    return np.where(np.abs(X[:, :1]) < .15, .5, 1) * (f(X, N) + f(X * M, N * M) * M) if P[0, 0] else f(X, N)


# ---------------------------------------------------------------- the forms, at full strength
def brow():
    """A heavy shelf of bone over the eyes"""
    return _move((3.0, 162.15, 13.0), (4.2, 1.9, 3.0), (0, -2.0, 8.5), .2) * [.8, 1, 1] + _move((0, 161.9, 13.9), (2.4, 1.9, 2.4), (0, -1.5, 6.5), .1) + _move((0, 167.4, 10.5), (9.5, 4.8, 8), (0, -2, -8))


def flat_nose():
    """Short, broad and pressed in, nostrils open"""
    return _widen((0, 156.2, 14.2), (3.1, 1.9, 3.0), (.42, 0, 0), .15) + _move((0, 157.0, 16.0), (2.4, 2.1, 2.8), (0, 2.6, -6.0), .15) + _move((0, 159.4, 14.3), (1.8, 2.0, 2.2), (0, 0, -1.6)) \
        + _line([(.5, 160.6, 14), (.9, 159.4, 14.4), (1.2, 158.4, 14.2)], .32, 1.1)


def no_nose():
    """The nose of a reptile or a skull: almost gone, nostrils as slits"""
    return _move((0, 156.7, 16.2), (2.6, 3.0, 4.4), (0, 1.5, -15.5), .18) + _widen((0, 156.2, 14.6), (2.6, 2.2, 3.4), (-.30, 0, 0), .2) + _move((0, 159.0, 14.6), (1.9, 2.4, 2.6), (0, 0, -3.5), .1)


def heavy_jaw():
    """Broad corners and a massive chin that stands in front of the upper lip"""
    return _move((5.9, 151.6, 7.6), (4.4, 4.0, 5.2), (10, -2, 1.5), .1) + _move((2.6, 149.8, 12.0), (3.4, 2.6, 4.0), (4, -4, 4), .1) + _move((0, 150.2, 13.6), (4.0, 3.0, 4.2), (0, -4, 6), .2)


def small_jaw():
    """The lower face narrows to a small pointed chin"""
    X, ears, _, _ = _points()
    w = (1 - step(149, 157.5, X[:, 1])) * step(1.0, 8, X[:, 2]) * step(144, 148.5, X[:, 1]) * ~ears
    out = np.zeros_like(X)
    out[:, 0] = -w * X[:, 0] * .30
    return out + _move((0, 149.6, 13.5), (3, 2.2, 3.4), (0, 1.5, -3), .2)


def cheeks():
    """Wide, high cheekbones that stand out like handles"""
    return _move((6.2, 157.4, 9.8), (2.8, 1.9, 3.6), (6.0, 1.0, 3.0)) + _move((5.2, 154.2, 10.6), (2.4, 2.2, 3.0), (-2.5, 0, -2.0))


def tall_skull():
    """A dome that rises far above the brow"""
    X, ears, _, head = _points()
    t = step(161.5, 176, X[:, 1]) * head * ~ears
    out = np.zeros_like(X)
    out[:, 1] = t * 5.2
    k = step(160, 169, X[:, 1]) * (1 - .3 * step(172, 178, X[:, 1])) * head * ~ears
    out[:, 0] = k * X[:, 0] * .13
    out[:, 2] = k * (X[:, 2] - 3) * .10
    return out


def long_skull():
    """The back of the head drawn out and up"""
    X, ears, _, head = _points()
    w = step(5.5, -6, X[:, 2]) * step(153.5, 163, X[:, 1]) * head * ~ears
    out = np.zeros_like(X)
    out[:, 2], out[:, 1] = -w * 6.0, w * 2.6
    out[:, 0] = -w * X[:, 0] * .12
    return out


def big_eyes():
    """Eyeballs and lids 45 percent larger, a little further apart"""
    def f(X):
        q = X - EYE
        d = np.linalg.norm(q * [1, 1, .7], axis=1)
        w = 1 - step(1.75, 5.6, d)
        w = np.where(X[:, 0] > -.2, w, 0) * step(.0, 1.1, X[:, 0])
        return w[:, None] * (q * .45 + np.array([.62, .1, -.25]))

    return _pair(f) * _mask(None)[:, None]


def ridges():
    """Bony ridges that run from the root of the nose up over the forehead"""
    return _line([(.75, 161.4, 13.9), (1.7, 163.6, 13.4), (3.0, 166.2, 12.2), (4.4, 168.8, 9.8)], .55, 4.4, .55) + _line([(2.6, 162.6, 13.3), (4.3, 164.0, 12.0), (5.8, 165.8, 9.6)], .50, 3.6, .4) \
        + _line([(0, 161.6, 13.9), (0, 164.0, 14.0), (0, 167.0, 12.6), (0, 170, 9.6)], .50, 2.4, .5)


def cheek_ridges():
    """Ridges of bone along the cheekbone and the jaw"""
    return _line([(4.6, 157.6, 12.0), (6.0, 158.0, 10.2), (7.1, 159.0, 7.4)], .62, 6.6, .5) + _line([(4.9, 155.6, 11.4), (6.1, 155.4, 9.2), (6.9, 156.2, 6.6)], .58, 5.0, .4) + _line([(2.0, 149.4, 13.0), (4.2, 150.0, 10.8), (6.2, 151.8, 7.4)], .62, 5.6, .6)


def no_ears():
    """Ears drawn into the skull until only smooth skin is left: every point of the ear moves onto a calm surface between the skin around it"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    from .. import geom

    X, ears, inside, _ = _points()
    b = model.base()
    A = geom.adjacency(b.nv, b.F).tocsr()
    free = ears & ~inside
    for _ in range(2):
        free = free | ((A @ free.astype(float)) > 0) & ~inside
    i, o = np.nonzero(free)[0], np.nonzero(~free)[0]
    L = sp.diags(np.asarray(A[i].sum(1)).ravel()) - A[i][:, i]
    Y = spsolve(L.tocsc(), A[i][:, o] @ X[o])
    out = np.zeros_like(X)
    out[i] = Y - X[i]
    return out


def sunken():
    """Flesh wasted away: eye sockets, temples and cheeks fall in"""
    return _move((5.0, 154.8, 10.8), (2.7, 3.0, 3.4), (-6.0, 0, -4.0), .1) + _move((6.9, 162.4, 8.4), (2.6, 3.2, 3.8), (-5, 0, -1)) + _line([(1.7, 158.6, 12.7), (3.0, 158.0, 12.5), (4.5, 158.6, 11.4)], .75, -3.4) \
        + _line([(4.4, 157.0, 12.2), (5.9, 157.3, 10.2), (7.0, 158.4, 7.4)], .55, 1.6)


def _creature(name):
    def f():
        from . import creature

        return getattr(creature, name)()

    return f


def _ghoul():
    from . import undead

    return undead.ghoul_face()


def _folk(name):
    def f():
        from . import folk

        return getattr(folk, name)()

    return f



def _legend(name):
    def f():
        from . import legends

        return getattr(legends, name)()

    return f


def _head(kind):
    def f():
        from . import beasts

        return beasts.bend(kind).copy()

    return f


HEADS = ("bear", "rabbit", "horse", "pig", "rhino", "goat", "sheep", "deer", "mouse", "ape", "bird")  # heads.py
JAWS = ("muzzle", "fox_face", "cat_face", "bull_face", "snout", *(f"{n}_face" for n in HEADS))  # forms that carry the jaws forward


def _water(name):
    def f():
        from . import water

        return getattr(water, name)()

    return f


FORMS = {"mer_face": _water("mer_face"), "newt_face": _water("newt_face"), "dragon_face": _water("dragon_face"), "shell_face": _water("shell_face"), "dwarf_face": _folk("dwarf_face"), "gnome_face": _folk("gnome_face"), "halfling_face": _folk("halfling_face"), "giant_face": _folk("giant_face"), "orc_face": _folk("orc_face"),
         "elf_face": _legend("elf_face"), "high_elf_face": _legend("high_elf_face"), "angel_face": _legend("angel_face"), "fairy_face": _legend("fairy_face"),
         "brow": brow, "ridges": ridges, "cheeks": cheeks, "cheek_ridges": cheek_ridges, "sunken": sunken, "snout": _creature("snout"), "croc_face": _creature("croc_face"), "flat_nose": flat_nose, "no_nose": no_nose, "heavy_jaw": heavy_jaw, "small_jaw": small_jaw,
         "tall_skull": tall_skull, "long_skull": long_skull, "big_eyes": big_eyes, "no_ears": no_ears, "glower": _creature("glower"), "broad_nose": _creature("broad_nose"), "jowls": _creature("jowls"), "muzzle": _creature("muzzle"), "fox_face": _creature("fox_face"), "cat_face": _creature("cat_face"), "bull_face": _creature("bull_face"), "beast_nose": _creature("beast_nose"), "goblin_face": _creature("goblin_face"), "troll_face": _creature("troll_face"), "demon_face": _creature("demon_face"), "ghoul_face": _ghoul, "low_skull": _creature("low_skull")} | {f"{n}_face": _head(n) for n in HEADS}
# the same faces for a woman; form() blends the two by the sex of the face
WOMEN = {"elf_face": _legend("elf_face_f"), "high_elf_face": _legend("high_elf_face_f"), "angel_face": _legend("angel_face_f"), "demon_face": _creature("demon_face_f"), "dwarf_face": _folk("dwarf_face_f"), "giant_face": _folk("giant_face_f"), "orc_face": _folk("orc_face_f")}


@functools.lru_cache(maxsize=1)
def _smoother():
    import scipy.sparse as sp

    from .. import geom

    b = model.base()
    A = geom.adjacency(b.nv, b.F).astype(np.float64)
    n = np.asarray(A.sum(1)).ravel()
    return (sp.diags(.5 / np.maximum(n, 1)) @ A + sp.diags(np.where(n > 0, .5, 1.0))).tocsr()


def form(name, woman=0.0):
    """(nv, 3) metres at full strength for a man (0), a woman (1) or somebody in between"""
    if name not in WOMEN or woman <= 0:
        return field(name)
    return field(name, True) if woman >= 1 else field(name) + np.float32(woman) * (field(name, True) - field(name))


@functools.lru_cache(maxsize=None)
def field(name, woman=False):
    """(nv, 3) metres at full strength, smoothed a little so that no edge of a brush shows."""
    b = model.base()
    D = (WOMEN if woman else FORMS)[name]()
    balls = b.group("left_eye") | b.group("right_eye")
    X, ears, inside, _ = _points()
    stay = balls | inside
    A = _smoother()
    for _ in range(4 if name != "no_ears" else 0):
        D = np.where(stay[:, None], D, A @ D)
    if name in (*JAWS, "mer_face", "newt_face", "shell_face"):
        from .water import meet

        D = meet(D)  # smoothing has pulled the lips apart
    M = np.array([-1, 1, 1])
    D = .5 * (D + D[b.mirror] * M)
    return (D * .01).astype(np.float32)
