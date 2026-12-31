"""The undead and the drained: the skull of a ghoul, the skin of the grave, and living skin that has lost its blood.

    ghoul_face()                 a form for sculpt.FORMS: nose cartilage gone to two holes, lips shrunk back from the teeth, skin tight over the bones
    CREASES                      the fine folds that belong to it (creature.FOLDS), in template centimetres
    apply(ch, scene, tier, opts) colours in the finished skin pictures: fantasy.drained (vampires) and fantasy.grave (ghouls)

Drained skin keeps its tone, dark or light. It loses warmth and blood: lids turn violet, lips pale with a dark inner line, veins show at the temples.
"""
from __future__ import annotations

import functools

import numpy as np

_GHOUL = [  # (place on the human face, place on the ghoul)
    ((0, 168.5, 11.3), (0, 168.7, 11.2)), ((0, 165.5, 13.0), (0, 165.5, 12.9)), ((3.2, 166.0, 11.9), (3.1, 166.1, 11.7)), ((5.0, 165.5, 9.8), (4.7, 165.5, 9.3)),
    ((0, 162.3, 13.87), (0, 162.0, 13.75)), ((1.5, 162.4, 13.84), (1.6, 162.1, 14.25)), ((3.3, 162.7, 13.3), (3.45, 162.4, 14.0)), ((5.0, 162.0, 11.9), (5.2, 162.0, 12.3)),
    ((0, 161.0, 13.74), (0, 160.9, 13.6)), ((0, 159.6, 14.4), (0, 159.6, 14.5)), ((.9, 159.4, 13.8), (.72, 159.4, 13.75)), ((0, 158.6, 15.1), (0, 158.75, 14.95)), ((1.3, 158.6, 14.0), (1.0, 158.5, 13.55)), ((2.2, 158.6, 13.0), (2.0, 158.4, 12.6)),
    # the bone of the nose ends here, below it the skin has fallen in
    ((0, 157.75, 15.75), (0, 158.05, 14.85)), ((0, 157.0, 16.01), (0, 157.45, 14.55)), ((0, 156.25, 15.85), (0, 156.75, 14.40)), ((0, 155.6, 14.95), (0, 155.95, 14.0)), ((.18, 155.9, 15.0), (.14, 156.35, 14.05)),
    ((.80, 157.6, 15.3), (.66, 157.95, 14.25)), ((1.05, 156.85, 15.45), (.98, 157.35, 14.05)), ((1.66, 156.5, 14.54), (1.38, 156.75, 13.45)), ((1.5, 157.1, 14.2), (1.25, 157.45, 13.4)), ((1.40, 156.0, 14.5), (1.12, 156.1, 13.55)), ((1.95, 156.4, 13.5), (1.75, 156.4, 12.95)),
    ((.62, 156.2, 15.55), (.56, 156.95, 14.2)), ((.85, 155.95, 14.5), (.62, 156.65, 13.55)),
    # a wide mouth over long teeth
    ((0, 154.8, 14.7), (0, 154.95, 14.25)), ((0, 154.05, 14.84), (0, 154.2, 14.35)), ((0, 153.4, 14.5), (0, 153.4, 14.3)), ((0, 152.75, 14.76), (0, 152.65, 14.3)), ((1.1, 154.1, 14.6), (1.3, 154.2, 14.15)), ((1.1, 152.8, 14.45), (1.3, 152.7, 14.0)),
    ((2.0, 154.1, 14.15), (2.5, 154.05, 13.45)), ((1.9, 152.7, 13.95), (2.4, 152.7, 13.25)), ((2.45, 153.35, 13.2), (3.15, 153.35, 12.45)), ((2.6, 155.0, 13.5), (2.8, 155.1, 12.8)), ((3.3, 156.3, 13.35), (3.3, 156.4, 12.75)),
    ((4.6, 157.3, 12.6), (4.8, 157.9, 12.75)), ((5.6, 157.6, 11.4), (5.9, 158.0, 11.65)), ((4.3, 154.4, 12.2), (4.0, 154.7, 10.65)), ((5.2, 155.4, 11.2), (4.95, 155.6, 9.9)), ((3.4, 151.9, 12.7), (3.3, 151.9, 11.7)),
    ((0, 151.4, 14.16), (0, 151.1, 13.55)), ((0, 150.2, 14.24), (0, 149.7, 14.35)), ((0, 149.1, 13.5), (0, 148.4, 13.8)), ((1.6, 151.4, 13.87), (1.6, 151.1, 13.05)), ((1.7, 149.7, 13.6), (1.65, 149.0, 13.7)), ((0, 148.2, 11.4), (0, 147.8, 11.5)), ((3.0, 150.2, 12.5), (2.9, 149.7, 12.2)), ((4.6, 151.2, 11.0), (4.55, 150.9, 10.8)),
]

CREASES = [  # (points, radius cm, depth mm, roll mm, side of the roll): short tight folds round the mouth, the eyes and the hole of the nose
    ([(.9, 158.1, 14.6), (1.55, 157.7, 13.9), (1.95, 156.8, 13.4), (2.1, 155.7, 13.5)], .10, 1.7, 1.2, (1, 0, 0)),
    ([(2.3, 157.6, 13.2), (3.0, 156.2, 13.2), (3.3, 154.6, 12.9), (3.25, 152.9, 12.7)], .15, 3.2, 1.8, (1, .1, 0)),
    ([(3.5, 156.6, 13.1), (4.0, 155.0, 12.4), (4.0, 153.2, 12.2), (3.6, 151.6, 12.2)], .13, 2.4, 1.4, (1, 0, 0)),
    ([(4.5, 156.3, 12.4), (4.8, 154.7, 11.6), (4.6, 152.9, 11.3)], .13, 1.9, 1, (1, 0, 0)),
    ([(.55, 155.3, 14.7), (.60, 154.6, 14.9)], .06, 0.94, 0.45, (1, 0, 0)), ([(1.15, 155.4, 14.4), (1.25, 154.6, 14.5)], .06, 1, 0.45, (1, 0, 0)), ([(1.75, 155.3, 14.0), (1.95, 154.5, 14.1)], .06, 0.94, 0.45, (1, 0, 0)),
    ([(.5, 152.2, 14.4), (.45, 151.4, 14.2)], .06, 0.85, 0.45, (1, 0, 0)), ([(1.2, 152.2, 14.2), (1.15, 151.3, 13.9)], .06, 0.94, 0.45, (1, 0, 0)), ([(1.9, 152.3, 13.7), (1.95, 151.4, 13.5)], .06, 0.85, 0.45, (1, 0, 0)),
    ([(1.5, 159.0, 12.9), (2.5, 158.3, 13.0), (3.6, 158.3, 12.4), (4.6, 159.0, 11.6)], .12, 2.5, 1.4, (0, 1, 0)),
    ([(4.8, 160.5, 11.8), (5.5, 160.7, 11.0), (6.1, 161.2, 10.2)], .08, 1.2, 0.6, (0, 1, 0)), ([(4.8, 160.0, 11.8), (5.5, 159.7, 11.1), (6.1, 159.7, 10.3)], .08, 1.2, 0.6, (0, 1, 0)),
    ([(0, 160.4, 14.0), (.6, 160.6, 13.9), (1.05, 161.1, 13.6)], .09, 1.9, 1, (0, 1, 0)),
]


@functools.lru_cache(maxsize=1)
def _shrunk_lips():
    """(nv, 3) centimetres: the dried lips have drawn back to the gums, the teeth stand bare between them"""
    from scipy.spatial import cKDTree

    from .. import model
    from . import sculpt as S

    b = model.base()
    X, _, inside, head = S._points()
    up, low = b.group("upper_lip"), b.group("lower_lip")
    lining = np.zeros(b.nv, bool)
    lining[np.unique(b.F[b.faces_of("mouth")])] = True
    x = np.abs(X[:, 0])
    line = np.interp(x, [0, 1.25, 2.4], [153.42, 153.4, 153.15])
    over = np.where(up, True, np.where(low, False, X[:, 1] > line))
    near = np.exp(-(cKDTree(X[(up | low) & head]).query(X)[0] / .45) ** 2)  # the lining of the mouth goes along where it joins the lips
    part = np.where(head & ~inside, 1.0, np.where(lining, near, 0))
    w = np.clip(1 - (x / 2.75) ** 2, 0, 1) ** .85 * S.step(10.8, 12.2, X[:, 2]) * part
    far = np.abs(X[:, 1] - line)
    u = w * (1 - S.step(0, 2.0, far))
    d = np.zeros_like(X)
    d[:, 1] = np.where(over, 1.02 * u, -.88 * u)  # two centimetres of lip and skin are pressed into one
    d[:, 2] = np.where(over, -.80, -.42) * w * np.exp(-((far - .35) / 1.15) ** 2) * np.where(lining, .6, 1)
    d[inside & ~lining, 2] = -.38  # teeth, gums and tongue sit a little deeper, so that no gum comes through a thin lip
    return d


def ghoul_face():
    """Skin dried onto a skull: the nose has fallen in, the lips have shrunk back from long teeth, cheeks and temples are hollow"""
    from . import creature as C
    from . import sculpt as S

    D = C._bend(_GHOUL + [(q, q) for q in C._STILL if q not in ((6.3, 157.0, 10.6), (6.2, 153.5, 9.6))])
    # without cartilage there are no wings and no tip: two upright holes under the end of the bone, the skin lies flat round them
    from scipy.spatial.transform import Rotation

    from .. import model

    b, X, M = model.base(), S._points()[0], np.array([-1, 1, 1])
    Y = X + D
    hole, _ = C._nostrils()
    left = hole & (X[:, 0] > 0)
    turn = Rotation.align_vectors([[.22, -.30, .93], [.30, .94, .20]], [[0, -1, 0], [0, 0, 1]])[0].as_matrix()
    Y[left] = ((X[left] - [.80, 156.05, 14.78]) * [.74, .70, .98]) @ turn.T + [.60, 157.0, 13.95]
    Y[b.mirror[left]] = Y[left] * M
    hole = hole | hole[b.mirror]
    free = S._ball(X, np.array([0, 156.7, 14.6]), np.array([2.5, 2.5, 3.0]), .62)
    D = C._iron(Y, .985 * free, hole) - X
    return D + _shrunk_lips() + S._move((6.6, 163.0, 8.6), (2.4, 3.4, 4.0), (-4.5, 0, -1.5)) + S._line([(1.4, 161.9, 13.9), (2.9, 162.6, 13.6), (4.4, 162.4, 12.5), (5.7, 161.2, 11.0)], .45, 1.8, .7) + S._line([(4.2, 157.6, 12.6), (5.7, 157.9, 11.2), (6.9, 158.8, 8.2)], .45, 1.8, .6)


def calmer(v, amounts):
    """For creature.calm: nothing is left of the nose this person had, so its own shape must not bend the holes"""
    k = float(v.get("fantasy.ghoul_face", 0) or 0)
    return amounts | {"beast_nose": max(float(amounts.get("beast_nose", 0) or 0), k)} if k > 0 else amounts


def apply(ch, scene, tier, opts):
    """Works on the finished pictures of head and body, so it is the same for every people and every colour"""
    drained, grave = float(ch.values.get("fantasy.drained", 0) or 0), float(ch.values.get("fantasy.grave", 0) or 0)
    if drained <= 0 and grave <= 0:
        return
    for part in ("head", "body"):
        mat = scene.materials.get("skin_" + part)
        if mat is None or "base_color" not in mat.maps:
            continue
        _colours(ch, scene, mat, part, min(drained, 1.0), min(grave, 1.0))


def _colours(ch, scene, mat, part, drained, grave):
    from .kernels import LUT
    from .skin import _srgb, place, up
    from .sculpt import step

    T = scene.textures
    rgb = np.array(T[mat.maps["base_color"]].data)
    size = rgb.shape[0]
    p = place(part, min(size, 1024))
    seed = int(ch.rng("undead skin", 0).integers(1, 4000))
    x, y, z, ax = p.x, p.y, p.z, p.ax
    head = part == "head"
    one = np.ones_like(x)
    f1, f2, f3 = p.fbm(.45, seed), p.fbm(1.3, seed + 1), p.fbm(3.6, seed + 2)
    bell = lambda cx, cy, rx, ry, front=8.0: np.exp(-((ax - cx) / rx) ** 2 - ((y - cy) / ry) ** 2) * step(front - 2, front + 1, z)
    chroma, light, blue, violet = one.copy(), one.copy(), 0 * one, 0 * one
    lip = step(-1.0, 1.0, p.A["lip_s"]) if head else 0 * one
    inner = step(3.6, 7.0, p.A["lip_s"]) if head else 0 * one
    if drained > 0:
        chroma *= 1 - drained * (.60 + .08 * f1)
        blue += drained * (.28 + .22 * f1 + .10 * f2)
        if head:
            lids = bell(3.1, 161.3, 1.7, .85) + .85 * bell(2.9, 159.0, 1.6, .75) + .55 * bell(1.75, 160.0, .55, 1.1)
            violet += drained * np.clip(lids * (1 + .35 * f2), 0, 1.2) * .46
            hollow = bell(4.7, 154.6, 1.7, 2.2, 6) + .8 * bell(6.6, 162.2, 1.3, 2.0, 5)
            blue += drained * .55 * hollow
            light *= 1 - drained * (.06 * hollow + .22 * np.clip(lids, 0, 1))
            violet += drained * lip * .10 * inner
            blue *= 1 - .80 * lip  # lips without blood are grey-rose, not lavender
            chroma *= 1 + drained * .35 * lip
            light *= 1 - drained * lip * (.26 * inner + .10)
        else:
            violet += drained * .35 * np.maximum(p.A["r_knuckle"], .4 * p.A["r_hand"]) if "r_knuckle" in p.A else 0
    if grave > 0:
        n = f1 + .55 * f2 + .30 * f3
        dark = np.clip(.20 + .75 * n, 0, 1)  # soaked, stained skin in clouds of every size
        light *= 1 - grave * (.46 * dark + .16 * f3)
        chroma *= 1 - grave * .25
        blue += grave * .25 * step(-.1, .5, p.fbm(.6, seed + 7))
        if head:
            socket = bell(3.1, 160.7, 2.0, 1.55) + .5 * bell(1.6, 160.2, .8, 1.4)
            hollow = bell(4.6, 154.7, 1.6, 2.4, 6) + .8 * bell(6.7, 162.6, 1.4, 2.2, 4)
            bone = bell(5.2, 157.9, 1.5, .6, 7) + bell(3.1, 162.7, 2.1, .5) + .8 * bell(0, 159.4, .4, 1.2) + .7 * bell(0, 149.6, 1.4, .8) + .5 * bell(2.4, 166.5, 2.4, 1.8)
            hole = bell(.75, 156.4, .75, .75, 12)
            mouth = step(-7.5, .5, p.A["lip_s"] + 3.0 * f2 + 1.8 * f3)  # what it eats has stained it
            light *= 1 - grave * np.clip(.50 * socket + .26 * hollow - .16 * bone * (1 + f2) + .62 * hole, -.2, .85)
            violet += grave * (.40 * socket + .25 * hollow)
            q = grave * np.clip(.62 * mouth + .10 * lip + .5 * inner, 0, .9)
            light *= 1 - .55 * q
            violet += .18 * q
            chroma *= 1 - grave * .45 * lip
        else:
            low = p.arm * step(22, 44, p.t) + step(34, 10, y)  # hands and feet dig in the earth
            light *= 1 - grave * .52 * np.clip(low * (.85 + .5 * f2), 0, 1)
            chroma *= 1 - min(2 * grave, 1) * .45 * np.clip(low, 0, 1)  # and no blood runs in them
    M = [np.float32(up(np.float32(q), size)) for q in (chroma, light, blue, violet)]
    c = LUT[rgb].astype(np.float32)
    if grave > 0 and head:  # dried lips are brown, not lilac
        c *= np.exp(np.float32(up(np.float32(lip * grave), size))[..., None] * np.array([.07, .02, -.24], np.float32))
    Y = c @ np.array([.2126, .7152, .0722], np.float32)
    pale = np.clip((Y - .10) / .25, 0, 1) if drained > 0 else 0  # light skin turns paler, dark skin only ashen
    gain = M[1] * (1 + .34 * drained * pale)
    if grave <= 0:
        M[2] = M[2] * (.12 + .88 * pale)  # dark skin turns to ash, not to blue
        M[3] = M[3] * (.35 + .65 * pale)
        if head:
            q = np.float32(up(np.float32(lip), size)) * (1 - pale) * min(1.6 * drained, 1)
            M[0] = M[0] * (1 - .30 * q)
            c *= np.exp(q[..., None] * np.array([.05, -.04, -.20], np.float32) - .22 * q[..., None])  # old wine, not ink, and darker than the face
            rose = np.float32(up(np.float32(lip), size)) * pale * drained
            c *= np.exp(rose[..., None] * np.array([.09, -.03, -.10], np.float32))
            blood = np.clip(.8 * bell(0, 157.0, 1.3, .9, 13) + .45 * bell(1.7, 156.8, .9, .8, 11) + .36 * p.A["r_ear"] * step(6.6, 7.7, ax) + .42 * bell(3.1, 161.2, 1.9, .8) + .42 * bell(3.0, 159.1, 1.8, .7) + .25 * bell(4.8, 157.0, 1.6, 1.3, 7), 0, 1) * (1 + .35 * f2)
            q = np.float32(up(np.float32(blood), size)) * (1 - pale) * min(1.6 * drained, 1)
            c *= np.exp(q[..., None] * np.array([.26, -.05, -.16], np.float32))  # a trace of warm blood where the skin is thin
    tint = np.array([[-.075, .005, .135], [.012, -.115, .050]], np.float32)  # towards blue-grey, towards violet
    for i in range(3):
        c[..., i] = np.clip((Y + (c[..., i] - Y) * M[0]) * gain * np.exp(M[2] * tint[0, i] * 1.6 + M[3] * tint[1, i] * 2.4), 0, 1)
    if drained > 0 and "roughness" in mat.maps:  # grey skin that shines looks like metal: it is dry
        import cv2

        t = T[mat.maps["roughness"]]
        r = np.asarray(t.data)
        k = np.float32(1 - np.broadcast_to(pale, (size, size)))
        k = k if r.shape[0] == size else cv2.resize(k, r.shape[1::-1], interpolation=cv2.INTER_AREA)
        size_r = r.shape[0]
        fit = lambda q: cv2.resize(np.float32(q), (size_r, size_r), interpolation=cv2.INTER_LINEAR)
        living = fit(np.clip(bell(0, 157.2, 1.0, 1.0, 13) + .8 * lip + .35 * bell(2.6, 163.0, 2.2, .7), 0, 1)) if head else np.zeros((size_r, size_r), np.float32)  # here the skin still has its oil
        living = living if r.ndim == 2 else living[..., None]
        k = k if r.ndim == 2 else k[..., None]
        dry = min(1.6 * drained, 1) * k * (1 - .75 * living)
        t.data = np.uint8(np.clip(r + 255 * (.10 + .30 * (1 - r / 255.0)) * dry, 0, 250))
        if "specular" in mat.maps:
            t = T[mat.maps["specular"]]
            s = np.asarray(t.data)
            if s.shape[0] == size_r:
                t.data = np.uint8(np.clip(s * (1 - .42 * dry.reshape(dry.shape[:2] + (1,) * (s.ndim - 2))), 0, 255))
    if grave > 0 and "sss_radius" in mat.params:  # no blood that glows in the ears
        r = mat.params["sss_radius"]
        mat.params["sss_radius"] = (float(r[0]) * (1 - .55 * grave), float(r[1]) * (1 - .15 * grave), float(r[2]))
    T[mat.maps["base_color"]].data = np.uint8(_srgb(c) * 255 + .5)
