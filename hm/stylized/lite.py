"""Fewer triangles than the design has. `thin` brings the finished figure down to any budget, `bake` draws the whole face into its picture
(for crowds, whose face has no eyes and lips of its own any more), `outline` makes the dark line around the figure."""
from __future__ import annotations

import numpy as np

from .. import geom
from . import few, facepaint, palette as PL

FACE = ("white", "iris", "lash", "brow", "mouth", "teeth")
MOVING = FACE + ("beard", "mask")
KIND = {"hair": 1, "thing": 2}
SOCKET = ("lid_up", "lid_low", "lip_up", "lip_low", "brow", "cheek", "nose", "fold", "temple", "moustache")
_G = np.array([[.5, .3, .2], [.2, .5, .3], [.3, .2, .5], [.70, .15, .15], [.15, .70, .15], [.15, .15, .70], [1 / 3] * 3])


def _corner_shares(S, F, tri, b):
    """Shares in the four corners of the face for places in the triangles of a surface built from faces F."""
    f = S.face_of_tri[tri]
    out = np.zeros((len(tri), 4))
    for k in range(3):
        c = S.T[tri, k]
        at = np.argmax(F[f] == c[:, None], 1)
        out[np.arange(len(tri)), at] += b[:, k]
    return f, out


def _holes(T, ok):
    """Triangles that close the small holes between the faces `ok`, where eyes and mouth were: (triangles, a neighbour face of each)."""
    m = np.nonzero(ok)[0]
    n = int(T.max()) + 1
    every = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E, f = np.concatenate([T[m][:, [0, 1]], T[m][:, [1, 2]], T[m][:, [2, 0]]]), np.tile(m, 3)
    edge = (E[:, 0] != E[:, 1]) & ~np.isin(E[:, 1] * n + E[:, 0], every[:, 0] * n + every[:, 1])
    way = {b: (a, q) for (a, b), q in zip(E[edge].tolist(), f[edge].tolist())}
    out, near = [], []
    while way:
        first = at = next(iter(way))
        loop, q = [], 0
        while at in way:
            loop.append(at)
            at, q = way.pop(at)
        if at != first or not 3 <= len(loop) <= 40:
            continue
        while len(loop) > 2:  # a strip from one end to the other
            k = len(loop) // 2 if len(loop) % 2 else 0
            out.append([loop[k - 1], loop[k], loop[(k + 1) % len(loop)]]), near.append(q)
            loop.pop(k)
    return np.array(out, int).reshape(-1, 3), np.array(near, int)


def thin(fig, V, W, F, target, crowd=False):
    """Reduces everything but the moving parts of the face. Point numbers stay the same, points that are gone are just not used any more."""
    kit, dress = fig.kit, fig.dress
    part, hard, uv, lift, light = np.array(kit.part), np.concatenate(kit.hard), np.concatenate(kit.uv), np.concatenate(kit.lift), np.concatenate(kit.light)
    front = (part == "skin") & ~np.isnan(uv[:, 0, 0])
    glasses = (part == "thing") & (hard >= 81) & (hard <= 84)
    gone = part == "lining"
    moving = np.zeros(len(V), bool)
    if crowd:
        gone |= np.isin(part, FACE + ("mask",)) | glasses | ((part == "beard") & (fig.beard is None or fig.beard["longest"] < 25))
        fixed = np.zeros(len(F), bool)
        kit.morphs = {}
    else:
        for x in kit.morphs.values():
            for i, _ in x:
                moving[i] = True
        fixed = np.isin(part, MOVING) | front | glasses | (moving[F].any(1) & (part == "skin"))
    fixed &= ~gone
    free = np.nonzero(~fixed & ~gone)[0]
    keep = np.nonzero(fixed)[0]
    size = 1 + (F[:, 2] != F[:, 3])
    left = max(int(target) - int(size[keep].sum()), 60)
    if size[free].sum() <= left:
        left = int(size[free].sum())
    # one mesh out of all free faces
    A = F[free]
    q = A[:, 2] != A[:, 3]
    Tr, src = np.concatenate([A[:, :3], A[q][:, [0, 2, 3]]]), np.concatenate([free, free[q]])
    first, inv = few.weld(V)
    Tr = inv[Tr]
    if crowd:
        more, near = _holes(Tr, front[src] & np.isin(fig.region[src], SOCKET))
        Tr, src = np.concatenate([Tr, more]), np.concatenate([src, src[near]])
    stay = np.zeros(len(V), bool)
    stay[F[keep].ravel()] = True
    rep = first.copy()
    i = np.nonzero(stay)[0]
    rep[inv[i]] = i
    lock = np.zeros(len(rep), bool)
    lock[inv[i]] = True
    number = {}
    kid = np.array([number.setdefault(k, len(number)) for k in kit.key])
    kid[front] = -1
    region = fig.region
    weigh = np.ones(len(src))
    weigh[np.isin(region[src], ("hand",))] = .5 if crowd else .8
    weigh[(part[src] == "skin") & np.isin(region[src], ("nose", "chin", "jaw", "cheek", "forehead"))] = 2.5
    weigh[part[src] == "rim"] = .3
    weigh[part[src] == "thing"] = 4.0  # hats, wings, bags make the outline
    P0 = V[rep]
    P, T, f2, into = few.simplify(P0, Tr, left, kid[src], lock, border=1.5, between=.35, weight=weigh)
    f2 = src[f2]
    V2, W2, light2 = V.copy(), W.copy(), light.copy()
    used = np.unique(T)
    V2[rep[used]] = P[used]
    # weights, light and colours come from the nearest place of the full figure
    family = np.array([KIND.get(p, 0) for p in part])
    keys, uvn, new = [None] * len(T), np.full((len(T), 4, 2), np.nan), np.zeros((len(T), len(_G)), int)
    num = np.array([dress.number(k) if k is not None else 0 for k in kit.key])
    S = {}
    for k in np.unique(family[f2]):
        g = free[family[free] == k]
        S[k] = geom.Surface(V, F[g]), g
        m = np.nonzero(family[f2] == k)[0]
        vs = np.unique(T[m])
        vs = vs[~lock[vs]]
        if len(vs):
            t, b, _, _ = S[k][0].closest(P[vs])
            c = S[k][0].T[t]
            W2[rep[vs]] = np.einsum("nk,nkb->nb", b, W[c]).astype(np.float32)
            light2[rep[vs]] = (b * light[c]).sum(1)

    def see(f, w):
        """Colour numbers at places on the new faces."""
        X = np.einsum("nk,nkd->nd", w[:, :3], P[T[f]])
        out = np.zeros(len(f), int)
        for k, (s, g) in S.items():
            m = np.nonzero(family[f2[f]] == k)[0]
            if not len(m):
                continue
            t, b, _, _ = s.closest(X[m])
            q_, sh = _corner_shares(s, F[g], t, b)
            face = g[q_]
            c = num[face]
            for j in np.unique(face):
                if j in cells:
                    im, _ = cells[j]
                    r = face == j
                    if F[j, 2] == F[j, 3]:
                        v = sh[r, 2]
                        u = sh[r, 1] + .5 * v
                    else:
                        u, v = sh[r, 1] + sh[r, 2], sh[r, 2] + sh[r, 3]
                    c[r] = im[np.clip((v * im.shape[0]).astype(int), 0, im.shape[0] - 1), np.clip((u * im.shape[1]).astype(int), 0, im.shape[1] - 1)]
            c[front[face]] = -1
            out[m] = c
        return out, None

    cells = kit.cells
    if len(T):
        n = len(_G)
        f = np.repeat(np.arange(len(T)), n)
        w = np.concatenate([np.tile(_G, (len(T), 1)), np.zeros((len(f), 1))], 1)
        new = see(f, w)[0].reshape(len(T), n)
    face = (new == -1).mean(1) > .5
    if crowd and face.any():  # the picture of the face lies on the reduced head
        real = (V2[rep[T[face]]] - fig.move.head(np.zeros((1, 3)))[0]) / fig.move.k
        uvn[face, :3] = np.clip(np.stack(facepaint.place(real, fig.face.E), -1), .012, .988)  # a long beard ends below the picture
        uvn[face, 3] = uvn[face, 2]
    most = np.array([np.bincount(r[r >= 0]).argmax() if (r >= 0).any() else 0 for r in new])
    keys = [dress.keys[i] for i in most]
    Q = np.concatenate([rep[T], rep[T][:, 2:]], 1) if len(T) else np.zeros((0, 4), int)
    kit.cells = {int(np.searchsorted(keep, j)): c for j, c in cells.items() if fixed[j]}
    kit.key = [kit.key[j] for j in keep] + keys
    if not crowd:
        mixed = np.array([len(np.unique(r[r >= 0])) > 1 and dress._differ(np.repeat(r[r >= 0], 2)) for r in new])
        dress.cells(see, np.arange(len(T)), len(keep), mixed & ~face, rep[np.concatenate([T, T[:, 2:]], 1)], V2, np.ones(len(T), bool))
    kit.V, kit.W, kit.F = [V2], [W2], [np.concatenate([F[keep], Q])]
    kit.hard, kit.uv, kit.lift, kit.light = [np.concatenate([hard[keep], hard[f2]])], [np.concatenate([uv[keep], uvn])], [np.concatenate([lift[keep], np.where(part[f2] == "rim", 0, lift[f2])])], [light2]
    names = part[f2]
    names[names == "skin"] = np.where(face[names == "skin"], "skin", "body")
    names[face] = "skin"  # also a triangle of a beard: whatever shows the picture of the face is looked up in its area, or it shows a piece of an eye
    kit.part = list(part[keep]) + list(names)
    fig.region = np.concatenate([region[keep], region[f2]])
    return V2, W2, kit.F[0]


def bake(fig, V, F, uv):
    """The face as one sees it from the front, with eyes, brows, lips, beard and glasses, in the picture of the face."""
    pic, part, hard = fig.pic, np.array(fig.kit.part), np.concatenate(fig.kit.hard)
    on = np.nonzero(np.isin(part, MOVING) | ((part == "skin") & (fig.region != "")) | ((part == "thing") & (hard >= 81) & (hard <= 84)))[0]
    S = geom.Surface(V, F[on])
    x0, y0, w, h = pic.box(PL.FACE)
    j, i = np.mgrid[0:h, 0:w]
    a, b = ((i + .5) / w).ravel(), (1 - (j + .5) / h).ravel()
    P = np.stack([(2 * a - 1) * facepaint.HALF, fig.face.E[1] + facepaint.LOW + b * facepaint.TALL, 0 * a], 1)
    P = fig.move.head(P)
    P[:, 2] = V[:, 2].max() + .2
    d, t = S.raycast(P, np.tile([0, 0, -1.0], (len(P), 1)), 1e-6, 5.0)
    m = np.nonzero(t >= 0)[0]
    T = S.T[t[m]]
    X = P[m] - np.array([0, 0, 1.0]) * d[m][:, None]
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(B - A, C - A)
    nn = np.maximum((n * n).sum(1), 1e-20)
    s = (np.cross(B - X, C - X) * n).sum(1) / nn
    r = (np.cross(C - X, A - X) * n).sum(1) / nn
    f, sh = _corner_shares(S, F[on], t[m], np.stack([s, r, 1 - s - r], 1))
    q = (uv[on][f] * sh[..., None]).sum(1)
    N = pic.im.shape[0]
    col = pic.im[np.clip(((1 - q[:, 1]) * N).astype(int), 0, N - 1), np.clip((q[:, 0] * N).astype(int), 0, N - 1)]
    im = pic.im[y0:y0 + h, x0:x0 + w].reshape(-1, 3).copy()
    im[m] = col
    pic.im[y0:y0 + h, x0:x0 + w] = im.reshape(h, w, 3)


def outline(fig, V, F):
    """Faces turned over and moved out: (faces, way of every point)."""
    part = np.array(fig.kit.part)
    on = ~np.isin(part, MOVING + ("lining",))
    f = F[on]
    first, inv = few.weld(V, 1e-4)
    n = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]) + np.cross(V[f[:, 2]] - V[f[:, 0]], V[f[:, 3]] - V[f[:, 0]])
    N = np.zeros((len(first), 3))
    for k in range(4):
        np.add.at(N, inv[f[:, k]], n)
    t = (.0012 + .0060 * float(fig.v["outline"])) * (fig.high - fig.low) / 1.65
    three = f[:, 2] == f[:, 3]
    return np.where(three[:, None], f[:, [0, 2, 1, 1]], f[:, ::-1]), geom.normalize(N)[inv] * t
