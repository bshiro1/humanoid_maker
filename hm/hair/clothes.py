"""Long hair and long beards lie on the clothes, not in them. Hair is grown on the bare body (and kept, whatever the person wears); here it is lifted
out of the garments of this scene with a distance grid of the dressed body."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter

from .. import geom, model
from . import build as BL
from . import kernels as K

NOT = ("shoes", "socks", "bottom", "underwear_bottom", "underwear_top", "belt", "gloves", "head", "glasses", "ears", "face", "hands")
STEP, REACH = .006, .12


def garments(scene, top, head):
    out = []
    for m in scene.meshes:
        if m.role != "garment" or m.meta.get("slot") in NOT or m.name == (scene.meta.get("headwear") or {}).get("mesh"):
            continue
        if m.V[:, 1].max() > top - .52 and m.V[:, 1].min() < head:
            out.append(m)
    return out


def grids(ch, scene):
    """The two distance grids of the head and of the dressed trunk, or None when nothing is in the way."""
    F = BL.body(ch)
    top = float(ch.shape.V[:, 1].max())
    chin = float(F.back(np.array([[0, -1.0, 8]]))[0, 1])
    ms = garments(scene, top, chin)
    if not ms or not F.far:
        return None
    key = "dressed" + BL.digest(BL.shape_key(ch), *[np.asarray(m.V, np.float32) for m in ms])

    def make():
        lo = np.array([-.27, top - .74, -.24])
        n = np.ceil((np.array([.27, chin + .02, .27]) - lo) / STEP).astype(int) + 1
        X = np.stack(np.meshgrid(*[lo[k] + STEP * np.arange(n[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        d = F.sdf(X)[0]
        body = d.copy()
        todo = np.nonzero((d > -.03) & (d < .16))[0]
        up = F.sdf(X[todo])[1]
        for m in ms:
            f = np.asarray(m.F)
            s = geom.Surface(m.V, f)
            c = s.V[s.T].mean(1)
            some = np.random.default_rng(0).permutation(len(c))[:4000]
            away = (F.sdf(c[some])[1] * s.TN[some]).sum(1)
            flip = -1.0 if away.sum() < 0 else 1.0
            if min((away > .3).mean(), (away < -.3).mean()) > .15:  # cloth with a lining: only its outside counts
                k = (F.sdf(c)[1] * s.TN).sum(1) > 0
                s, flip = geom.Surface(m.V, geom.as_quads(s.T[k].astype(np.int32))), 1.0
            t = np.sort(np.concatenate([s.T[:, [0, 1]], s.T[:, [1, 2]], s.T[:, [2, 0]]]), 1)
            # seams are doubled vertices: weld them, or every seam would count as an open edge
            w = np.unique(np.round(s.V / 2e-4).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
            e, cnt = np.unique(np.sort(w[t], 1), axis=0, return_counts=True)
            rim = np.zeros(w.max() + 1, bool)
            rim[e[cnt == 1].ravel()] = True
            tri, bary, dist, q = s.closest(X[todo], max_dist=REACH)
            ok = tri >= 0
            side = np.sign(((X[todo] - q) * s.TN[np.maximum(tri, 0)]).sum(1)) * flip
            on_rim = (rim[w[s.T[np.maximum(tri, 0)]]] * bary).sum(1) > .93
            # under the cloth = the cloth lies outwards from here. A point on the neck above a hemmed collar has it below: it is free, however the hem is turned
            over = ((q - X[todo]) * up).sum(1) > .35 * dist
            out = np.where((side < 0) & ~on_rim & (over | (dist < .004)), -dist, dist) - (float(m.meta.get("thickness") or 0) + .0010)
            d[todo[ok]] = np.minimum(d[todo[ok]], out[ok])
        if not (d < body - 1e-4).any():
            return None
        d = gaussian_filter(d.reshape(n), .7)
        g = np.concatenate([d[..., None], np.stack(np.gradient(d, STEP), -1)], -1)
        return np.ascontiguousarray(g.astype(np.float32)), lo, 1.0 / STEP

    g = BL.keep(key, make, 24)
    return None if g is None else (F, chin, g)


def lift(ch, scene, P, clear, root=1):
    """Move the points of strands (N, K, 3) out of the clothes. clear (N,): how high each strand lies on them. The first `root` points stay."""
    got = grids(ch, scene)
    if got is None or not len(P):
        return P
    F, chin, (g, o, inv) = got
    j = np.nonzero(P[..., 1].min(1) < chin + .01)[0]
    if not len(j):
        return P
    Q = np.ascontiguousarray(P[j], np.float32).copy()
    c = np.broadcast_to(np.asarray(clear, float), len(P))[j].copy()
    old = Q.copy()
    step = np.linalg.norm(Q[:, 1:] - Q[:, :-1], axis=2)
    keep = np.exp(-step / .080)
    along = np.concatenate([np.zeros((len(Q), 1), np.float32), np.cumsum(step, 1)], 1)
    calm = (1 - np.exp(-(along / .06) ** 2))[..., None].astype(np.float32)
    # both grids of the kernels are the dressed one here; points above it are put back
    for r in range(3):
        low = (Q[..., 1] < chin + .01)[..., None]
        T = Q.copy()
        K.push_out(T, c, g, o, inv, g, o, inv, 3, root)
        Q = np.where(low, T, Q)
        if r < 2:
            move = Q - old
            size = np.linalg.norm(move, axis=2)
            for k in range(Q.shape[1] - 2, 0, -1):  # hair bends towards a collar long before it reaches it
                up = keep[:, k] * size[:, k + 1]
                m = up > size[:, k]
                move[m, k] = move[m, k + 1] * keep[m, k, None]
                size[m, k] = up[m]
            move = np.ascontiguousarray(move * calm, np.float32)
            K.smooth(move, 2, .5)
            Q = old + move
    out = np.array(P, np.float32)
    out[j] = Q
    return out


def lift_cards(ch, scene, V, faces, clear, most=None):
    """The same for the vertices of cards. Every card gets a height of its own, or they would all lie in one plane and flicker."""
    got = grids(ch, scene)
    if got is None:
        return V
    F, chin, (g, o, inv) = got
    j = np.nonzero(V[:, 1] < chin + .01)[0]
    if not len(j):
        return V
    deep = np.clip(F.sdf(V[j].astype(np.float64))[0], 0, .025)  # cards that lay on each other still do
    f = np.asarray(faces)
    A = sp.csr_matrix((np.ones(3 * len(f), np.int8), (np.repeat(f[:, 0], 3), f[:, 1:].ravel())), shape=(len(V), len(V)))
    n, card = connected_components(A, directed=False)
    own = np.random.default_rng(3).random(n)[card][j]
    G = (A + A.T).astype(np.float32).tocsr()
    G.data[:] = 1
    G = sp.diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G
    out = np.array(V, np.float32)
    c = clear * (1 + 2.2 * own) + .45 * deep
    for r in range(4):  # lift, then let the neighbours along the card follow, so that it bends instead of folding
        Q = np.repeat(out[j][:, None], 2, 1)
        K.push_out(Q, c, g, o, inv, g, o, inv, 5, 1)
        move = np.zeros_like(out)
        move[j] = Q[:, 1] - V[j]
        if r < 3:
            for _ in range(3):
                move = .5 * move + .5 * (G @ move)
            move[V[:, 1] > chin + .05] = 0
        out = (V + move).astype(np.float32)
    if most:  # a short beard stands in front of a collar and is never carried over it: what would have to go much farther stays where it grows
        far = np.linalg.norm(out - V, axis=1, keepdims=True)
        out = (V + (out - V) * np.clip(2 - far / most, 0, 1)).astype(np.float32)
    return out
