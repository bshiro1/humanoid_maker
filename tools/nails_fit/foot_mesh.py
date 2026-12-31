"""Our foot with real toes. 1. delta for the base vertices (whole foot follows the reference, toes as ridges). 2. new front of the foot, sewn to the base mesh."""
import pickle, scipy.sparse as sp, scipy.sparse.linalg as sla
from toefit import S, b, geom, np, cv2, SR, shot, wire, F, ft, border, basis
from collections import defaultdict
NT = pickle.load(open(S + "nails_toes.pkl", "rb")); V0 = b.V.astype(float)
from stage2 import signed  # noqa (also loads the hand; harmless)
def local(e, P): q = (P - e["c"]) * 1000; return q @ e["x"], q @ e["y"], q @ e["n"]
def carve(P, sex, deep=(.62, .45, .42, .40, .36), lift=(.55, .32, .30, .28, .24)):
    """Sink the bed under each toe nail and raise the folds around it."""
    P = P.copy()
    for i in range(5):
        e = NT[f"toe{i+1}", sex]; r = .015 if i == 0 else .0085; k = np.nonzero(np.linalg.norm(P - e["c"], axis=1) < r)[0]
        if not len(k): continue
        u, v, h = local(e, P[k]); surf = basis(np.clip(u, -abs(e["p"][2]) * 1.15, abs(e["p"][2]) * 1.15), np.clip(v, e["p"][4], e["p"][5])) @ e["poly"]; near = np.abs(h - surf) < (2.6 if i == 0 else 1.6)
        d = signed(np.stack([u, v], 1), border(e["p"])); w = e["p"][2] / 5; g = np.clip((d + .1) / (.35 + .4 * min(w, 1.4)), 0, 1); g = g * g * (3 - 2 * g) * near
        dh = (surf - deep[i] - h) * g
        o = -d; q = np.clip((o + .05) / .35, 0, 1) * np.clip((2.4 * min(w, 1.2) - o) / (1.9 * min(w, 1.2)), 0, 1); q = q * q * (3 - 2 * q); y0, y1 = e["p"][4], e["p"][5]
        dh = dh + lift[i] * q * np.clip((y1 - .8 - v) / 1.6, 0, 1) * (.65 + .35 * np.clip((v - y0) / 2, 0, 1)) * near * (d < .1)
        P[k] += e["n"] * dh[:, None] * 1e-3
    return P
# ---- 1. delta
body = b.F[b.faces_of("body")]; fb = body[(V0[body][:, :, 1] < .21).all(1) & (V0[body][:, :, 0] > 0).all(1)]
sel = np.unique(fb); n0 = len(sel); r = np.full(b.nv, -1); r[sel] = np.arange(n0); Fb = r[fb]; X0 = V0[sel]
L1 = b.level(1); S1f = L1["S"].tocsr(); fc1 = L1["faces"][L1["part"] == b.part_names.index("body")]; rows = np.unique(fc1); inn = np.asarray(S1f[rows][:, sel].sum(1)).ravel() > .999; rows = rows[inn]
S1 = S1f[rows][:, sel].tocsr().astype(float); m1 = np.full(S1f.shape[0], -1); m1[rows] = np.arange(len(rows)); Fb1 = m1[fc1]; Fb1 = Fb1[(Fb1 >= 0).all(1)]
A_ = geom.adjacency(n0, Fb); Lap = (sp.identity(n0) - sp.diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_).tocsr(); Lap2 = (Lap.T @ Lap).tocsr()
fade = 1 - np.clip((X0[:, 1] - .125) / .06, 0, 1); fade = fade * fade * (3 - 2 * fade)
def zcut(x): return .090 - (x - .150) / .085 * .021
def delta(sex, iters=16):
    P = ft[sex].astype(float); SF = geom.Surface(P, F); N = geom.vertex_normals(P, F); U = np.zeros((n0, 3)); SS = sp.vstack([S1, sp.identity(n0)]).tocsr()
    toes0 = np.clip((X0[:, 2] - zcut(X0[:, 0]) - .006) / .008, 0, 1); toes = SS @ toes0; Fall = np.concatenate([Fb1, Fb + S1.shape[0]])
    for it, l in enumerate(np.geomspace(20, .15, iters)):
        Y = SS @ (X0 + U); Ny = geom.vertex_normals(Y, Fall)
        tri, ba, dist, q = SF.closest(Y, Ny, .3); ok = tri >= 0; qn = geom.normalize(np.einsum("nk,nkd->nd", ba, N[SF.T[np.maximum(tri, 0)]]))
        # over the gaps between toes: straight down along the mitten's own direction, but not deeper than 4.5 mm
        Y00 = SS @ X0; N00 = geom.vertex_normals(Y00, Fall); t, tt = SF.raycast(Y00 + N00 * .010, -N00, tmax=.0145); hit = np.where(tt >= 0, t, .0145)[:, None]; ray = Y00 + N00 * .010 - N00 * hit
        w = ok * np.exp(-(dist / .004) ** 2) * (SS @ fade); w[S1.shape[0]:] *= .3
        q = np.where(toes[:, None] > 0, q * (1 - toes[:, None]) + ray * toes[:, None], q); qn = geom.normalize(qn * (1 - toes[:, None]) + N00 * toes[:, None]); w = w * (1 - toes) + toes * np.where(np.arange(len(w)) < S1.shape[0], 1, .3)
        k = .12; M3 = w[:, None, None] * (np.einsum("ni,nj->nij", qn, qn) * (1 - k) + k * np.eye(3)); rhs = np.einsum("nij,nj->ni", M3, q - Y)
        fix = fade < .02
        B = [[SS.T @ sp.diags(M3[:, i, j]) @ SS + ((l * Lap2 + sp.diags(np.where(fix, 1e4, 1e-4))) if i == j else 0 * Lap2) for j in range(3)] for i in range(3)]
        g = np.concatenate([SS.T @ rhs[:, i] - l * (Lap2 @ U[:, i]) for i in range(3)]); dU = sla.spsolve(sp.bmat(B).tocsc(), g).reshape(3, n0).T; dU[fix] = 0; U += dU
    e = np.linalg.norm(q - Y, axis=1)[:S1.shape[0]]; rear = toes[:S1.shape[0]] == 0; print(sex, 'rear error mm', np.percentile(e[rear & (w[:S1.shape[0]] > .3)] * 1000, [50, 95]).round(3), 'delta max', np.abs(U).max().round(4)); return U * fade[:, None]
if __name__ == "__main__":
    D = {s: delta(s).astype(np.float32) for s in ("male", "female")}
    np.savez(S + "foot_delta.npz", sel=sel, D_male=D["male"], D_female=D["female"])
    im = []
    for s in ("male", "female"):
        for lv, X, FF in (("base", X0 + D[s], Fb), ("smooth", S1 @ (X0 + D[s]), Fb1)):
            for d, c, h in (((.1, .8, 1), (.188, .03, .10), .13), ((0, -1, .01), (.188, .03, .10), .14), ((1, .25, .1), (.188, .05, .03), .27)): im.append(shot(X, FF, np.array(c), d, h, size=(250, 250)))
    cv2.imwrite(S + "f3.jpg", SR.sheet(im, 6)[..., ::-1], [1, 88])
