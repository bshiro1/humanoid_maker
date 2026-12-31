"""Step 2: let the bent template hand flow onto the reference hand, sink the skin under the nail plates, bend it back: delta in template space."""
import pickle
from fit_hand import *
import scipy.sparse as sp, scipy.sparse.linalg as sla
from refnails import KEEP
RES = pickle.load(open(S + "refnails.pkl", "rb"))
L1 = b.level(1)
def local_sub():
    """Subdivision matrix of the hand patch, columns = sel; faces of level 1."""
    inside = np.zeros(b.nv, bool); inside[sel] = True
    f0 = np.nonzero(np.isin(b.F, sel).all(1) & np.isin(np.arange(len(b.F)), b.faces_of("body")))[0]
    F1 = L1["faces"]; par = L1.get("parent") if hasattr(L1, "get") else None
    return f0, F1
S1full = L1["S"].tocsr()
F1 = L1["faces"]; f1 = L1["part"] == b.part_names.index("body")
rows = np.unique(F1[f1]); Sb = S1full[rows]
inner = np.asarray((Sb[:, sel].sum(1))).ravel() > .999
rows = rows[inner]; S1 = S1full[rows][:, sel].tocsr().astype(float)
m1 = np.full(S1full.shape[0], -1); m1[rows] = np.arange(len(rows)); Fh1 = m1[F1[f1]]; Fh1 = Fh1[(Fh1 >= 0).all(1)]
A_ = geom.adjacency(len(sel), Fh); Lap = (sp.identity(len(sel)) - sp.diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_).tocsr()
Lap2 = (Lap.T @ Lap).tocsr(); n0 = len(sel)
fixed = fore > .985
def outline_uv(r, th=np.linspace(0, 2 * np.pi, 96, endpoint=False)):
    ok = np.isfinite(r); return th[ok], r[ok]
def nail_inside(P, nm, sex, NAIL):
    """Signed distance (mm, + inside) of points to the nail outline, and the nail normal."""
    e = NAIL[nm, sex]; q = P - e["c"]; u, v, h = q @ e["x"] * 1000, q @ e["y"] * 1000, q @ e["n"] * 1000
    return u, v, h
def run(sex, V, NAIL=None, iters=26, sink=.55, log=True):
    p = np.load(S + "hand_fit.npz")["p_" + sex]; X0, LA, JN = deform(p)
    out, _ = build(p); Lt = X0 - np.einsum("nij,nj->ni", LA, V0)
    SF = geom.Surface(V, RF); N = geom.vertex_normals(V, RF)
    U = np.zeros((n0, 3)); t0 = time.time()
    lam = np.geomspace(60, .35, iters)
    for it in range(iters):
        Y = S1 @ (X0 + U); Ny = geom.vertex_normals(Y, Fh1)
        tri, ba, dist, q = SF.closest(Y, Ny, .35)
        ok = tri >= 0
        qn = geom.normalize(np.einsum("nk,nkd->nd", ba, N[SF.T[np.maximum(tri, 0)]]))
        w = ok * np.clip(np.einsum("nd,nd->n", Ny, qn), 0, 1) ** 2 * np.exp(-(dist / (.006 if it < 10 else .004)) ** 2)
        w *= 1 - np.clip((S1 @ fore - .5) / .5, 0, 1)
        if NAIL is not None and it > iters * .55:
            for f in FING:
                d = NAIL[f, sex](q)  # mm inside the outline
                g = np.clip(d / .7, 0, 1); g = g * g * (3 - 2 * g)
                q = q - NAIL[f, sex].n * (g * sink * 1e-3)[:, None]
        # normal equations: point to plane + a little point to point
        r = q - Y
        k = .06 if it < iters * .6 else .10
        M3 = w[:, None, None] * (np.einsum("ni,nj->nij", qn, qn) * (1 - k) + k * np.eye(3))
        rhs = np.einsum("nij,nj->ni", M3, r)
        B = [[None] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                B[i][j] = S1.T @ sp.diags(M3[:, i, j]) @ S1
                if i == j: B[i][j] = B[i][j] + lam[it] * Lap2 + sp.diags(np.where(fixed, 1e4, 1e-4))
        A = sp.bmat(B).tocsc()
        g = np.concatenate([S1.T @ rhs[:, i] - lam[it] * (Lap2 @ U[:, i]) for i in range(3)])
        dU = sla.spsolve(A, g).reshape(3, n0).T; dU[fixed] = 0
        U += dU
        if log and it % 5 == 4: print(sex, it, 'rms mm', round(float(np.sqrt((w * dist ** 2).sum() / w.sum()) * 1000), 3), 'p99', round(float(np.percentile(dist[w > .2], 99) * 1000), 2), round(time.time() - t0, 1), 's')
    X = X0 + U
    Rst = np.linalg.solve(LA, (X - Lt)[..., None])[..., 0]
    D = (Rst - V0) * (1 - np.clip((fore - .3) / .6, 0, 1))[:, None]
    # the reference itself, bent back into the template's rest pose
    Y = S1 @ X; tri, ba, dist, _ = geom.Surface(Y, Fh1).closest(V); T1 = geom.triangulate(Fh1) if False else geom.Surface(Y, Fh1).T
    WA = np.einsum("nk,nkij->nij", ba, (S1 @ LA.reshape(n0, 9)).reshape(-1, 3, 3)[T1[tri]]); Wt = np.einsum("nk,nkj->nj", ba, (S1 @ Lt)[T1[tri]])
    back = np.linalg.solve(WA, (V - Wt)[..., None])[..., 0]
    return dict(D=D, X=X, back=back.astype(np.float32), gap=dist)
if __name__ == "__main__":
    im = []; sv = {}
    for sex, V in (("male", M), ("female", Wm)):
        o = run(sex, V); sv["D_" + sex] = o["D"].astype(np.float32); sv["back_" + sex] = o["back"]
        X1 = S1 @ (V0 + o["D"]); T1_ = S1 @ V0
        print(sex, 'delta mm: median, 95 %, max', np.percentile(np.linalg.norm(o["D"], axis=1) * 1000, [50, 95, 100]).round(2))
        c0 = V0[Wh.sum(1) > .5].mean(0); ax = geom.normalize(J0["left_hand_middle_1"] - wrist)
        for nm, VV, FF in (("before", T1_, Fh1), ("after", X1, Fh1), ("reference", o["back"].astype(float), RF)):
            for d in (DORS, -DORS):
                im.append(SR.label(shot(VV, FF, c0, d, .22, size=(420, 420)), f"{sex} {nm}") if False else shot(VV, FF, c0, d, .22, size=(420, 420)))
    np.savez(S + "hand_nrr.npz", sel=sel, **sv)
    cv2.imwrite(S + "h1.jpg", SR.sheet(im, 6)[..., ::-1], [1, 86])
