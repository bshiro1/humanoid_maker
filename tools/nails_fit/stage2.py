"""Step 3: in the rest pose, fit the subdivided hand to the bent-back reference with the skin under every nail plate pushed down."""
import pickle
from nrr_hand import *
from nailfit import outline, border, basis
NAILS = pickle.load(open(S + "nails_hand.pkl", "rb"))
NAILS["thumb", "female"]["p"][5] = 8.2; NAILS["pinky", "female"]["p"][5] = 6.2; NAILS["thumb", "male"]["p"][3] = 5.2; NAILS["ring", "male"]["p"][[0, 1, 2, 3]] = [-.45, .75, 3.95, 4.15]; NAILS["ring", "male"]["p"][5] = 6.9
def signed(P, B):
    """Distance (mm) of points to a closed polygon, + inside."""
    A, C = B, np.roll(B, -1, 0); out = np.empty(len(P))
    e = C - A; L = np.maximum((e * e).sum(1), 1e-12)
    for k in range(0, len(P), 4000):
        p = P[k:k + 4000, None]; t = np.clip(((p - A) * e).sum(2) / L, 0, 1); d = np.linalg.norm(p - A - e * t[..., None], axis=2).min(1)
        c = ((A[:, 1] > p[..., 1]) != (C[:, 1] > p[..., 1])) & (p[..., 0] < (C - A)[:, 0] * (p[..., 1] - A[:, 1]) / np.where(np.abs(e[:, 1]) < 1e-12, 1e-12, e[:, 1]) + A[:, 0])
        out[k:k + 4000] = np.where(c.sum(1) % 2 == 1, d, -d)
    return out
def local(e, P):
    q = (P - e["c"]) * 1000; return q @ e["x"], q @ e["y"], q @ e["n"]
LIFT = {"male": .52, "female": .40}
_NN = [None]
def N_at(q): return None
def sink_plates(q, sex, deep):
    for f in FING:
        e = NAILS[f, sex]; near = np.linalg.norm(q - e["c"], axis=1) < .013
        if not near.any(): continue
        i = np.nonzero(near)[0]; u, v, h = local(e, q[i]); up = h > basis(u, v) @ e["poly"] - 2.2
        i, u, v = i[up], u[up], v[up]
        d = signed(np.stack([u, v], 1), border(e["p"])); g = np.clip((d + .1) / .75, 0, 1); g = g * g * (3 - 2 * g)
        want = basis(u, v) @ e["poly"] - deep; hh = local(e, q[i])[2]
        q[i] += e["n"] * (np.minimum(want - hh, 0) * g * 1e-3)[:, None]
        # in front of the nail the finger pad stays below the line of the plate, so that longer nails pass over it
        p_ = e["p"]; ye = p_[5] - .8; uc = p_[1]; sl = np.clip((basis(np.array([uc]), np.array([ye]))[0] - basis(np.array([uc]), np.array([ye - .8]))[0]) @ e["poly"] / .8, -.55, .1)
        ext = basis(np.clip(u, uc - p_[3], uc + p_[3]), np.full(len(u), ye)) @ e["poly"] + sl * (v - ye) - .006 * np.maximum(v - ye, 0) ** 2 - deep * .85
        g2 = np.clip((p_[3] * 1.02 - np.abs(u - uc)) / 1.2, 0, 1) * np.clip((v - ye) / .8, 0, 1) * np.clip((p_[5] + 5.5 - v) / 1.5, 0, 1); hh = local(e, q[i])[2]
        q[i] += e["n"] * (np.minimum(ext - hh, 0) * g2 * 1e-3)[:, None]; hh = local(e, q[i])[2]
        # the nail folds: skin just outside the plate stands up around it, highest at the sides, nothing at the free edge
        o = -d; ring = np.clip((o + .05) / .45, 0, 1) * np.clip((2.7 - o) / 2.1, 0, 1); ring = ring * ring * (3 - 2 * ring)
        y0, y1 = e["p"][4], e["p"][5]; along = np.clip((y1 - 1.2 - v) / 2.5, 0, 1); side = np.clip((v - y0 - .8) / 2.5, 0, 1)
        nn = N_at(q[i]); face = np.clip(nn @ e["n"] * 1.6 - .1, 0, 1) if nn is not None else 1
        q[i] += e["n"] * (LIFT[sex] * ring * along * (.62 + .38 * side) * face * deep / .55 * 1e-3)[:, None]
    return q
def polish(sex, V, D0, iters=14, deep=.55, lam=(3, .12), base_share=.25):
    SF = geom.Surface(V, RF); N = geom.vertex_normals(V, RF); U = D0.astype(float).copy(); t0 = time.time()
    fade = 1 - np.clip((fore - .3) / .6, 0, 1); I0 = sp.identity(n0, format="csr"); SS = sp.vstack([S1, I0]).tocsr()
    for it, l in enumerate(np.geomspace(*lam, iters)):
        Y1 = S1 @ (V0 + U); Y0 = V0 + U; Y = np.concatenate([Y1, Y0]); Ny = np.concatenate([geom.vertex_normals(Y1, Fh1), geom.vertex_normals(Y0, Fh)])
        tri, ba, dist, q = SF.closest(Y, Ny, .3); ok = tri >= 0; qn = geom.normalize(np.einsum("nk,nkd->nd", ba, N[SF.T[np.maximum(tri, 0)]]))
        w = ok * np.exp(-(dist / .003) ** 2) * (SS @ fade); w[len(Y1):] *= base_share
        q = sink_plates(q, sex, deep * min(1, (it + 1) / 5)); r = q - Y; k = .12
        M3 = w[:, None, None] * (np.einsum("ni,nj->nij", qn, qn) * (1 - k) + k * np.eye(3)); rhs = np.einsum("nij,nj->ni", M3, r)
        B = [[SS.T @ sp.diags(M3[:, i, j]) @ SS + ((l * Lap2 + sp.diags(np.where(fade < .02, 1e4, 1e-4))) if i == j else 0 * I0) for j in range(3)] for i in range(3)]
        g = np.concatenate([SS.T @ rhs[:, i] - l * (Lap2 @ (U - 0)[:, i]) for i in range(3)])
        dU = sla.spsolve(sp.bmat(B).tocsc(), g).reshape(3, n0).T; dU[fade < .02] = 0; U += dU
    r1 = np.linalg.norm(r[:len(Y1)], axis=1) * 1000; print(sex, 'rms mm', np.sqrt((w[:len(Y1)] * r1 ** 2).sum() / w[:len(Y1)].sum()).round(3), round(time.time() - t0, 1), 's'); return U
def plate_mesh(e, nu=21, nv=21, lift=0.):
    s, t = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv)); X, Y = outline(e["p"], s, t); h = basis(X, Y) @ e["poly"] + lift
    P = e["c"] + (X[..., None] * e["x"] + Y[..., None] * e["y"] + h[..., None] * e["n"]) * 1e-3
    i = np.arange(nu * nv).reshape(nv, nu); F = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    P = P.reshape(-1, 3); n = np.cross(P[F[0, 1]] - P[F[0, 0]], P[F[0, 2]] - P[F[0, 0]]); return P, F if n @ e["n"] > 0 else F[:, ::-1]
if __name__ == "__main__":
    h = np.load(S + "hand_nrr.npz"); im, sv = [], {}
    for sex in ("male", "female"):
        back = h["back_" + sex].astype(float); D = polish(sex, back, h["D_" + sex]); sv["D_" + sex] = D.astype(np.float32)
        X1 = S1 @ (V0 + D)
        for lvl, X, FF in ((1, X1, Fh1), (0, V0 + D, Fh)):
            for f in ("thumb", "index", "ring"):
                e = NAILS[f, sex]; P, Fp = plate_mesh(e)
                VV = np.concatenate([X, P]); FA = np.concatenate([FF, Fp + len(X)]); col = np.tile([.47, .30, .235], (len(FA), 1)); col[len(FF):] = (.62, .38, .32)
                d = geom.normalize(e["n"] + .35 * e["y"] - .3 * e["x"]); im.append(shot(VV, FA, e["c"], d, .026, size=(400, 400), face_color=col, w=False))
    np.savez(S + "hand_s2.npz", sel=sel, **sv); pickle.dump({k: {q: v[q] for q in ("c", "n", "x", "y", "p", "poly")} for k, v in NAILS.items()}, open(S + "nails_final.pkl", "wb"))
    cv2.imwrite(S + "h2.jpg", SR.sheet(im, 6)[..., ::-1], [1, 86])
