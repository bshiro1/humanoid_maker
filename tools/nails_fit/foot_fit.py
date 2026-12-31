"""Bend the reference foot (both sexes, real toes) smoothly onto our foot, whose toes are one mitten."""
import sys, time; sys.path.insert(0, __import__('os').environ['HM_NAILS_WORK'] + '/')
from view import *
from scipy.spatial import cKDTree
z = np.load(S + "ref.npz"); F = z["foot_F"]
V0 = b.V.astype(float); body = b.F[b.faces_of("body")]
fb = body[(V0[body][:, :, 1] < .21).all(1) & (V0[body][:, :, 0] > 0).all(1)]
T = geom.Surface(V0, fb); TN = geom.vertex_normals(V0, fb)
def fps(P, r):
    idx = [0]; d = np.linalg.norm(P - P[0], axis=1)
    while d.max() > r: i = int(np.argmax(d)); idx.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return P[idx]
def fit(sex):
    V = z["foot_" + sex].astype(float); n = geom.vertex_normals(V, F)
    # start: our foot's box; heel, tip and the outer side of the ball
    big = V[np.argmax(V[:, 2])]; heel = V[np.argmin(V[:, 2])]; tip = V0[np.unique(fb)][np.argmax(V0[np.unique(fb)][:, 2])]; hb = V0[np.unique(fb)][np.argmin(V0[np.unique(fb)][:, 2])]
    ang = np.arctan2(*(tip - hb)[[0, 2]]) - np.arctan2(*(big - heel)[[0, 2]]); sc = np.linalg.norm((tip - hb)[[0, 2]]) / np.linalg.norm((big - heel)[[0, 2]])
    c, s_ = np.cos(ang), np.sin(ang); R = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    X = (V - heel) @ R.T * sc + hb; X[:, 1] += 0 - np.percentile(X[:, 1], .5) + .003
    print(sex, 'turn', round(float(np.degrees(ang)), 1), 'scale', round(float(sc), 3))
    sub = np.random.default_rng(0).choice(len(X), 7000, replace=False)
    # only what the outside world touches: skin that a ball of 9 mm can reach
    surf = geom.Surface(X, F); nn = geom.vertex_normals(X, F); ctr = X[sub] + nn[sub] * .0075
    tr = cKDTree(X); open_ = tr.query(ctr)[0] > .0069
    P0 = X.copy(); K = fps(X, .021); print('nodes', len(K), 'open', open_.mean().round(2))
    ker = lambda A, sg: np.exp(-.5 * (np.linalg.norm(A[:, None] - K[None], axis=2) / sg) ** 2)
    sg = .030; B = np.c_[ker(P0[sub], sg), np.ones(len(sub)), P0[sub]]; KK = ker(K, sg); W = np.zeros((B.shape[1], 3)); W[-3:] = 0
    for it in range(30):
        Y = P0[sub] + B @ W
        J = np.eye(3) # normals change little
        tri, ba, dist, q = T.closest(Y); tn = geom.normalize(np.einsum("nk,nkd->nd", ba, TN[T.T[tri]]))
        w = open_ * np.clip((np.einsum("nd,nd->n", tn, nn[sub]) - .35) / .4, 0, 1) * np.exp(-(dist / (.014 if it < 8 else .008)) ** 2) * (Y[:, 1] < .15)
        a = .10 if it < 12 else .04
        lam = np.geomspace(3, .02, 30)[it]
        A = []; r = []
        G = [B * (np.sqrt(w) * 1)[:, None]]
        M3 = w[:, None, None] * (np.einsum("ni,nj->nij", tn, tn) * (1 - a) + a * np.eye(3)); res = q - P0[sub]
        m = B.shape[1]; H = np.zeros((3 * m, 3 * m)); g = np.zeros(3 * m); rh = np.einsum("nij,nj->ni", M3, res)
        reg = np.zeros((m, m)); reg[:len(K), :len(K)] = KK * lam * 60 + np.eye(len(K)) * 1e-3; reg[-3:, -3:] += np.eye(3) * 1e-2
        for i in range(3):
            g[i * m:(i + 1) * m] = B.T @ rh[:, i]
            for j in range(3): H[i * m:(i + 1) * m, j * m:(j + 1) * m] = (B * M3[:, i, j][:, None]).T @ B + (reg if i == j else 0)
        W = np.linalg.solve(H, g).reshape(3, m).T
    out = np.empty_like(P0)
    for k in range(0, len(P0), 20000): out[k:k + 20000] = P0[k:k + 20000] + np.c_[ker(P0[k:k + 20000], sg), np.ones(len(P0[k:k + 20000])), P0[k:k + 20000]] @ W
    print(sex, 'fit mm: median, 90 %', np.percentile(dist[w > .2] * 1000, [50, 90]).round(2), 'big toe tip', out[np.argmax(out[:, 2])].round(4), 'ours', tip.round(4))
    return out
if __name__ == "__main__":
    im, sv = [], {}
    for sex in ("male", "female"):
        X = fit(sex); sv[sex] = X.astype(np.float32)
        for d, c in (((0, 1, .01), (.188, .03, .10)), ((0, .35, 1), (.188, .03, .10)), ((0, -1, .01), (.188, .03, .10)), ((1, .25, .1), (.188, .05, .03)), ((-1, .25, .1), (.188, .05, .03))):
            h = .14 if abs(d[0]) < .5 else .27; i = shot(X, F, np.array(c), d, h, size=(296, 296))
            im.append(wire(i, V0, fb, geom.normalize(np.array(d, float)) * .8, np.array(c), h, col=(40, 60, 160)) if sex == "male" else i)
    np.savez(S + "foot_fit.npz", **sv); cv2.imwrite(S + "f2.jpg", SR.sheet(im, 5)[..., ::-1], [1, 88])
