"""Step 1: bend and scale the template hand (bones only) until it lies on the reference hand."""
import sys, time; sys.path.insert(0, __import__('os').environ['HM_NAILS_WORK'] + '/')
from view import *
from hm.model import axis_angle
from scipy.optimize import least_squares
FING = ("thumb", "index", "middle", "ring", "pinky")
# picked on the male, pixels of the dorsal view: joints 1 2 3 and tip, nail centre
PICK = {"thumb": [(430, 135), (290, 195), (208, 268), (128, 335), (146, 316)], "index": [(352, 372), (268, 494), (230, 584), (198, 660), (200, 640)], "middle": [(452, 372), (375, 562), (325, 672), (297, 764), (297, 738)],
        "ring": [(534, 385), (487, 572), (446, 678), (417, 766), (420, 744)], "pinky": [(603, 392), (618, 560), (618, 648), (611, 722), (615, 705)]}
z = np.load(S + "ref.npz"); RF = z["hand_F"]
M = z["hand_male"].astype(float); Wm = z["hand_female"].astype(float)
tip = M[np.argmax(M[:, 0])]; P = M[np.linalg.norm(M - tip, axis=1) < .16]; c = P.mean(0)
U = np.linalg.svd(P - c, full_matrices=False)[2]; n = U[2] * np.sign(U[2][0])
R, o = SR.look_at(c + geom.normalize(n) * .8, c)
surf = geom.Surface(M, RF); T = surf.T
def pick(xy):
    k = 860 / .215
    q = np.array([(xy[0] - 430) / k, (430 - xy[1]) / k, 0.]) @ R + o
    d1, t1 = surf.raycast(q[None], R[2][None]); a = q + R[2] * d1[0]
    d2, t2 = surf.raycast((q + R[2] * 1.6)[None], -R[2][None]); e = q + R[2] * (1.6 - d2[0])
    return (a, int(t1[0])), (e, int(t2[0]))
def bary(p, t):
    A = M[T[t]]; return np.linalg.lstsq(np.vstack([A.T, np.ones(3)]), np.r_[p, 1], rcond=None)[0]
LM = {}
for f in FING:
    for i, xy in enumerate(PICK[f]):
        (a, ta), (e, te) = pick(xy)
        LM[f, i] = (T[ta], bary(a, ta), T[te], bary(e, te))
def landmark(V, f, i):
    ta, ba, te, be = LM[f, i]
    a, e = ba @ V[ta], be @ V[te]
    if i == 4: return a
    if i == 3: return .5 * (a + e)
    return .52 * a + .48 * e
jn = b.joint_names; J0 = {k: b.joints[jn.index(k)].astype(float) for k in jn}
W = b.weights.toarray() if False else b.weights
ids_b = [i for i, k in enumerate(b.deform_names) if k.startswith("left_hand")]
names = [b.deform_names[i] for i in ids_b]
wh = np.asarray(W[:, ids_b].sum(1)).ravel()
body = np.unique(b.F[b.faces_of("body")])
wrist = J0["left_hand"]
sel = body[(wh[body] > .02) | (np.linalg.norm(b.V[body] - wrist, axis=1) < .05)]
sel = sel[b.V[sel, 0] > 0]
Wh = np.asarray(W[sel][:, ids_b].todense()); fore = 1 - Wh.sum(1)
print(len(sel), "vertices; bones", names, 'forearm share', fore.min(), fore.max())
V0 = b.V[sel].astype(float)
Fh = b.F[b.faces_of("body")]; Fh = Fh[np.isin(Fh, sel).all(1)]; r = np.full(b.nv, -1); r[sel] = np.arange(len(sel)); Fh = r[Fh]
SUB = np.arange(0, len(sel), 3)
BI = {k: i for i, k in enumerate(names)}
NP = 3 + 3 + 1 + 1 + 3 + 5 * 16  # global rot, trans, log scale, palm thickness, forearm rot, per finger: r1 r2 r3 (9), base offset 3, 3 lengths, thickness

def frame(d, up):
    d = geom.normalize(d); u = geom.normalize(up - d * (up @ d)); return np.stack([d, np.cross(u, d), u], 1)

UPT = {}
al = geom.normalize(J0["left_hand_middle_1"] - wrist); ac = geom.normalize(J0["left_hand_index_1"] - J0["left_hand_pinky_1"]); DORS = geom.normalize(np.cross(ac, al))

def build(p):
    """Matrices (A, t) of every bone: x -> A x + t."""
    Rg, tg, s, th = axis_angle(p[:3]), p[3:6], np.exp(p[6]), np.exp(p[7])
    Fp = frame(al, DORS); Sp = Fp @ np.diag([1, 1, th]) @ Fp.T
    out = {"left_hand": (Rg @ Sp * s, wrist + tg - Rg @ Sp @ wrist * s)}
    Rf = Rg @ axis_angle(p[8:11]); out["fore"] = (Rf * s, wrist + tg - Rf @ wrist * s)
    JN = {}
    for i, f in enumerate(FING):
        q = p[11 + 16 * i:11 + 16 * (i + 1)]
        A, t = out["left_hand"]
        pos = A @ J0[f"left_hand_{f}_1"] + t + Rg @ q[9:12] * .01
        G = Rg
        for k in range(3):
            j0, j1 = J0[f"left_hand_{f}_{k+1}"], J0[f"left_hand_{f}_{k+2}"]
            G = G @ axis_angle(q[3 * k:3 * k + 3])
            d = geom.normalize(j1 - j0); D = np.outer(d, d)
            L = D * np.exp(q[12 + k]) + (np.eye(3) - D) * np.exp(q[15])
            Ak = G @ L * s
            nm = f"left_hand_{f}_{k+1}"
            out[nm] = (Ak, pos - Ak @ j0); JN[f, k] = pos
            pos = Ak @ j1 + out[nm][1]
        JN[f, 3] = pos
    return out, JN

def deform(p, V=V0, Wv=None, fv=None):
    out, JN = build(p)
    Wv = Wh if Wv is None else Wv; fv = fore if fv is None else fv
    A = np.stack([out.get(k, out["left_hand"])[0] for k in names]); t = np.stack([out.get(k, out["left_hand"])[1] for k in names])
    LA = np.einsum("nb,bij->nij", Wv, A) + fv[:, None, None] * out["fore"][0]; Lt = Wv @ t + fv[:, None] * out["fore"][1]
    return np.einsum("nij,nj->ni", LA, V) + Lt, LA, JN

def fit(V, name, log=True):
    S_ = geom.Surface(V, RF); N = geom.vertex_normals(V, RF)
    L = {k: landmark(V, *k) for k in LM}
    p = np.zeros(NP)
    # start: similarity from the knuckles
    A = np.array([J0[f"left_hand_{f}_1"] for f in FING[1:]] + [J0[f"left_hand_{f}_4"] for f in FING]); B = np.array([L[f, 0] for f in FING[1:]] + [L[f, 3] for f in FING])
    ca, cb = A.mean(0), B.mean(0); u, sv, vt = np.linalg.svd((A - ca).T @ (B - cb)); D = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]); Rg = vt.T @ D @ u.T
    from scipy.spatial.transform import Rotation as Rot
    p[:3] = Rot.from_matrix(Rg).as_rotvec(); s = 1.0; p[3:6] = cb + Rg @ (wrist - ca) - wrist
    tgt = None
    def res(p, wl, wr):
        X, _, JN = deform(p, V0[SUB], Wh[SUB], fore[SUB]) if tgt is not None else (None, None, build(p)[1])
        r1 = [wl * (JN[f, i] - L[f, i]) for f in FING for i in range(4)]
        q = p[11:].reshape(5, 16)
        reg = [wr * .002 * p[8:11], wr * .004 * p[6:8] * 3, (wr * .004 * q[:, 3:9] * np.array([.25, 1, .25, .25, 1, .25]) * 0 + wr * .0015 * q[:, 3:9]).ravel(), (wr * .002 * q[:, 9:12]).ravel(), (wr * .01 * (q[:, 12:15])).ravel(), (wr * .01 * q[:, 15])]
        out = [np.concatenate([np.ravel(x) for x in r1]) * 1000, np.concatenate([np.ravel(x) for x in reg]) * 1000]
        if tgt is not None:
            qx, qn, w = tgt
            out.append(np.einsum("nd,nd->n", X - qx, qn) * w * 1000 * .06)
        return np.concatenate(out)
    t0 = time.time()
    p = least_squares(res, p, args=(1.0, .5), method="trf", max_nfev=12).x
    for it in range(24):
        X, _, _ = deform(p)
        Nx = geom.vertex_normals(X, Fh)
        tri, ba, dist, q = S_.closest(X)
        qn = geom.normalize(np.einsum("nk,nkd->nd", ba, N[S_.T[tri]]))
        w = (np.einsum("nd,nd->n", Nx, qn) > .3) * np.exp(-(dist / .008) ** 2) * (fore < .98)
        tgt = (q[SUB], qn[SUB], w[SUB])
        p = least_squares(res, p, args=(max(.6 * .85 ** it, .12), .5), method="trf", max_nfev=3).x
        if log and it % 6 == 5:
            print(name, it, 'rms mm', round(float(np.sqrt((w * dist ** 2).sum() / w.sum())) * 1000, 3), 'max', round(float((dist * (w > .1)).max() * 1000), 2), round(time.time() - t0, 1), 's')
    return p, L

if __name__ == "__main__":
    out = {}
    for nme, V in (("male", M), ("female", Wm)):
        p, L = fit(V, nme); out["p_" + nme] = p
        X, LA, JN = deform(p)
        q = p[11:].reshape(5, 16)
        print(nme, 'scale', np.exp(p[6]).round(3), 'palm thick', np.exp(p[7]).round(3), 'length', np.exp(q[:, 12:15]).round(2).tolist(), 'thick', np.exp(q[:, 15]).round(2).tolist())
        print('landmark error mm', {f: [round(float(np.linalg.norm(JN[f, i] - L[f, i]) * 1000), 1) for i in range(4)] for f in FING})
    np.savez(S + "hand_fit.npz", sel=sel, **out)
    im = []
    for nme, V in (("male", M), ("female", Wm)):
        X = deform(out["p_" + nme])[0]
        c0 = X[Wh.sum(1) > .5].mean(0); nn = R[2] * -1
        for d in (nn, -nn, R[0]):
            im.append(shot(X, Fh, c0, d, .22, size=(420, 420), w=True))
            im.append(shot(V, RF, c0, d, .22, size=(420, 420)))
    cv2.imwrite(S + "s5.jpg", SR.sheet(im, 6)[..., ::-1], [1, 85])
