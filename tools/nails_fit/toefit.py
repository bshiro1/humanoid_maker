"""Toe nails on the bent reference feet: frame, outline (with turning), plate surface."""
import nailfit as NF
from nailfit import *
z = np.load(S + "ref.npz"); F = z["foot_F"]; ft = np.load(S + "foot_fit.npz")
START_T = {("toe1", "male"): (0, 0, 8.4, 7.6, -7.6, 8.8, 3.5, .8), ("toe2", "male"): (0, 0, 4.1, 3.9, -3.6, 3.7, 2.2, .5), ("toe3", "male"): (0, 0, 3.2, 3.2, -3.0, 3.0, 2, .5), ("toe4", "male"): (0, 0, 2.8, 2.7, -1.8, 3.0, 1.7, .4), ("toe5", "male"): (0, 0, 2.4, 2.2, -2.0, 1.8, 1.4, .4),
           ("toe1", "female"): (0, 0, 7.0, 6.6, -6.6, 9.0, 3, .8), ("toe2", "female"): (0, 0, 3.8, 3.4, -3.4, 4.6, 2, .6), ("toe3", "female"): (0, 0, 3.6, 3.2, -3.4, 4.6, 2, .7), ("toe4", "female"): (0, 0, 3.2, 3.0, -4.0, 4.2, 2, .7), ("toe5", "female"): (0, 0, 2.6, 2.4, -2.4, 2.6, 1.6, .5)}
TURN = {"male": (8, 24, 36, 26, 22), "female": (8, 6, 12, 16, 10)}  # degrees, first guess
FIX = {("toe3", "male"): (.1, .4, 3.1, 3.2, -.9, 3.5, 1.6, .6), ("toe5", "male"): (.4, .2, 2.0, 1.9, -2.0, 1.7, 1.2, .4), ("toe3", "female"): (-.4, .4, 2.6, 3.2, -1.7, 3.7, 1.4, .7), ("toe4", "female"): (-1.2, -.1, 2.1, 2.7, -1.9, 3.2, 1.3, .7), ("toe5", "female"): (.2, .4, 2.0, 2.1, -1.2, 2.9, 1.2, .6),
       ("toe1", "male"): (.9, -.3, 7.7, 7.2, -6.7, 7.2, 4.0, 1.5), ("toe1", "female"): (1.2, -.6, 6.8, 6.3, -5.5, 7.3, 2.6, .9), ("toe2", "female"): (-.8, .1, 2.9, 3.6, -1.9, 3.8, 1.4, .5)}
def fit_turn(e, start):
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False); ok = np.isfinite(e["r"]); P = np.stack([np.cos(th[ok]) * e["r"][ok], np.sin(th[ok]) * e["r"][ok]], 1)
    B0 = border(start, 60); near = np.array([np.min(np.linalg.norm(B0 - q, axis=1)) < 1.5 for q in P]); P = P[near] if near.sum() > 12 else P
    p0 = np.r_[start, 0.]; w = start[2]; sc = np.array([1.2, 1.2, .16 * w, .16 * w, 1.2, .8, .25 * w, .1 * w, .22])
    def pts(q): c, s_ = np.cos(q[8]), np.sin(q[8]); return border(q[:8], 40) @ np.array([[c, s_], [-s_, c]])
    def res(q): B = pts(q); d = np.sqrt(((P[:, None] - B[None]) ** 2).sum(2).min(1)); return np.r_[np.sqrt(np.log1p((d / .3) ** 2)), (q - p0) / sc * .9]
    q = least_squares(res, p0, diff_step=1e-3).x; B = pts(q); return q, np.sqrt(((P[:, None] - B[None]) ** 2).sum(2).min(1)).mean()
if __name__ == "__main__":
    tiles, out = [], {}
    old = {(n, s): (V, c) for n, s, part, V, F_, N, c, d in centres() if part == "foot"}
    for s in ("male", "female"):
        V = ft[s].astype(float); N = geom.vertex_normals(V, F)
        for i in range(5):
            f = f"toe{i+1}"; Vo, c0 = old[f, s]; so = RN.SURF.setdefault(id(Vo), geom.Surface(Vo, F)); RN.KEEP[id(Vo)] = Vo; tri, ba, _, _ = so.closest(c0[None]); c = ba[0] @ V[so.T[tri[0]]]
            half = .0135 if i == 0 else .0065; d = np.array([[.12, -.35, 1], [-.02, -.6, 1], [-.12, -.7, 1], [-.22, -.75, 1], [-.3, -.75, 1]][i])
            ang = np.radians(TURN[s][i])
            for rep in range(3):
                e = NF.measure(V, F, N, c, d, half, START_T[f, s]); x, y = e["x"], e["y"]
                if rep == 0: d = y * np.cos(ang) - x * np.sin(ang); continue
                q, err = fit_turn(e, START_T[f, s]); cc, s_ = np.cos(q[8]), np.sin(q[8]); e["p"], e["err"] = q[:8], err
                d = y * cc - x * s_
                if rep == 1: c = c + (x * (q[0] + q[1]) / 2 * cc + y * 0) * 1e-3 * .8
            e["p"] = np.array(FIX.get((f, s), q[:8]), float); e["poly"], pe = plate(e); out[f, s] = e; tiles.append(draw(e, f"{f} {s} turn {np.degrees(q[8]):.0f} p{pe:.3f}"))
    pickle.dump({k: {q: v[q] for q in ("c", "n", "x", "y", "p", "poly")} for k, v in out.items()}, open(S + "nails_toes.pkl", "wb"))
    cv2.imwrite(S + "n3.jpg", SR.sheet(tiles, 5)[..., ::-1], [1, 85])
    for k, e in out.items(): print(k, np.round(e["p"], 1).tolist(), round(e["err"], 2))
