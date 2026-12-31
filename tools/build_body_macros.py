"""Solves for the most probable real body at every (sex, height, weight) on a grid.

Targets come from regressions on the public ANSUR II survey (4,082 men, 1,986 women; US Army, public release).
Only the regression results are used. The body is found by maximum a posteriori estimation in GNM's identity space:
stay as close as possible to the population average while matching the predicted tape measurements.

Output: data/base/macros.npz  V deltas (sex, height, bmi, V, 3) as float16, joint deltas, grid axes, regressions
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import measure, model  # noqa: E402

SRC = ROOT.parent / "_sources" / "ansur2"
HEIGHTS = np.array([1.45, 1.60, 1.75, 1.90, 2.08])
BMIS = np.array([16.0, 19.0, 22.5, 27.0, 33.0, 42.0])

# relaxed arm on the mesh versus flexed arm in the survey
FLEX = {"bicepscircumferenceflexed": (0.945, 0.925), "forearmcircumferenceflexed": (0.985, 0.975)}
SIGMA = {  # how strictly each target is enforced, metres
    "neckcircumference": .006, "chestcircumference": .012, "waistcircumference": .010, "buttockcircumference": .010,
    "thighcircumference": .008, "lowerthighcircumference": .008, "calfcircumference": .005, "anklecircumference": .005,
    "bicepscircumferenceflexed": .005, "forearmcircumferenceflexed": .005, "wristcircumference": .003,
}
BREADTH = {"biacromialbreadth": .006, "hipbreadth": .006, "waistbreadth": .006, "chestbreadth": .008,
           "chestdepth": .006, "waistdepth": .007, "buttockdepth": .007}
LENGTH = {"crotchheight": .008, "acromionradialelength": .006, "radialestylionlength": .005, "handlength": .003,
          "footlength": .004, "kneeheightmidpatella": .006, "waistheightomphalion": .010}


def load():
    out = []
    for s in ("FEMALE", "MALE"):
        raw = np.genfromtxt(SRC / f"ansur2_{s}.csv", delimiter=",", names=True, dtype=None, encoding="latin-1")
        out.append(raw)
    return out


def regress(data, key):
    """log(m) = a + b log(H) + c log(W); W is recorded in hectograms, lengths in millimetres."""
    co = []
    for d in data:
        H, W = d["stature"] / 1000.0, d["weightkg"] / 10.0
        A = np.stack([np.ones(len(H)), np.log(H), np.log(W)], 1)
        x, *_ = np.linalg.lstsq(A, np.log(d[key] / 1000.0), rcond=None)
        co.append(x)
    return np.array(co)


def main():
    b = model.base()
    data = load()
    keys = list(SIGMA) + list(BREADTH) + list(LENGTH)
    reg = {k: regress(data, k) for k in keys}
    predict = lambda k, s, H, W: float(np.exp(reg[k][s] @ [1, np.log(H), np.log(W)]))
    tp = measure.tape()
    T = b.V.astype(np.float64)
    J0 = {n: i for i, n in enumerate(b.joint_names)}

    # latent z -> coefficients: skeleton through its PCA, soft tissue directly, hand modes left at zero
    A = np.zeros((161, 161))
    A[:61, :61] = b.skeletal_pca
    A[61:, 61:] = np.eye(100)
    BV = (A @ b.id_body[:161]).reshape(161, -1, 3).astype(np.float64)
    BJ = np.tensordot(A, b.joint_identity[:161], 1).astype(np.float64)
    # symmetric people only: average every mode with its mirror image
    flip = np.array([-1.0, 1, 1])
    BV = 0.5 * (BV + BV[:, b.mirror] * flip)
    jm = np.array([J0[n.replace("left", "~").replace("right", "left").replace("~", "right")] for n in b.joint_names])
    BJ = 0.5 * (BJ + BJ[:, jm] * flip)
    Ts = 0.5 * (T + T[b.mirror] * flip)
    Js = 0.5 * (b.joints + b.joints[jm] * flip)

    top = int(np.argmax(T[:, 1]))
    sole = np.nonzero(b.group("feet_bases"))[0]
    tris = measure._skin_tris()
    loops = tp["loops"]

    # breadth and depth as extents between two fixed extreme points of a loop
    def extreme(loop, axis):
        P = loop.points(T)
        i, j = int(np.argmax(P[:, axis])), int(np.argmin(P[:, axis]))
        return (loop, i, j, axis)

    from hm.measure import Loop
    hip_loop = loops["buttockcircumference"]
    ext = {"hipbreadth": extreme(hip_loop, 0), "buttockdepth": extreme(hip_loop, 2),
           "waistbreadth": extreme(loops["waistcircumference"], 0), "waistdepth": extreme(loops["waistcircumference"], 2),
           "chestbreadth": extreme(loops["chestcircumference"], 0), "chestdepth": extreme(loops["chestcircumference"], 2)}
    lhand = np.nonzero(b.group("left_hand"))[0]
    tip = lhand[np.argmax(((T[lhand] - T[lhand].mean(0)) @ (b.joints[J0["left_hand_middle_4"]] - b.joints[J0["left_hand"]])))]
    lf = np.nonzero((T[:, 1] < .06) & (T[:, 0] > 0))[0]
    toe, heel = lf[np.argmax(T[lf, 2])], lf[np.argmin(T[lf, 2])]
    crotch_c = np.nonzero((np.abs(T[:, 0]) < .006) & (T[:, 1] > .6) & (T[:, 1] < .95))[0]
    crotch = crotch_c[np.argmin(T[crotch_c, 1])]

    def residuals(z, s, H, W, bias):
        V = Ts + np.tensordot(z, BV, 1)
        Jn = Js + np.tensordot(z, BJ, 1)
        rows, r = [], []

        def add(val, grad, target, sig):
            r.append((val - target) / sig)
            rows.append(grad / sig)

        ground = V[sole, 1].mean()
        gg = BV[:, sole, 1].mean(1)
        add(V[top, 1] - ground, BV[:, top, 1] - gg, H, .0015)
        P = V[tris]
        N = np.cross(P[:, 1], P[:, 2])
        vol = np.einsum("ij,ij->", P[:, 0], N) / 6
        gv = np.zeros_like(V)
        for k in range(3):
            np.add.at(gv, tris[:, k], np.cross(P[:, (k + 1) % 3], P[:, (k + 2) % 3]) / 6)
        add(vol * measure.DENSITY, np.tensordot(BV, gv, ((1, 2), (0, 1))) * measure.DENSITY, W, .35)
        for k, sg in SIGMA.items():
            L = loops[k]
            Q = L.points(V)
            d = np.roll(Q, -1, 0) - Q
            n = np.linalg.norm(d, axis=1, keepdims=True)
            u = d / np.maximum(n, 1e-9)
            g = np.roll(u, 1, 0) - u
            BP = BV[:, L.a] * (1 - L.t)[None, :, None] + BV[:, L.b] * L.t[None, :, None]
            t = predict(k, s, H, W) * (FLEX[k][s] if k in FLEX else 1)
            add(n.sum(), np.tensordot(BP, g, ((1, 2), (0, 1))), t, sg)
        for k, (L, i, j, ax) in ext.items():
            Q = L.points(V)
            BP = lambda q: BV[:, L.a[q], ax] * (1 - L.t[q]) + BV[:, L.b[q], ax] * L.t[q]
            add(Q[i, ax] - Q[j, ax], BP(i) - BP(j), predict(k, s, H, W) * bias.get(k, 1), BREADTH[k])

        def dist(pa, pb, ga, gb, key, sg):
            d = pa - pb
            n = np.linalg.norm(d)
            add(n, (ga - gb) @ (d / n), predict(key, s, H, W) * bias.get(key, 1), sg)

        jp = lambda n: (Jn[J0[n]], BJ[:, J0[n]])
        (a, ga), (e, ge), (h, gh) = jp("left_arm"), jp("left_elbow"), jp("left_hand")
        dist(a, e, ga, ge, "acromionradialelength", LENGTH["acromionradialelength"])
        dist(e, h, ge, gh, "radialestylionlength", LENGTH["radialestylionlength"])
        dist(V[tip], h, BV[:, tip], gh, "handlength", LENGTH["handlength"])
        dist(V[toe], V[heel], BV[:, toe], BV[:, heel], "footlength", LENGTH["footlength"])
        (ra, gra) = jp("right_arm")
        dist(a, ra, ga, gra, "biacromialbreadth", BREADTH["biacromialbreadth"])
        (kn, gk) = jp("left_knee")
        add(kn[1] - ground, gk[:, 1] - gg, predict("kneeheightmidpatella", s, H, W) * bias.get("kneeheightmidpatella", 1), .006)
        add(V[crotch, 1] - ground, BV[:, crotch, 1] - gg, predict("crotchheight", s, H, W) * bias.get("crotchheight", 1), .008)
        nl = loops["waistcircumference"]
        nv = nl.a[np.argmax(nl.points(T)[:, 2])]
        add(V[nv, 1] - ground, BV[:, nv, 1] - gg, predict("waistheightomphalion", s, H, W) * bias.get("waistheightomphalion", 1), .010)
        return np.array(r), np.array(rows)

    # joints are inside the body and survey landmarks are on it: remove that constant offset using the average person
    H0, W0 = float(T[top, 1]), measure.weight_kg(T)
    print(f"template: {H0*100:.1f} cm, {W0:.1f} kg, BMI {W0/H0**2:.1f}")
    avg = lambda k: 0.5 * (predict(k, 0, H0, W0) + predict(k, 1, H0, W0))
    jd = lambda p, q: float(np.linalg.norm(b.joints[J0[p]] - b.joints[J0[q]]))
    raw = {"acromionradialelength": jd("left_arm", "left_elbow"), "radialestylionlength": jd("left_elbow", "left_hand"),
           "handlength": float(np.linalg.norm(T[tip] - b.joints[J0["left_hand"]])), "footlength": float(np.linalg.norm(T[toe] - T[heel])),
           "biacromialbreadth": jd("left_arm", "right_arm"), "kneeheightmidpatella": float(b.joints[J0["left_knee"], 1]),
           "crotchheight": float(T[crotch, 1]), "waistheightomphalion": float(tp["navel_y"])}
    for k, (L, i, j, ax) in ext.items():
        raw[k] = float(L.points(T)[i, ax] - L.points(T)[j, ax])
    bias = {k: v / avg(k) for k, v in raw.items()}
    print("definition offsets:", {k: round(v, 3) for k, v in bias.items()})
    print("template tape vs survey average (cm):", {k: (round(loops[k].length(T) * 100, 1), round(avg(k) * 100, 1)) for k in SIGMA})
    for k in ("hipbreadth", "waistbreadth", "chestbreadth", "chestdepth", "waistdepth", "buttockdepth"):
        bias[k] = float(np.clip(bias[k], .94, 1.06))

    dV = np.zeros((2, len(HEIGHTS), len(BMIS), b.nv, 3), np.float16)
    dJ = np.zeros((2, len(HEIGHTS), len(BMIS), len(b.joints), 3), np.float32)
    worst = []
    for s in range(2):
        for hi, H in enumerate(HEIGHTS):
            z = np.zeros(161)
            for bi, B_ in enumerate(BMIS):
                W = B_ * H * H
                for _ in range(9):
                    r, Jc = residuals(z, s, H, W, bias)
                    lam = 0.55
                    z = np.linalg.solve(Jc.T @ Jc + lam * np.eye(161), Jc.T @ (Jc @ z - r))
                V = Ts + np.tensordot(z, BV, 1)
                Jn = Js + np.tensordot(z, BJ, 1)
                g = V[sole, 1].mean()
                V[:, 1] -= g
                Jn[:, 1] -= g
                dV[s, hi, bi] = V - b.V
                dJ[s, hi, bi] = Jn - b.joints
                m = measure.measure_all(V)
                worst.append(np.abs(z).max())
                if hi == 2 or bi == 2:
                    print("FM"[s], f"{H*100:.0f}cm BMI{B_:.0f} -> {m['height']}cm {m['weight']}kg (want {W:.1f}) chest {m['chest']} "
                          f"waist {m['waist']} hips {m['hips']} neck {m['neck']} |z|max {np.abs(z).max():.1f} rms {np.sqrt((z**2).mean()):.2f}")
    np.savez_compressed(ROOT / "data" / "base" / "macros.npz", dV=dV, dJ=dJ, heights=HEIGHTS, bmis=BMIS)
    print("max |z| overall", max(worst))


if __name__ == "__main__":
    main()
