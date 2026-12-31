"""Builds data/hair/roots.npz: where every possible hair of the body can grow, as points on the base mesh.

    python tools/build_hair.py

Each pool is a progressive blue-noise set: any first part of it is evenly spread, so a style takes as many as it needs, keeps
the same roots when a slider moves, and uses the first few hundred as centres of locks. Also stores the eyelid rims.
"""
import json
import pathlib
import sys
import time

import numpy as np
from numba import njit

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom, model  # noqa: E402
from hm.hair import space  # noqa: E402


@njit(cache=True)
def _progressive(P, want, r0, shrink, order):
    """Dart throwing with a slowly shrinking radius. Returns how many were taken; order[] lists them."""
    n = len(P)
    size = 1 << 21
    head, nxt = np.empty(size, np.int64), np.empty(n, np.int64)
    left = np.arange(n)
    taken, r = 0, r0
    while taken < want and len(left):
        head[:] = -1
        inv, r2 = 1.0 / r, r * r
        for k in range(taken):
            i = order[k]
            c = (int(P[i, 0] * inv + 4096) * 73856093 ^ int(P[i, 1] * inv + 4096) * 19349663 ^ int(P[i, 2] * inv + 4096) * 83492791) & (size - 1)
            nxt[i] = head[c]
            head[c] = i
        m = 0
        for q in range(len(left)):
            i = left[q]
            x, y, z = int(P[i, 0] * inv + 4096), int(P[i, 1] * inv + 4096), int(P[i, 2] * inv + 4096)
            ok = True
            for a in range(-1, 2):
                for b in range(-1, 2):
                    for d in range(-1, 2):
                        j = head[((x + a) * 73856093 ^ (y + b) * 19349663 ^ (z + d) * 83492791) & (size - 1)]
                        while j >= 0:
                            if (P[i, 0] - P[j, 0]) ** 2 + (P[i, 1] - P[j, 1]) ** 2 + (P[i, 2] - P[j, 2]) ** 2 < r2:
                                ok = False
                                break
                            j = nxt[j]
                        if not ok:
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                order[taken] = i
                taken += 1
                c = (x * 73856093 ^ y * 19349663 ^ z * 83492791) & (size - 1)
                nxt[i] = head[c]
                head[c] = i
                if taken >= want:
                    break
            else:
                left[m] = i
                m += 1
        left = left[:m]
        r *= shrink
    return taken


def pool(V, T, weight, want, seed):
    """want points on the triangles T, density proportional to weight (per triangle, 0..1)."""
    rng = np.random.default_rng(seed)
    a = .5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    p = a * weight
    n = int(want * 7)
    t = np.searchsorted(np.cumsum(p) / p.sum(), rng.random(n)).clip(0, len(p) - 1)
    r = rng.random((n, 2))
    r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
    bc = np.stack([1 - r.sum(1), r[:, 0], r[:, 1]], 1)
    X = np.einsum("ij,ijk->ik", bc, V[T[t]])
    k = 1 / np.sqrt(np.maximum(weight[t], .02))  # denser where the weight is higher: shrink space there
    order = np.empty(n, np.int64)
    if weight.max() - weight[p > 0].min() < 1e-6:
        m = _progressive(X, want, 4.0, .93, order)
    else:  # variable density: progressive inside bands of equal weight is good enough
        m, out = 0, []
        for w in np.unique(np.round(weight[p > 0], 2)):
            i = np.nonzero(np.abs(np.round(weight[t], 2) - w) < 1e-9)[0]
            o = np.empty(len(i), np.int64)
            c = _progressive(X[i], max(int(len(i) / 7), 1), 6.0, .92, o)
            out.append(np.stack([np.arange(c) / c, i[o[:c]].astype(float)], 1))
        o = np.concatenate(out)
        order = o[np.argsort(o[:, 0], kind="stable"), 1].astype(np.int64)
        m = len(order)
    o = order[:m]
    return T[t[o]], bc[o], a[p > 0].sum()


def rims(b, H):
    """Eyelid rims: for each eye and lid a (M, R, 3) table of template points, from the inner to the outer corner, from the eyeball
    edge of the lid margin (row 0) over its front edge (rows 2-3 upper, 1-2 lower) onto the lid skin."""
    out = {}
    faces = b.F[b.faces_of("head")]
    e, _ = geom.unique_edges(faces)
    sock = b.group("eye_sockets")
    hd = np.zeros(b.nv, bool)
    hd[np.unique(faces)] = True
    adj = [[] for _ in range(b.nv)]
    for x, y in e:
        adj[x].append(y)
        adj[y].append(x)
    for s, n in (("l", "left_eye"), ("r", "right_eye")):
        c, r = model.fit_sphere(H[b.group(n) & b.group("scleras")])
        near = hd & (np.linalg.norm(H - c, axis=1) < 3.0) & (H[:, 2] > c[2] - .2)
        rings = [[v for v in np.nonzero(near & sock)[0] if any(not sock[u] for u in adj[v])]]
        seen = set(rings[0])
        for _ in range(7):
            nx = []
            for v in rings[-1]:
                for u in adj[v]:
                    if u not in seen and near[u] and not sock[u]:
                        seen.add(u)
                        nx.append(u)
            rings.append(nx)
        es = {frozenset(x) for x in e.tolist()}
        loops = []
        for vs in rings:  # walk around each ring; order by angle about the opening centre, which is safe for these convex loops
            q = H[vs]
            m = H[rings[0]].mean(0)
            a = np.arctan2(q[:, 1] - m[1], (q[:, 0] - m[0]) * (1 if s == "l" else -1))
            loops.append(q[np.argsort(a)])
        sg = 1 if s == "l" else -1
        for lid in ("upper", "lower"):
            tab = []
            for q in loops:
                i, o = np.argmin(q[:, 0] * sg), np.argmax(q[:, 0] * sg)  # inner and outer corner
                k = len(q)
                path = [i]
                step = -1 if lid == "upper" else 1  # angles run counter-clockwise: inner corner is at 180 degrees
                while path[-1] != o:
                    path.append((path[-1] + step) % k)
                pt = q[path]
                w = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pt, axis=0), axis=1))]
                tab.append(np.stack([np.interp(np.linspace(0, w[-1], 64), w, pt[:, d]) for d in range(3)], 1))
            out[f"rim_{lid}_{s}"] = np.stack(tab, 1).astype(np.float32)
    return out


def main():
    t0 = time.perf_counter()
    b = model.base()
    H = space.hcm(b.V)
    out = {}

    def tris(*parts):
        T, _ = geom.triangulate(geom.as_quads(b.F[b.faces_of(*parts)]))
        return T

    def store(name, res):
        T, bc, area = res
        out[name + "_tri"], out[name + "_bary"] = T.astype(np.uint16), np.round(bc[:, :2] * 65535).astype(np.uint16)
        out[name + "_area"] = np.float32(area)
        print(f"{name}: {len(T)} roots on {area:.0f} cm2, {len(T) / area:.0f} per cm2, {time.perf_counter() - t0:.0f}s", flush=True)

    T = tris("head")
    c = H[T].mean(1)
    N = space.nrm(np.cross(H[T[:, 1]] - H[T[:, 0]], H[T[:, 2]] - H[T[:, 0]]))
    ear = b.group("ears")[T].all(1)
    inner = (b.group("eye_sockets") | b.group("mouth_sock"))[T].any(1)
    out_ = np.einsum("nd,nd->n", c - space.CENTRE, N) > 0
    x, y, z = np.abs(c[:, 0]), c[:, 1], c[:, 2]
    # scalp with a wide margin: forehead down to a very low hairline, sideburns to the jaw angle, nape
    front = 15.2 - .30 * np.maximum(x - 2.5, 0) * 0
    scalp = ~ear & ~inner & out_ & (((z > 7.5) & (y > front)) | ((z <= 9.8) & (y > 9.6 + np.maximum(z - 7.6, 0) * 2.2)) | ((z <= 7.8) & (z > 3.0) & (y > 4.0) & (x > 5)) | ((z <= 3.0) & (y > .2)))
    store("scalp", pool(H, T[scalp], np.ones(scalp.sum()), 130000, 1))
    lip = (b.group("upper_lip") | b.group("lower_lip"))[T].any(1)
    beard = ~ear & ~inner & ~lip & out_ & (z > 2.6) & (y < 11.0 - .55 * np.maximum(z - 6, 0)) & (y > -7.5) & (z > 2.6 + np.maximum(-y - .5, 0) * .15)
    beard &= ~((x < 1.75) & (y > 5.55) & (z > 13.2))  # not on the nose
    store("beard", pool(H, T[beard], np.ones(beard.sum()), 46000, 2))
    # peach fuzz: whole face, ears, neck. Denser on forehead, nose and cheeks than on the neck
    fz = ~inner & (y > -6) & ((z > 1.0) | ear) & ~lip
    w = np.where(y < -.5, .45, np.where(ear, .55, 1.0))[fz]
    store("vellus", pool(H, T[fz], w, 170000, 3))
    # body hair: regions by bone
    T = tris("body", "head")
    c = H[T].mean(1)
    names = b.deform_names
    W = b.weights.tocsc()
    bone = lambda *k: np.asarray(sum(W[:, i] for i, n in enumerate(names) if any(q in n for q in k)).todense()).ravel()[T].mean(1)
    N = space.nrm(np.cross(H[T[:, 1]] - H[T[:, 0]], H[T[:, 2]] - H[T[:, 0]]))
    arm, fore, hand = bone("_arm"), bone("_elbow"), bone("_hand")
    thigh, shin, foot = bone("_leg"), bone("_knee"), bone("_foot", "_toe")
    wt = np.zeros(len(T))
    trunk = (arm + fore + hand + thigh + shin + foot < .5) & (c[:, 1] < -5)
    wt[trunk] = np.where(N[trunk, 2] > -.1, .6, .4)
    wt[arm > .5] = .5
    wt[fore > .5] = 1.0
    wt[hand > .5] = .5
    wt[thigh > .5] = .4
    wt[shin > .5] = .6
    wt[foot > .5] = .3
    wt[inner_b(b, T)] = 0
    k = wt > 0
    store("body", pool(H, T[k], wt[k], 150000, 4))
    out |= rims(b, H)
    d = ROOT / "data" / "hair"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "roots.npz", **out)
    (d / "SOURCES.json").write_text(json.dumps([{"files": ["roots.npz"], "title": "Hair root positions and eyelid rims", "author": "Humanoid Maker", "licence": "CC0-1.0", "url": "", "changes": "Generated by tools/build_hair.py from the base mesh"}], indent=1), "utf8")
    print(f"{(d / 'roots.npz').stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.0f}s")


def inner_b(b, T):
    return (b.group("eye_sockets") | b.group("mouth_sock") | b.group("upper_lip") | b.group("lower_lip") | b.group("ears"))[T].any(1)


if __name__ == "__main__":
    main()
