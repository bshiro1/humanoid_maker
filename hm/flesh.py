"""How a body bends. Plain skinning (scene.skin_points) averages the matrices of two bones, and the average of two turns is a shrunken one: raised
shoulders become stalks, bent elbows and knees pinch. Here a point turns about its joint by the average turn instead and keeps its distance to it.
Where a limb folds onto itself (elbow, knee, fingers, thigh and belly) the two sides meet in a plane and press each other flat instead of crossing.

    P = place(V, W, D, skeleton)            points (n, 3) in the pose, for skin and cloth alike
    R, t = turns(W, D, skeleton)            the same as one turn and one shift per row of W: hairs keep their shape

A game engine blends matrices; `place` is what every picture of this package shows (Scene.posed)."""
from __future__ import annotations

import numba as nb
import numpy as np

FOLDS = {"elbow": 1.0, "knee": 1.0, "leg": .8, "index_2": .8, "index_3": .8, "middle_2": .8, "middle_3": .8, "ring_2": .8, "ring_3": .8, "pinky_2": .8, "pinky_3": .8, "thumb_3": .8}


def _quats(R):
    """(B, 3, 3) turns -> (B, 4) quaternions (w, x, y, z)"""
    q = np.empty((len(R), 4))
    for k, m in enumerate(R):
        t = m[0, 0], m[1, 1], m[2, 2]
        c = np.array([1 + t[0] + t[1] + t[2], 1 + t[0] - t[1] - t[2], 1 - t[0] + t[1] - t[2], 1 - t[0] - t[1] + t[2]])
        i = int(np.argmax(c))
        a, b, d = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
        e, f, g = m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1]
        q[k] = ((c[0], a, b, d), (a, c[1], e, f), (b, e, c[2], g), (d, f, g, c[3]))[i]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _matrices(q):
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


class Bend:
    """What a pose asks of every bone, made once per pose"""

    def __init__(self, D, sk):
        D = np.asarray(D, np.float64)
        self.D, self.names, self.J = D, list(sk.names), np.asarray(sk.rest, np.float64)[:, :3, 3]
        par = np.asarray(sk.parents, int)
        n = len(D)
        R = D[:, :3, :3]
        self.rigid = n == len(par) and bool(np.abs(np.einsum("bij,bkj->bik", R, R) - np.eye(3)).max() < 1e-3)  # a stretched bone has no turn to average
        self.folds = []
        if not self.rigid:
            return
        q = _quats(R)
        self.under = np.zeros((n, n))  # under[d, j]: bone d hangs on bone j
        self.bent = np.zeros(n)
        for d in range(n):  # parents come first
            p = par[d]
            if p >= 0:
                if q[d] @ q[p] < 0:
                    q[d] = -q[d]
                self.under[d] = self.under[p]
                self.bent[d] = 1 - min(q[d] @ q[p], 1)
            self.under[d, d] = 1
        self.q = q
        self.at = np.einsum("bij,bj->bi", R, self.J) + D[:, :3, 3]
        self.used = np.nonzero(self.bent > 1e-6)[0]
        self.folds = self._folds()

    def _folds(self):
        out, at = [], {n: i for i, n in enumerate(self.names)}
        kid = {"elbow": "hand", "knee": "foot", "leg": "knee"}
        for side in ("left_", "right_"):
            for k, strength in FOLDS.items():
                j = at.get(side + k if k in kid else f"{side}hand_{k}")
                if j is None:
                    continue
                if not {side + "hand", side + "foot", "spine_2"} <= at.keys():
                    continue  # a skeleton of another kind
                if k in kid:
                    c, p = at[side + kid[k]], {"elbow": side + "arm", "knee": side + "leg", "leg": "spine_2"}[k]
                    p = at[p]
                else:
                    f, i = k.split("_")
                    c, p = at.get(f"{side}hand_{f}_{int(i) + 1}"), at[f"{side}hand_{f}_{int(i) - 1}"]
                    if c is None:
                        continue
                o = self.at[j]
                u, v = self.at[p] - o, self.at[c] - o
                size = min(np.linalg.norm(u), np.linalg.norm(v))
                u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
                bend = np.degrees(np.arccos(np.clip(-u @ v, -1, 1)))
                on = np.clip((bend - 35) / 30, 0, 1) * strength
                if on <= 0 or bend > 175:
                    continue
                f, m = u + v, u - v
                if k == "leg":  # belly and thigh
                    own = self.under[:, j] - self.under[:, c]
                    own[[at[x] for x in ("hips", "spine_1", "spine_2")]] = 1
                else:
                    own = self.under[:, p] - self.under[:, c]
                wide, most = (.34, .10) if k == "leg" else (.72, .24)  # parts of `size`: half the width of the fold, and how far flesh gives way at most
                out.append((j, o, m / np.linalg.norm(m), f / np.linalg.norm(f), size, on, own, wide * size, most * size))
        return out

    def turns(self, W):
        """R (n, 3, 3) and t (n, 3) for every row of weights"""
        W = W.tocsr()
        A = np.asarray(W @ self.D[:, :3].reshape(-1, 12)).reshape(-1, 3, 4)
        if not self.rigid:
            return A[:, :, :3], A[:, :, 3]
        q = np.asarray(W @ self.q)
        R = _matrices(q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9))
        if not len(self.used):
            return R, A[:, :, 3] + 0.0
        S = np.asarray(W @ self.under[:, self.used])
        e = S * (1 - S) * self.bent[self.used]
        s = e.sum(1, keepdims=True)
        c = e @ self.J[self.used] / np.maximum(s, 1e-12)
        c = np.where(s > 1e-9, c, 0)
        rigid = s[:, 0] <= 1e-9
        R[rigid] = A[rigid][:, :, :3]
        t = np.einsum("nij,nj->ni", A[:, :, :3] - R, c) + A[:, :, 3]
        return R, t

    def press(self, P, W):
        """Moves points (in place) that crossed the plane in which two parts of a limb meet."""
        if not self.rigid or not self.folds:
            return P
        W = W.tocsr()
        for j, o, m, f, size, on, own, wide, most in self.folds:
            S = np.asarray(W @ self.under[:, j]).ravel()
            d = P - o
            h, b = d @ m, d @ f
            side = np.where(S < .5, 1.0, -1.0)
            near = (b > 0) & (np.linalg.norm(d, axis=1) < 1.3 * size) & (np.abs(h) < .55 * size) & (side * h < .12 * size)
            part = np.clip(np.asarray(W @ own).ravel() * 4 - 2.6, 0, 1)  # only these two parts of the limb, not whatever else is close
            across = np.clip((wide - np.abs(d @ np.cross(m, f))) / (.35 * wide), 0, 1)
            near &= (part > 0) & (across > 0)
            i = np.nonzero(near)[0]
            if not len(i):
                continue
            g = .03 * size * np.abs(1 - 2 * S[i]) + 1e-5
            z = side[i] * h[i] / g
            soft = g * np.where(z > 30, z, np.log1p(np.exp(np.clip(z, -60, 30))))  # deeper points stay deeper: cloth keeps lying on skin
            far = np.clip(b[i] / (.08 * size), 0, 1)
            w = on * part[i] * across[i] * far * far * (3 - 2 * far)
            P[i] += (most * np.tanh((soft - side[i] * h[i]) * w / most) * side[i])[:, None] * m
        return P


@nb.njit(cache=True, fastmath=True, nogil=True)
def _quick(X, J, K, D, q, at, used, bent, under, fold, own, out):
    e = np.zeros(len(used))
    for i in range(len(X)):
        a = np.zeros(12)
        w0 = x0 = y0 = z0 = 0.0
        for k in range(J.shape[1]):
            w, j = K[i, k], J[i, k]
            if w == 0:
                continue
            for r in range(3):
                for c in range(4):
                    a[4 * r + c] += w * D[j, r, c]
            w0 += w * q[j, 0]
            x0 += w * q[j, 1]
            y0 += w * q[j, 2]
            z0 += w * q[j, 3]
        s, cx, cy, cz = 0.0, 0.0, 0.0, 0.0
        for u in range(len(used)):
            v = 0.0
            for k in range(J.shape[1]):
                v += K[i, k] * under[J[i, k], used[u]]
            v = v * (1 - v) * bent[used[u]]
            s += v
            cx += v * at[used[u], 0]
            cy += v * at[used[u], 1]
            cz += v * at[used[u], 2]
        x, y, z = X[i, 0], X[i, 1], X[i, 2]
        px = a[0] * x + a[1] * y + a[2] * z + a[3]
        py = a[4] * x + a[5] * y + a[6] * z + a[7]
        pz = a[8] * x + a[9] * y + a[10] * z + a[11]
        if s > 1e-9:
            cx, cy, cz = cx / s, cy / s, cz / s
            l = 1 / np.sqrt(w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0)
            w0, x0, y0, z0 = w0 * l, x0 * l, y0 * l, z0 * l
            x, y, z = x - cx, y - cy, z - cz
            tx, ty, tz = 2 * (y0 * z - z0 * y), 2 * (z0 * x - x0 * z), 2 * (x0 * y - y0 * x)
            px = x + w0 * tx + y0 * tz - z0 * ty + a[0] * cx + a[1] * cy + a[2] * cz + a[3]
            py = y + w0 * ty + z0 * tx - x0 * tz + a[4] * cx + a[5] * cy + a[6] * cz + a[7]
            pz = z + w0 * tz + x0 * ty - y0 * tx + a[8] * cx + a[9] * cy + a[10] * cz + a[11]
        for f in range(len(fold)):
            j, size = int(fold[f, 0]), fold[f, 10]
            dx, dy, dz = px - fold[f, 1], py - fold[f, 2], pz - fold[f, 3]
            b = dx * fold[f, 7] + dy * fold[f, 8] + dz * fold[f, 9]
            h = dx * fold[f, 4] + dy * fold[f, 5] + dz * fold[f, 6]
            if b <= 0 or abs(h) >= .55 * size or dx * dx + dy * dy + dz * dz >= (1.3 * size) ** 2:
                continue
            S = part = 0.0
            for k in range(J.shape[1]):
                S += K[i, k] * under[J[i, k], j]
                part += K[i, k] * own[f, J[i, k]]
            side = 1.0 if S < .5 else -1.0
            part = min(max(part * 4 - 2.6, 0.0), 1.0)
            nx = fold[f, 5] * fold[f, 9] - fold[f, 6] * fold[f, 8]
            ny = fold[f, 6] * fold[f, 7] - fold[f, 4] * fold[f, 9]
            nz = fold[f, 4] * fold[f, 8] - fold[f, 5] * fold[f, 7]
            across = min((fold[f, 12] - abs(dx * nx + dy * ny + dz * nz)) / (.35 * fold[f, 12]), 1.0)
            if part <= 0 or side * h >= .12 * size or across <= 0:
                continue
            g = .03 * size * abs(1 - 2 * S) + 1e-5
            m = side * h / g
            soft = g * m if m > 30 else g * np.log1p(np.exp(max(m, -60.0)))
            far = min(max(b / (.08 * size), 0.0), 1.0)
            m = fold[f, 13] * np.tanh((soft - side * h) * fold[f, 11] * part * across * far * far * (3 - 2 * far) / fold[f, 13]) * side
            px, py, pz = px + m * fold[f, 4], py + m * fold[f, 5], pz + m * fold[f, 6]
        out[i, 0], out[i, 1], out[i, 2] = px, py, pz


def quick(X, J, K, b):
    """`place` for weights given as bones J (n, k) and shares K (n, k): some milliseconds for a whole person, for pictures that follow a slider. b: a Bend"""
    out = np.empty((len(X), 3), np.float32)
    if not b.rigid:
        out[:] = np.einsum("nij,nj->ni", np.einsum("nk,nkij->nij", K, b.D[J][:, :, :3, :3]), X) + np.einsum("nk,nki->ni", K, b.D[J][:, :, :3, 3])
        return out
    fold = np.array([(j, *o, *m, *f, size, on, wide, most) for j, o, m, f, size, on, _, wide, most in b.folds], np.float64).reshape(-1, 14)
    own = np.array([x[6] for x in b.folds], np.float64).reshape(-1, len(b.D))
    _quick(np.ascontiguousarray(X, np.float64), np.ascontiguousarray(J, np.int32), np.ascontiguousarray(K, np.float64), np.ascontiguousarray(b.D), np.ascontiguousarray(b.q), b.J, b.used, b.bent, b.under, fold, own, out)
    return out


def bend(D, sk):
    return D if isinstance(D, Bend) else Bend(D, sk)


def turns(W, D, sk):
    return bend(D, sk).turns(W)


def place(V, W, D, sk):
    b = bend(D, sk)
    R, t = b.turns(W)
    return b.press(np.einsum("nij,nj->ni", R, np.asarray(V, np.float64)) + t, W)
