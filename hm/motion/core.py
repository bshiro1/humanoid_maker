"""Small vector maths for clips: T frames at once, joints in the order of model.base().joint_names, turns about world axes relative to the parent."""
from __future__ import annotations

import functools

import numpy as np
from scipy.spatial.transform import Rotation

FPS = 30


@functools.lru_cache(maxsize=1)
def bones():
    """(names, {name: index}, parents)"""
    from .. import model

    b = model.base()
    return tuple(b.joint_names), {n: i for i, n in enumerate(b.joint_names)}, tuple(int(p) for p in b.joint_parents)


@functools.lru_cache(maxsize=1)
def template():
    """Joints and skin of the average body, which every stored clip is made for"""
    from .. import model

    s = model.evaluate()
    return np.asarray(s.J, float), np.asarray(s.V, float)


def mat(q):
    q = np.asarray(q, float)
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def quat(R):
    """Quaternions x y z w that never jump to the other half of the sphere from one frame to the next"""
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(*R.shape[:-2], 4)
    q[0] *= np.where(q[0, ..., 3:] < 0, -1, 1)
    if len(q) > 1:
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0, -1, 1), 0)[..., None]
    return q


def vec(R):
    return Rotation.from_matrix(np.asarray(R).reshape(-1, 3, 3)).as_rotvec().reshape(*R.shape[:-2], 3)


def rot(v):
    v = np.asarray(v, float)
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


def mix(A, B, w):
    """From rotations A to B, share w (broadcast over the leading axes)"""
    d = vec(np.swapaxes(A, -1, -2) @ B)
    return A @ rot(d * np.asarray(w, float)[..., None])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def dot(R, v):
    return np.einsum("...ij,...j->...i", R, v)


def between(a, b):
    """The smallest turn that brings direction a to direction b, for whole arrays"""
    a, b = np.broadcast_arrays(unit(np.asarray(a, float)), unit(np.asarray(b, float)))
    c = np.cross(a, b)
    s, d = np.linalg.norm(c, axis=-1, keepdims=True), (a * b).sum(-1, keepdims=True)
    return rot(c / np.maximum(s, 1e-9) * np.arctan2(s, d))


def fk(J, L, root):
    """World turns (T, n, 3, 3) and places (T, n, 3) for local turns L and the travel of the hips"""
    _, _, up = bones()
    G, X = np.empty_like(L), np.empty(L.shape[:2] + (3,))
    for i, p in enumerate(up):
        if p < 0:
            G[:, i], X[:, i] = L[:, i], J[i] + root
        else:
            G[:, i] = G[:, p] @ L[:, i]
            X[:, i] = X[:, p] + G[:, p] @ (J[i] - J[p])
    return G, X


def local(G):
    _, _, up = bones()
    L = G.copy()
    for i, p in enumerate(up):
        if p >= 0:
            L[:, i] = np.swapaxes(G[:, p], -1, -2) @ G[:, i]
    return L


def soft(x, s, loop=False):
    """Gaussian smoothing over time"""
    if s <= 0 or len(x) < 3:
        return x
    from scipy.ndimage import gaussian_filter1d

    if loop:  # the last frame repeats the first
        y = gaussian_filter1d(x[:-1], s, axis=0, mode="wrap")
        return np.concatenate([y, y[:1]])
    return gaussian_filter1d(x, s, axis=0, mode="nearest")


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def two_bones(S, T, l1, l2, pole):
    """Where the knee or elbow goes: hip S, ankle T, bone lengths, the joint bends toward `pole`. -> (middle, end)"""
    t = T - S
    d = np.clip(np.linalg.norm(t, axis=-1, keepdims=True), abs(l1 - l2) + .05 * l1, (l1 + l2) * .9995)
    t = unit(t)
    q = unit(pole - t * (pole * t).sum(-1, keepdims=True))
    c = (l1 ** 2 + d ** 2 - l2 ** 2) / (2 * l1 * d)
    a = np.sqrt(np.clip(1 - c ** 2, 0, 1))
    return S + l1 * (c * t + a * q), S + t * d


def deform(J, L, G, X):
    """(T, 88, 4, 4) matrices of the skin bones: model.pose_transforms for many frames at once"""
    from .. import model

    b = model.base()
    ctrl, drv, frac = np.asarray(b.deform_control), np.asarray(b.deform_twist_driver), np.asarray(b.deform_twist_fraction, float)
    R = G[:, ctrl].copy()
    for d in np.nonzero(drv >= 0)[0]:
        j, v = int(ctrl[d]), int(drv[d])
        ax = model.bone_axis(b, J, j)
        M = L[:, v]
        q = np.stack([1 + M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2], M[:, 2, 1] - M[:, 1, 2], M[:, 0, 2] - M[:, 2, 0], M[:, 1, 0] - M[:, 0, 1]], 1)
        n = np.linalg.norm(q, axis=1)
        t = np.where(n < 1e-9, 0, 2 * np.arctan2(q[:, 1:] @ ax, q[:, 0]))
        R[:, d] = G[:, j] @ rot((frac[d] - (v == j)) * t[:, None] * ax)
    D = np.zeros(R.shape[:2] + (4, 4))
    D[..., :3, :3] = R
    D[..., :3, 3] = X[:, ctrl] - np.einsum("tdij,dj->tdi", R, J[ctrl])
    D[..., 3, 3] = 1
    return D


def skin(V, W, D):
    """Posed points (T, n, 3) and their turns (T, n, 3, 3) of a few vertices: V (n, 3), W (n x 88) sparse"""
    T, n = len(D), len(V)
    A = np.stack([W @ D[t, :, :3].reshape(-1, 12) for t in range(T)]).reshape(T, n, 3, 4)
    return np.einsum("tnij,nj->tni", A[..., :3], V) + A[..., 3], A[..., :3]
