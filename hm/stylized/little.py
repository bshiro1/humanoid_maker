"""Proportions: a real person's joints and bones -> the joints and bone sizes of the little one.

Every bone gets a new place and a stretch matrix; a skin point goes where its bones take it (linear blend, like skinning). Anything that
has bone weights can be moved this way: the body, a hat, a bag, a lock of hair. `little(ch)` is the same character with the new shape,
so posing, cameras, colliders and exporters that use `ch.shape` work with the small body as they do with the real one.
"""
from __future__ import annotations

import functools

import numpy as np

from .. import geom, model
from ..character import Character

# heads: how many heads tall. size: height compared with the real person. The rest are factors on top of that.
STYLES = {
    "adventure": dict(label="Adventure: big head, sturdy hands and boots", heads=4.9, size=1.0, legs=.98, torso=.95, neck=.74, shoulders=1.0, hips=1.0, arms=1.0, limbs=1.22, girth=1.06, neck_girth=.90, hands=1.42, feet=1.30, taper=.24, boxy=.12, eye="iris"),
    "heroic": dict(label="Heroic: broad shoulders, long legs, strong hands", heads=5.9, size=1.0, legs=1.06, torso=.94, neck=.72, shoulders=1.17, hips=.97, arms=1.05, limbs=1.14, girth=1.06, neck_girth=1.06, hands=1.42, feet=1.30, taper=.30, boxy=.22, eye="iris"),
    "slim": dict(label="Slim: long legs, narrow and elegant", heads=6.0, size=1.0, legs=1.12, torso=.90, neck=.86, shoulders=.92, hips=.92, arms=1.04, limbs=.90, girth=.90, neck_girth=.74, hands=1.16, feet=1.10, taper=.18, boxy=.0, eye="iris"),
    "chibi": dict(label="Chibi: three heads tall, huge eyes", heads=2.95, size=.70, legs=.86, torso=1.06, neck=.34, shoulders=.92, hips=1.0, arms=1.02, limbs=1.12, girth=1.04, neck_girth=.66, hands=1.32, feet=1.30, taper=.34, boxy=.05, eye="anime"),
    "blocky": dict(label="Blocky: everything is a box", heads=4.1, size=.88, legs=.92, torso=1.04, neck=.42, shoulders=1.04, hips=1.02, arms=1.0, limbs=1.22, girth=1.08, neck_girth=.95, hands=1.30, feet=1.24, taper=.04, boxy=.92, eye="pixel"),
    "toy": dict(label="Toy figure: smooth and round, dot eyes", heads=3.7, size=.78, legs=.86, torso=1.04, neck=.36, shoulders=.92, hips=1.0, arms=.96, limbs=1.22, girth=1.06, neck_girth=.80, hands=1.42, feet=1.36, taper=.16, boxy=.0, eye="oval"),
}
PARENT_SCALE = {}


def group(name):
    """Which part of the body a joint belongs to."""
    n = name.split("_", 1)[-1] if name.startswith(("left_", "right_")) else name
    if name in ("hips", "spine_1", "spine_2", "spine_3"):
        return "torso"
    if n in ("neck", "head", "eye", "shoulder", "leg", "foot"):
        return n
    return {"arm": "arm", "elbow": "arm", "knee": "leg", "toe_base": "foot"}.get(n, "hand")


@functools.lru_cache(maxsize=1)
def _groups():
    return [group(n) for n in model.base().joint_names]


def style(ch):
    """The numbers of the chosen style with the sliders on top."""
    v = ch.group("low_poly")
    s = dict(STYLES[v.get("style", "adventure")])
    e = lambda x, k: (1 + k) ** float(v.get(x, 0))  # -1 .. 1 -> 1 / (1 + k) .. 1 + k
    s["id"] = v.get("style", "adventure")
    s["heads"] /= e("head_size", .45)
    s["hands"] *= e("hands", .5)
    s["feet"] *= e("feet", .5)
    s["limbs"] *= e("limbs", .45)
    s["size"] *= float(v.get("size", 1.0))
    s["legs"] *= e("leg_length", .35)
    s["shoulders"] *= e("shoulders", .3)
    return s


class Move:
    """New joints and one 3x4 matrix per joint: x -> A x + t."""

    def __init__(self, ch, s=None):
        b, sh = model.base(), ch.shape
        s = self.style = style(ch) if s is None else s
        J, n = sh.J.astype(np.float64), b.joint_names.index
        G = _groups()
        top = float(sh.V[:, 1].max())
        chin = float(b.landmarks(sh.V)[8, 1])
        H = self.H = top * s["size"]
        span = top - chin if (ch.values.get("fantasy.croc_face", 0) or 0) < .3 else max(top - chin, .215)  # a skull without a crown is no small head
        k = H / s["heads"] / span  # size of the head
        k = float(np.clip(k, .8, 3.2))
        # how much is left for legs and torso
        foot, leg, neck, head = J[n("left_foot"), 1], J[n("left_leg"), 1], J[n("neck"), 1], J[n("head"), 1]
        small = s["size"] ** .9
        f = s["feet"] * small
        nk = s["neck"] * s["size"]
        rest = H - f * foot - nk * (head - neck) - k * (top - head)
        c = rest / (s["legs"] * (leg - foot) + s["torso"] * (neck - leg))
        c = float(np.clip(c, .25, 1.5))
        g = c ** .45  # a shorter body does not get equally thin
        self.k, self.c = k, c
        wide = dict(torso=(g * s["shoulders"] * s["girth"], c * s["torso"], g * s["girth"]), shoulder=(g * s["shoulders"], c * s["torso"], g * s["girth"]))
        limb, arm = g * s["limbs"], s["arms"] * (c * s["torso"] * .5 + c * s["legs"] * .5) ** .9
        hand = s["hands"] * small ** .5 * g ** .4
        hip = g * max(s["hips"], s["limbs"] * .97)
        self.limb, self.hand, self.foot = limb, hand, f
        N = np.zeros_like(J)
        A = np.zeros((len(J), 3, 3))
        axis = geom.normalize(np.stack([J[n(e)] - J[n(a)] for a, e in (("left_arm", "left_hand"), ("right_arm", "right_hand"), ("left_leg", "left_foot"), ("right_leg", "right_foot"))]))
        for j, name in enumerate(b.joint_names):
            p = b.joint_parents[j]
            d = J[j] - J[p] if p >= 0 else J[j]
            q, left = G[j], name.startswith("left")
            if q == "torso":
                m = np.diag(wide["torso"]) if name == "spine_3" else np.diag([g * s["girth"] * (s["hips"] if name in ("hips", "spine_1") else (s["hips"] + s["shoulders"]) / 2), c * s["torso"], g * s["girth"]])
                step = np.array([1, c * s["torso"], g])
            elif q == "neck":
                m, step = np.diag([s["neck_girth"] * k ** .5 * g ** .5, nk, s["neck_girth"] * k ** .5 * g ** .5]), np.array([1, c * s["torso"], g])
            elif q == "head":
                m, step = np.eye(3) * k, np.array([1, nk, s["neck_girth"] * g])
            elif q == "eye":
                m, step = np.eye(3) * k, np.full(3, k)
            elif q == "shoulder":
                m, step = np.diag(wide["shoulder"]), np.array([g * s["shoulders"], c * s["torso"], g])
            elif q in ("arm", "leg"):
                a = axis[(0 if left else 1) + (0 if q == "arm" else 2)]
                along = arm if q == "arm" else c * s["legs"]
                m = limb * np.eye(3) + (along - limb) * np.outer(a, a)
                step = np.array([g * s["shoulders"], c * s["torso"], g]) if name.endswith("_arm") else np.array([hip, c * s["torso"], g]) if name.endswith("_leg") else np.full(3, along)
            elif q == "hand":
                m, step = np.eye(3) * hand, np.full(3, arm if name.endswith("_hand") else hand)
            else:
                m, step = np.eye(3) * f, np.full(3, c * s["legs"] if name.endswith("_foot") else f)
            A[j] = m
            N[j] = (N[p] if p >= 0 else 0) + step * d
        N[:, 1] += f * foot - N[n("left_foot"), 1]
        self.J0, self.J, self.A = J, N, A
        self.M = np.concatenate([A, (N - np.einsum("nij,nj->ni", A, J))[:, :, None]], 2)  # (joints, 3, 4)
        self.deform = self.M[b.deform_control]  # twist helpers move with the bone they belong to

    def __call__(self, P, W):
        """Points of the real person with their bone weights (n, 88) -> points of the little one."""
        X = np.asarray(W @ self.deform.reshape(len(self.deform), 12)).reshape(-1, 3, 4)
        return np.einsum("nij,nj->ni", X[:, :, :3], P) + X[:, :, 3]

    def turn(self, D, W):
        """The same for directions."""
        X = np.asarray(W @ self.deform.reshape(len(self.deform), 12)).reshape(-1, 3, 4)
        return geom.normalize(np.einsum("nij,nj->ni", X[:, :, :3], D))

    def head(self, P):
        j = model.base().joint_names.index("head")
        return P @ self.A[j].T + self.M[j, :, 3]

    def scale(self, q):
        """Everything q times as big, seen from the ground."""
        self.J, self.A, self.M, self.deform = self.J * q, self.A * q, self.M * q, self.deform * q
        self.k, self.c, self.limb, self.hand, self.foot = (x * q for x in (self.k, self.c, self.limb, self.hand, self.foot))

    def shift(self, y):
        """Everything up by y metres (soles)."""
        self.J = self.J + [0, y, 0]
        self.M = self.M.copy()
        self.M[:, 1, 3] += y
        self.deform = self.M[model.base().deform_control]


class Still:
    """A character that is being looked at: its shape is asked for once, everything else comes from the real one."""

    def __init__(self, ch):
        self.__dict__.update(_ch=ch, shape=ch.shape)

    def __getattr__(self, k):
        return getattr(self.__dict__["_ch"], k)

    def __getitem__(self, k):
        return self._ch[k]


class Little(Character):
    """The same person with the proportions of the low-poly style. Its shape is the moved skin, for cameras, colliders and joints."""

    def __init__(self, ch, move: Move):
        self.name, self.seed, self.values, self.notes, self._cache = ch.name, ch.seed, ch.values, ch.notes, {}
        self.real, self.move = ch, move

    @functools.cached_property
    def _little(self):
        b, sh = model.base(), self.real.shape
        V = self.move(sh.V.astype(np.float64), b.weights)
        J = self.move.J
        eye = {s: (J[b.joint_names.index(n + "_eye")].astype(np.float32), float(sh.eye[s][1] * self.move.k)) for s, n in (("l", "left"), ("r", "right"))}
        return model.Shape(V.astype(np.float32), J.astype(np.float32), eye)

    @property
    def shape(self):
        return self._little

    def measure(self):
        return self.real.measure()

    def scene(self, tier=5, features=None, **opts):
        if int(tier) == 5:
            from . import scene

            return scene(self.real, **opts)
        return self.real.scene(tier, **({} if features is None else {"features": features}), **opts)
