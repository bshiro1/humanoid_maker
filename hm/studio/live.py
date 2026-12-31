"""The warm character behind the studio page. It knows the cheapest way to show every change.

A character on the screen is made of parts (body, head skin, body skin, eyes, mouth, nails, clothes, hair, shade). Two things happen when
a control moves:
  * at once: every mesh that is there already follows the new body, pose and expression (`Session.live`, about 40 ms)
  * behind it: parts whose own controls changed are made again by a worker thread, newest wins (`Session._work`)
The page receives numbers, not files: see `Packet`.
"""
from __future__ import annotations

import ast
import copy
import functools
import hashlib
import importlib
import inspect
import json
import struct
import textwrap
import threading
import time
import traceback
import types

import numba as nb
import numpy as np

from .. import character, flesh, geom, model, poses, registry, sculpt, tiers
from ..scene import Scene

FACE_TEXTURE, BODY_TEXTURE, FINE = 1024, 1024, 2048
WORDS = {"body": "body", "skin_head": "face", "skin_body": "skin", "eyes": "eyes", "mouth": "teeth", "nails": "nails", "outfit": "clothes", "hair": "hair", "shade": "shading", "being": "creature", "figure": "low-poly figure"}
AFFECTS = {"skin_head": ("skin", "makeup"), "skin_body": ("skin",), "eyes": ("eyes",), "mouth": ("mouth",), "nails": ("nails",), "outfit": ("outfit",), "hair": ("hair",)}
FOLLOW = {"outfit": .0035, "hair": .0035, "nails": .004, "mouth": .004, "eyes": .0012, "shade": .006, "being": .003}  # metres the body may move under a part before it is made again


# ---------------------------------------------------------------- a person that remembers what was looked at
class Values(dict):
    """The controls of a character. While `seen` is a set it collects every control that is read."""

    seen = None

    def __getitem__(self, k):
        if self.seen is not None:
            self.seen.add(k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        if self.seen is not None and k in self:
            self.seen.add(k)
        return dict.get(self, k, default)


class Person(character.Character):
    def __init__(self, spec=None, values=None):
        super().__init__(spec, values)
        self.values = Values(self.values)

    def _quiet(self, fn):
        seen, self.values.seen = self.values.seen, None
        try:
            return fn()
        finally:
            self.values.seen = seen

    @property
    def shape(self):
        return self._quiet(lambda: character.Character.shape.fget(self))

    def _heel(self):
        key = tuple(dict.__getitem__(self.values, k) if not isinstance(dict.__getitem__(self.values, k), list) else str(dict.__getitem__(self.values, k)) for k in outfit_keys())
        hit = self._cache.get("studio_heel")
        if hit is None or hit[0] != key:
            hit = self._cache["studio_heel"] = key, self._quiet(lambda: character.Character._heel(self))
        return hit[1]

    def twin(self):
        """The same person for another thread: what it reads is written down separately."""
        p = Person({"name": self.name, "seed": self.seed}, values=dict(self.values))
        p._cache = self._cache
        return p

    def group(self, prefix):
        n = len(prefix) + 1
        out = {k[n:]: v for k, v in dict.items(self.values) if k.startswith(prefix + ".")}
        if self.values.seen is not None:
            self.values.seen.update(f"{prefix}.{k}" for k in out)
        return out

    hold = None  # (pose controls, joint rotations) of the last complete pose: good enough while a slider is being dragged

    def _posekey(self):
        return tuple(dict.__getitem__(self.values, k) for k in pose_keys())

    def skinning(self, thick=None):
        now = self._posekey()
        held = self.hold is not None and self.hold[0] == now
        key = id(self.shape), now, held, None if held or thick is None else round(float(np.sum(thick)), 4)
        hit = self.__dict__.get("_skinning")
        if hit is None or hit[0] != key:
            hit = self.__dict__["_skinning"] = key, self._quiet(lambda: self._bones(held, thick))
        return hit[1]

    def _bones(self, held, thick=None):
        if held:
            try:
                rot = self.hold[1]
                return model.pose_transforms(self.shape.J, rot, root=rot.root)[1]
            except Exception:
                self.hold = None
        return character.Character.skinning(self, thick)

    def changed(self, params, name=None, seed=None):
        """The same person with other values; products that still fit are kept. Returns (person, notes)."""
        P = registry.params()
        vals, rest, notes = dict(self.values), {}, []
        for k, v in params.items():
            p = P.get(k)
            if p is not None and p.kind == "slider" and isinstance(v, (int, float)) and not isinstance(v, bool):
                vals[k] = float(min(max(v, p.min), p.max))
            else:
                rest[k] = v
        if rest:
            vals, notes = registry.resolve({"params": rest}, base=vals, relative=True)
        new = Person({"name": name or self.name, "seed": self.seed if seed is None else seed}, values=vals)
        new._cache = dict(self._cache)
        if any(vals[k] != dict.__getitem__(self.values, k) for k in shape_keys()) or new.seed != self.seed:
            for k in ("measure", "tiers_high", "occlusion", "lid_shapes"):  # these are filed under the address of the old shape
                new._cache.pop(k, None)
        return new, [dict(n) for n in notes]


@functools.lru_cache(maxsize=1)
def shape_keys():
    return [k for k, p in registry.params().items() if "shape" in p.affects]


@functools.lru_cache(maxsize=1)
def outfit_keys():
    return [k for k, p in registry.params().items() if "outfit" in p.affects]


@functools.lru_cache(maxsize=1)
def pose_keys():
    return [k for k, p in registry.params().items() if "pose" in p.affects]


# ---------------------------------------------------------------- numbers for the page
class Packet:
    """One answer: 4 bytes length, JSON, then the raw arrays it points to ({"o": offset, "n": count, "t": type})."""

    def __init__(self):
        self.blobs, self.n = [], 0

    def put(self, a, kind=None):
        a = np.ascontiguousarray(a if kind is None else np.asarray(a, kind))
        b = a.tobytes()
        d = {"o": self.n, "n": int(a.size), "t": a.dtype.name}
        pad = -len(b) % 4
        self.blobs += [b, b"\0" * pad] if pad else [b]
        self.n += len(b) + pad
        return d

    def finish(self, head):
        js = json.dumps(head, default=_plain).encode()
        js += b" " * (-len(js) % 4)
        return b"".join([struct.pack("<I", len(js)), js, *self.blobs])


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


# ---------------------------------------------------------------- one mesh on the screen
class Item:
    """A mesh and how it follows the body: `bind` (tied to the skin), `eye` (rolls with the eyeball) or `loose` (hangs near the skin)."""

    def __init__(self, m, part, ch):
        self.name, self.role, self.part, self.mesh = m.name, m.role, part, m
        sh = ch.shape
        self.V0 = np.asarray(m.V, np.float32)
        self.eye = None
        if m.bind is not None:
            self.bind = m.bind.tocsr().astype(np.float32)
            self.off = self.V0 - (self.bind @ sh.V).astype(np.float32)
        elif m.role[:-1] in ("eye_", "cornea_"):
            self.bind, s = None, m.role[-1]
            self.eye = s, np.asarray(sh.eye[s][0], np.float64), float(sh.eye[s][1])
        else:
            self.bind = tiers.stick(self.V0, V=sh.V, spread=.012).tocsr()
            self.off = self.V0 - (self.bind @ sh.V).astype(np.float32)
        W = m.W
        if W is None:
            self.J, self.K = np.zeros((len(self.V0), 1), np.int32), np.ones((len(self.V0), 1), np.float32)
        else:
            j, w = tiers.top_weights(W, 4)
            self.J, self.K = j.astype(np.int32), w.astype(np.float32)
        self.loose = m.bind is None and self.eye is None
        self.ao = None

    def rest(self, ch, Y):
        """Points before the pose. Y: the skin with its expression."""
        if self.eye:
            s, c, r = self.eye
            c1, r1 = ch.shape.eye[s]
            return ((self.V0 - c) * (r1 / r) + c1).astype(np.float32)
        return (self.bind @ (ch.shape.V if self.loose else Y)).astype(np.float32) + self.off

    def corners(self, keep=None):
        """Split at texture seams: dict(vid, uv, index, groups). keep: faces to draw."""
        m = self.mesh
        F, U = geom.as_quads(np.asarray(m.F)), geom.as_quads(np.asarray(m.uvF))
        fm = np.zeros(len(F), np.int32) if m.fmat is None or isinstance(m.material, str) else np.asarray(m.fmat, np.int32)
        if keep is not None:
            F, U, fm = F[keep], U[keep], fm[keep]
        q = F[:, 2] != F[:, 3]
        T = np.concatenate([F[:, :3], F[q][:, [0, 2, 3]]])
        TU = np.concatenate([U[:, :3], U[q][:, [0, 2, 3]]])
        mt = np.concatenate([fm, fm[q]])
        o = np.argsort(mt, kind="stable")
        T, TU, mt = T[o], TU[o], mt[o]
        key = T.astype(np.int64) * (len(m.uv) + 1) + TU
        u, inv = np.unique(key, return_inverse=True)
        uv = np.asarray(m.uv, np.float32)[u % (len(m.uv) + 1)].copy()
        uv[:, 1] = 1 - uv[:, 1]  # the page counts rows from the top
        n = np.bincount(mt, minlength=len(m.materials)) * 3
        at = np.concatenate([[0], np.cumsum(n)])
        return dict(vid=(u // (len(m.uv) + 1)).astype(np.uint32), uv=uv, index=inv.reshape(-1).astype(np.uint32), groups=[[int(at[i]), int(n[i]), m.materials[i]] for i in range(len(n)) if n[i]])


# ---------------------------------------------------------------- skin and expression of the moment
@functools.lru_cache(maxsize=None)
def _expr(name):
    b = model.base()
    d = b.expr[:, b.expr_names.index(name)].toarray().reshape(-1, 3)
    i = np.nonzero(np.abs(d).max(1) > 1e-7)[0]
    return i, d[i]


def surface(ch):
    """All base points with the expression of the character, lids resting on the eyeballs."""
    sh, ex = ch.shape, ch.expression()
    if not ex:
        return sh.V
    return sculpt.face_points(ch, ex, ch.gaze())[1].astype(np.float32)


# ---------------------------------------------------------------- skin: only what changed is painted again
class Painter:
    """Stands in front of hm.skin.paint.paint inside the studio. The real function is cut in two before tattoos and make-up, and the
    canvas is kept at that point: a new lipstick then needs a fraction of the time. The cut is made on the source itself, so the
    result is always the same as without it; if the function ever looks different, it is simply called as it is."""

    def __init__(self):
        from ..skin import paint

        self.mod, self.real, self.kept, self.reads, self.lock = paint, getattr(paint.paint, "real", paint.paint), {}, {}, threading.Lock()
        self.early = self.late = None
        try:
            self._cut()
        except Exception:
            traceback.print_exc()
        paint.paint = self

    def _cut(self):
        fn = ast.parse(textwrap.dedent(inspect.getsource(self.real))).body[0]
        at = next(i for i, st in enumerate(fn.body) if any(isinstance(c, ast.Call) and ast.unparse(c.func) == "tattoo.apply" for c in ast.walk(st)))
        first, rest = fn.body[:at], fn.body[at:]
        if any(isinstance(x, ast.Return) for st in first for x in ast.walk(st)):
            return
        args = [x.arg for x in fn.args.args]
        made = sorted({n.id for st in first for n in ast.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - set(args))
        needs = sorted({n.id for st in rest for n in ast.walk(st) if isinstance(n, ast.Name)} & set(made))
        make = lambda name, a, body: ast.fix_missing_locations(ast.Module([ast.FunctionDef(name=name, args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=x) for x in a], kwonlyargs=[], kw_defaults=[], defaults=[]), body=body, decorator_list=[], type_params=[])], []))
        out = ast.parse("{" + ", ".join(f"'{n}': {n}" for n in needs) + "}").body[0].value
        ns = {}
        exec(compile(make("early", args, first + [ast.Return(out)]), "<studio early>", "exec"), self.mod.__dict__, ns)
        exec(compile(make("late", args + needs, rest), "<studio late>", "exec"), self.mod.__dict__, ns)
        self.early, self.late, self.needs = ns["early"], ns["late"], needs

    def __call__(self, ch, part, size, *more):
        more = (*more, *(self.real.__defaults__ or ())[len(more):])  # the tier, and whatever else the real function takes after these
        seen = getattr(ch.values, "seen", None)
        if self.early is None or seen is None or size > FACE_TEXTURE:
            return self.real(ch, part, size, *more)
        get = lambda ids: json.dumps([size, more, ch.face_seed, [[k, dict.get(ch.values, k)] for k in sorted(ids)]], default=str)
        with self.lock:
            hit = self.kept.get(part)
            if hit is None or hit[0] != get(self.reads[part]):
                ch.values.seen = mine = set()
                try:
                    kept = self.early(ch, part, size, *more)
                finally:
                    ch.values.seen = seen
                seen |= mine
                P = registry.params()
                self.reads[part] = self.reads.get(part, set()) | mine | {k for k, p in P.items() if ("skin" in p.affects or "hair" in p.affects) and "makeup" not in p.affects and not k.startswith("tattoo")}
                hit = self.kept[part] = get(self.reads[part]), kept
            seen |= self.reads[part]
            state = {k: _copy(v) for k, v in hit[1].items()}
        return self.late(ch, part, size, *more, *[state[n] for n in self.needs])


def _copy(o):
    """A canvas or an array that may be painted on."""
    if isinstance(o, np.ndarray):
        return o.copy()
    if not hasattr(o, "__dict__"):
        return o
    c = copy.copy(o)
    for k, a in vars(o).items():
        if isinstance(a, np.ndarray):
            setattr(c, k, a.copy())
        elif isinstance(a, dict) and k != "A":
            setattr(c, k, {i: x.copy() if isinstance(x, np.ndarray) else x for i, x in a.items()})
    return c


# ---------------------------------------------------------------- parts
class Part:
    def __init__(self, name):
        self.name, self.rev = name, 0
        self.items, self.looks, self.images, self.extra = [], {}, {}, {}
        self.values, self.reads, self.shapeV, self.eyes, self.deps = {}, set(), None, None, None
        self.error, self.ms, self.fine = None, 0, False


def _run(feature, ch, sc, tier, opts):
    try:
        mod = importlib.import_module("hm." + feature)
    except ModuleNotFoundError as e:
        if e.name != "hm." + feature:
            raise
        return
    mod.apply(ch, sc, tier, opts)


def _looks(sc, tier, meshes):
    """Materials and pictures as the exporter writes them, packed for the page: colour + alpha, occlusion/roughness/metal/specular, normal."""
    from ..export import materials

    geos = [types.SimpleNamespace(materials=m.materials, fmat=np.zeros(1, int) if m.fmat is None or isinstance(m.material, str) else np.unique(m.fmat), two_sided=bool(m.meta.get("two_sided")), role=m.role) for m in meshes]
    looks, images = materials.convert(sc, geos, tier, rich=True, padding=False)
    out, pics = {}, {}

    def add(a, srgb):
        a = np.ascontiguousarray(a)
        k = hashlib.blake2b(a.tobytes(), digest_size=10).hexdigest() + ("s" if srgb else "d")
        pics[k] = a
        return k

    def rgba(a, fill=255):
        h, w, c = a.shape
        o = np.full((h, w, 4), fill, np.uint8)
        o[..., :c if c != 1 else 3] = a
        return o

    done = {}
    for n, L in looks.items():
        t, X = {}, dict(L.extra)
        for slot, im in L.images.items():
            sp = X.get("specular_map") if slot == "orm" else None
            k = (slot, im, sp)
            if k not in done:
                a = rgba(images[im].data)
                if sp:
                    s = images[sp].data[..., 3]
                    if s.shape != a.shape[:2]:
                        import cv2

                        s = cv2.resize(s, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
                    a[..., 3] = s
                done[k] = add(a, slot in ("base_color", "emission"))
            t[slot] = done[k]
        if "coat_map" in X and X["coat_map"] in images:
            t["coat"] = done.setdefault(("coat", X["coat_map"]), None) or add(rgba(images[X["coat_map"]].data), False)
        X.pop("coat_map", None)
        spec_in_orm = bool(X.pop("specular_map", None)) and "orm" in t
        out[n] = {"kind": L.kind, "color": [float(x) for x in L.base_color], "alpha": L.alpha, "mode": L.alpha_mode, "cutoff": L.cutoff, "roughness": L.roughness, "metallic": L.metallic, "normal_scale": L.normal_scale, "two_sided": L.two_sided,
                  "uv_scale": L.uv_scale, "extra": X, "hints": {k: v for k, v in L.hints.items() if k in ("sss_radius", "through", "ior", "clear", "specular")}, "spec_map": spec_in_orm, "tex": t}
    return out, pics


def _head_zone():
    b = model.base()
    y = b.V[:, 1]
    return y > float(b.landmarks(b.V)[8][1]) - .06


@functools.lru_cache(maxsize=None)
def zone(name):
    """Base points whose movement matters to a part."""
    b = model.base()
    skin = np.zeros(b.nv, bool)
    skin[np.unique(b.F[b.faces_of("head", "body")])] = True
    head = _head_zone()
    L = b.landmarks(b.V)
    if name == "hair":
        return np.nonzero(skin & head & (b.V[:, 1] > L[27][1]))[0]
    if name == "eyes":
        return np.nonzero(skin & (np.linalg.norm(b.V - L[36:42].mean(0), axis=1) < .028) | skin & (np.linalg.norm(b.V - L[42:48].mean(0), axis=1) < .028))[0]
    if name == "mouth":
        return np.nonzero(skin & (np.linalg.norm(b.V - L[48:60].mean(0), axis=1) < .035))[0]
    if name == "outfit":
        return np.nonzero(skin & ~head)[0]
    return np.nonzero(skin)[0]


def _numba_lock():
    """Compiled loops may run from several threads at once, except with numba's simplest thread pool: then everything takes turns."""
    try:
        _warm(np.zeros(64))
        return threading.RLock() if nb.threading_layer() == "workqueue" else None
    except Exception:
        return threading.RLock()


@nb.njit(parallel=True, cache=True)
def _warm(a):
    for i in nb.prange(len(a)):
        a[i] += i


class Session:
    """One character on one page."""

    def __init__(self, spec=None, tier=2, keep=200):
        self.lock = threading.RLock()
        self.news = threading.Condition(self.lock)
        self.tier, self.parts, self.rev, self.pose_rev, self.keep = tier, {}, 1, 1, keep
        self.person = Person(spec if isinstance(spec, dict) else {})
        self.past, self.future = [], []  # (label, name, seed, values) before / after now
        self.now = self._state("Start")
        self.touched, self.making, self.closed, self.counter = 0.0, [], False, 1
        self.near = False  # is the camera close to the face? Then it gets finer pictures
        self.pictures = {}
        self.sent = 0, {}  # pose number and points the page got last
        self.warm = False
        self.painter = None
        self.wake = threading.Event()
        self.serial = _numba_lock()
        for i in range(1 if self.serial else 2):
            threading.Thread(target=self._work, name=f"studio-builder-{i}", daemon=True).start()
        threading.Thread(target=self._polish, name="studio-polish", daemon=True).start()

    @property
    def busy(self):
        """The part that has been in the making for the longest time."""
        return self.making[0] if self.making else None

    # ---- what the character is
    def _state(self, label):
        p = self.person
        return label, p.name, p.seed, dict(p.values)

    def _restore(self, st):
        _, name, seed, vals = st
        old = self.person
        self.person = Person({"name": name, "seed": seed}, values=dict(vals))
        self.person._cache = dict(old._cache)
        for k in ("measure", "tiers_high", "occlusion", "lid_shapes"):
            self.person._cache.pop(k, None)
        self._touch()

    def settled(self):
        """Nothing left to make?"""
        with self.lock:
            return self.busy is None and not isinstance(self._next(), tuple) and time.perf_counter() - self.touched > .6

    def _touch(self):
        self.rev += 1
        self.pose_rev += 1
        self.touched = time.perf_counter()
        self.news.notify_all()

    def change(self, params, name=None, seed=None):
        """Values change but nothing is written to the history yet (a slider is being dragged). Returns the values that differ and notes."""
        with self.news:
            old = self.person
            self.person, notes = old.changed(params, name, seed)
            v0, v1 = dict(old.values), dict(self.person.values)
            diff = {k: v for k, v in v1.items() if v0[k] != v}
            if diff or self.person.name != old.name or self.person.seed != old.seed:
                self._touch()
            return diff, notes

    def commit(self, label="Change"):
        """The present state becomes a step that undo can return to."""
        with self.news:
            st = self._state(label)
            if st[1:] == self.now[1:]:
                return False
            self.past.append(self.now[:0] + (label,) + self.now[1:])
            del self.past[:-self.keep]
            self.future.clear()
            self.now = st
            return True

    def replace(self, spec, label):
        """Another person. Undo brings the old one back."""
        with self.news:
            new = Person(spec)
            old = self.person
            self.person = new
            new._cache = {k: v for k, v in old._cache.items() if k not in ("measure", "tiers_high", "occlusion", "lid_shapes")}
            self._touch()
            self.commit(label)
            return [dict(n) for n in new.notes]

    def undo(self):
        with self.news:
            if not self.past:
                return None
            label, *st = self.past.pop()
            self.future.append((label, *self.now[1:]))
            self.now = (label, *st)
            self._restore(self.now)
            return label

    def redo(self):
        with self.news:
            if not self.future:
                return None
            label, *st = self.future.pop()
            self.past.append((label, *self.now[1:]))
            self.now = (label, *st)
            self._restore(self.now)
            return label

    def set_tier(self, tier):
        with self.news:
            before, self.tier = self.view_tier, tier
            if self.view_tier != before:
                r = {k: p.rev for k, p in self.parts.items()}
                self.parts = {}
                for k in r:  # empty parts take the old meshes off the screen
                    self.parts[k] = Part(k)
                    self.parts[k].rev = self._count()
                    self.parts[k].tier = None
                self._touch()

    def _count(self):
        self.counter += 1
        return self.counter

    @property
    def view_tier(self):
        """Tier 1 is made for film pictures; the page shows its tier 2 meshes."""
        return 2 if self.tier == 1 else self.tier

    def names(self):
        if self.view_tier == 5:
            return ["figure"]
        if self.person.beyond_human:  # fur, scales and machine parts reach across skin, hair and clothes: made in one piece
            return ["being"]
        extra = [f for f in character.FEATURES if f not in ("skin", "eyes", "mouth", "nails", "outfit", "hair", "fantasy")]
        return ["body", "skin_head", "eyes", "outfit", "hair", "skin_body", "mouth", "nails", *extra, "shade"]

    # ---- at once: everything follows the body
    def positions(self, ch, only=None):
        """[(item, points on the screen)]"""
        with self.lock:
            items = [i for p in self.parts.values() for i in p.items if only is None or i.name in only]
            low = [float(i.V0[:, 1].min()) for p in self.parts.values() for i in p.items if i.mesh.meta.get("slot") in ("shoes", "socks", "legwear") and len(i.V0)]
        if not items:
            return []
        if self.view_tier == 5:
            return [(i, i.V0) for i in items]
        Y = ch._quiet(lambda: surface(ch))
        D = np.asarray(ch.skinning(self._thick()), np.float64).copy()
        D[:, 1, 3] += max(0.0, -min(low, default=0.0))
        bend, out = flesh.Bend(D, ch.skeleton()), []
        for i in items:
            X = i.rest(ch, Y)
            out.append((i, flesh.quick(X, i.J, i.K, bend)))
        return out

    def anchors(self, ch):
        with self.lock:
            fig = self.parts.get("figure")
        if self.view_tier == 5 and fig is not None and fig.extra.get("anchors"):
            return fig.extra["anchors"]
        return {k: [round(float(x), 4) for x in p] for k, p in ch.anchors(ch.skinning(self._thick())).items()}

    def _thick(self):
        """Cloth on the skin as it was when the clothes were last made"""
        with self.lock:
            return next((self.parts[n].extra.get("thick") for n in ("being", "outfit") if n in self.parts and self.parts[n].items), None)

    def tones(self, ch):
        """Mean colours of skin and hair right now: the page tints the old pictures with them until the new ones are painted."""
        out = {}
        try:
            from ..skin import paint, pigment

            m, b, tint = paint.tone(ch)
            out["skin"] = [float(x) for x in np.asarray(pigment.rgb(m, b)) * tint]
        except Exception:
            pass
        try:
            from ..hair import color, options

            out["hair"] = [float(x) for x in color.seen(options.tones(ch)["sigma"])]
        except Exception:
            pass
        return out

    def packet(self, ch, parts=(), positions=True, more=None, since=None):
        """Bytes for the page: whole parts, and the points of every other mesh that moved. since: the pose the page shows now."""
        pk = Packet()
        pose_rev = self.pose_rev
        inside = {i.name for p in parts for i in p.items}
        pos = dict((id(i), P) for i, P in self.positions(ch, None if positions else inside))
        head = {"rev": self.rev, "pose": pose_rev, "tier": self.tier, "anchors": self.anchors(ch), "tones": self.tones(ch), "parts": [], "moved": []}
        with self.lock:
            hidden = self.parts["outfit"].extra.get("hidden") if "outfit" in self.parts else None
            every = list(self.parts.values())
        for p in parts:
            ms = []
            for i in p.items:
                keep = None
                if i.name == "body" and hidden is not None and i.mesh.bind is not None:
                    keep = _visible(i.mesh, hidden)
                c = i.corners(keep)
                d = {"name": i.name, "role": i.role, "flat": bool(i.mesh.meta.get("flat")), "slot": i.mesh.meta.get("slot"), "layer": i.mesh.meta.get("layer"), "layer": i.mesh.meta.get("layer"), "item": i.mesh.meta.get("item"), "label": i.mesh.meta.get("label"), "layer": i.mesh.meta.get("layer") if isinstance(i.mesh.meta.get("layer"), int) else None, "groups": c["groups"],
                     "vid": pk.put(c["vid"]), "uv": pk.put(c["uv"]), "index": pk.put(c["index"]), "pos": pk.put(pos[id(i)], np.float32) if id(i) in pos else pk.put(i.V0)}
                if i.mesh.N is not None and i.loose | (i.role in ("lashes", "hair_cards")):
                    d["normal"] = pk.put(np.asarray(i.mesh.N, np.float32))
                if i.ao is not None:
                    d["ao"] = pk.put(i.ao)
                if i.name == "body" and i.mesh.bind is not None:
                    from . import regions

                    d["region"] = pk.put(regions.of_vertices()[np.asarray(i.bind.argmax(1)).ravel()], np.uint8)
                ms.append(d)
            head["parts"].append({"name": p.name, "rev": p.rev, "meshes": ms, "looks": p.looks, "ms": p.ms, "error": p.error, "fine": p.fine, "tone": p.extra.get("tones")})
        if positions:
            last = self.sent if since is not None and self.sent[0] == since else (0, {})
            for p in every:
                for i in p.items:
                    if i.name not in inside and id(i) in pos:
                        a, b = pos[id(i)], last[1].get(id(i))
                        if b is None or b is not a and float(np.abs(a - b).max(initial=0)) > 2e-6:
                            head["moved"].append({"name": i.name, "pos": pk.put(a, np.float32)})
            self.sent = pose_rev, pos
        head["sizes"] = self.numbers()
        head["busy"] = WORDS.get(self.busy, self.busy)
        return pk.finish(head | (more or {}))

    def numbers(self):
        """Triangles per part and texture pictures of what is on the screen."""
        with self.lock:
            key = self.tier, tuple((k, p.rev) for k, p in self.parts.items())
            if getattr(self, "_numbers", (None,))[0] == key:
                return self._numbers[1]
            out = {p.name: int(sum((1 + (np.asarray(i.mesh.F)[:, 2] != np.asarray(i.mesh.F)[:, -1])).sum() for i in p.items)) for p in self.parts.values() if p.items}
            hid = self.parts["outfit"].extra.get("hidden") if "outfit" in self.parts else None
            if "body" in self.parts and self.parts["body"].items:
                m = self.parts["body"].items[0].mesh
                keep = None if hid is None else _visible(m, hid)
                F = np.asarray(m.F) if keep is None else np.asarray(m.F)[keep]
                out["body"] = int((1 + (F[:, 2] != F[:, 3])).sum())
        r = {"triangles": sum(out.values()), "by_part": {WORDS.get(k, k): v for k, v in out.items() if v}, "texture": tiers.TEXTURE[self.tier], "shown_tier": self.view_tier}
        self._numbers = key, r
        return r

    # ---- behind it: parts that must be made again
    def _stale(self, name, ch, exact=False):
        """0 fits, 1 the body moved under it, 2 something it looks at changed, 3 its own controls changed. exact None: controls only."""
        p = self.parts.get(name)
        if p is None or getattr(p, "tier", 0) != self.view_tier:
            return 2
        v = ch.values
        diff = [k for k, x in p.values.items() if dict.get(v, k) != x]
        if diff:
            return 3 if set(diff) & self._declared(name) else 2
        if p.deps is not None and p.deps != self._deps(name):
            return 2 if name == "hair" else 1
        if exact is not None and name in FOLLOW and p.shapeV is not None and p.shapeV is not ch.shape.V:
            z = zone(name)
            d = ch.shape.V[z] - p.shapeV[z]
            if name != "outfit":
                d = d - np.median(d, 0)  # moving as a whole is no change of form
            if float(np.abs(d).max()) > FOLLOW[name] * (.35 if exact else 1):
                return 1
        return 0

    def _deps(self, name):
        """Other parts that a part looks at."""
        o = self.parts.get("outfit")
        if name == "hair":
            return None if o is None else o.extra.get("hat")
        if name == "shade":
            return None if o is None else o.rev
        return None

    def _next(self):
        ch = self.person
        idle = time.perf_counter() - self.touched
        soft = first = None
        for n in self.names():
            if n in self.making or n == "shade" and "outfit" in self.making:
                continue
            s = self._stale(n, ch, None if idle < .45 else idle > 2.5)
            if s == 3:
                return n, ch
            if s == 2 and first is None and not (n == "shade" and idle < .5):
                first = n
            if s == 1 and soft is None:
                soft = n
        if first or soft and idle > .45:
            return first or soft, ch
        if idle < .5:
            return .52 - idle
        return None

    def _polish(self):
        """Face and hair again with four times the pixels when nobody has touched anything for a while. A newer change simply overtakes it."""
        while not self.closed:
            with self.news:
                self.news.wait(.5)
                ch, tier = self.person, self.view_tier
                if self.making or not self.near or tier > 2 or time.perf_counter() - self.touched < 2.5:
                    continue
                p = next((p for n in ("skin_head", "hair") if (p := self.parts.get(n)) is not None and not (p.fine or p.error or self._stale(n, ch))), None)
            if p is None:
                continue
            try:
                part = self._build(p.name, ch, tier, True)
            except Exception:
                traceback.print_exc()
                p.fine = True
                continue
            with self.news:
                if self.parts.get(p.name) is p and tier == self.view_tier:
                    part.tier, part.deps, part.fine, part.ms = tier, p.deps, True, p.ms
                    part.rev = self._count()
                    self.parts[p.name] = part
                    self.news.notify_all()

    def _work(self):
        while not self.closed:
            with self.news:
                try:
                    job = self._next()
                except Exception:
                    traceback.print_exc()
                    job = 1.0
                if not isinstance(job, tuple):
                    self.news.wait(5 if job is None else max(job, .02))
                    continue
                name, ch = job
                tier = self.view_tier
                self.making.append(name)
                self.news.notify_all()
            t = time.perf_counter()
            old = self.parts.get(name)
            try:
                part = self._build(name, ch, tier)
            except Exception as e:
                traceback.print_exc()
                part = Part(name)
                part.error = f"{type(e).__name__}: {e}"
                part.values = {k: dict.get(ch.values, k) for k in self._declared(name)}
                part.shapeV = ch.shape.V
                part.fine = True
                if old is not None and getattr(old, "tier", 0) == tier:
                    part.items, part.looks, part.images, part.extra, part.reads = old.items, old.looks, old.images, old.extra, old.reads
            part.ms = round(1000 * (time.perf_counter() - t))
            part.tier = tier
            with self.news:
                self.making.remove(name)
                self.news.notify_all()
                if tier != self.view_tier:
                    continue
                part.deps = self._deps(name)
                part.rev = self._count()
                if name == "outfit" and "body" in self.parts:
                    self.parts["body"].rev = self._count()  # other skin is hidden now
                self.parts[name] = part
                for k, p in list(self.parts.items()):  # from a human to another being or back: the old one leaves when the new one is there
                    if (k == "being") != (name == "being") and (p.items or p.looks):
                        self.parts[k] = Part(k)
                        self.parts[k].rev, self.parts[k].tier = self._count(), None
                for k, v in ch._cache.items():  # whatever was worked out is good for the present person too
                    self.person._cache.setdefault(k, v)
                self.pose_rev += 1
                self.news.notify_all()

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _declared(name):
        a = AFFECTS.get(name)
        P = registry.params()
        if name == "figure":
            return frozenset(P)
        return frozenset(k for k, p in P.items() if a and set(a) & set(p.affects))

    def _build(self, name, ch, tier, fine=False):
        if self.serial:
            with self.serial:
                return self._make(name, ch, tier, fine)
        return self._make(name, ch, tier, fine)

    def _make(self, name, ch, tier, fine=False):
        part = Part(name)
        ch = ch.twin()
        sh = ch.shape
        seen = ch.values.seen = set()
        opts = {"morphs": False, "posed": False, "texture_size": 1024, "toes": False, "bake": False, "hair_texture_size": 2048 if fine else 1024}
        sc = Scene(ch.name, tier, ch.skeleton(), meta={})
        try:
            if name == "figure":
                self._figure(part, ch)
            elif name == "being":
                sc = ch._scene(tier, character.FEATURES, **opts | {"bake": True, "texture_size": 2048 if tier <= 2 else 1024})
                ms = [m for m in sc.meshes if len(m.F)]
                part.items = [Item(m, name, ch) for m in ms]
                part.looks, part.images = _looks(sc, tier, ms)
                part.extra = {"thick": sc.thick}
            elif name == "body":
                tiers.add_body(ch, sc, tier, opts)
                part.items = [Item(m, name, ch) for m in sc.meshes]
            elif name in ("skin_head", "skin_body"):
                self._skin_part(part, name, ch, sc, tier, opts, fine)
            elif name == "shade":
                self._shade(part, ch)
            else:
                o = self.parts.get("outfit")
                if name == "hair" and o is not None:
                    sc.meta.update(o.extra.get("meta", {}))
                    sc.meshes += [i.mesh for i in o.items if i.name == (o.extra.get("meta", {}).get("headwear") or {}).get("mesh")]
                n0 = len(sc.meshes)
                if name == "nails" and tier >= 3:
                    tiers.add_body(ch, sc, tier, opts)
                    n0 = 1
                _run(name, ch, sc, tier, opts)
                ms = [m for m in sc.meshes[n0:] if len(m.F)]
                part.items = [Item(m, name, ch) for m in ms]
                part.looks, part.images = _looks(sc, tier, ms)
                if name == "outfit":
                    part.extra = {"thick": sc.thick, "hidden": None if sc.hidden is None else np.asarray(sc.hidden, bool), "meta": {k: v for k, v in sc.meta.items() if k == "headwear"}}
                    hw = sc.meta.get("headwear")
                    part.extra["hat"] = None if not hw else [hw.get("mode"), next((i.mesh.meta.get("item") for i in part.items if i.name == hw.get("mesh")), None)]
        finally:
            ch.values.seen = None
        old = self.parts.get(name)
        part.reads = seen | (old.reads if old is not None else set())
        if name == "hair":
            part.extra["tones"] = self.tones(ch).get("hair")
        if name not in ("body", "shade"):
            part.values = {k: dict.get(ch.values, k) for k in part.reads | self._declared(name)}
        part.shapeV = sh.V
        return part

    def _skin_part(self, part, name, ch, sc, tier, opts, fine):
        from .. import skin

        if self.painter is None:
            self.painter = Painter()
        head = name == "skin_head"
        size = min(FINE if fine else FACE_TEXTURE if head else BODY_TEXTURE, tiers.TEXTURE[tier])
        tiers.add_body(ch, sc, tier, opts)
        body = sc.meshes[0]
        V = body.V.copy()
        skin.apply(ch, sc, tier, opts | {"texture_size": size, "skin_skip": ("body",) if head else ("head",)})
        if tier >= 3:  # the coarse body needs a relief picture of the full one
            tiers.bake_normals(ch, sc, tier, {"texture_size": size})
            sc.materials.pop("skin_body" if head else "skin_head", None)
        part.looks, part.images = _looks(sc, tier, [types.SimpleNamespace(materials=[name], fmat=None, material=name, meta={}, role="body")])
        if head:
            fold = body.V - V
            with self.lock:
                b = self.parts.get("body")
                if b is not None and b.items and len(b.items[0].off) == len(fold):
                    it = b.items[0]
                    base = it.V0 - (it.bind @ b.shapeV).astype(np.float32) if b.shapeV is not None else it.off
                    it.off = base + fold.astype(np.float32)
        part.extra = {"tones": self.tones(ch).get("skin")}
        part.fine = fine or not head

    def _shade(self, part, ch):
        """Soft shade where skin and clothes are close together, one number per point."""
        b = model.base()
        i, d = _expr("jawOpen")
        V = ch.shape.V.astype(np.float64).copy()
        V[i] += .45 * d
        F = b.F[b.faces_of(*tiers.SKIN_PARTS)]
        with self.lock:
            cloth = [i for p in self.parts.values() if p.name == "outfit" for i in p.items]
            body = [i for p in self.parts.values() if p.name in ("body", "mouth", "nails") for i in p.items]
        P, T, n = [V], [F], len(V)
        for i in cloth:
            P.append(i.rest(ch, ch.shape.V).astype(np.float64)), T.append(geom.as_quads(np.asarray(i.mesh.F)) + n)
            n += len(i.V0)
        S = geom.Surface(np.concatenate(P), np.concatenate(T))
        ids = np.unique(b.F[b.faces_of("head", "body")])
        x = np.ones(b.nv, np.float32)
        x[ids] = tiers._soften(S.ambient_occlusion(V[ids], geom.vertex_normals(V, F)[ids], 40, .10, .0012), .12)
        out = {}
        for i in body:
            a = np.clip(i.bind @ x, 0, 1) if i.part == "body" else np.ones(len(i.V0), np.float32)
            out[i.name] = a
        for i, X in zip(cloth, P[1:]):
            out[i.name] = tiers._soften(S.ambient_occlusion(X, geom.vertex_normals(X, geom.as_quads(np.asarray(i.mesh.F))), 24, .10, .0025), .25)
        part.extra = {"ao": {k: np.round(np.asarray(a).clip(0, 1) * 255).astype(np.uint8) for k, a in out.items()}}

    def _figure(self, part, ch):
        ch2 = character.Character({"name": ch.name, "seed": ch.seed}, values=dict(ch.values))
        ch2._cache = ch._cache
        sc = ch2.scene(5)
        ps = sc.posed()
        part.looks, part.images = _looks(sc, 5, sc.meshes)
        for m in ps.meshes:
            m = copy.copy(m)
            m.bind, m.W = None, None
            it = Item.__new__(Item)
            it.name, it.role, it.part, it.mesh, it.V0, it.eye, it.ao, it.loose = m.name, m.role, "figure", m, np.asarray(m.V, np.float32), None, None, False
            part.items.append(it)
        part.extra = {"anchors": {k: [round(float(x), 4) for x in p] for k, p in sc.anchors.items()}}

    # ---- what the page asks for
    def live(self, params, final=False, label="Change", since=None):
        before = self.person
        diff, notes = self.change(params)
        if final:
            self.commit(label)
        ch = self.person
        if self.serial:
            with self.serial:
                ch.shape
        solved = before._cache.get("pose" if self._thick() is None else "pose_clothed")
        if not final and diff and solved is not None and before._posekey() == ch._posekey():
            ch.hold = before.hold or (ch._posekey(), solved[1])
        elif ch.hold is not None and not diff:
            ch.hold = None  # nothing moves any more: the complete pose
        return self.packet(ch, positions=True, since=since, more={"values": diff, "notes": notes, "undo": self.steps()})

    def news_for(self, have, rev, busy, wait=20.0):
        """Waits until a part is newer than what the page has, then sends it."""
        end = time.perf_counter() + wait
        with self.news:
            while not self.closed:
                new = [p for p in self.parts.values() if p.rev > int(have.get(p.name, 0))]
                b = WORDS.get(self.busy, self.busy)
                if new or b != busy or self.rev != rev and time.perf_counter() - self.touched > .3:
                    break
                left = end - time.perf_counter()
                if left <= 0:
                    break
                self.news.wait(min(left, .35 if self.rev != rev else left))
            ch = self.person
            sh = next((p for p in new if p.name == "shade" and "ao" in p.extra), None)
            new = [p for p in new if p is sh or p.name != "shade"]  # right after a change of tier there is no shade yet
            if sh is not None:
                for p in self.parts.values():
                    for i in p.items:
                        i.ao = sh.extra["ao"].get(i.name, i.ao)
                pk = Packet()
            new.sort(key=lambda p: p.rev)
        if not new:
            return self.packet(ch, positions=False, more={"idle": True, "undo": self.steps()})
        ao = None
        if sh is not None:
            new = [p for p in new if p is not sh]
        for p in new:
            self.pictures.update(p.images)
        with self.lock:
            live = {k for p in self.parts.values() for k in p.images} | {k for p in new for k in p.images}
        if len(self.pictures) > len(live) + 24:
            for k in [k for k in self.pictures if k not in live][:-24]:
                self.pictures.pop(k, None)
        body = self.packet(ch, new, more={"undo": self.steps()})
        if sh is None:
            return body
        n = struct.unpack("<I", body[:4])[0]  # put the shade behind the rest
        head, rest = json.loads(body[4:4 + n]), body[4 + n:]
        pk.blobs, pk.n = [rest], len(rest)
        head["shade"] = {"rev": sh.rev, "ao": {k: pk.put(a) for k, a in sh.extra["ao"].items()}}
        return pk.finish(head)

    def steps(self):
        with self.lock:
            return {"undo": [s[0] for s in self.past[-12:]], "redo": [s[0] for s in self.future[-12:]], "count": len(self.past)}

    def close(self):
        with self.news:
            self.closed = True
            self.news.notify_all()


def _visible(m, hidden):
    """Faces of the body that clothes do not cover (the same rule as tiers.hide_skin)."""
    if m.meta.get("lod"):
        R = tiers.reduced(m.meta["lod"])
        show = ~hidden
        keep = show[R["vertices"]][m.F].any(1)
        keep[R["tri"][show[R["inside"]]]] = True
        return keep
    cover = m.bind @ hidden.astype(np.float32)
    return ~np.all(cover[np.asarray(m.F)] > .999, 1)


_ = poses  # imported early so that the first pose does not wait for it
