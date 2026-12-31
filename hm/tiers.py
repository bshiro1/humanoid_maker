"""Body meshes for the five quality tiers. Tier 1 and 2 use the scanned topology; 3 to 5 use reduced versions bound to it.

The reduced versions come from tools/build_lods.py (data/base/lods.npz). They are the same for everybody: a sparse matrix places
their vertices, so bones, expressions and uvs are shared by all tiers and a new character costs a few milliseconds.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from . import geom, model
from .scene import Material, Mesh

NAMES = {1: "cinematic", 2: "realistic", 3: "semi-realistic", 4: "medium", 5: "low poly"}
SKIN_PARTS = ("head", "body", "mouth")
INFLUENCES = {1: 8, 2: 4, 3: 4, 4: 4, 5: 4}  # bones per vertex
TEXTURE = {1: 8192, 2: 4096, 3: 2048, 4: 1024, 5: 512}  # default skin texture size, opts["texture_size"] overrides it


def compact_mesh(V, F, uv, uvF):
    """Drop vertices and uvs nobody uses. Returns V, F, uv, uvF, kept vertex ids."""
    k = np.unique(F)
    m = np.full(len(V), -1, np.int64)
    m[k] = np.arange(len(k))
    ku = np.unique(uvF)
    mu = np.full(len(uv), -1, np.int64)
    mu[ku] = np.arange(len(ku))
    return V[k], m[F].astype(np.int32), uv[ku], mu[uvF].astype(np.int32), k


def morph_table(S, keep=None, names=None):
    """Expression shapes on another vertex set. S (sparse, points x base vertices) maps base vertices to it, or None."""
    b = model.base()
    out = {}
    for i, n in enumerate(b.expr_names):
        if names is not None and n not in names:
            continue
        d = b.expr[:, i].toarray().reshape(-1, 3)
        if S is not None:
            d = S @ d
        if keep is not None:
            d = d[keep]
        idx = np.nonzero(np.abs(d).max(1) > 2e-6)[0]
        out[n] = (idx.astype(np.int32), d[idx].astype(np.float32))
    return out


def stick(points, V=None, spread=0.0):
    """Tie free points to the skin: sparse (points x base vertices), rows sum to 1.

    spread = 0 uses the closest triangle. spread > 0 (metres) averages over the skin within about that distance, for loose
    things that should not copy every wrinkle. V: the unposed body the points were made on (default: the base model)."""
    b = model.base()
    V = b.V if V is None else V
    P = np.asarray(points, np.float64)
    skin = b.faces_of("head", "body", "mouth")
    surf = geom.Surface(V, b.F[skin])
    tri, bary, dist, _ = surf.closest(P)
    T = geom.transfer_matrix(tri, bary, surf.T, b.nv).tocsr()
    if spread > 0:
        from scipy.spatial import cKDTree

        ids = np.unique(b.F[skin])
        d, j = cKDTree(V[ids]).query(P, k=48)
        w = np.exp(-.5 * ((d - d[:, :1]) / spread) ** 2) + 1e-12
        w /= w.sum(1, keepdims=True)
        T = sp.csr_matrix((w.ravel(), ids[j].ravel(), np.arange(0, w.size + 1, 48)), shape=(len(P), b.nv))
    return T.astype(np.float32)


def follow(mesh, bind, morphs=True):
    """Give a mesh the bones and the expressions of the skin it is tied to. bind comes from `stick`."""
    mesh.bind = bind.tocsr()
    mesh.W = (mesh.bind @ model.base().weights).tocsr()
    mesh.morphs = morph_table(mesh.bind) if morphs else {}
    return mesh


@functools.lru_cache(maxsize=None)
def reduced(tier, part="skin"):
    """The stored low topology for tier 3 or 4. part: skin (head, body and mouth), teeth, gums or tongue.

    dict: vertices (base ids), F (m, 4), uv, uvF, part (per face), fit (sparse, reduced x base vertices: places the points),
    W (n x 88, at most 4 bones), inside + tri (skin only: base vertex -> the reduced triangle it lies in)."""
    b = model.base()
    z = _lods()
    k = f"{part}{tier}_"
    vid = z[k + "vertices"].astype(np.int64)
    n = len(vid)
    if k + "fit_data" in z:
        fit = sp.csr_matrix((z[k + "fit_data"], z[k + "fit_indices"], z[k + "fit_indptr"]), shape=(n, b.nv))
    else:
        fit = sp.csr_matrix((np.ones(n, np.float32), vid, np.arange(n + 1)), shape=(n, b.nv))
    out = dict(vertices=vid, F=geom.as_quads(z[k + "F"].astype(np.int32)), uv=b.uv[z[k + "uvs"].astype(np.int64)], uvF=geom.as_quads(z[k + "uvF"].astype(np.int32)), part=z[k + "part"].astype(np.int64),
               fit=fit, W=limit_influences(b.weights[vid], 4))
    if part == "skin":
        out |= dict(inside=z[k + "inside"].astype(np.int64), tri=z[k + "tri"].astype(np.int64))
    return out


@functools.lru_cache(maxsize=1)
def _lods():
    z = np.load(model.base().dir / "lods.npz")
    return {k: z[k] for k in z.files}


def top_weights(W, n):
    """The n strongest bones of every row: ids (rows, n) and weights (rows, n) that sum to 1, strongest first."""
    W = W.tocsr()
    rows, cnt = W.shape[0], np.diff(W.indptr)
    k = max(int(cnt.max()) if rows else 0, n)
    at = np.arange(k)[None] < cnt[:, None]
    w, j = np.zeros((rows, k), np.float64), np.zeros((rows, k), np.int64)
    w[at], j[at] = np.maximum(W.data, 0), W.indices
    o = np.argsort(-w, axis=1, kind="stable")[:, :n]
    w, j = np.take_along_axis(w, o, 1), np.take_along_axis(j, o, 1)
    s = w.sum(1, keepdims=True)
    w = np.divide(w, s, out=np.zeros_like(w), where=s > 1e-12)
    j[w <= 0] = 0
    return j, w


def limit_influences(W, n=4):
    """Keep the n strongest bones per vertex, rows still sum to 1."""
    j, w = top_weights(W, n)
    r = np.repeat(np.arange(len(w)), n)
    k = w.ravel() > 0
    return sp.csr_matrix((w.ravel()[k].astype(np.float32), (r[k], j.ravel()[k])), shape=W.shape)


def hide_skin(scene):
    """Remove body faces that clothes cover completely (scene.hidden), so nothing pokes through."""
    if scene.hidden is None or not np.any(scene.hidden):
        return
    for m in scene.meshes:
        if m.role != "body" or m.bind is None:
            continue
        if scene.sink is not None:
            m.V = (np.asarray(m.V) + m.bind @ scene.sink).astype(np.float32)
        if m.meta.get("lod"):  # a big triangle may only go when all the skin it stands for is covered
            R = reduced(m.meta["lod"])
            show = ~np.asarray(scene.hidden, bool)
            keep = show[R["vertices"]][m.F].any(1)
            keep[R["tri"][show[R["inside"]]]] = True
        else:
            cover = m.bind @ scene.hidden.astype(np.float32)
            keep = ~np.all(cover[m.F] > .999, 1)
        m.F, m.uvF = m.F[keep], m.uvF[keep]
        if m.fmat is not None:
            m.fmat = m.fmat[keep]


def part_mesh(ch, name, role, parts, materials, level=0, morphs=True, lod=None):
    """One mesh made of the given parts of the scanned model at a subdivision level.
    lod=3 or 4 takes the stored low topology instead (skin parts together, or teeth, gums, tongue on their own)."""
    b = model.base()
    if lod:
        return _reduced_mesh(ch, name, role, parts, materials, lod, morphs)
    L = b.level(level)
    S = L["S"]
    ids = [b.part_names.index(p) for p in parts]
    sel = np.isin(L["part"], ids)
    V = ch.shape.V if S is None else (S @ ch.shape.V.astype(np.float64)).astype(np.float32)
    v, f, uv, uvf, keep = compact_mesh(V, L["faces"][sel], L["uv"], L["uv_faces"][sel])
    W = b.weights if S is None else (S @ b.weights).tocsr()
    bind = (sp.identity(b.nv, format="csr", dtype=np.float32) if S is None else S.tocsr())[keep]
    fm = None
    mats = materials
    if not isinstance(materials, str):
        p = L["part"][sel]
        fm = np.zeros(len(p), np.int32)
        for i, q in enumerate(ids):
            fm[p == q] = min(i, len(materials) - 1)
    m = Mesh(name, role, v, f, uv, uvf, mats, W[keep].tocsr(), morph_table(S, keep) if morphs else {}, fmat=fm, bind=bind)
    m.meta["level"] = level
    return m


def _reduced_mesh(ch, name, role, parts, materials, lod, morphs=True):
    b = model.base()
    R = reduced(lod, "skin" if set(parts) <= set(SKIN_PARTS) else parts[0])
    V = (R["fit"] @ ch.shape.V.astype(np.float64)).astype(np.float32)
    ids = [b.part_names.index(p) for p in parts]
    fm = None
    if not isinstance(materials, str):
        fm = np.zeros(len(R["part"]), np.int32)
        for i, q in enumerate(ids):
            fm[R["part"] == q] = min(i, len(materials) - 1)
    m = Mesh(name, role, V, R["F"].copy(), R["uv"], R["uvF"].copy(), materials, R["W"].copy(), morph_table(R["fit"]) if morphs else {}, fmat=fm, bind=R["fit"])
    m.meta["lod"] = lod
    return m


def add_body(ch, scene, tier, opts):
    morphs = opts.get("morphs", True)
    if tier >= 3 and not opts.get("full_body"):
        m = part_mesh(ch, "body", "body", SKIN_PARTS, ["skin_head", "skin_body", "mouth"], morphs=morphs, lod=min(int(tier), 4))
        for s, i in _lid_faces(m.meta["lod"]).items():
            clear_eye(m.V, m.F[i], ch.shape.eye[s])
    else:
        m = part_mesh(ch, "body", "body", SKIN_PARTS, ["skin_head", "skin_body", "mouth"], int(opts.get("subdiv", 1 if tier == 1 else 0)) if tier <= 2 else 0, morphs=morphs)
        if tier == 2:  # Blender only: light scattering in the skin draws the edges of coarse faces. Exported meshes stay as they are
            m.meta["render_subdiv"] = 1
    scene.add_mesh(m)


# ---------------------------------------------------------------- eyelids on coarse meshes
@functools.lru_cache(maxsize=None)
def _lid_faces(tier):
    """Triangles of a reduced body that rest on each eyeball (without the socket lining, which runs through the ball)."""
    b, R = model.base(), reduced(tier)
    out = {}
    for s, n in (("l", "left_eye"), ("r", "right_eye")):
        c, r = model.fit_sphere(b.V[b.group(n) & b.group("scleras")])
        d = np.linalg.norm(b.V - c, axis=1)
        near = (d > r * .985) & (d < r + .006) & (b.V[:, 2] > c[2] + .001)
        out[s] = np.nonzero(near[R["vertices"]][R["F"][:, :3]].all(1))[0]
    return out


_GRID = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6.0


def clear_eye(V, F, eye, margin=.00025, rounds=6):
    """Move lid vertices outward (in place) until the flat triangles between them no longer cut through the eyeball."""
    c, r = np.asarray(eye[0], np.float64), eye[1]
    T = np.asarray(F)[:, :3]
    for _ in range(rounds):
        q = np.einsum("gk,tkd->tgd", _GRID, V[T].astype(np.float64)) - c
        d = np.linalg.norm(q, axis=2)
        need = model.eye_radius(q[..., 2] / np.maximum(d, 1e-9), r) + margin - d
        need[(need > .002) | (need < 1e-6)] = 0  # anything deeper is not a lid
        if need.max() <= 1e-5:
            break
        push = np.zeros(len(V))
        for k in range(3):  # each corner answers for the samples it is close to
            np.maximum.at(push, T[:, k], (need * np.minimum(1.35 * _GRID[None, :, k] + .15, 1) * (_GRID[None, :, k] > 0)).max(1))
        i = np.nonzero(push)[0]
        u = V[i] - c
        V[i] += (u / np.linalg.norm(u, axis=1, keepdims=True) * push[i, None]).astype(V.dtype)
    return V


def lid_shapes(ch):
    """{expression: (n, 3) extra move of the base vertices} so that eyelids slide over this character's eyeballs instead of through them.

    Pictures get this correction for the exact expression they show (Character._follow_expression). A game only adds blend shapes, so it
    has to be inside the shapes: the same contact, solved for each shape at full strength, without what is already so at rest."""
    from . import poses, sculpt

    def make():
        b, sh = model.base(), ch.shape
        look = lambda x, y: model.axis_angle(np.array([[-poses.GAZE_Y * y, poses.GAZE_X * x, 0.0]]))[0] @ np.array([0, 0, 1.0])
        contact = lambda X, g=None: (model.rest_lids(X.copy(), sh.eye, g and {"l": g[0], "r": g[0]}, b=b) - X).astype(np.float64)
        zone = [(idx, *sh.eye[s]) for s, (idx, _) in model._lid_zone(b).items()]
        real = np.zeros(b.nv)  # 0 for socket lining that lies inside the eyeball anyway, 1 for real lids
        for idx, c, r in zone:
            real[idx] = np.clip((np.linalg.norm(sh.V[idx] - c, axis=1) - r + .0012) / .0008, 0, 1)
        rest, out, more = np.linalg.norm(contact(sh.V), axis=1), {}, ch.lid_moves()
        for i, n in enumerate(b.expr_names):
            d = b.expr[:, i].toarray().reshape(-1, 3)
            x = {"eyeLookOutLeft": 1, "eyeLookInRight": 1, "eyeLookInLeft": -1, "eyeLookOutRight": -1}.get(n, 0)
            y = 1 if n.startswith("eyeLookUp") else -1 if n.startswith("eyeLookDown") else 0
            if not (x or y) and max(np.abs(d[z[0]]).max() for z in zone) < 1e-4:
                continue
            e = np.zeros((b.nv, 3))
            if n in more:  # lids of this person meet, and the fold opens
                e[more[n][0]] = more[n][1]
            m = contact(sh.V + (d + e).astype(np.float32), [look(x, y)])
            far = np.linalg.norm(m, axis=1)
            m *= (real * np.maximum(far - rest, 0) / np.maximum(far, 1e-12))[:, None]
            m += e
            if np.abs(m).max() > 2e-6:
                out[n] = m
        for i, n in enumerate(b.expr_names):  # the gums stay inside the face
            if n[:4] in sculpt.CALM_MOUTH or n[:6] == "tongue":
                continue
            Y = sh.V + b.expr[:, i].toarray().reshape(-1, 3).astype(np.float32)
            m = sculpt.cushion(Y.copy(), sh.V, float("Roll" in n)) - Y
            if np.abs(m).max() > 2e-5:
                out[n] = out.get(n, 0) + m
        return out

    return ch.cached("lid_shapes", make, id(ch.shape))


def fit_lids(ch, scene, meshes=None):
    """Bake `lid_shapes` into the expressions of everything that follows the skin, and keep coarse lids clear of the eyeball."""
    fix = lid_shapes(ch)
    for m in scene.meshes if meshes is None else meshes:
        if m.bind is None or not m.morphs:
            continue
        coarse = _lid_faces(m.meta["lod"]) if m.role == "body" and m.meta.get("lod") else {}
        if coarse:
            full = reduced(m.meta["lod"])["F"]  # not m.F: faces under clothes may be gone
        for n, c in fix.items():
            if n not in m.morphs:
                continue
            i, d = m.morphs[n]
            D = np.zeros((len(m.V), 3))
            D[i] = d
            D += m.bind @ c
            for s, f in coarse.items():
                for w, gap in ((1.0, .0002), (.5, -.0003)):
                    X = m.V + w * D
                    Y = clear_eye(X.copy(), full[f], ch.shape.eye[s], gap, 4)
                    D += (Y - X) / w
            i = np.nonzero(np.abs(D).max(1) > 2e-6)[0]
            m.morphs[n] = (i.astype(np.int32), D[i].astype(np.float32))


# ---------------------------------------------------------------- after all modules have run
def _skin_material(scene, name):
    if name not in scene.materials:  # the skin module is missing: plain skin, as Character.scene would make it
        scene.add_material(Material(name, "skin", (0.45, 0.29, 0.22)))
    return scene.materials[name]


def _high_surface(ch):
    """The finely subdivided skin with its normals, split into head and body. Kept until the shape changes."""
    from . import bake

    def make():
        b = model.base()
        L = b.level(1)
        V = L["S"] @ ch.shape.V.astype(np.float64)
        skin = np.isin(L["part"], [b.part_names.index(p) for p in SKIN_PARTS])
        N = geom.vertex_normals(V, L["faces"][skin])
        out = {}
        for p in ("head", "body"):
            s = L["part"] == b.part_names.index(p)
            out[p] = bake.Corners(V, L["faces"][s], L["uv"], L["uv_faces"][s], N)
        return out

    return ch.cached("tiers_high", make, id(ch.shape))


def bake_normals(ch, scene, tier, opts):
    """Give the reduced body the look of the full one: a normal map per skin material, made for this mesh's own tangents."""
    from . import bake

    for m in scene.meshes:
        if m.role != "body" or not m.meta.get("lod") or m.fmat is None:
            continue
        N = bake.smooth_normals(m.V, m.F)
        for i, name in enumerate(m.materials):
            part = {"skin_head": "head", "skin_body": "body"}.get(name)
            f = m.fmat == i
            if part is None or not f.any():
                continue
            mat = _skin_material(scene, name)
            old = scene.textures.get(mat.maps.get("normal"))
            size = int(opts.get("texture_size") or (max(old.data.shape[:2]) if old is not None else TEXTURE[min(tier, 5)]))
            low = bake.Corners(m.V, m.F[f], m.uv, m.uvF[f], N)
            img, _ = bake.rebase_normals(_high_surface(ch)[part], low, size, None if old is None else old.data, mat.params.pop("normal_strength", 1.0))
            mat.maps["normal"] = scene.add_texture(f"{name}_normal", img, "data")


LOOSE = ("hair", "eye", "cornea", "tear", "lash", "teeth", "gums", "tongue", "body")  # not solid enough, or already part of the skin, to darken it
AJAR = .45  # the jaw is half open while shade is measured: a closed mouth would come out pitch black


def _soften(x, floor=.25):
    x = np.maximum(x, ((x * .586 - 1.516) * x + 1.930) * x)  # light that skin throws back into its own folds
    return np.clip(floor + (1 - floor) * x, 0, 1)


def occlusion(ch, scene, size=1024, reach=.10, rays=48):
    """Soft shade in eye sockets, ears, mouth, between fingers and under collars, as the "occlusion" map of the materials.

    For game files: engines dim their ambient light and reflections with it. Pictures from Blender trace real light and do not need it."""
    from . import bake

    b = model.base()
    V = ch.shape.V.astype(np.float64) + AJAR * b.expr[:, b.expr_names.index("jawOpen")].toarray().reshape(-1, 3)
    F = b.F[b.faces_of(*SKIN_PARTS)]
    solid = [m for m in scene.meshes if not m.role.startswith(LOOSE) and not m.name.startswith(LOOSE) and len(m.F)]
    key = (id(ch.shape), size, reach, tuple((m.name, len(m.V), float(np.asarray(m.V).sum())) for m in solid))

    def make():
        ids = np.unique(b.F[b.faces_of("head", "body")])
        P, T, k = [V], [F], len(V)
        for m in solid:
            P.append(np.asarray(m.V, np.float64)), T.append(geom.as_quads(m.F) + k)
            k += len(m.V)
        x = np.ones(b.nv, np.float32)
        x[ids] = _soften(geom.Surface(np.concatenate(P), np.concatenate(T)).ambient_occlusion(V[ids], geom.vertex_normals(V, F)[ids], rays, reach, .0012))
        out = {}
        for part in ("head", "body"):
            f = b.faces_of(part)
            img, mask = bake.paint(x, b.F[f], b.uv, b.uv_faces[f], size)
            out[part] = np.round(bake.pad(img[..., None], mask)[..., 0].clip(0, 1) * 255).astype(np.uint8)
        return out

    maps = ch.cached("occlusion", make, key)
    for m in scene.meshes:
        for name in m.materials if m.role == "body" else ():
            part = {"skin_head": "head", "skin_body": "body"}.get(name)
            if part:
                _skin_material(scene, name).maps.setdefault("occlusion", scene.add_texture(f"{name}_occlusion", maps[part], "data"))
    _mouth_occlusion(scene, rays)


def _mouth_occlusion(scene, rays, reach=.07):
    """The same for the lining of the mouth, teeth, gums and tongue, without which a talking mouth glows in the dark."""
    from . import bake

    body = next((m for m in scene.meshes if m.role == "body"), None)
    inner = [m for m in scene.meshes if m.role in ("teeth", "gums", "tongue") and len(m.F)]
    if body is None or not (inner or "mouth" in scene.materials):
        return

    def ajar(m):
        X = np.asarray(m.V, np.float64).copy()
        if "jawOpen" in m.morphs:
            i, d = m.morphs["jawOpen"]
            X[i] += AJAR * d
        return X

    P, T, k = [], [], 0
    for m in [body] + inner:
        X = ajar(m)
        P.append(X), T.append(geom.as_quads(m.F) + k)
        k += len(X)
    around = geom.Surface(np.concatenate(P), np.concatenate(T))
    front = max((float(np.quantile(X[:, 2], .98)) for m, X in zip(inner, P[1:]) if m.role == "teeth"), default=0.0)
    lining = np.isin(np.arange(len(T[0])), np.nonzero(np.asarray(body.fmat) == body.materials.index("mouth"))[0]) if "mouth" in body.materials and body.fmat is not None else np.zeros(len(T[0]), bool)
    lining &= P[0][T[0]].mean(1)[:, 2] < front - .03  # not the inside of the lips
    bare = geom.Surface(np.concatenate(P), np.concatenate([T[0][lining], *T[1:]])) if inner else None  # the same mouth when a smile has drawn the lips away
    todo = {}  # material -> [(values, faces, uv, uv faces)]
    for m, X in zip([body] + inner, P):
        for i, n in enumerate(m.materials):
            mat = scene.materials.get(n)
            f = m.F if m.fmat is None or isinstance(m.material, str) else m.F[m.fmat == i]
            fu = m.uvF if m.fmat is None or isinstance(m.material, str) else m.uvF[m.fmat == i]
            if mat is None or not len(f) or (m is body and n != "mouth") or "occlusion" in mat.maps or "orm" in mat.maps:
                continue
            ids = np.unique(f)
            x = np.ones(len(X), np.float32)
            x[ids] = _soften(around.ambient_occlusion(X[ids], geom.vertex_normals(X, m.F)[ids], rays, reach, .0008), .04)
            if m.role in ("teeth", "gums"):  # behind closed lips the front teeth are as dark as the throat, and stood in a smile like grey stones: they count as uncovered, those farther back less and less
                w = np.clip((X[ids, 2] - front + .034) / .026, 0, 1)
                x[ids] = np.maximum(x[ids], (.92 if m.role == "teeth" else .7) * w * _soften(bare.ambient_occlusion(X[ids], geom.vertex_normals(X, m.F)[ids], rays, reach, .0008), .04))
            todo.setdefault(n, []).append((x, f, m.uv, fu))
    for n, parts in todo.items():
        mat = scene.materials[n]
        big = max([max(scene.textures[t].data.shape[:2]) for t in mat.maps.values() if t in scene.textures] or [256])
        size = int(np.clip(big, 128, 512))
        img, mask = np.ones((size, size), np.float32), np.zeros((size, size), bool)
        for x, f, uv, fu in parts:
            a, k = bake.paint(x, f, uv, fu, size)
            img[k], mask = a[k], mask | k
        mat.maps["occlusion"] = scene.add_texture(f"{n}_occlusion", np.round(bake.pad(img[..., None], mask)[..., 0].clip(0, 1) * 255).astype(np.uint8), "data")


def finish(ch, scene, tier, opts):
    """Called by Character.scene after every module has run, before pose and expression."""
    hide_skin(scene)
    if tier in (3, 4) and opts.get("bake", True):
        bake_normals(ch, scene, tier, opts)
    if not opts.get("posed", True) and opts.get("morphs", True):
        fit_lids(ch, scene)
