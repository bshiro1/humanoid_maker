"""Ties the small meshes of eyes and mouth to the base model. Same result as tiers.follow, but all expressions in one go."""
from __future__ import annotations

import functools

import numpy as np

from .. import model


@functools.lru_cache(maxsize=8)
def _moves(ids):
    """Names of the expressions that move any of these base vertices, and the moves as (n, 3 * names)."""
    b = model.base()
    i = np.frombuffer(ids, np.int64)
    E = b.expr.tocsr()[(i[:, None] * 3 + np.arange(3)).ravel()].tocsc()
    n = np.nonzero(np.diff(E.indptr))[0]
    return n, E[:, n].toarray().reshape(len(i), 3 * len(n)).astype(np.float32)


def follow(mesh, bind, morphs=True):
    b = model.base()
    mesh.bind = bind = bind.tocsr()
    mesh.W = (bind @ b.weights).tocsr()
    mesh.morphs = {}
    if morphs:
        ids = np.unique(bind.indices).astype(np.int64)
        n, D = _moves(ids.tobytes())
        M = (bind[:, ids] @ D).reshape(bind.shape[0], 3, len(n))
        big = np.abs(M).max(1) > 2e-6
        table = {b.expr_names[k]: (i.astype(np.int32), M[i, :, j].astype(np.float32)) for j, k in enumerate(n) for i in [np.nonzero(big[:, j])[0]]}
        nothing = (np.zeros(0, np.int32), np.zeros((0, 3), np.float32))
        mesh.morphs = {k: table.get(k, nothing) for k in b.expr_names}
    return mesh
