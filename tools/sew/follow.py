"""Inner folds, parts that lie on top (pockets, plackets) and solid parts (buttons) follow the cloth they belong to when hm/outfit/fit.py moves a garment.

item.followers() writes two arrays into mesh.npz: lead (for every point the point it follows, the outside follows itself) and pull (points that touch the layer below first and take the
outside along). hm/outfit/fit.py should use them itself, see docs/notes/sew.md; until it does, install() adds it for the tools of this folder."""
import inspect

import numpy as np


def mover(item, other=None):
    """The function solid_mean() of fit.py should return for a sewn garment."""
    lead = item.mesh.get("lead")
    if lead is None or item.moves != "cloth":
        return other
    lead, pull = np.asarray(lead), np.nonzero(np.asarray(item.mesh["pull"]).astype(bool))[0]

    def move(u):
        u = u.copy()
        if len(pull):
            to, n = lead[pull], np.linalg.norm(u[pull], axis=1)
            o = np.argsort(n)
            o = o[n[o] > np.linalg.norm(u[to[o]], axis=1)]
            u[to[o]] = u[pull[o]]
        return u[lead]

    return move


def outwards(P, body_normals, other):
    """What outward() of fit.py should return for a sewn garment: the outside is known, it need not be guessed from the skin (which points down between the legs)."""
    lead = P.item.mesh.get("lead")
    return other(P, body_normals) if lead is None or P.item.moves != "cloth" else P.normals[lead]


def edges(P, body_normals, other):
    """What rims() of fit.py should return for a sewn garment: open edges and the round of folded hems, seen from the cloth itself."""
    lead = P.item.mesh.get("lead")
    if lead is None or P.item.moves != "cloth":
        return other(P, body_normals)
    return ((np.abs(np.einsum("nd,nd->n", P.normals, P.normals[lead])) < .5) | P.item.border).astype(np.float64)


def install():
    from hm.outfit import fit

    if 'mesh["lead"]' in inspect.getsource(fit):  # fit.py knows the rule itself since 23 December: a second round would move everything twice
        return False
    # squeeze(): a T-shirt hangs up to 7 cm in front of the hem band of a hoodie; it must be found there and pressed under it
    src = inspect.getsource(fit.squeeze)
    if "else .04)" in src:
        exec(src.replace("else .04)", "else .09)").replace("over.V.min(0) - .02", "over.V.min(0) - .09").replace("over.V.max(0) + .02", "over.V.max(0) + .09").replace("h + clear, 0, .06)", "h + clear, 0, .09)").replace("for r in range(4)", "for r in range(6)"), fit.__dict__)

    if "lead" not in inspect.getsource(fit.outward) and not getattr(fit.outward, "follows", False):
        old_out = fit.outward
        fit.outward = lambda P, n: outwards(P, n, old_out)
        fit.outward.follows = True
    if "lead" not in inspect.getsource(fit.rims) and not getattr(fit.rims, "follows", False):
        old_rims = fit.rims
        fit.rims = lambda P, n: edges(P, n, old_rims)
        fit.rims.follows = True

    if "lead" in inspect.getsource(fit.solid_mean) or getattr(fit.solid_mean, "follows", False):
        return False
    old = fit.solid_mean
    fit.solid_mean = lambda item: mover(item, old(item))
    fit.solid_mean.follows = True
    return True
