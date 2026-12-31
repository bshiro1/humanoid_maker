"""Tier 5: a designed low-poly version of the character: one mesh, one material, one small texture.

`scene(ch, **opts)` is the whole job. `build(ch, scene, opts)` fills a scene that Character.scene has started. `little(ch)` is the character with
the proportions of the figure: give it to anything that needs joints or colliders of tier 5 (exporters, animation)."""
from __future__ import annotations

import contextlib

from ..scene import Scene
from . import little as _shape  # noqa: F401  loaded before the function `little` below, or the module would take its name later


@contextlib.contextmanager
def _steady(ch):
    """While a figure is made the shoes of the person are looked up once, not with every question about the shape."""
    if "_heel" in ch.__dict__:
        yield
        return
    h = ch._heel()
    ch.__dict__["_heel"] = lambda: h
    try:
        yield
    finally:
        ch.__dict__.pop("_heel", None)


def make(ch, opts=None):
    from .figure import Figure

    return Figure(ch, opts).build()


def little(ch):
    """The same person with the joints and proportions of the low-poly figure."""
    from .figure import Figure
    from .little import Little

    if isinstance(ch, Little):
        return ch
    return make(ch).little


def build(ch, scene, opts=None):
    """Adds the figure to a scene of tier 5. The caller poses real people; `_Scene` gives the small one its own pose and camera points."""
    with _steady(ch):
        f = make(ch, opts)
        f.finish(scene)
    scene.__dict__["_little"] = f.little
    scene.__class__ = _Scene
    return f


def crowd(ch, triangles=400, texture_size=256, **opts):
    """The version for crowds and great distances: no expressions, the face is painted, the same bones."""
    return scene(ch, triangles=triangles, texture_size=texture_size, **opts)


def scene(ch, **opts):
    """A finished scene, posed like the character unless posed=False."""
    ch = getattr(ch, "real", ch)
    with _steady(ch):
        sc = Scene(ch.name, 5, ch.skeleton(), meta={"spec": ch.spec(), "height_cm": round(ch.height_cm, 1)})
        f = make(ch, opts)
        f.finish(sc)
        if opts.get("posed", True):
            sc.pose, sc.expression = f.little.skinning(), ch.expression()
        sc.anchors = f.little.anchors(sc.pose)
    return sc


class _Scene(Scene):
    """Until the caller has set pose and camera points, both are taken from the little character. After that it is an ordinary Scene."""

    def __setattr__(self, k, x):
        me = self.__dict__.get("_little")
        if me is not None and k == "pose" and x is not None:
            x = me.skinning()
        if me is not None and k == "anchors":
            x = me.anchors(self.__dict__.get("pose"))
            del self.__dict__["_little"]
            self.__dict__[k] = x
            object.__setattr__(self, "__class__", Scene)
            return
        object.__setattr__(self, k, x)
