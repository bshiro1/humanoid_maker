"""Peoples and beings beyond humans: elves, orcs, lizardfolk, androids ...

    races.settle(values, asked)     a race only sets the defaults of ordinary controls; what somebody chose himself always wins
    shape(ch)                       forms of the skull, snout, ears and the swelling around horns, added by Character._shape
    apply(ch, scene, tier, opts)    scales, stone, glowing veins, panels ... in the finished skin pictures, then horns, ears, tails, metal parts

sculpt.py forms, skin.py surfaces, parts.py things that grow or are built on, races.py the table.
"""
from __future__ import annotations

import numpy as np


def shape(ch):
    """(nv, 3) metres on the average body, or None for ordinary people."""
    from . import sculpt

    v, out = ch.values, None
    for n in sculpt.FORMS:
        k = float(v.get("fantasy." + n, 0) or 0)
        if k:
            out = (0 if out is None else out) + np.float32(k) * sculpt.form(n, 1 - min(max(ch.face_sex, -.3), 1.3))
    from . import creature, hooves, parts, undead, water

    if hooves.worn(ch) != "none":
        out = (0 if out is None else out) + hooves.field()
    for more in (creature.calm(ch, water.calmer(v, undead.calmer(v, {n: v.get("fantasy." + n, 0) for n in ("beast_nose", *sculpt.JAWS)}))), parts.swelling(ch), parts.lower_canines(ch), parts.tusk_lips(ch), water.calm_ears(ch)):
        if more is not None:
            out = more if out is None else out + more
    return out


def apply(ch, scene, tier, opts):
    if tier >= 5:
        return
    try:
        from . import hooves, legends, manyeyes, panels, parts, skin, snakes, undead, wings
    except ImportError:
        return
    skin.apply(ch, scene, tier, opts)
    if tier <= 2 and ch.values["fantasy.skin"] != "none":
        _toes(ch, scene)
    undead.apply(ch, scene, tier, opts)
    legends.apply(ch, scene, tier, opts)
    parts.apply(ch, scene, tier, opts)
    if snakes.wanted(ch.values):
        snakes.apply(ch, scene, tier, opts)
    hooves.apply(ch, scene, tier, opts)
    manyeyes.apply(ch, scene, tier, opts)
    wings.apply(ch, scene, tier, opts)
    panels.apply(ch, scene, tier, opts)


def _toes(ch, scene):
    """The separate toes (hm/nails) took their colours from the foot before it had fur or scales: they take them again"""
    from .. import nails
    from ..nails import feet

    m = next((m for m in scene.meshes if m.role == "body" and not m.meta.get("lod")), None)
    x, y, s = feet.CORNER[1]
    if m is None or m.uv is None or not ((m.uv[:, 0] > x) & (m.uv[:, 0] < x + s) & (m.uv[:, 1] > y) & (m.uv[:, 1] < y + s)).any():
        return  # tiers and scenes without separate toes
    V, sex = nails.body_points(ch), round(float(ch.sex), 2)
    feet.pictures(ch, scene, {side: feet.points(V, sex, side) for side in (1, -1)})


def finish(ch, scene, tier, opts):
    """After clothes and hair: fur grows only where nothing covers it"""
    if tier >= 5:
        return
    from . import fur, halfskull, machines, panels

    if machines.finish(ch, scene, tier, opts):  # a whole machine: nothing of the person is left
        return
    if ch.values.get("beak.style", "none") != "none":  # a bird has no teeth: they showed as white specks beside the beak
        scene.meshes[:] = [m for m in scene.meshes if m.name not in ("teeth", "gums", "teeth_upper", "teeth_lower")]
    panels.clear_hair(ch, scene)
    panels.stray_locks(ch, scene)
    halfskull.finish(ch, scene, tier, opts)
    fur.apply(ch, scene, tier, opts)
