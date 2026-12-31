"""Heads of bears, rabbits, horses, pigs, rhinos, goats, sheep, deer, mice and apes: tables for beasts.bend(), made by rule.

Every table starts from the places of the wolf's table. How far a place travels forward on a wolf (m: 0 at the cheeks .. 1 at the front of the lips)
says how far it travels here; the rule then lays the bridge from the root of the nose to the nose pad, the lips and the chin below it.

    dy, dz      how far the nose pad travels down (-) and forward, in centimetres        back     how far the lips stay behind the pad
    lift        the bridge bends up (sheep, rabbit) or in (pig, bear)                     hump     (where, how high): the bump that carries a rhino's horn
    top, side   width of the bridge at its root and at the front, the same for the lips   tall     how deep the jaws are
    chin        how far the chin goes along                                               corner   the same for the corners of the mouth: factor, more
    skull       flat crown (1 as with a wolf), width of the skull; back_of: a smaller back  own      single places: where on the human head -> where here
    holes, aside            size of the nostrils of a nose without a pad, and how far they turn to the sides
    dome, thin              the crown smoothed to one sweep (0 .. 1); no lips but a line
    wide, low, high, flat   the pad: width of its upper and lower half, height, 0 .. 1 how much it is a flat disc
"""
from __future__ import annotations

import numpy as np

_CROWN = {(0, 171.6, 2.0): (0, 169.5, .9), (0, 170.5, 7.0): (0, 168.7, 5.2), (0, 169.5, -4.0): (0, 166.9, -3.5), (4.6, 170.0, 2.0): (4.2, 167.9, .9), (4.6, 168.6, 7.0): (4.1, 166.7, 5.2), (7.3, 166.0, 3.0): (6.7, 163.5, 2.3), (0, 168.5, 11.3): (0, 167.0, 8.8)}  # low, but round
_TOP = {(0, 171.6, 2.0), (0, 170.5, 7.0), (0, 168.5, 11.3), (0, 165.5, 13.0), (0, 169.5, -4.0), (3.2, 166.0, 11.9), (4.6, 170.0, 2.0), (4.6, 168.6, 7.0), (7.3, 166.0, 3.0), (7.8, 162.0, 3.0), (5.5, 163.0, 11.4)}

HEADS = {
    "bear": dict(dy=-.55, dz=3.9, back=.45, lift=-.30, top=(1.30, 1.40), side=(1.22, 1.30), tall=1.14, chin=1.05, corner=(1.0, 0), skull=(1.0, 1.13), back_of=1.0, wide=1.22, low=1.0, high=1.0, eyes=dict(turn=9, tilt=-2, shift=(.05, .10, -.40)),
                 own={(7.2, 158.0, 8.0): (8.3, 157.5, 7.2), (6.6, 154.0, 8.0): (7.9, 153.3, 7.0), (5.8, 156.5, 11.1): (6.4, 156.0, 10.2), (4.6, 151.2, 11.0): (5.3, 150.7, 10.6)}),
    "rabbit": dict(dy=-.55, dz=2.0, back=.50, lift=.55, top=(1.05, .95), side=(1.15, 1.35), tall=1.08, chin=.80, corner=(.9, 0), skull=(.80, .90), back_of=1.4, wide=.66, low=.40, high=.62, eyes=dict(turn=27, tilt=0, shift=(1.05, .30, -1.15)),
                   own={(7.2, 158.0, 8.0): (6.9, 157.3, 7.6), (6.6, 154.0, 8.0): (6.6, 153.6, 7.6), (0, 149.1, 13.5): (0, 150.3, 13.6), (0, 153.4, 14.5): (0, 153.75, 16.0)}),
    "horse": dict(dy=-4.7, dz=7.6, back=.55, lift=.12, top=(1.18, 1.22), side=(1.10, 1.30), tall=1.0, chin=1.35, corner=(1.7, .08), skull=(.95, .88), back_of=1.5, holes=(1.5, 2.0, 1.6), aside=.35, wide=1.75, low=1.50, high=1.45, eyes=dict(turn=34, tilt=-9, shift=(1.05, .10, -1.10)),
                  own={(7.2, 158.0, 8.0): (6.7, 156.6, 7.4), (6.6, 154.0, 8.0): (6.2, 151.8, 7.8), (5.8, 156.5, 11.1): (5.0, 155.4, 11.6), (4.6, 151.2, 11.0): (4.6, 148.4, 11.4), (3.4, 148.9, 9.6): (3.0, 146.3, 9.8)}),
    "pig": dict(dy=-1.0, dz=5.0, back=1.45, lift=-.60, top=(1.25, 1.18), side=(1.20, 1.10), tall=.92, chin=.50, corner=(.62, 0), skull=(1.05, 1.06), back_of=1.7, dome=1.0, thin=1, wide=1.72, low=1.62, high=1.62, flat=.80, holes=(1.5, 1.7, 1.2), eyes=dict(turn=16, tilt=3, shift=(.38, .10, -.40)),
                own={(7.2, 158.0, 8.0): (8.0, 156.8, 7.4), (6.6, 154.0, 8.0): (8.0, 152.4, 7.4), (5.8, 156.5, 11.1): (6.3, 155.6, 10.6), (4.6, 151.2, 11.0): (5.5, 149.9, 11.0), (3.4, 148.9, 9.6): (4.2, 147.6, 9.6)}),
    "rhino": dict(dy=-3.7, dz=6.3, back=.15, lift=-.30, hump=(.74, 1.15), top=(1.45, 1.75), side=(1.35, 1.75), tall=1.12, chin=1.30, corner=(1.35, .05), skull=(1.25, 1.02), back_of=1.5, dome=1.0, holes=(1.4, 1.5, 1.6), aside=.40, wide=2.25, low=2.05, high=1.05, eyes=dict(turn=33, tilt=-5, shift=(1.00, -.45, -.85)),
                  own={(7.2, 158.0, 8.0): (7.4, 156.4, 7.4), (6.6, 154.0, 8.0): (7.3, 151.6, 7.6), (5.8, 156.5, 11.1): (5.9, 155.0, 11.2), (4.6, 151.2, 11.0): (5.3, 148.8, 11.2)}),
    "goat": dict(dy=-3.0, dz=5.7, back=.30, lift=.10, top=(1.10, 1.02), side=(1.0, 1.12), tall=.96, chin=1.12, corner=(1.4, .04), skull=(1.05, .90), back_of=1.5, holes=(1.2, 1.35, 1.4), aside=.12, wide=1.42, low=1.10, high=.98, eyes=dict(turn=33, tilt=-7, shift=(1.00, .22, -1.05)),
                 own={(7.2, 158.0, 8.0): (6.6, 157.0, 7.4), (6.6, 154.0, 8.0): (5.9, 152.8, 7.6), (5.8, 156.5, 11.1): (4.9, 155.8, 11.0), (4.6, 151.2, 11.0): (4.2, 150.0, 11.0), (3.4, 148.9, 9.6): (2.8, 148.0, 9.6)}),
    "sheep": dict(dy=-2.7, dz=5.0, back=.30, lift=.85, top=(1.20, 1.12), side=(1.05, 1.20), tall=1.0, chin=1.12, corner=(1.35, .04), skull=(1.0, .95), back_of=1.4, holes=(1.2, 1.3, 1.4), aside=.12, wide=1.38, low=1.05, high=.96, eyes=dict(turn=33, tilt=-7, shift=(1.00, .15, -1.05)),
                  own={(7.2, 158.0, 8.0): (6.8, 156.9, 7.4), (6.6, 154.0, 8.0): (6.2, 152.8, 7.6), (5.8, 156.5, 11.1): (5.1, 155.7, 11.0), (4.6, 151.2, 11.0): (4.4, 150.1, 11.0), (3.4, 148.9, 9.6): (3.0, 148.0, 9.6)}),
    "deer": dict(dy=-2.35, dz=5.7, back=.40, lift=-.05, top=(1.08, .98), side=(.98, 1.05), tall=.95, chin=1.0, corner=(1.35, .02), skull=(1.05, .90), back_of=1.5, wide=1.12, low=.92, high=.92, eyes=dict(turn=29, tilt=-3, shift=(.90, .32, -.95)),
                 own={(7.2, 158.0, 8.0): (6.6, 157.2, 7.4), (6.6, 154.0, 8.0): (5.9, 153.3, 7.6), (5.8, 156.5, 11.1): (4.9, 156.0, 10.9), (4.6, 151.2, 11.0): (4.0, 150.8, 10.9), (3.4, 148.9, 9.6): (2.7, 148.8, 9.5)}),
    "mouse": dict(dy=-.55, dz=4.4, back=1.05, lift=.28, top=(1.02, .62), side=(.95, .72), tall=.86, chin=.62, corner=(.95, 0), skull=(1.25, .97), back_of=1.4, wide=.58, low=.46, high=.62, eyes=dict(turn=27, tilt=5, shift=(.72, .25, -.75)),
                  own={(7.2, 158.0, 8.0): (7.0, 157.6, 7.4), (6.6, 154.0, 8.0): (6.6, 154.0, 7.4), (5.8, 156.5, 11.1): (5.4, 156.4, 10.6), (0, 148.2, 11.4): (0, 149.6, 11.6)}),
    "bird": dict(dy=-.30, dz=-1.7, back=.35, lift=.15, top=(1.0, .9), side=(.85, .70), tall=.62, drop=.10, chin=1.0, corner=(1.0, 0), skull=(1.30, .96), back_of=.9, dome=.8, wide=.66, low=.50, high=.62, eyes=dict(turn=27, tilt=0, shift=(.62, .30, -.85)),
                 own={(7.2, 158.0, 8.0): (6.5, 158.0, 7.2), (6.6, 154.0, 8.0): (5.4, 155.2, 6.6), (5.8, 156.5, 11.1): (5.0, 157.2, 9.6), (4.6, 151.2, 11.0): (3.4, 153.2, 8.8), (3.4, 148.9, 9.6): (2.5, 150.6, 7.9), (0, 149.1, 13.5): (0, 152.4, 10.6), (0, 150.2, 14.24): (0, 153.1, 11.4),
                      (0, 151.4, 14.16): (0, 153.7, 11.9), (0, 148.2, 11.4): (0, 150.6, 9.2), (1.6, 151.4, 13.87): (1.4, 153.6, 11.6), (1.7, 149.7, 13.6): (1.4, 152.5, 10.7), (3.0, 150.2, 12.5): (2.2, 152.7, 10.0), (4.6, 157.3, 12.6): (4.4, 157.8, 11.7), (4.4, 159.0, 12.35): (4.3, 159.2, 11.8)}),
    "ape": dict(dy=-.25, dz=.15, back=-1.55, lift=-.20, top=(1.1, 1.1), side=(1.18, 1.34), tall=1.30, drop=.55, chin=1.05, corner=(1.5, .10), skull=(1.05, 1.02), back_of=.6, wide=1.12, low=1.12, high=.86, eyes=dict(turn=2, tilt=0, shift=(-.05, .05, -.55)),
                own={(7.2, 158.0, 8.0): (7.4, 157.8, 8.0), (6.6, 154.0, 8.0): (6.9, 153.4, 7.8)}),
}


def table(kind, places):
    """places: the pairs of beasts.WOLF"""
    d, out = HEADS[kind], []
    fwd = d["dz"] + .95 - d["back"]
    root, tip = np.array([161.95, 13.75]), np.array([158.35 + d["dy"] + .35 * (d["high"] - 1), 15.75 + d["dz"]])  # the bridge runs from here to there (y, z)
    drop = d.get("drop", -d["dy"])
    flat, broad = d["skull"]
    own = d.get("own", {})
    for a, b in places:
        x, y, z = a
        m = float(np.clip((b[2] - z) / 6.15, 0, 1))
        if a in own:
            q = own[a]
        elif a in _TOP:
            q = np.add(a, np.subtract(_CROWN.get(a, b), a) * flat) * [broad, 1, 1]
        elif y > 157.4 and m > .1 and x < 2.4:  # the bridge
            k = m if m < .69 else .69 + (m - .69) * 1.0
            p = root + (tip - root) * (k / .80)
            bow = d["lift"] * np.sin(np.pi * min(k / .85, 1))
            if "hump" in d:
                bow += d["hump"][1] * np.exp(-((k - d["hump"][0]) / .20) ** 2)
            w = d["top"][0] + (d["top"][1] - d["top"][0]) * k
            q = (x * w, p[0] + bow - .16 * x ** 2 * (1 if x < 2 else 1.2), p[1] - .10 * x ** 2)
        elif m > .012 and y < 157.4:
            if y < 152.0:
                m = min(1.0, m * d["chin"])
            elif x > 2.3:
                m = min(1.0, m * d["corner"][0] + d["corner"][1])
            w = 1 + ((d["side"][0] + (d["side"][1] - d["side"][0]) * m) * 1.22 - 1) * min(1, m * 1.8)  # the wolf's own muzzle is a fifth broader than human lips
            low = min(1.0, 1.35 * m + .04) if x > 2.3 and y >= 152 else m  # the corners of the mouth hang as low as its middle: no grin
            q = (x * w, 155.2 + (y - 155.2) * (1 + (d["tall"] - 1) * m) - drop * low, z + fwd * m - .30 * (x / 2.5) ** 2 * m)
        else:
            q = b if y < 152 or y > 161.6 else a
        out.append((a, tuple(float(c) for c in q)))
    k = d["back_of"]  # people carry more brain than beasts
    out += [((0, 164.5, -8.3), (0, 163.6 - .9 * k, -8.3 + 1.2 * k)), ((5.0, 164.0, -5.0), (5.0 - .6 * k, 163.4 - .8 * k, -5.0 + .9 * k)), ((6.9, 160.0, -2.0), (6.9 - .5 * k, 160.0, -2.0 + .2 * k))]
    return dict(nose=(0, d["dy"], d["dz"]), wide=d["wide"], low=d["low"], tall=d["high"], flat=d.get("flat", 0), eyes=d["eyes"], pairs=out) | {k: d[k] for k in ("holes", "aside", "dome", "thin") if k in d}
