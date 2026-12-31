"""Clothes of older times: knee breeches as men wore them from about 1580 to 1830."""
import numpy as np

from .. import details as D
from ..families import at_height, both, table, trousers, waist_front


def _falls(wide=.086, deep=.170, buttons=3):
    """The front is a flap that is let down (no fly): a lapped edge on each side that ends in a curve, a button at each upper corner. The slit at the outer side of the knee has buttons too."""

    def finish(f):
        waist_front(f, kind="fine", metal=False)
        f.along("waistband", .0022, "fine")
        n = f.G.notes["trousers"]
        share = n["Cf"] / (n["Cf"] + n["Cb"])  # of the band at the knee: from the inner seam to the outer one

        def front(name, m, s):
            mid, out = table(f, "front_l", "left"), table(f, "front_l", "right")
            top = at_height(mid, mid[-1, 1])
            x0 = top[0]
            y = np.linspace(top[1] - .001, top[1] - deep, 40)
            t = (top[1] - y) / deep
            c = np.stack([x0 + wide - .010 * t - .030 * np.clip((t - .80) / .20, 0, 1) ** 2.4, y], 1)[::-1]
            sg = 1 if s == "l" else -1
            f.lip("fall_" + s, name, m(c), .012, .0019, side=sg)  # the flap lies on top, so its cloth is the side towards the middle
            f.stitch(name, m(c + [-.0030, 0]), "fine")
            a = c[0]
            f.stitch(name, m(np.stack([np.linspace(a[0] - .005, a[0] + .006, 6), np.full(6, a[1] + .001)], 1)), "bartack")
            D.button(f, name, m(np.array([x0 + wide - .016, top[1] - .016])), .0165, .0030, lift=.0012)
            # the knee
            y0 = out[0, 1]
            h = np.linspace(y0 + .002, y0 + .092, 24)
            e = np.stack([np.interp(h, out[:, 1], out[:, 0]) - .007, h], 1)
            f.lip("slit_" + s, name, m(e), .011, .0017, side=sg)
            for k in range(buttons):
                b = at_height(out, y0 + .014 + .027 * k) - [.0165, 0]
                D.button(f, name, m(b), .0120, .0026, lift=.0010)
            q = f.grids["ankle_" + s].Q
            x = q[0, 0, 0] + share * np.ptp(q[0, :, 0]) - .016 if s == "l" else q[0, 0, 0] + .016
            D.button(f, "ankle_" + s, (x, .5 * (q[0, 0, 1] + q[-1, 0, 1])), .0135, .0028, lift=.0012)

        both(f, "front", front)

    return finish


trousers("breeches", "Knee breeches", cloth="suiting", heavy=False, shoes=False, fit="relaxed", thick=.0011, grid=.0135, rise=.205, side_short=.090, rise_front=-.018, fly_stiff=12, rise_ease=.970, hip=1.050, thigh=.690, knee=.555, hem_width=.465, inseam=.357, ankle=.034, ankle_ratio=.80, waistband=.048, hem=.0,
         extra_finish=_falls(), main=dict(fabric="coat_wool", color="#8a7a60"), more=dict(rib=dict(fabric="coat_wool", color="#8a7a60", dye=1), buttons=dict(fabric="plastic", color="#6a5639"), thread=dict(fabric="poplin", color="#6f6350")),
         info=dict(tags=["breeches", "knee breeches", "knickerbockers", "knickers", "small clothes", "colonial", "history", "georgian", "pirate", "musketeer", "baroque", "renaissance", "knee trousers"]))
