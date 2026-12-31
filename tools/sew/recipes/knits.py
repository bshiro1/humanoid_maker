"""Sweaters, a cardigan and jersey or silk dresses."""
import numpy as np

from .. import details as D
from ..families import sweat, top
from ..finish import shape_grid

sweat("sweater_crew", "Knitted sweater", cloth="knit", fit="regular", ease=.13, cuff=.060, hem_band=.060, hem_ratio=.94, cuff_ratio=.80, band=.026, thick=.0022, main=dict(fabric="sweater_knit", color="#7a6a55"), info=dict(tags=["sweater", "jumper", "knit", "wool", "crew neck", "winter", "casual"]))
sweat("sweater_turtle", "Turtleneck sweater", cloth="knit", fit="regular", ease=.11, cuff=.070, hem_band=.060, hem_ratio=.95, cuff_ratio=.80, band=.058, band_ratio=.86, neck_open=.006, collar_ease=.030, thick=.0020, main=dict(fabric="fisherman_knit", color="#d9d2c2"), info=dict(tags=["turtleneck", "roll neck", "sweater", "knit", "winter", "wool", "elegant"]))


def _cardigan(f):
    q = f.G.notes["p"]
    y0, y1 = -q["length"] + .001, -q["neck_front"] - .004
    f.patch("placket", "front", np.stack(np.broadcast_arrays(np.linspace(-.017, .017, 9)[None], np.linspace(y0, y1, 90)[:, None]), -1), t=.0032, puff=.0003, region="rib")
    f.stitch("placket", np.stack([np.full(80, -.0168), np.linspace(y0, y1, 80)], 1), "ridge")
    for y in np.linspace(y1 - .020, y0 + .030, 5):
        D.button(f, "placket", (0, y), d=.0190, t=.0036, lift=.0010)


sweat("cardigan", "Cardigan", cloth="knit", fit="regular", ease=.14, neck_shape="v", neck_front=.205, neck_open=.016, band=.028, band_ratio=.94, cuff=.060, hem_band=.055, hem_ratio=.95, cuff_ratio=.80, thick=.0022, extra_finish=_cardigan, more=dict(buttons=dict(fabric="wood", color="#4a3424"), thread=dict(fabric="poplin", color="#33302b")),
      main=dict(fabric="sweater_knit", color="#5a6350"), info=dict(tags=["cardigan", "knit", "buttoned", "wool", "casual", "grandpa", "layer", "v-neck"]))
top("dress_summer", "Summer dress", who="female", slot="one_piece", cloth="linen", fit="slim", ease=.055, length="knee", sleeve="none", strap=.050, neck_shape="scoop", neck_front=.150, neck_back=.090, neck_open=.030, band=.010, band_ratio=.96, arm_band=0, rib="linen", fitted=.065, hem_width=1.52, tail=.050, thick=.0008, sim=dict(under=None),
    main=dict(fabric="linen", color="#e9dcc3", pattern="ditsy"), info=dict(tags=["summer dress", "sundress", "floral", "casual", "beach", "sleeveless", "light"]))
top("dress_evening", "Evening dress", who="female", slot="one_piece", cloth="satin", fit="slim", ease=.050, length="floor", sleeve="none", strap=.034, neck_shape="v", neck_front=.190, neck_back=.150, neck_open=.034, band=.009, band_ratio=.96, arm_band=0, rib="satin", fitted=.050, hem_width=1.50, tail=.040, thick=.0006, sim=dict(under=None), grid=.0145,
    main=dict(fabric="satin", color="#5a1220"), info=dict(tags=["evening dress", "gown", "elegant", "formal", "ball", "satin", "red carpet", "long dress"]))
