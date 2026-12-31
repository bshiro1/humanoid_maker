"""The hairstyles, as data. Add a style by adding a row; nothing else has to change.

Lengths and spacings are millimetres, positions "head centimetres" (see space.py: eyes y 10, hairline y 17.7, top 20.8, chin -0.8, nape 2.5).
Values can differ over the head: {'all': 40, 'front': 80, 'crown': 25}. Places: front corner top upper crown side burn back nape, or the finer ones
in engine.PLACES.

  kind        free (loose hair) | tied (pony tails, buns, braids) | cells (box braids, locs, twists, knots) | rows (cornrows) | coily (afro) | none
  len         natural length            len_blend   how softly lengths blend (cm)
  flow        combing directions (engine.FLOWS), comb = changes at single places
  part        parting: x, x2 = centimetres to the left at the front and at its end, end = how far back (z, crown is -3), gap
  rise        (degrees off the skin at the root, degrees later), rise_len = how fast it settles. Volume comes from here
  grav        (strength, starts at, full at)   hold = how long the combing direction rules   stiff = bending length
  layer, lmax how much hair piles up on the hair below it
  clumps      list of (spacing, strength, shape, variation, share of the width kept at the tip), big locks first
  wave        r radius, wl wavelength, flat (0 = flat S-wave, 1 = round curl), start, ramp, nest, lock = which clump level, fine = second curl
  hem         blunt cut: y = {azimuth from the front: height}, soft     shape: a function that says what sticks out (barber)
  fringe      len or hem (height of the cut), depth, width, flow, side      fade: lo, hi, mm, hard, drop      strip: mohawk
  look        default finish: wet, shine, messy, frizz, fly
"""
from __future__ import annotations

import numpy as np

STYLES: dict = {}
GROUPS = ("short", "medium", "long", "tied", "textured", "thinning")

BASE = dict(
    kind="free", len={"all": 60}, flow="natural", part=None, rise={"all": (25, 4)}, rise_len=18, grav=(.9, 20, 90), hold=100, floor=.12, stiff=20, layer=.055, lmax=9, noise=.10, nsize=26, bow=.10,
    lock_var=.16, len_var=.09, clumps=[(10, .55, .9, .8, .40), (4.2, .70, .75, .7, .30), (1.8, .55, .6, .9, .25)], wave=None, hem=None, shape=None, fringe=None, fade=None, strip=None, points=28, march=40, look={}, line={}, count=1.0, sexes=(1, 1), auto=0.0,
)


def S(id, label, group, like=None, **kw):
    d = dict(BASE if like is None else STYLES[like])
    d.update(kw)
    d.update(id=id, label=label, group=group)
    STYLES[id] = d


CP = dict(x=0.0, x2=0.0, end=-1.5, gap=.045)  # centre parting
LP = dict(x=3.4, x2=3.2, end=-1.0, gap=.055)  # on the character's left
SOFT = dict(x=1.0, x2=.6, end=0.0, gap=.035)
FINE = [(9, .45, 1.0, .8, .5), (3.6, .62, .8, .7, .35), (1.6, .5, .6, .9, .25)]
SPIKY = [(9, .72, .7, .5, .22), (3.8, .75, .6, .6, .22), (1.7, .5, .6, .9, .25)]
SLEEK = [(7, .35, 1.0, .8, .6), (2.6, .55, .7, .7, .4), (1.4, .5, .6, .9, .3)]
LONG = [(15, .55, .8, .6, .45), (6, .80, .55, .5, .34), (2.4, .72, .5, .8, .26)]
CURLY = [(12, .78, .5, .35, .30), (5, .70, .5, .5, .30), (2.2, .5, .6, .9, .3)]

# ---------------------------------------------------------------- short
S("buzz", "Buzz cut", "short", len={"all": 5}, rise={"all": (42, 24)}, rise_len=4, grav=(0, 20, 90), clumps=[], noise=.05, points=6, march=9, lock_var=0, len_var=.10, short_hairs=.03, whorl=1, auto=.5, sexes=(.02, 1), stray=.2)
S("crew", "Crew cut", "short", len={"front": 32, "mid": 26, "top": 21, "crown": 14, "corner": 22, "side_hi": 13, "side": 8, "back": 8, "nape": 4, "burn": 7}, comb=dict(front=(.25, .55, .75), front2=(.4, .4, .7)), rise={"all": (36, 8), "front": (62, 30), "top": (48, 18)}, rise_len=14,
  grav=(.35, 20, 60), clumps=[(6, .30, 1, .8, .5), (2.6, .55, .7, .7, .3)], fade=dict(lo=3.5, hi=12.5, mm=2.5), points=12, march=18, auto=1.0, sexes=(0, 1))
S("side_part", "Side part", "short", len={"front": 80, "mid": 84, "top": 74, "crown": 44, "corner": 62, "side_hi": 52, "side": 26, "back_hi": 30, "back_side": 18, "back": 22, "occ": 13, "nape": 6, "burn": 12}, flow="side", part=LP, rise={"all": (18, 0), "front": (46, 0), "mid": (32, 0), "top": (24, 1), "crown": (14, 1)},
  rise_len=17, grav=(1.1, 14, 55), clumps=[(11, .60, .8, .8, .35), (4.5, .75, .7, .7, .25), (1.9, .55, .6, .9, .2)], fade=dict(lo=2.0, hi=8.0, mm=3), points=20, march=34, auto=1.0, sexes=(0, 1), look=dict(shine=.1))
S("quiff", "Quiff", "short", len={"front": 78, "front2": 70, "mid": 66, "top": 52, "crown": 30, "corner": 46, "side_hi": 26, "side": 12, "back": 12, "nape": 5, "burn": 9}, flow="back", comb=dict(front=(.10, .5, -.55), front2=(.10, .45, -.65), side=(0, -.8, -.5), ear=(0, -1, -.3), temple=(0, -.7, -.7)),
  rise={"all": (24, 5), "front": (68, 26), "mid": (54, 18), "top": (38, 9), "crown": (20, 3)}, rise_len=30, grav=(.22, 30, 90), stiff=17, lock_var=.24, clumps=SPIKY, fade=dict(lo=3, hi=12, mm=3), points=20, march=34, noise=.16, auto=.8, sexes=(.02, 1), look=dict(messy=.12))
S("pompadour", "Pompadour", "short", len={"front": 112, "front2": 104, "mid": 92, "top": 72, "crown": 44, "corner": 74, "side_hi": 44, "side": 24, "back": 26, "nape": 10, "burn": 16}, flow="back", comb=dict(front=(.02, .75, -.40), front2=(.05, .6, -.55)), rise={"all": (16, 2), "front": (76, -10), "front2": (70, -9), "mid": (50, -2), "top": (34, 0), "side": (8, 0)},
  rise_len=36, grav=(.14, 40, 100), stiff=15, layer=.12, lmax=18, clumps=[(8, .42, .9, .7, .5), (3.2, .65, .7, .7, .35), (1.6, .5, .6, .9, .25)], points=24, march=40, noise=.06, look=dict(shine=.35, wet=.12), auto=.25, sexes=(0, 1))
S("slick_back", "Slicked back", "short", len={"front": 105, "mid": 100, "top": 85, "crown": 60, "corner": 90, "side_hi": 70, "side": 55, "back": 40, "nape": 16, "burn": 26}, flow="back", rise={"all": (9, 0), "front": (26, 1)}, rise_len=16, grav=(.25, 30, 90), layer=.030, lmax=4.5, clumps=[(6, .70, .5, .5, .45), (2.6, .85, .4, .4, .22), (1.3, .6, .5, .8, .2)],
  noise=.03, bow=.03, points=22, march=36, look=dict(wet=.45, shine=.4, fly=-.6), auto=.35, sexes=(.1, 1))
S("textured_crop", "Textured crop", "short", len={"front": 40, "mid": 38, "top": 34, "crown": 26, "corner": 28, "side_hi": 16, "side": 7, "back": 8, "nape": 4, "burn": 6}, comb=dict(front=(.2, -.15, 1), front2=(-.2, -.1, 1), mid=(.3, .1, .8), top=(-.3, .1, .8)), rise={"all": (40, 10), "top": (56, 26), "front": (44, 10)}, rise_len=16, grav=(.30, 20, 60),
  clumps=SPIKY, noise=.30, nsize=14, bow=.5, fade=dict(lo=5, hi=13.5, mm=1.2), points=14, march=24, look=dict(messy=.30), auto=1.0, sexes=(0, 1))
S("caesar", "Caesar cut", "short", len={"front": 30, "mid": 28, "top": 25, "crown": 18, "corner": 22, "side_hi": 15, "side": 9, "back": 10, "nape": 5, "burn": 8}, comb=dict(front=(0, -.2, 1), front2=(0, -.2, 1), corner=(0, -.4, 1)), rise={"all": (30, 5), "front": (30, -4)}, rise_len=12, grav=(.35, 15, 40), clumps=[(5, .45, .8, .7, .4), (2.2, .6, .7, .7, .3)], fade=dict(lo=3, hi=12, mm=3),
  fringe=dict(depth=2.0, width=5.4, hem=15.6, soft=.25), points=12, march=20, auto=.35, sexes=(0, 1))
S("undercut", "Undercut", "short", len={"front": 125, "mid": 120, "top": 105, "crown": 80, "corner": 110, "side_hi": 90, "all": 4}, flow="side", part=dict(x=4.3, x2=4.2, end=-2.5, gap=.05), comb=dict(front=(.85, .5, -.55), mid=(.9, .1, -.5)), rise={"all": (16, 1), "front": (46, 2), "mid": (34, 2), "top": (24, 1)}, rise_len=20, grav=(.95, 22, 75), short_side=4, fade=dict(lo=14.6, hi=15.4, mm=3.0, mm2=4, hard=True),
  points=24, march=38, look=dict(shine=.15), auto=.45, sexes=(.12, 1))
S("low_fade", "Low fade", "short", len={"front": 34, "mid": 32, "top": 28, "crown": 20, "corner": 26, "side_hi": 18, "side": 13, "back": 13, "nape": 8, "burn": 12}, comb=dict(front=(.35, .35, .8)), rise={"all": (38, 10), "front": (56, 24), "top": (50, 18)}, rise_len=14, grav=(.3, 20, 60), clumps=[(6.5, .45, .8, .8, .4), (2.8, .65, .7, .7, .28)], fade=dict(lo=4.5, hi=8.5, mm=.5), points=12, march=20, auto=.5, sexes=(0, 1))
S("mid_fade", "Mid fade", "short", like="low_fade", fade=dict(lo=8.0, hi=12.0, mm=.5), auto=.6)
S("high_fade", "High fade", "short", like="low_fade", fade=dict(lo=11.0, hi=15.0, mm=.5), auto=.4)
S("skin_fade", "Skin fade", "short", like="low_fade", fade=dict(lo=9.5, hi=14.0, mm=.12), auto=.5)
S("comb_over", "Comb over fade", "short", like="side_part", fade=dict(lo=9.5, hi=14.2, mm=.8), len={"front": 86, "mid": 84, "top": 72, "crown": 40, "corner": 56, "side_hi": 38, "side": 14, "back": 12, "nape": 5, "burn": 9}, auto=.6)
S("spiky", "Spiky", "short", len={"front": 46, "mid": 46, "top": 44, "crown": 38, "corner": 36, "side_hi": 28, "side": 14, "back": 20, "nape": 9, "burn": 10}, flow="up", rise={"all": (46, 24), "top": (80, 70), "front": (72, 56), "crown": (66, 48)}, rise_len=22, grav=(.05, 30, 90), stiff=26, clumps=[(10, .85, .7, .35, .12), (3.8, .7, .6, .6, .25)], noise=.16, bow=.4, points=14, march=24, look=dict(wet=.12), auto=.15, sexes=(.02, 1))
S("faux_hawk", "Faux hawk", "short", len={"front": 52, "mid": 50, "top": 46, "crown": 40, "corner": 22, "side_hi": 24, "side": 9, "back": 22, "back_side": 10, "nape": 8, "burn": 7}, flow="up", rise={"all": (26, 10), "top": (72, 60), "front": (74, 56), "crown": (56, 44), "side_hi": (40, 34)}, rise_len=26, grav=(.06, 30, 90), stiff=22, clumps=SPIKY, noise=.14, points=16, march=26, auto=.2, sexes=(.02, 1))
S("mohawk", "Mohawk", "short", len={"front": 78, "mid": 96, "top": 98, "crown": 92, "back": 74, "occ": 60, "nape": 42, "all": 88}, flow="up", comb=dict(front=(0, 1, .25), front2=(-.9, .5, .2), mid=(0, 1, .05), top=(0, .5, -.3), side_hi=(-1, .4, 0), corner=(-1, .4, 0), back=(0, .1, -1), occ=(0, -.3, -1)), whorl=0, rise={"all": (84, 82)}, rise_len=60, grav=(.02, 30, 90), stiff=60,
  clumps=[(9, .55, .8, .5, .5), (3.5, .72, .6, .6, .3), (1.6, .5, .6, .9, .25)], strip=dict(w=2.4, mm=.7, low=3.4), noise=.05, points=18, march=30, look=dict(wet=.15, shine=.2), auto=.04, sexes=(.3, 1))
S("flat_top", "Flat top", "short", len={"front": 48, "mid": 44, "top": 40, "crown": 34, "corner": 34, "side_hi": 26, "side": 7, "back": 8, "nape": 3, "burn": 5}, flow="up", comb=dict(front=(0, 1, .25), front2=(0, 1, .2), mid=(0, 1, 0), top=(0, 0, .05), side_hi=(0, 1, 0), corner=(0, 1, .1)), whorl=0, rise={"all": (40, 20), "top": (90, 88), "front": (84, 78), "side_hi": (74, 66), "corner": (70, 60), "crown": (84, 80)}, rise_len=50, grav=(0, 30, 90),
  stiff=40, clumps=[(3.0, .35, .8, .7, .5)], shape="flat_top", fade=dict(lo=7, hi=13, mm=1.0), noise=.04, points=12, march=20, auto=.05, sexes=(0, 1))
S("pixie", "Pixie cut", "short", len={"front": 88, "front2": 82, "mid": 74, "top": 62, "crown": 52, "corner": 66, "side_hi": 48, "side": 38, "back_hi": 40, "back": 32, "nape": 20, "burn": 26, "ear": 26}, flow="side", part=dict(x=3.0, x2=2.4, end=1.0, gap=.03), comb=dict(front=(1, -.05, .35), front2=(.95, -.3, .2), mid=(.9, 0, .35), corner=(.5, -.85, .15), temple=(.1, -1, -.05), side=(0, -1, -.2), crown=(.2, -.9, -.4)),
  rise={"all": (26, 4), "front": (44, 4), "top": (42, 8), "crown": (46, 8)}, rise_len=20, grav=(.8, 20, 70), layer=.07, lmax=9, clumps=[(10, .66, .7, .6, .25), (4, .72, .6, .6, .25), (1.8, .55, .6, .9, .2)], noise=.14, points=20, march=34, look=dict(messy=.12), auto=.7, sexes=(1, .05))
S("bowl", "Bowl cut", "short", len={"all": 190, "nape": 6, "occ": 60, "behind": 10}, flow="fringe", comb=dict(crown=(0, -.4, -1), back_hi=(.3, -.7, -.8), back_side=(.2, -1, -.2), side=(.2, -1, 0), side_hi=(1, -.4, .1), top=(.05, 0, .3)), rise={"all": (26, 2)}, rise_len=16, grav=(1.0, 20, 70), hold=140, layer=.075, lmax=10, clumps=FINE, hem=dict(y={0: 12.1, 40: 11.8, 75: 9.9, 100: 9.3, 140: 8.4, 180: 7.8}, soft=.28), turn=.22,
  points=26, march=40, noise=.05, tip=.85, natural_tips=.12, auto=.03, sexes=(.3, 1))
S("curtains", "Curtains", "short", len={"front": 128, "front2": 124, "mid": 122, "top": 112, "crown": 84, "corner": 104, "side_hi": 92, "side": 46, "back_hi": 74, "back": 44, "occ": 26, "nape": 9, "burn": 16}, flow="curtain", part=dict(x=.3, x2=0, end=0, gap=.07), rise={"all": (24, 3), "front": (62, 4), "mid": (48, 4)}, rise_len=24, grav=(1.0, 28, 80), layer=.07, lmax=9, clumps=[(12, .62, .7, .6, .30), (5, .75, .6, .6, .28), (2, .55, .6, .9, .2)],
  wave=dict(r=4, wl=95, flat=.4, start=20, ramp=40), points=24, march=38, auto=.7, sexes=(.03, 1))
S("bedhead", "Messy short", "short", len={"front": 66, "mid": 60, "top": 56, "crown": 48, "corner": 48, "side_hi": 38, "side": 24, "back": 28, "nape": 14, "burn": 16}, comb=dict(front=(.8, .2, .5), mid=(-.5, .2, .8), top=(.6, .1, -.5)), rise={"all": (42, 10), "top": (62, 26), "front": (56, 14), "crown": (58, 20)}, rise_len=22, grav=(.45, 25, 80), clumps=SPIKY, noise=.42, nsize=18, bow=.7, wave=dict(r=3, wl=60, flat=.6, start=8, ramp=20, nest=.1),
  points=18, march=32, look=dict(messy=.35), auto=.9, sexes=(.08, 1))
S("ivy_league", "Ivy league", "short", like="side_part", len={"front": 56, "mid": 50, "top": 42, "crown": 28, "corner": 38, "side_hi": 26, "side": 15, "back": 14, "nape": 5, "burn": 10}, rise={"all": (24, 4), "front": (56, 12), "mid": (44, 10), "top": (34, 8), "crown": (18, 3)}, points=16, march=26, auto=.9)

# ---------------------------------------------------------------- medium
S("bob", "Bob", "medium", len={"all": 300, "nape": 120}, flow="fall", part=dict(x=1.6, x2=1.2, end=-1.0, gap=.045), rise={"all": (20, 2), "top": (28, 3), "crown": (32, 3)}, rise_len=18, grav=(1.0, 15, 70), hold=110, layer=.080, lmax=12, clumps=FINE, hem=dict(y={0: -.6, 60: -.6, 100: .4, 150: 1.9, 180: 2.3}, soft=.22), turn=.36, points=34, march=48, noise=.05, tip=.9, natural_tips=.10, lock_var=.05, auto=.9, sexes=(1, .02),
  look=dict(shine=.1), front_share=.5, steer=0)
S("french_bob", "French bob with fringe", "medium", like="bob", hem=dict(y={0: 3.4, 60: 3.4, 100: 3.6, 150: 3.6, 180: 3.4}, soft=.35), part=dict(x=.2, x2=.2, end=1.0, gap=.02), fringe=dict(depth=3.8, width=5.8, hem=11.5, soft=.35, len=110), wave=dict(r=2.2, wl=70, flat=.5, start=40, ramp=60), look=dict(messy=.10), auto=.5)
S("long_bob", "Long bob", "medium", like="bob", len={"all": 380, "nape": 190}, hem=dict(y={0: -7.6, 60: -7.4, 100: -6.0, 150: -5.0, 180: -4.8}, soft=.45), turn=.10, part=SOFT, auto=1.2, lock_var=.08, steer=.15)
S("shag", "Shag", "medium", len={"front": 125, "front2": 135, "mid": 125, "top": 130, "crown": 135, "corner": 165, "side_hi": 165, "side": 195, "back_hi": 180, "back": 235, "nape": 235, "burn": 170}, flow="fall", part=dict(x=.4, x2=.2, end=0, gap=.05), rise={"all": (32, 6), "top": (48, 9), "crown": (56, 10)}, rise_len=26, grav=(.9, 25, 90), layer=.085, lmax=13, clumps=[(12, .74, .55, .45, .25), (5, .75, .5, .5, .25), (2, .55, .6, .9, .2)], fringe=dict(depth=3.4, width=5.0, flow="curtain", len=112),
  wave=dict(r=6.5, wl=70, flat=.6, start=25, ramp=60, nest=.35), noise=.16, lock_var=.30, points=34, march=48, look=dict(messy=.22), auto=.6, sexes=(1, .25))
S("wolf", "Wolf cut", "medium", like="shag", len={"front": 105, "front2": 115, "mid": 92, "top": 88, "crown": 92, "corner": 125, "side_hi": 105, "side": 130, "back_hi": 125, "back": 230, "occ": 270, "nape": 290, "burn": 120}, rise={"all": (34, 6), "top": (62, 15), "crown": (68, 15), "side_hi": (50, 9)}, turn=-.25, auto=.5, sexes=(1, .3))
S("mullet", "Mullet", "medium", len={"front": 52, "mid": 56, "top": 54, "crown": 70, "corner": 44, "side_hi": 46, "side": 24, "ear": 24, "burn": 16, "back_hi": 110, "back": 190, "back_side": 120, "occ": 225, "nape": 235, "behind": 170}, flow="natural", comb=dict(front=(.25, .1, 1), crown=(0, -.5, -1)), rise={"all": (30, 5), "top": (54, 16), "front": (50, 14), "crown": (48, 10)}, rise_len=22, grav=(.8, 25, 80), clumps=[(11, .72, .6, .5, .25), (4.5, .74, .5, .5, .25), (1.9, .55, .6, .9, .2)],
  wave=dict(r=4.5, wl=65, flat=.6, start=30, ramp=50, nest=.4), fade=dict(lo=5, hi=10, mm=8, drop=-9), noise=.16, points=30, march=44, front_share=.06, look=dict(messy=.18), auto=.12, sexes=(.12, 1), turn=-.12)
S("messy_medium", "Messy medium", "medium", len={"front": 135, "mid": 130, "top": 125, "crown": 120, "corner": 130, "side_hi": 130, "side": 118, "back": 130, "nape": 105, "burn": 80}, flow="fall", part=dict(x=1.8, x2=1.0, end=2.5, gap=.03), rise={"all": (36, 6), "top": (54, 12), "front": (56, 8), "crown": (54, 12)}, rise_len=26, grav=(.85, 25, 85), clumps=[(12, .74, .6, .45, .25), (5, .74, .5, .5, .25), (2, .55, .6, .9, .2)], wave=dict(r=6, wl=62, flat=.65, start=15, ramp=45, nest=.25),
  noise=.30, bow=.5, lock_var=.26, points=30, march=44, look=dict(messy=.32), auto=.5, sexes=(.35, 1))
S("shoulder_layers", "Shoulder-length layers", "medium", len={"front": 235, "mid": 240, "top": 245, "crown": 250, "corner": 250, "side_hi": 260, "side": 262, "back": 280, "nape": 235, "burn": 215}, flow="fall", part=SOFT, rise={"all": (22, 3), "top": (25, 4), "crown": (34, 5), "front": (28, 3)}, rise_len=22, grav=(1.0, 20, 85), layer=.085, lmax=13, clumps=LONG, wave=dict(r=6, wl=105, flat=.45, start=70, ramp=90, nest=.5), turn=.18, lock_var=.2, points=38, march=52, auto=1.0, sexes=(1, .06), steer=.2)
S("asymmetric_bob", "Asymmetric bob", "medium", like="bob", hem=dict(y={0: -1.5, 60: -2.0, 100: .5, 150: 3.0, 180: 3.4}, soft=.3), part=LP, turn=.28, auto=.15)

# ---------------------------------------------------------------- long
S("long_straight", "Long straight", "long", len={"all": 460, "front": 420, "nape": 380}, flow="fall", part=CP, rise={"all": (17, 1), "top": (24, 2), "crown": (28, 2)}, rise_len=18, grav=(1.0, 15, 80), hold=110, layer=.075, lmax=12, clumps=[(14, .42, .9, .7, .55), (5.5, .70, .6, .6, .38), (2.2, .68, .5, .8, .28)], noise=.06, bow=.06, hem=dict(y={0: -25.5, 180: -27}, soft=1.3), lock_var=.05, points=48, march=64, auto=1.0, sexes=(1, .05),
  look=dict(shine=.12, fly=-.1))
S("long_layered", "Long layers", "long", len={"front": 290, "mid": 310, "top": 340, "crown": 360, "corner": 330, "side_hi": 350, "side": 385, "back": 430, "nape": 400, "burn": 310}, flow="fall", part=SOFT, rise={"all": (20, 2), "top": (24, 3), "crown": (33, 4), "front": (30, 3)}, rise_len=24, grav=(1.0, 18, 90), layer=.085, lmax=14, clumps=LONG, wave=dict(r=7, wl=120, flat=.45, start=110, ramp=120, nest=.55), turn=.12, lock_var=.20, points=48, march=64, auto=1.2, sexes=(1, .05))
S("beach_waves", "Beach waves", "long", like="long_layered", wave=dict(r=11, wl=72, flat=.55, start=70, ramp=130, nest=.42, fine=dict(r=2.2, wl=40, flat=.8, start=50, ramp=90, lock=1)), clumps=[(15, .74, .55, .4, .36), (5.8, .80, .5, .45, .36), (2.3, .6, .6, .9, .30)], noise=.09, look=dict(messy=.12), auto=1.0)
S("big_curls", "Big glamorous curls", "long", like="long_layered", part=LP, rise={"all": (26, 3), "top": (34, 5), "crown": (42, 5), "front": (44, 3)}, clumps=[(20, .86, .45, .25, .42), (6, .72, .5, .5, .42), (2.3, .5, .6, .9, .3)], wave=dict(r=19, wl=64, flat=.95, start=60, ramp=100, nest=.62), look=dict(shine=.25), auto=.4)
S("long_curly", "Long curls", "long", len={"front": 330, "mid": 350, "top": 370, "crown": 380, "side_hi": 390, "side": 390, "back": 420, "nape": 380, "burn": 300}, flow="fall", part=dict(x=.8, x2=.4, end=2, gap=.04), rise={"all": (40, 8), "top": (56, 14), "crown": (60, 14)}, rise_len=30, grav=(.95, 25, 100), layer=.11, lmax=20, clumps=CURLY, wave=dict(r=8.5, wl=36, flat=1.0, start=12, ramp=60, nest=.0, mirror=False, shift=.05, fine=dict(r=1.6, wl=22, flat=.9, start=15, ramp=40, lock=1)),
  noise=.14, lock_var=.24, points=72, march=84, look=dict(frizz=.25), auto=.5, sexes=(1, .05))
S("hime", "Hime cut", "long", like="long_straight", fringe=dict(depth=3.9, width=5.2, hem=11.7, soft=.14, len=120), hem=dict(y={0: 3.4, 58: 3.4, 64: 3.6, 70: -25, 180: -26}, soft=.22), rise={"all": (15, 1), "top": (20, 1), "crown": (24, 2)}, lock_var=.02, tip=.92, natural_tips=.06, look=dict(shine=.35, fly=-.4), part=dict(x=0, x2=0, end=2.5, gap=.05), auto=.05, front_share=.45)
S("long_fringe", "Long with fringe", "long", like="long_layered", fringe=dict(depth=4.0, width=5.2, hem=11.3, soft=.42, len=125), part=dict(x=0, x2=0, end=2.0, gap=.04), auto=.6)
S("side_swept", "Side swept", "long", like="big_curls", part=dict(x=-4.0, x2=-3.2, end=-3, gap=.12), one_side=1, wave=dict(r=13, wl=95, flat=.65, start=110, ramp=140, nest=.7), auto=.25)
S("wet_look", "Wet look", "long", like="long_straight", flow="back", part=None, len={"all": 330, "front": 300, "nape": 260}, rise={"all": (7, 0), "front": (16, 0)}, rise_len=12, layer=.030, lmax=4.5, clumps=[(8, .86, .35, .3, .22), (3.4, .92, .3, .3, .14), (1.4, .7, .4, .7, .15)], hem=None, noise=.07, front_share=.12, wave=dict(r=3, wl=60, flat=.7, start=100, ramp=80, nest=.2), look=dict(wet=1.0, shine=.7, fly=-.9), auto=.02)
S("very_long", "Very long", "long", like="long_straight", len={"all": 760, "front": 700}, hem=dict(y={0: -52, 180: -56}, soft=2.5), wave=dict(r=8, wl=170, flat=.4, start=160, ramp=200, nest=.6), points=64, march=80, auto=.1)
S("blowout", "Voluminous blowout", "long", like="long_layered", rise={"all": (34, 4), "top": (48, 8), "crown": (60, 10), "front": (54, 4), "side_hi": (48, 5)}, rise_len=36, layer=.13, lmax=24, turn=-.22, wave=dict(r=12, wl=130, flat=.55, start=90, ramp=120, nest=.6), auto=.5, look=dict(shine=.2))
S("long_men", "Long and loose", "long", like="long_layered", len={"front": 270, "mid": 270, "top": 280, "crown": 290, "side_hi": 290, "side": 285, "back": 300, "nape": 260, "burn": 220}, flow="fall", comb=dict(front=(.8, .3, -.5), front2=(.6, 0, -.7), corner=(.2, -.6, -.7), temple=(0, -.9, -.6)), wave=dict(r=6, wl=80, flat=.6, start=60, ramp=90, nest=.35), noise=.12, front_share=.35, look=dict(messy=.15), auto=.4, sexes=(.05, 1))

# ---------------------------------------------------------------- tied
S("wisps", "Loose wisps (used by tied styles)", "hidden", len={"all": 190}, flow="fall", rise={"all": (30, 0)}, rise_len=14, grav=(1.0, 8, 60), hold=50, layer=.05, lmax=5, clumps=[(9, .90, .5, .2, .40), (3, .6, .6, .6, .4)], wave=dict(r=5.5, wl=78, flat=.7, start=20, ramp=50, nest=.2, mirror=False), noise=.10, nsize=50, lock_var=.35, steer=0)
TIED = [(8, .45, .6, .6, .6), (3.0, .60, .5, .6, .5), (1.5, .5, .5, .9, .4)]


def P_(**k):
    return dict(type="pony", **k)


T = dict(kind="tied", part=None, points=56, clumps=TIED, wave=None, flow="back", len={"all": 200}, loose=.10, loose_len=150, sexes=(1, .02), sag=.04)
S("low_ponytail", "Low ponytail", "tied", ties=[dict(at=(180, -14), out=(1.0, -.4), tail=P_(len=330, bend=.030))], **T | dict(auto=.9, sexes=(1, .12)))
S("high_ponytail", "High ponytail", "tied", ties=[dict(at=(180, 47), out=(1.0, -.32), tail=P_(len=360, bend=.036, spread=1.35))], **T | dict(auto=.9, puff=.12))
S("sleek_ponytail", "Sleek high ponytail", "tied", ties=[dict(at=(180, 45), out=(1.0, -.30), tail=P_(len=430, bend=.034, spread=.8, twist=.1))], **T | dict(loose=0, look=dict(wet=.30, shine=.6, fly=-.8), auto=.3))
S("sleek_low_ponytail", "Sleek low ponytail", "tied", ties=[dict(at=(180, -15), out=(1.0, -.4), tail=P_(len=420, bend=.028, spread=.8, twist=.1))], **T | dict(loose=0, part=CP, look=dict(wet=.30, shine=.6, fly=-.8), sag=.01))
S("curly_ponytail", "Curly ponytail", "tied", ties=[dict(at=(180, 44), out=(1.0, -.45), tail=P_(len=300, bend=.030, spread=2.0))], **T | dict(wave=dict(r=9, wl=42, flat=1, start=20, ramp=60, nest=.1, mirror=False), loose=.22, puff=.25, points=72, auto=.4))
S("side_ponytail", "Side ponytail", "tied", ties=[dict(at=(118, -8), out=(1.0, -.8), tail=P_(len=330, drape="front", spread=1.2, bend=.018))], **T | dict(loose=.12, wave=dict(r=7, wl=90, flat=.6, start=60, ramp=80, nest=.5), auto=.25))
S("pigtails", "Pigtails", "tied", ties=[dict(at=(122, 4), region="left", out=(1.0, -.75), tail=P_(len=270, drape="front", bend=.017, spread=1.2)), dict(at=(-122, 4), region="right", out=(1.0, -.75), tail=P_(len=270, drape="front", bend=.017, spread=1.2))], **T | dict(part=CP, auto=0))
S("high_pigtails", "High pigtails", "tied", ties=[dict(at=(112, 48), region="left", out=(1.0, -.35), tail=P_(len=330, bend=.036, spread=1.3)), dict(at=(-112, 48), region="right", out=(1.0, -.35), tail=P_(len=330, bend=.036, spread=1.3))], **T | dict(part=CP, auto=0))
S("low_bun", "Low bun", "tied", ties=[dict(at=(180, -18), tail=dict(type="bun", len=300, turns=2.2))], **T | dict(points=64, auto=.6, loose=.08))
S("top_knot", "Top knot", "tied", ties=[dict(at=(180, 76), tail=dict(type="bun", len=300, turns=2.1, ring=1.30, flat=1.25))], **T | dict(points=64, auto=.4, puff=.10))
S("man_bun", "Man bun", "tied", ties=[dict(at=(180, 48), tail=dict(type="messy", len=240, loops=5, ring=1.35))], **T | dict(points=64, auto=.45, sexes=(.02, 1), puff=.08, loose=.08))
S("messy_bun", "Messy bun", "tied", ties=[dict(at=(180, 58), tail=dict(type="messy", len=300, loops=8, ring=1.9))], **T | dict(points=64, auto=.7, puff=.40, loose=.30, look=dict(messy=.25), sag=.10))
S("chignon", "Chignon", "tied", ties=[dict(at=(180, -20), tail=dict(type="bun", len=360, turns=1.7, ring=1.85, flat=.55, oval=.72))], **T | dict(points=64, auto=.35, loose=.05, look=dict(shine=.25), part=dict(x=3.2, x2=2.4, end=1, gap=.04)))
S("single_braid", "Single braid", "tied", ties=[dict(at=(180, -12), out=(1.0, -.5), tail=dict(type="braid", len=370))], **T | dict(points=84, auto=.5, sexes=(1, .06)))
S("side_braid", "Side braid", "tied", ties=[dict(at=(112, -17), out=(.7, -1.0), tail=dict(type="braid", len=330, drape="front", bend=.018, loose_braid=.35))], **T | dict(points=84, auto=.35, puff=.12, loose=.22, look=dict(messy=.10)))
S("double_braids", "Two braids", "tied", ties=[dict(at=(126, -12), region="left", out=(.7, -1.0), tail=dict(type="braid", len=320, drape="front", bend=.018)), dict(at=(-126, -12), region="right", out=(.7, -1.0), tail=dict(type="braid", len=320, drape="front", bend=.018))], **T | dict(points=84, part=CP, auto=.08))
S("braided_ponytail", "High braided ponytail", "tied", ties=[dict(at=(180, 46), out=(1.0, -.32), tail=dict(type="braid", len=460, bend=.034))], **T | dict(points=96, loose=0, look=dict(shine=.4, fly=-.5), auto=.25))
S("bubble_ponytail", "Bubble ponytail", "tied", ties=[dict(at=(180, 46), out=(1.0, -.32), tail=P_(len=430, bubbles=68, bend=.034, spread=.7))], **T | dict(points=72, loose=.02, auto=.06))
S("space_buns", "Space buns", "tied", ties=[dict(at=(66, 60), region="left", tail=dict(type="bun", len=220, turns=2.0, ring=1.25)), dict(at=(-66, 60), region="right", tail=dict(type="bun", len=220, turns=2.0, ring=1.25))], **T | dict(points=64, part=CP, loose=.16, auto=0))
S("half_up", "Half up", "tied", ties=[dict(at=(180, 44), region="top", out=(1.0, -.2), tail=P_(len=300, bend=.022, spread=1.4))], **T | dict(half=True, rest="long_layered", puff=.18, wave=dict(r=7, wl=95, flat=.5, start=90, ramp=110, nest=.5), auto=.8, points=56, len=STYLES["long_layered"]["len"]))
S("half_up_bun", "Half-up bun", "tied", ties=[dict(at=(180, 62), region="top", tail=dict(type="messy", len=240, loops=6, ring=1.7))], **T | dict(half=True, rest="shoulder_layers", puff=.22, points=64, auto=.4, loose=.12, look=dict(messy=.10)))
S("half_up_braid", "Half up with a braid", "tied", ties=[dict(at=(180, 40), region="top", out=(1.0, -.4), tail=dict(type="braid", len=300, bend=.02))], **T | dict(half=True, rest="long_layered", puff=.15, points=84, auto=.3))
S("half_up_space_buns", "Half-up space buns", "tied", ties=[dict(at=(66, 62), region="top_left", tail=dict(type="bun", len=170, turns=2, ring=1.3)), dict(at=(-66, 62), region="top_right", tail=dict(type="bun", len=170, turns=2, ring=1.3))], **T | dict(half=True, rest="long_straight", part=CP, points=64, auto=0))
S("crown_braid", "Crown braid", "tied", **T | dict(kind="rows", row=dict(type="ring", r=[9.6, 9.2, 9.4, 11.6, 13.4], wid=9.5, lift=.75, travel=420), points=64, march=60, puff=.1, auto=.2, clumps=TIED))

# ---------------------------------------------------------------- textured
CO = dict(r=2.1, wl=4.7, flat=.95, start=1, ramp=6, nest=0, mirror=False, lock=1, shift=.09, room=.007)
AF = dict(flow="out", whorl=0, rise={"all": (78, 74)}, rise_len=40, grav=(.10, 20, 90), hold=400, floor=1.0, stiff=16, layer=.02, lmax=4, noise=.55, nsize=11, bow=.2, clumps=[(8.5, .50, 1.0, .6, .55), (3.4, .74, .7, .5, .38), (1.6, .35, .7, .9, .4)], part=None, tip=.8, natural_tips=.1, lock_var=.10, count=.74, short_hairs=.08, sexes=(1, 1),
          look=dict(frizz=.10, shine=-.3))
# what tight coils do to a cut that was described with straight hair (options.scalp)
SHORT_COILS = {k: v for k, v in AF.items() if k not in ("sexes", "tip", "count", "short_hairs", "look")} | dict(
    wave=dict(CO, r=1.35, wl=3.3, start=.3, ramp=2), rise={"all": (72, 62)}, tip=.8, natural_tips=.1, count=.95, short_hairs=.04, fringe=None, whorl=0, comb=None, noise=.45, stiff=12, clumps=[(7.0, .35, 1.0, .6, .6), (2.9, .66, .7, .5, .42), (1.4, .35, .7, .9, .4)], relief=.12)
STRAIGHT = ("slick_back", "flat_top", "bowl", "long_straight", "hime", "very_long", "wet_look", "undercut", "pompadour")  # cuts that only exist with straight hair
S("short_afro", "Short afro", "textured", len={"all": 92, "side": 70, "back": 66, "nape": 22, "burn": 20}, wave=dict(CO, r=1.8, wl=4.0), shape="round", ball=-.6, points=84, march=88, **AF | dict(auto=1.2, sexes=(.8, 1)))
S("twa", "Teeny weeny afro", "textured", len={"all": 17, "side": 13, "back": 12, "nape": 7, "burn": 8}, wave=dict(CO, r=1.5, wl=3.4), points=26, march=28, **AF | dict(auto=.9, sexes=(.7, 1), rise={"all": (70, 60)}))
S("afro", "Afro", "textured", len={"all": 205, "side": 185, "back": 180, "nape": 90, "burn": 60}, wave=CO, shape="round", ball=2.6, points=110, march=116, **AF | dict(auto=1.0, sexes=(1, .7)))
S("big_afro", "Big afro", "textured", len={"all": 330, "side": 310, "back": 310, "nape": 190, "burn": 110}, wave=dict(CO, r=2.4, wl=6.4), shape="round", ball=6.4, points=126, march=130, **AF | dict(auto=.35, count=.85, sexes=(1, .5)))
S("curly_fro", "Curly fro", "textured", len={"all": 150, "side": 135, "back": 135, "nape": 85, "burn": 60}, wave=dict(r=4.6, wl=12, flat=1, start=2, ramp=12, nest=0, mirror=False, lock=1, shift=.05), points=72, march=80, **AF | dict(clumps=[(10, .55, .8, .5, .45), (5.0, .85, .5, .35, .28), (2, .5, .6, .9, .3)], rise={"all": (74, 40)}, rise_len=30, grav=(.40, 20, 80), noise=.35, auto=.9, sexes=(1, .5), look=dict(frizz=.12)))
S("coils", "Defined coils", "textured", len={"all": 130, "front": 115, "nape": 80, "burn": 60}, wave=dict(r=3.0, wl=7.5, flat=1, start=1, ramp=8, nest=0, mirror=False, lock=1, shift=.03), points=96, march=100, **AF | dict(clumps=[(9, .35, .8, .5, .5), (4.4, .93, .35, .2, .16), (1.8, .5, .6, .9, .3)], rise={"all": (66, 26)}, rise_len=24, grav=(.75, 12, 55), hold=60, floor=.2, layer=.10, lmax=16, noise=.25, nsize=16, auto=.6, look=dict(frizz=-.10, shine=.1, wet=.1), sexes=(1, .4)))
S("twist_out", "Twist-out", "textured", len={"all": 190, "front": 165, "nape": 130, "burn": 80}, wave=dict(r=5.2, wl=17, flat=1, start=3, ramp=20, nest=0, mirror=False, lock=1, shift=.05), points=80, march=90, **AF | dict(clumps=[(11, .45, .8, .5, .5), (5.4, .86, .4, .3, .30), (2.2, .5, .6, .9, .3)], rise={"all": (68, 24)}, rise_len=34, grav=(.62, 20, 80), hold=80, floor=.2, layer=.13, lmax=24, noise=.28, nsize=18, auto=.6, sexes=(1, .15)))
S("tapered_curls", "Tapered curls", "textured", len={"front": 62, "mid": 62, "top": 58, "crown": 44, "corner": 48, "side_hi": 30, "side": 10, "back": 12, "nape": 4, "burn": 7}, wave=dict(r=3.0, wl=8, flat=1, start=1, ramp=7, nest=0, mirror=False, lock=1, shift=.05), points=52, march=56, fade=dict(lo=4, hi=11.5, mm=1.4), **AF | dict(clumps=[(8, .4, .8, .5, .5), (4.0, .85, .5, .4, .25), (1.8, .5, .6, .9, .3)], rise={"all": (62, 34)}, grav=(.35, 20, 70), noise=.35, nsize=14, auto=1.0, sexes=(.4, 1)))
S("high_top", "High-top fade", "textured", len={"front": 95, "mid": 95, "top": 90, "crown": 85, "corner": 75, "side_hi": 60, "side": 4, "back": 5, "nape": 2, "burn": 4, "back_hi": 50}, wave=dict(CO, r=1.8, wl=4.2), shape="high_top", points=84, march=90, fade=dict(lo=8, hi=14.5, mm=.8), **AF | dict(rise={"all": (86, 86), "side_hi": (72, 72), "corner": (76, 76)}, flow="up", comb=dict(front=(0, 1, .1), front2=(0, 1, .1), mid=(0, 1, 0), top=(0, 0, .05), side_hi=(0, 1, 0), corner=(0, 1, 0), crown=(0, 1, 0)), noise=.28, auto=.25, sexes=(.03, 1)))
S("waves", "360 waves", "textured", len={"all": 9, "side": 5, "nape": 3, "burn": 4}, wave=dict(r=1.1, wl=9.5, flat=.15, start=0, ramp=2, nest=1.0, mirror=False), flow="natural", rise={"all": (12, 4)}, rise_len=6, grav=(0, 20, 90), clumps=[(4, .35, .8, .6, .5)], fade=dict(lo=5, hi=10, mm=1), noise=.03, points=12, march=18, count=1.05, auto=.5, sexes=(.02, 1), look=dict(shine=.2, wet=.15, fly=-1), lock_var=.02, len_var=.05)
S("afro_puff", "Afro puff", "textured", ties=[dict(at=(180, 62), out=(1.0, .8), tail=dict(type="puff", len=120, ball=66))], **T | dict(wave=CO, points=100, count=.70, auto=.8, loose=0, look=dict(frizz=.1, shine=-.1)))
S("double_puffs", "Two puffs", "textured", ties=[dict(at=(70, 56), region="left", out=(1.0, .5), tail=dict(type="puff", len=110, ball=48)), dict(at=(-70, 56), region="right", out=(1.0, .5), tail=dict(type="puff", len=110, ball=48))], **T | dict(wave=CO, points=100, count=.70, part=CP, auto=.2, loose=0, look=dict(frizz=.1, shine=-.1)))
CE = dict(kind="cells", flow="fall", rise={"all": (46, 6), "crown": (52, 8)}, rise_len=20, grav=(1.0, 15, 70), hold=70, floor=.15, stiff=16, layer=.12, lmax=16, noise=.10, nsize=40, bow=.15, clumps=TIED, count=1.0, look=dict(fly=-.5))
S("box_braids", "Box braids", "textured", cell=dict(mm=16, rad=3.3, type="braid"), len={"all": 430, "front": 400}, part=CP, points=88, march=88, **CE | dict(auto=1.0, sexes=(1, .12), lock_var=.06))
S("bob_braids", "Braided bob", "textured", cell=dict(mm=15, rad=3.1, type="braid"), len={"all": 205, "front": 215, "back": 150, "nape": 95}, part=CP, points=64, march=64, **CE | dict(auto=.4, lock_var=.03))
S("knotless_braids", "Long thin braids", "textured", cell=dict(mm=11.5, rad=2.3, type="braid"), len={"all": 560}, part=SOFT, points=104, march=104, **CE | dict(auto=.4, lock_var=.05))
S("twists", "Two-strand twists", "textured", cell=dict(mm=14, rad=3.4, type="twist"), len={"all": 240, "front": 220, "nape": 170}, part=dict(x=.6, x2=.4, end=1, gap=.04), points=64, march=64, **CE | dict(auto=.7, sexes=(1, .5), rise={"all": (58, 10), "crown": (62, 14)}, lock_var=.10))
S("short_twists", "Short twists", "textured", cell=dict(mm=12, rad=3.0, type="twist"), len={"front": 75, "all": 70, "side": 40, "back": 40, "nape": 15}, points=40, march=40, **CE | dict(flow="natural", rise={"all": (72, 40)}, grav=(.45, 15, 70), stiff=20, auto=.6, sexes=(.15, 1), fade=None, fuzzy=.12))
S("short_locs", "Short locs", "textured", cell=dict(mm=12.5, rad=3.0, type="loc"), len={"front": 105, "all": 100, "side": 75, "back": 75, "nape": 50}, points=44, march=44, **CE | dict(flow="natural", comb=dict(front=(.5, .2, .8), top=(.8, 0, .4)), rise={"all": (70, 22), "top": (76, 34)}, grav=(.75, 15, 70), noise=.30, nsize=26, bow=.6, auto=.7, sexes=(.2, 1), fuzzy=.20, lock_var=.22))
S("long_locs", "Long locs", "textured", cell=dict(mm=13.5, rad=3.5, type="loc"), len={"all": 400, "front": 360, "nape": 330}, part=dict(x=1.0, x2=.6, end=1, gap=.04), points=80, march=80, **CE | dict(auto=.7, sexes=(.7, 1), noise=.20, fuzzy=.18, lock_var=.16, rise={"all": (54, 8), "crown": (58, 12)}))
S("bantu_knots", "Bantu knots", "textured", cell=dict(mm=46, rad=5.0, type="knot"), len={"all": 100}, points=88, march=88, **CE | dict(auto=.15, part=CP, sexes=(1, .03)))
S("cornrows", "Cornrows", "textured", kind="rows", row=dict(type="back", n=13, wid=4.2, half=11.6), len={"all": 130}, flow="back", points=72, march=66, clumps=TIED, count=.95, look=dict(fly=-.6), auto=.7, sexes=(.7, 1))
S("cornrows_short", "Cornrows, short ends", "textured", like="cornrows", row=dict(type="back", n=11, wid=4.7, half=11.2), len={"all": 28}, points=60, march=56, auto=.5, sexes=(.2, 1))
S("cornrows_long", "Long feed-in braids", "textured", like="cornrows", row=dict(type="back", n=9, wid=5.6, half=11.0), len={"all": 380}, points=110, march=104, auto=.4, sexes=(1, .2))
S("zigzag_cornrows", "Zigzag cornrows", "textured", like="cornrows", row=dict(type="back", n=11, wid=4.4, half=11.2, zigzag=.42), len={"all": 90}, auto=.10)

# ---------------------------------------------------------------- thinning and bald
S("receding", "Receding, short", "thinning", like="crew", loss="receding", auto=.0)
S("receding_long", "Receding, combed back", "thinning", like="slick_back", loss="deep", len={"front": 85, "mid": 85, "top": 80, "crown": 60, "corner": 70, "side_hi": 60, "side": 45, "back": 40, "nape": 16, "burn": 20}, look=dict(shine=.1), auto=.0)
S("thin_crown", "Thin crown", "thinning", like="ivy_league", loss="crown", auto=.0)
S("balding", "Balding", "thinning", like="crew", loss="balding", auto=.0)
S("horseshoe", "Horseshoe", "thinning", like="crew", loss="horseshoe", len={"all": 16, "side": 16, "back": 17, "nape": 6, "burn": 9}, fade=None, auto=.0)
S("combover_bald", "Comb-over", "thinning", like="side_part", loss="balding", part=dict(x=6.0, x2=6.0, end=-3, gap=.05), len={"front": 120, "mid": 130, "top": 125, "crown": 90, "corner": 120, "side_hi": 120, "side": 40, "back": 25, "nape": 8, "burn": 12}, rise={"all": (8, 0)}, auto=.0)
S("diffuse", "Thin on top", "thinning", like="shoulder_layers", loss="diffuse", auto=.0, len={"front": 105, "mid": 100, "top": 90, "crown": 80, "side": 90, "back": 80, "nape": 40, "all": 90})
S("shaved", "Shaved to stubble", "thinning", like="buzz", len={"all": 1.0}, points=4, march=4, rise={"all": (50, 40)}, auto=.25, sexes=(.01, 1))
