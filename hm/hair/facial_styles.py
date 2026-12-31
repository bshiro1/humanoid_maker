"""Eyebrows, eyelashes and beards, as data. Lengths in millimetres, thickness in micrometres."""
from __future__ import annotations

BROWS: dict = {}
LASHES: dict = {}
BEARDS: dict = {}

# width of the brow along it (0 inner end .. 1 tail); arch, tail, lift, inner, out move the line; hair = length at the inner end, middle and tail;
# comb = how much every hair is brushed upward (laminated), mess = disorder, soft = how soft the outline is
_B = dict(w=(6.6, 10.8, 11.0, 8.4, 3.0), arch=0.0, tail=0.0, lift=0.0, inner=0.0, out=0.0, n=560, hair=(7.0, 8.5, 6.0), um=62, comb=0.0, mess=.16, soft=.30, slit=0, join=0.0, melanin=1.0, sexes=(1, 1), auto=0.0)


def _b(id, label, **kw):
    BROWS[id] = _B | kw | dict(id=id, label=label)


_b("natural", "Natural", auto=2.0)
_b("soft", "Soft and light", w=(5.6, 9.4, 9.2, 7.0, 2.5), n=450, um=54, soft=.45, auto=1.4, sexes=(1, .3))
_b("straight", "Straight", w=(6.6, 10.2, 10.4, 8.4, 3.1), arch=-2.2, tail=1.6, auto=1.0, sexes=(.5, 1))
_b("high_arch", "High arch", w=(6.0, 9.6, 9.4, 6.4, 2.1), arch=2.6, tail=-.6, soft=.2, auto=.7, sexes=(1, .05))
_b("rounded", "Rounded", w=(6.0, 9.6, 9.7, 7.2, 2.5), arch=1.4, tail=-1.0, auto=.6, sexes=(1, .1))
_b("thick", "Thick", w=(8.4, 12.4, 12.0, 9.0, 3.2), n=700, hair=(8.0, 9.5, 7.0), um=68, auto=1.2, sexes=(.12, 1))
_b("bushy", "Bushy", w=(8.4, 12.6, 12.4, 9.6, 4.0), n=620, hair=(9.0, 11.5, 8.5), um=76, mess=.36, soft=.5, auto=.8, sexes=(.02, 1))
_b("coarse", "Coarse and wild", w=(8.2, 11.6, 11.4, 8.8, 4.4), n=270, hair=(10.0, 14.0, 11.0), um=112, mess=.75, soft=.60, sexes=(0, 0))  # wiry hairs with skin between them, for heavy ridges; nobody gets it by chance
_b("thin", "Thin", w=(3.2, 5.2, 5.0, 3.6, 1.4), arch=1.0, n=300, hair=(5.0, 6.0, 4.5), soft=.15, auto=.25, sexes=(1, .05))
_b("feathered", "Feathered (laminated)", w=(6.4, 10.2, 10.2, 7.6, 2.5), n=600, hair=(9.0, 10.5, 7.0), comb=.85, mess=.10, soft=.25, auto=.5, sexes=(1, .08))
_b("tapered", "Defined and tapered", w=(6.0, 10.0, 9.8, 6.6, 1.7), arch=1.4, n=600, mess=.07, soft=.10, out=1.5, auto=.8, sexes=(1, .1))
_b("angular", "Sharp angle", w=(5.4, 9.0, 9.0, 6.0, 1.7), arch=2.2, tail=-1.2, mess=.08, soft=.14, auto=.3, sexes=(.6, .6))
_b("flat_thick", "Straight and thick", w=(8.0, 11.0, 11.0, 8.8, 3.4), arch=-2.4, tail=1.8, n=680, um=68, auto=.6, sexes=(.10, 1))
_b("short", "Short", w=(5.6, 9.0, 9.0, 7.2, 3.0), out=-7.0, arch=-1.0, n=440, auto=.2)
_b("unibrow", "Unibrow", w=(8.0, 11.6, 11.2, 8.4, 3.0), inner=-3.0, join=.75, n=680, um=70, mess=.3, soft=.45)
_b("slit", "Eyebrow slit", w=(6.8, 10.4, 10.4, 7.8, 2.8), n=600, um=66, slit=1)
_b("sparse", "Sparse", w=(5.2, 8.6, 8.4, 6.0, 2.0), n=220, um=52, soft=.55, auto=.25)
_b("half", "Half brows (tail missing)", w=(5.0, 8.0, 7.0, 2.0, .5), out=-14.0, n=300)
_b("bleached", "Bleached", n=430, melanin=.06)
_b("none", "No eyebrows", n=0)

# up, low = length in the middle; along = length profile from the inner to the outer corner; curl = degrees the hair turns up; fan = how far they spread
# to the outer corner; group = hairs that lean together; stick = how firmly
_L = dict(up=9.8, low=6.4, along=(.52, .80, .97, 1.05, .82), n_up=138, n_low=70, um=80, curl=62, fan=1.0, group=2.6, stick=.55, mess=.12, melanin=1.0, spikes=0, auto=0.0, sexes=(1, 1))


def _l(id, label, **kw):
    LASHES[id] = _L | kw | dict(id=id, label=label)


_l("natural", "Natural", auto=2.0)
_l("short", "Short", up=7.2, low=4.8, um=70, curl=40, auto=1.0, sexes=(.1, 1))
_l("sparse", "Sparse", up=7.8, low=5.0, n_up=78, n_low=38, um=66, auto=.3)
_l("straight", "Straight, pointing down", up=8.6, curl=16, um=76, auto=.3)
_l("long", "Long", up=11.4, low=7.2, n_up=138, n_low=74, auto=1.0, sexes=(1, .2))
_l("curled", "Curled", up=10.4, low=6.4, curl=98, n_up=134, auto=.9, sexes=(1, .05))
_l("wispy", "Wispy", up=11.6, low=6.6, n_up=118, spikes=9, group=3.4, stick=.8, curl=78, auto=.5, sexes=(1, 0))
_l("doll", "Doll eyes", up=11.6, low=7.6, along=(.62, .92, 1.12, .92, .66), n_up=145, n_low=80, curl=86, group=3.0, auto=.2, sexes=(1, 0))
_l("cat_eye", "Cat eye", up=11.8, low=6.4, along=(.42, .62, .80, 1.10, 1.12), n_up=140, curl=72, fan=1.45, group=3.0, auto=.3, sexes=(1, 0))
_l("volume", "Full volume", up=11.0, low=7.0, n_up=150, n_low=80, um=92, curl=82, group=3.0, auto=.3, sexes=(1, 0))
_l("dramatic", "Dramatic strip lashes", up=13.6, low=7.4, n_up=150, n_low=80, um=100, curl=84, spikes=11, group=4.2, stick=.85, fan=1.2)
_l("clumped", "Clumpy mascara", up=10.8, low=7.0, n_up=140, n_low=76, um=112, curl=72, group=5.2, stick=.96)
_l("white", "White lashes", melanin=.02)
_l("none", "No lashes", n_up=0, n_low=0)

# length per region (0 = shaved). cover = density; cheek, neck = shift of the cheek line and the neck line (cm); trim = shape the ends are cut to;
# only = narrow masks for special moustaches; curl = natural bend of the hair (radius, wavelength); fall = how much long hair hangs
_R = ("moustache", "soul", "chin", "corner", "jaw", "cheek", "burn", "neck")
_BD = dict(moustache=0, soul=0, chin=0, corner=0, jaw=0, cheek=0, burn=0, neck=0, cover=1.0, cheek_line=0.0, neck_line=0.0, vary=.12, curl=(1.2, 14), clump=(.35, 3.2), trim=None, only=None, comb=0.0, points=14, auto=0.0, narrow=0.0, sharp=.25, um=88)


def _d(id, label, like=None, **kw):
    BEARDS[id] = (_BD if like is None else BEARDS[like]) | kw | dict(id=id, label=label)


def _all(mm, **kw):
    return {k: mm for k in _R} | kw


_d("none", "Clean shaven", auto=2.2)
_d("shadow", "Five o'clock shadow", **_all(.55), clump=(0, 3), points=4, auto=1.1)
_d("stubble", "Stubble", **_all(1.8), clump=(0, 3), points=5, auto=1.4)
_d("heavy_stubble", "Heavy stubble", **_all(4.0, neck=2.5, cheek=3.4), clump=(.12, 2), points=7, auto=1.0)
_d("patchy", "Patchy young beard", **_all(4.5, cheek=2.0, neck=2.0), cover=.42, points=8, clump=(.15, 2), vary=.3, auto=.25)
_d("short", "Short full beard", **_all(9, neck=5, cheek=7, burn=7, moustache=8), points=10, auto=1.0)
_d("full", "Full beard", **_all(24, moustache=15, cheek=15, burn=11, neck=16, chin=34, soul=18), points=16, auto=.8, curl=(1.8, 17))
_d("long", "Long beard", **_all(70, moustache=26, cheek=30, burn=16, neck=45, chin=110, soul=40, corner=60), points=26, clump=(.55, 4.5), curl=(2.6, 24), auto=.25)
_d("wizard", "Wizard beard", **_all(190, moustache=85, cheek=70, burn=35, neck=150, chin=310, soul=120, corner=190), points=44, clump=(.62, 6), curl=(4.0, 48), vary=.22)
_d("ducktail", "Ducktail", **_all(18, moustache=14, cheek=10, burn=8, neck=14, chin=58, soul=26, corner=26), points=20, trim="point", auto=.15)
_d("viking", "Viking beard", **_all(60, moustache=45, cheek=32, burn=20, neck=45, chin=135, soul=50, corner=70), points=30, clump=(.70, 6), curl=(3.4, 26), vary=.22)
_d("goatee", "Goatee", chin=16, soul=9, points=12, auto=.25)
_d("van_dyke", "Van Dyke", chin=30, soul=10, moustache=15, points=16, trim="point", narrow=.35, comb=.8, auto=.15)
_d("circle", "Circle beard", chin=12, soul=9, moustache=9, corner=10, points=11, auto=.45)
_d("anchor", "Anchor beard", chin=14, soul=9, moustache=8, jaw=4, points=11, narrow=.5, only="anchor")
_d("balbo", "Balbo", chin=15, soul=12, corner=10, moustache=11, jaw=9, points=12, only="balbo")
_d("chin_strap", "Chin strap", chin=6, jaw=5, burn=5, points=9, only="strap", sharp=.10)
_d("chin_curtain", "Chin curtain", chin=36, jaw=26, burn=12, neck=20, cheek=6, points=16, cheek_line=-2.4)
_d("soul_patch", "Soul patch", soul=9, points=10, auto=.08)
_d("mutton_chops", "Mutton chops", burn=20, cheek=24, jaw=26, points=16, only="chops")
_d("friendly_chops", "Friendly mutton chops", burn=20, cheek=24, jaw=26, corner=18, moustache=18, points=16, only="friendly")
# a moustache alone covers the skin: about 100 hairs a square centimetre, thicker than those of the cheeks
_d("moustache", "Moustache", moustache=12, points=12, auto=.3, cover=1.45, um=98)
_d("chevron", "Chevron moustache", moustache=16, points=13, um=100, cover=1.5)
_d("handlebar", "Handlebar moustache", moustache=38, points=22, comb=1.6, only="handlebar", cover=1.3, um=94, clump=(.85, 7), curl=(.4, 20))
_d("pencil", "Pencil moustache", moustache=5.5, points=8, only="pencil", sharp=.06, cover=1.9, um=106)
_d("horseshoe", "Horseshoe moustache", moustache=17, corner=17, points=13, only="horseshoe", cover=1.3, um=94)
_d("fu_manchu", "Fu Manchu", moustache=95, points=26, only="fu", clump=(.85, 7), comb=1.2)
_d("walrus", "Walrus moustache", moustache=30, points=16, um=98, clump=(.5, 4))
