"""Hair colour: melanin like in real hair, dyes, greying. Everything ends as an absorption per channel, which gives both the strand shader's
numbers and the colour a mass of hair shows (used for cards, stubble and the scalp)."""
from __future__ import annotations

import numpy as np

EU, PH = np.array([.506, .841, 1.653]), np.array([.343, .733, 1.924])  # absorption of dark and of reddish melanin
# melanin 0 white .. 1 black, redness 0 ash .. 1 ginger
NATURAL = {
    "black": ("Black", .95, .12), "soft_black": ("Soft black", .86, .24), "dark_brown": ("Dark brown", .73, .36), "brown": ("Brown", .60, .42), "chestnut": ("Chestnut", .56, .64), "light_brown": ("Light brown", 0.39, 0.6), "ash_brown": ("Ash brown", 0.49, 0.22),
    "auburn": ("Auburn", .54, .90), "red": ("Natural red", .46, 1.0), "ginger": ("Ginger", .35, 1.0), "strawberry": ("Strawberry blond", 0.2, 1.0), "dark_blond": ("Dark blond", 0.245, 0.70), "honey": ("Honey blond", 0.205, 0.86), "blond": ("Blond", 0.165, 0.82), "ash_blond": ("Ash blond", 0.21, 0.42),
    "light_blond": ("Light blond", 0.11, 0.76), "platinum": ("Platinum blond", 0.045, 0.5), "grey": ("Grey", .23, .02), "silver": ("Silver", .10, .0), "white": ("White", .012, .0),
}
# grey hair is a mix of white hairs and hairs that still have their colour: share of white ones, melanin and redness of the others
GREYED = {"grey": (.70, .82, .05), "silver": (.93, .74, .04), "white": (1.0, .012, .0)}
FASHION = {"dyed_black": ("Blue black (dyed)", "#0b0d16"), "cherry": ("Cherry red (dyed)", "#6d0f1c"), "bright_red": ("Bright red (dyed)", "#b3140f"), "copper": ("Copper (dyed)", "#a8481a"), "orange": ("Orange (dyed)", "#d8621a"), "yellow": ("Yellow (dyed)", "#d9b32a"), "green": ("Green (dyed)", "#1f7a45"),
           "mint": ("Mint (dyed)", "#8fd3b4"), "teal": ("Teal (dyed)", "#137075"), "blue": ("Blue (dyed)", "#1d4fb0"), "pastel_blue": ("Pastel blue (dyed)", "#94b8dc"), "purple": ("Purple (dyed)", "#5a2688"), "lavender": ("Lavender (dyed)", "#b6a2d4"), "pink": ("Pink (dyed)", "#d9618f"),
           "pastel_pink": ("Pastel pink (dyed)", "#e7afc0"), "burgundy": ("Burgundy (dyed)", "#471021")}


def melanin_sigma(m, red):
    m = np.asarray(m, float)
    q = -np.log(np.maximum(1 - m, 1e-4))
    warm = np.clip(1 - m / .5, 0, 1)[..., None] * np.clip(m / .08, 0, 1)[..., None]  # measured in the renderer: blond is pale gold, not orange
    red = np.asarray(red, float)
    copper = 1 - np.clip((red - .78) / .22, 0, 1)[..., None] * np.array([.40, .04, .0])  # real red hair lets red light through: copper, not golden brown
    return q[..., None] * copper * (1 + warm * np.array([-.46, -.25, -.28])) * (EU * (1 - np.asarray(red, float)[..., None]) + PH * np.asarray(red, float)[..., None])


def albedo(sigma, rough=.30):
    """Colour of a thick mass of hair for an absorption (inverse of the usual albedo inversion)."""
    d = 5.969 - .215 * rough + 2.532 * rough ** 2 - 10.73 * rough ** 3 + 5.574 * rough ** 4 + .245 * rough ** 5
    return np.exp(-np.sqrt(np.maximum(sigma, 0)) * d)


def seen(sigma):
    """What hair of this absorption looks like in soft light: body colour plus the white of its surface shine. Linear RGB."""
    a = albedo(np.asarray(sigma, float))
    return np.clip(.80 * a ** .82 + .010, 0, 1)


def for_strands(sigma, dyed=1.0):
    """The absorption real strands need for the hue of a dye. Measured: path traced hair throws back at most .4 of the light, so a strong channel is cut off while
    the weak ones are not, and rose became a dusty violet. All channels are brought down alike instead. Natural colours are tuned without this."""
    s = np.asarray(sigma, float)
    if dyed <= 0:
        return s
    c = seen(s)
    top = np.maximum(c.max(-1, keepdims=True), 1e-4)
    y = c * .40 * (1 - np.exp(-top / .30)) / top
    return s * (1 - dyed) + dye_sigma(-.30 * np.log(1 - np.minimum(y / .40, .995))) * dyed


def dye_sigma(rgb):
    """Absorption that makes a mass of hair look like this linear RGB colour."""
    c = np.clip((np.asarray(rgb, float) - .010) / .80, .0004, .97) ** (1 / .82)
    return (np.log(c) / 5.80) ** 2
