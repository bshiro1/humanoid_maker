"""Pupil outlines. Each shape is a distance from the centre for every direction, so the iris fibres can stretch around it."""
from __future__ import annotations

import numpy as np

TAU = 2 * np.pi


def _outline(points, th):
    """Distance from the origin to a closed outline that every ray crosses once."""
    P = np.asarray(points, float)
    P = np.concatenate([np.linspace(a, b, 24, endpoint=False) for a, b in zip(P, np.roll(P, -1, 0))])
    a = np.arctan2(P[:, 1], P[:, 0]) % TAU
    o = np.argsort(a)
    a, r = a[o], np.hypot(*P[o].T)
    return np.interp(th % TAU, np.r_[a[-1] - TAU, a, a[0] + TAU], np.r_[r[-1], r, r[0]])


def _lens(w, h, th, sharp=2.0):
    """Slit with pointed (sharp > 1.5) or round ends; w and h are half sizes."""
    y = np.linspace(-1, 1, 181)
    x = (1 - np.abs(y) ** 1.6) ** (sharp / 2)
    return _outline(np.concatenate([np.stack([x * w, y * h], 1), np.stack([-x * w, y * h], 1)[::-1]])[1:-1], th)


def _rays(n, inner, th, turn=0.0, power=1.0):
    k = np.abs(((th - turn) * n / TAU) % 1 * 2 - 1)
    return inner + (1 - inner) * k ** power


def outline(shape, radius, th):
    """radius: size of the pupil in mm if it were round. th: directions in radians, 0 = the character's left, 90 degrees = up."""
    th = np.asarray(th, float)
    r = float(radius)
    big = float(np.clip((r - .8) / 2.7, 0, 1))  # slit pupils open up when they widen
    if shape == "cat":
        return _lens(.32 + 2.4 * big ** 1.5, min(2.1 + 2.0 * big + .35 * r, 4.7), th, 2.0 - .7 * big)
    if shape == "snake":
        return _lens(.20 + 1.1 * big ** 1.4, min(3.2 + 1.5 * big, 4.8), th, 1.5)
    if shape == "goat":
        a, b = min(1.7 + 1.0 * r, 4.4), .55 + .75 * big + .12 * r
        c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
        return ((c / a) ** 5 + (s / b) ** 5) ** (-1 / 5)
    if shape == "star":
        pts = [(r * 1.55 * (1 if i % 2 == 0 else .42) * np.cos(np.pi / 2 + i * np.pi / 5), r * 1.55 * (1 if i % 2 == 0 else .42) * np.sin(np.pi / 2 + i * np.pi / 5)) for i in range(10)]
        return _outline(pts, th)
    if shape == "heart":
        t = np.linspace(0, TAU, 200, endpoint=False)
        x, y = 16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        return _outline(np.stack([x, y + 1.0], 1) * r * 1.35 / 15, th)
    if shape == "diamond":
        return _outline([(r * .85, 0), (0, r * 1.45), (-r * .85, 0), (0, -r * 1.45)], th)
    if shape == "triangle":
        return _outline([(r * 1.5 * np.cos(np.pi / 2 + i * TAU / 3), r * 1.5 * np.sin(np.pi / 2 + i * TAU / 3)) for i in range(3)], th)
    if shape == "square":
        c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
        return r * .95 / np.maximum(c, s)
    if shape == "cross":
        a, b = 1.55 * r, .46 * r
        c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
        hi, lo = np.maximum(c, s), np.minimum(c, s)
        return np.minimum(a / hi, b / np.maximum(lo, b / a / 1.2))
    if shape == "flower":
        return r * (.78 + .42 * np.abs(np.cos(2.5 * (th - np.pi / 2))) ** .8)
    if shape == "keyhole":  # coloboma: the pupil runs out into a notch below
        d = np.abs((th + np.pi / 2 + np.pi) % TAU - np.pi)
        return np.maximum(r, np.minimum(.42 * r / np.maximum(np.sin(np.minimum(d, 1.5)), 1e-3), 4.9) * (d < 1.2))
    if shape == "aperture":  # seven straight blades
        d = (th % (TAU / 7)) - np.pi / 7
        return r * np.cos(np.pi / 7) / np.cos(d) * 1.05
    # round, but not perfectly
    return r * (1 + .010 * np.cos(2 * th + .7) + .006 * np.cos(3 * th + 2.1) + .004 * np.cos(5 * th))


SHAPES = [("round", "Round"), ("cat", "Cat"), ("snake", "Snake"), ("goat", "Goat"), ("star", "Star"), ("heart", "Heart"), ("diamond", "Diamond"), ("triangle", "Triangle"), ("square", "Square"), ("cross", "Cross"),
          ("flower", "Flower"), ("keyhole", "Keyhole (coloboma)"), ("aperture", "Camera aperture"), ("none", "No pupil")]
