"""Sewing lines: threads of real size, the dents they press into the cloth, seams, buttonholes, bar tacks and pressed creases.

A garment brings its lines along (mesh.npz: stitch_pts uv points, stitch_n points per line, stitch_kind number of the kind). draw() paints them into the
colour, relief, roughness and shade of a garment picture of any size: at 4096 every stitch is there, small pictures only keep a fine even line.

Kinds (numbers are fixed, garments store them):
    groove   where two panels meet            fell     raised double seam, lies on the left side of the line, 8 mm
    top      ordinary topstitching            ridge    seam allowance lying on the left side, 6 mm (neckbands, yokes)
    heavy    thick jeans thread               crease   pressed edge (trousers, pleats)
    fine     shirts and blouses               blind    tiny pricks of an invisible hem
    cover    knitwear hems                    shade    soft shadow beside a laid-on piece
    bartack  dense bar at pocket corners      quilt    deep channel in padded cloth
    hole     buttonhole along the line        overlock thread loops over a raw edge, on the left side"""
from __future__ import annotations

import numba as nb
import numpy as np

KINDS = ["groove", "top", "heavy", "fine", "cover", "bartack", "hole", "overlock", "fell", "ridge", "crease", "blind", "shade", "quilt"]
MM = 1e-3
#            thread radius, visible length, gap, dent depth, dent width, pucker, wave, band height, band from, band to, bars half width, slit, reach
_T = {
    "groove": (0, 0, 0, .42, .75, .10, 9, 0, 0, 0, 0, 0, 7), "top": (.17, 2.35, .45, .16, 1.0, .09, 7, 0, 0, 0, 0, 0, 7), "heavy": (.27, 2.9, .5, .24, 1.3, .13, 8, 0, 0, 0, 0, 0, 8), "fine": (.115, 1.75, .35, .10, .8, .07, 6, 0, 0, 0, 0, 0, 6),
    "cover": (.15, 2.1, .4, .14, 1.0, .07, 6, 0, 0, 0, 0, 0, 7), "bartack": (.14, 0, .42, .05, 1.6, 0, 0, .30, 0, 0, .95, 0, 4), "hole": (.11, 0, .36, .06, 2.4, 0, 0, .28, 0, 0, 1.45, .28, 5), "overlock": (.13, 0, 2.4, .0, 1, .05, 6, .10, 0, 5, 0, 0, 7),
    "fell": (0, 0, 0, .30, .5, .10, 9, .42, 0, 8.6, 0, 0, 12), "ridge": (0, 0, 0, .30, .6, .08, 8, .26, 0, 6, 0, 0, 9), "crease": (0, 0, 0, -.55, 1.5, 0, 0, 0, 0, 0, 0, 0, 7), "blind": (.10, .7, 6.3, .05, 1.0, .10, 7, 0, 0, 0, 0, 0, 6),
    "shade": (0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 5), "quilt": (.17, 2.6, .5, 1.6, 3.0, .35, 11, 0, 0, 0, 0, 0, 14),
}
TABLE = np.array([_T[k] for k in KINDS], np.float64) * MM


def number(kind) -> int:
    return KINDS.index(kind) if isinstance(kind, str) else int(kind)


@nb.njit(cache=True, fastmath=True)
def _wobble(s, seed):
    """Slow random wave along a line, about -1..1."""
    return .55 * np.sin(s + seed) + .35 * np.sin(1.83 * s + 2.1 * seed + 1.0) + .25 * np.sin(3.1 * s + .7 * seed + 2.0)


@nb.njit(cache=True, fastmath=True)
def _draw(P, n, kind, panel_of, T, t, size, metres, panel, have_panel, color, own, col, slope, rough, ao, dist, stamp):
    """All lines one after another. dist, stamp: scratch pictures."""
    along = np.empty((size, size), np.float32)
    todo = np.empty((400000, 2), np.int32)
    a0 = 0
    for l in range(len(n)):
        q = P[a0:a0 + n[l]]
        a0 += n[l]
        k = T[kind[l]]
        r, vis, gap, dep, wid, puck, wave, bh, b0, b1, bars, slit, reach = k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11], k[12]
        reach = reach + 1.5 * t
        seed = 1.7 * l + 13.0 * (l % 7)
        cnt = 0
        s0 = 0.0
        for e in range(len(q) - 1):
            ax, ay, bx, by = q[e, 0], q[e, 1], q[e + 1, 0], q[e + 1, 1]
            dx, dy = bx - ax, by - ay
            ln = np.sqrt(dx * dx + dy * dy)
            if ln < 1e-9:
                continue
            dx, dy = dx / ln, dy / ln
            j0, j1 = max(0, int((min(ax, bx) - reach) / t)), min(size - 1, int((max(ax, bx) + reach) / t) + 1)
            i0, i1 = max(0, int((metres - max(ay, by) - reach) / t)), min(size - 1, int((metres - min(ay, by) + reach) / t) + 1)
            for i in range(i0, i1 + 1):
                y = metres - (i + .5) * t
                for j in range(j0, j1 + 1):
                    x = (j + .5) * t
                    u = (x - ax) * dx + (y - ay) * dy
                    d = -(x - ax) * dy + (y - ay) * dx  # positive: left of the line
                    over = u - min(max(u, 0.0), ln)
                    m = np.sqrt(d * d + over * over)
                    if m > reach or (have_panel and panel[i, j] != panel_of[l]):
                        continue
                    new = stamp[i, j] != l
                    if new and cnt < len(todo):
                        stamp[i, j] = l
                        todo[cnt, 0], todo[cnt, 1] = i, j
                        cnt += 1
                    if new or m < abs(dist[i, j]) - 1e-9:
                        dist[i, j] = m if d >= 0 else -m
                        along[i, j] = s0 + u
            s0 += ln
        L = s0
        rr = max(r, .001 * MM)
        per = vis + gap
        soft = np.sqrt(wid * wid + .36 * t * t)
        amp = dep * wid / soft
        fade = min(1.0, max(0.0, (1.5 * MM - t) / (.9 * MM)))  # relief of single threads disappears in small pictures
        tone = own[l] < .5
        for c in range(cnt):
            i, j = todo[c]
            d, s = float(dist[i, j]), float(along[i, j])
            # direction in which d grows, from the neighbours of the distance picture
            gx = gy = 0.0
            if 0 < j < size - 1 and stamp[i, j - 1] == l and stamp[i, j + 1] == l:
                gx = (dist[i, j + 1] - dist[i, j - 1]) / (2 * t)
            if 0 < i < size - 1 and stamp[i - 1, j] == l and stamp[i + 1, j] == l:
                gy = (dist[i - 1, j] - dist[i + 1, j]) / (2 * t)
            g = np.sqrt(gx * gx + gy * gy)
            if g < .3 or g > 1.8:
                gx, gy, g = 0.0, 0.0, 1.0
            gx, gy = gx / g, gy / g
            tx, ty = gy, -gx  # along the line
            hd = hs = 0.0  # slopes across and along
            sh = 1.0
            if dep != 0:
                z = np.exp(-(d / soft) ** 2)
                w = 1.0 + (.35 * _wobble(s / (.35 * wave + 1e-9), seed) if wave > 0 else 0.0)
                hd += 2 * d / (soft * soft) * amp * w * z
                sh *= 1 - min(.5, .55 * abs(amp) / (.5 * MM)) * np.exp(-(d / (.62 * soft)) ** 2) * (1.0 if dep > 0 else 0.0)
            if puck > 0 and wave > 0:
                f = np.exp(-(d / (3.2 * MM)) ** 2)
                w1 = _wobble(6.283 * s / wave, seed + (3.0 if d > 0 else 0.0))
                w2 = _wobble(6.283 * (s + .15 * wave) / wave, seed + (3.0 if d > 0 else 0.0))
                hs += puck * f * (w2 - w1) / (.15 * wave)
                hd += -2 * d / (3.2 * MM) ** 2 * puck * f * w1
            if b1 > b0:
                e0 = .55 * MM + .5 * t
                x0, x1 = (d - b0) / e0, (d - b1) / e0
                hd += bh * (np.exp(-x0 * x0) - np.exp(-x1 * x1)) / (e0 * 1.772)
            if slit == 0 and wid > 0 and kind[l] == 12:  # shade
                if d < .3 * MM:
                    sh *= 1 - .55 * np.exp(-max(-d, 0.0) / (1.4 * MM + .5 * t))
            slope[i, j, 0] += hd * gx + hs * tx
            slope[i, j, 1] += hd * gy + hs * ty
            ao[i, j] *= sh
            # threads
            cov, td, ts, dark = 0.0, 0.0, 0.0, 0.0
            if bars > 0:  # dense threads across the line
                e0 = .5 * t
                m = abs(d)
                body = min(1.0, max(0.0, (bars - m) / (2 * e0) + .5)) * min(1.0, max(0.0, (m - slit) / (2 * e0) + .5) if slit > 0 else 1.0)
                if s < -bars or s > L + bars:
                    body = 0.0
                x = 6.283 * (s + .12 * d) / gap
                rib = min(1.0, max(0.0, (gap - t) / (.7 * gap)))
                cov = body
                ts = -np.sin(x) * .55 * rib
                td = -np.sign(d) * bh * 1.6 / bars * (m / bars) ** 3 * 4
                dark = .28 * rib * (.5 - .5 * np.cos(x))
                if slit > 0 and m < slit + e0:
                    ao[i, j] *= 1 - .92 * min(1.0, (slit + e0 - m) / (2 * e0))
                    for a in range(3):
                        col[i, j, a] *= 1 - .8 * min(1.0, (slit + e0 - m) / (2 * e0))
            elif kind[l] == 7:  # overlock
                if 0 < d < b1:
                    x = (s + .5 * d) / gap
                    x = (x - np.floor(x) - .5) * gap
                    y = (s - .22 * d) / gap
                    y = (y - np.floor(y) - .5) * gap
                    m = min(abs(x), abs(y), abs(d - b1 + .4 * MM), abs(d - .55 * b1))
                    cov = min(1.0, max(0.0, (rr - m) / t + .5)) * min(1.0, 2 * rr / t + .15)
            elif r > 0 and s > .2 * per and s < L - .2 * per:
                x = (s + .06 * d) / per + .13 * np.sin(seed)
                x = (x - np.floor(x) - .5) * per
                y = d - .055 * x - .10 * rr * np.sin(3.1 * np.floor((s + .06 * d) / per) + seed)
                h = max(abs(x) - (.5 * vis - rr), 0.0)
                m = np.sqrt(y * y + h * h)
                dash = min(1.0, max(0.0, (rr - m) / t + .5)) * min(1.0, 2.0 * rr / t)
                line = min(1.0, max(0.0, (max(rr, .5 * t) - abs(y)) / t + .5)) * min(1.0, 2.0 * rr / t) * vis / per
                f = min(1.0, max(0.0, (t - .22 * per) / (.2 * per)))
                cov = dash * (1 - f) + line * f
                if cov > 0:
                    v = min(max(y / rr, -.93), .93)
                    td = -v / np.sqrt(1 - v * v) * .75 * fade
                    ts = -4 * .55 * rr / (.5 * vis) * (x / (.5 * vis)) ** 3 * fade * 1.6
                    # twist of the thread
                    if t < .16 * MM:
                        dark = .16 * (.5 + .5 * np.sin(6.283 * (x + 1.1 * y) / (1.9 * rr)))
                # the needle holes and the shadow the thread throws
                hole = np.sqrt(d * d + (abs(x) - .5 * per) ** 2)
                ao[i, j] *= 1 - .5 * fade * np.exp(-(hole / (1.25 * rr + .3 * t)) ** 2) * (1 - cov)
                ao[i, j] *= 1 - .30 * fade * np.exp(-(max(m - rr, 0.0) / (.9 * rr + .2 * t)) ** 2) * (1 - cov)
            if cov > 0:
                cov = min(cov, 1.0)
                for a in range(3):
                    b = min(col[i, j, a] * 1.10 + .012, .92) if tone else color[l, a]
                    col[i, j, a] = col[i, j, a] * (1 - cov) + b * (1 - dark) * cov
                slope[i, j, 0] = slope[i, j, 0] * (1 - cov) + (td * gx + ts * tx) * cov
                slope[i, j, 1] = slope[i, j, 1] * (1 - cov) + (td * gy + ts * ty) * cov
                rough[i, j] = rough[i, j] * (1 - .55 * cov) + .30 * cov


def _panels(P, n, S, t, size, metres):
    """Which panel each line lies on: the most common one just beside its points."""
    out = np.zeros(len(n), np.int64)
    a = 0
    for l, k in enumerate(n):
        q = P[a:a + k]
        a += k
        g = np.gradient(q, axis=0) if k > 1 else np.zeros_like(q)
        g /= np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]
        w = np.stack([-g[:, 1], g[:, 0]], 1)
        best = []
        for d in (0, 1.6, -1.6, 3.2, -3.2):
            r = q + w * d * t
            i, j = np.clip(((metres - r[:, 1]) / t).astype(int), 0, size - 1), np.clip((r[:, 0] / t).astype(int), 0, size - 1)
            m = S.mask[i, j]
            best.append(S.panel[i, j][m])
            if len(best[0]) > .6 * k:
                break
        best = np.concatenate(best)
        out[l] = np.bincount(best).argmax() if len(best) else -1
    return out


def draw(item, style, S, col, slope, rough, ao):
    """Adds the garment's sewing lines. style["thread"]: colour of the thread, else the garment's own (item.json "thread") or the colour of the cloth."""
    from . import fabric

    m = item.mesh
    P = np.ascontiguousarray(m["stitch_pts"], np.float64) * item.metres
    n, kind = m["stitch_n"].astype(np.int64), m["stitch_kind"].astype(np.int64)
    if not len(n) or style.get("no_stitches"):
        return col, slope, rough, ao
    size = S.size
    t = item.metres / size
    own = np.zeros(len(n))
    color = np.zeros((len(n), 3))
    lin = lambda h: fabric.to_linear(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)).astype(float)
    table = item.info.get("threads", {})  # {"heavy": "#..."}: colour per kind
    for k in np.unique(kind):
        h = style.get("thread") if k != number("hole") or style.get("thread") else ""
        h = h or table.get(KINDS[k]) or item.info.get("thread")
        if h:
            own[kind == k], color[kind == k] = 1, lin(h)
    have = getattr(S, "panel", None) is not None
    pan = _panels(P, n, S, t, size, item.metres) if have else np.zeros(len(n), np.int64)
    c, s, r, a = (np.ascontiguousarray(x, np.float32).copy() if x.dtype != np.float32 or not x.flags.c_contiguous or not x.flags.writeable else x for x in (col, slope, rough, ao))
    _draw(P, n, kind, pan, TABLE, float(t), int(size), float(item.metres), S.panel.astype(np.int32) if have else np.zeros((1, 1), np.int32), have, color, own, c, s, r, a, np.zeros((size, size), np.float32), np.full((size, size), -1, np.int32))
    return c, s, r, a
