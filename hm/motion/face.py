"""Moving faces: lip-sync from text or from sound timings, blinking, small eye movements, moods that come and go. Everything is weights of the ARKit shapes over time.

    speak("Hello, my name is Ada.")                    -> dict(fps, seconds, morphs {shape: (T,)}, head (T, 3) degrees, sounds [(name, start, end)], loop False)
    speak([("HH", 0, .08), ("EH", .08, .2), ...])      the same from the timing of a speech tool: visemes (PP aa ...), ARPAbet (AH0 ...) or IPA
    alive(seconds, seed)                               blinks and eye movements for any length
    moods([(0, "neutral"), (1.5, "happy", .8)], 4.0)   one mood flows into the next
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import core

FPS = core.FPS
# ---------------------------------------------------------------- letters to sounds (the fifteen shapes of speech tools)
WORDS = {w: v.split() for w, v in (x.split(":") for x in (
    "a:U|the:TH U|of:O FF|to:DD U|and:aa nn DD|you:I U|is:I SS|are:aa RR|was:U aa SS|were:U E RR|have:kk aa FF|i:aa I|my:PP aa I|we:U I|he:kk I|she:CH I|they:TH E I|one:U aa nn|two:DD U|do:DD U|does:DD aa SS|"
    "what:U aa DD|who:kk U|said:SS E DD|there:TH E RR|their:TH E RR|here:kk I RR|your:I O RR|our:aa U RR|hello:kk E nn O U|people:PP I PP nn|because:PP I kk O SS|love:nn aa FF|come:kk aa PP|some:SS aa PP|"
    "know:nn O U|no:nn O U|go:kk O U|so:SS O U|now:nn aa U|how:kk aa U|out:aa U DD|time:DD aa I PP|name:nn E I PP|right:RR aa I DD|night:nn aa I DD|good:kk U DD|could:kk U DD|would:U U DD|should:CH U DD|"
    "through:TH RR U|though:TH O U|thought:TH O DD|enough:I nn aa FF|laugh:nn aa FF|eye:aa I|eyes:aa I SS|world:U E RR nn DD|word:U E RR DD|work:U E RR kk|heart:kk aa RR DD|friend:FF RR E nn DD|"
    "very:FF E RR I|never:nn E FF E RR|over:O U FF E RR|only:O U nn nn I|ever:E FF E RR|give:kk I FF|live:nn I FF|sorry:SS O RR I|please:PP nn I SS|thank:TH aa nn kk|thanks:TH aa nn kk SS|welcome:U E nn kk aa PP|"
    "yes:I E SS|okay:O U kk E I|dead:DD E DD|head:kk E DD|ready:RR E DD I|money:PP aa nn I|move:PP U FF|water:U O DD E RR|sword:SS O RR DD|war:U O RR|any:E nn I|many:PP E nn I|again:U kk E nn|says:SS E SS|"
    "this:TH I SS|that:TH aa DD|with:U I TH|from:FF RR aa PP|not:nn O DD|be:PP I|me:PP I|it:I DD|in:I nn|on:O nn|at:aa DD|all:O nn|for:FF O RR|human:kk I U PP aa nn|real:RR I nn|face:FF E I SS|goodbye:kk U DD PP aa I"
).split("|"))}
RULES = [(re.compile(p), v.split()) for p, v in (
    ("tion", "CH U nn"), ("sion", "CH U nn"), ("ture", "CH E RR"), ("ough", "O U"), ("augh", "O"), ("eigh", "E I"), ("igh", "aa I"), ("tch", "CH"), ("dge", "CH"), ("sch", "SS kk"), ("all", "O nn"), ("alk", "O kk"), ("eau", "O U"),
    ("ch", "CH"), ("sh", "CH"), ("th", "TH"), ("ph", "FF"), ("wh", "U"), ("ck", "kk"), ("ng", "nn kk"), ("qu", "kk U"), ("kn", "nn"), ("wr", "RR"), ("gh", ""), ("mb$", "PP"),
    ("ee", "I"), ("ea", "I"), ("oo", "U"), ("ou", "aa U"), ("ow", "aa U"), ("oi", "O I"), ("oy", "O I"), ("ai", "E I"), ("ay", "E I"), ("ey", "I"), ("ie", "I"), ("oa", "O U"), ("au", "O"), ("aw", "O"), ("ew", "U"), ("ue$", "U"), ("ui", "U"),
    ("ar", "aa RR"), ("er", "E RR"), ("ir", "E RR"), ("ur", "E RR"), ("or", "O RR"), ("les$", "nn SS"), ("le$", "nn"),
    ("a(?=[^aeiouwxy]e$)", "E I"), ("i(?=[^aeiouwxy]e$)", "aa I"), ("o(?=[^aeiouwxy]e$)", "O U"), ("u(?=[^aeiouwxy]e$)", "U"), ("e(?=[^aeiouwxy]e$)", "I"),
    ("(?<=[bcdfgklmnprstvz])e$", ""), ("(?<=[^td])ed$", "DD"), ("^y", "I"), ("y$", "I"), ("c(?=[eiy])", "SS"), ("g(?=[ey])", "CH"), ("x", "kk SS"),
    ("bb|pp|mm", "PP"), ("tt|dd", "DD"), ("ss|zz", "SS"), ("ll|nn", "nn"), ("ff", "FF"), ("rr", "RR"), ("gg|cc", "kk"),
    ("[bpm]", "PP"), ("[fv]", "FF"), ("[td]", "DD"), ("[kgcq]", "kk"), ("h", "kk"), ("j", "CH"), ("[sz]", "SS"), ("[nl]", "nn"), ("r", "RR"), ("w", "U"), ("a", "aa"), ("e", "E"), ("[iy]", "I"), ("o", "O"), ("u", "aa"))]
VOWELS = {"aa", "E", "I", "O", "U"}
ARPA = {"aa": "AA AE AH AY AW", "E": "EH ER EY", "I": "IH IY Y", "O": "AO OW OY", "U": "UH UW W", "PP": "B P M", "FF": "F V", "TH": "TH DH", "DD": "D T", "kk": "K G HH NG", "CH": "CH JH SH ZH", "SS": "S Z", "nn": "N L", "RR": "R", "sil": "SIL SP PAU"}
IPA = {"aa": "a ɑ æ ʌ ə ɐ", "E": "e ɛ ɜ ɝ ɚ", "I": "i ɪ j", "O": "o ɔ ɒ", "U": "u ʊ w", "PP": "p b m", "FF": "f v", "TH": "θ ð", "DD": "t d ɾ", "kk": "k ɡ g h ŋ", "CH": "ʃ ʒ tʃ dʒ", "SS": "s z", "nn": "n l", "RR": "r ɹ"}
_SOUND = {s: k for t in (ARPA, IPA) for k, v in t.items() for s in v.split()}
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
# seconds of a sound at normal speed, and how firmly the mouth insists on its shape
LONG = {"aa": .115, "E": .10, "I": .085, "O": .115, "U": .10, "PP": .085, "FF": .09, "TH": .08, "DD": .06, "kk": .065, "CH": .10, "SS": .095, "nn": .065, "RR": .07}
FIRM = {"PP": 3.2, "FF": 2.2, "CH": 1.5, "U": 1.4, "O": 1.25, "aa": 1.1, "E": 1.0, "I": 1.0, "SS": 1.0, "TH": 1.1, "RR": .75, "nn": .55, "DD": .55, "kk": .4, "sil": .9}


def sounds(word):
    w = re.sub("[^a-z]", "", word.lower())
    if w in WORDS:
        return list(WORDS[w])
    out, i = [], 0
    while i < len(w):
        for p, v in RULES:
            m = p.match(w, i)
            if m and m.end() > i:
                out += v
                i = m.end()
                break
        else:
            i += 1
    return out


def timing(text, seconds=None, rate=1.0):
    """[(sound, start, end)], [(word start, stressed?)], pauses [(start, end)]"""
    seq, words, rests, t = [("sil", 0.0, .14)], [], [], .14
    text = re.sub(r"\d+", lambda m: " ".join(NUMBERS[int(m[0])] if int(m[0]) <= 12 else " ".join(NUMBERS[int(c)] for c in m[0]) for _ in (0,)), str(text))
    small = {"a", "the", "of", "to", "and", "is", "are", "was", "in", "on", "at", "for", "it", "i", "you", "he", "she", "we", "my", "with", "that", "this", "be", "have"}
    for tok in re.findall(r"[A-Za-z']+|[.!?;:,\-—…]+", text):
        if not tok[0].isalpha():
            gap = .20 if tok[0] in ",-—:;" else .42
            seq.append(("sil", t, t + gap)), rests.append((t, t + gap))
            t += gap
            continue
        light = tok.lower() in small
        words.append((t, not light))
        q = sounds(tok)
        strong = next((i for i, s in enumerate(q) if s in VOWELS), -1)
        for i, s in enumerate(q):
            d = LONG[s] * (.78 if light else 1.0) * (1.25 if i == strong and not light else 1.0)
            if i and q[i - 1] in VOWELS and s in ("I", "U"):
                d *= .75  # the second half of a double vowel
            seq.append((s, t, t + d))
            t += d
    seq.append(("sil", t, t + .22))
    end = t + .22
    k = (seconds / end) if seconds else 1 / rate
    f = lambda q: [(s, a * k, b * k) for s, a, b in q]
    return f(seq), [(a * k, b) for a, b in words], [(a * k, b * k) for a, b in rests]


def _known(s):
    s = str(s)
    if s in FIRM:
        return s
    b = re.sub(r"[\dˈˌː]", "", s)
    low = {k.lower(): k for k in FIRM}
    return _SOUND.get(b) or _SOUND.get(b.upper()) or _SOUND.get(b.lower()) or low.get(b.lower(), "sil")


def speak(text, seconds=None, mood=None, strength=1.0, seed=0, rate=1.0, eyes=True):
    """Speech for the face. text: English text, or [(sound, start, end)] from a speech tool. seconds: stretch to the length of a recording."""
    from .. import poses

    if isinstance(text, str):
        seq, words, rests = timing(text, seconds, rate)
    else:
        seq = [(_known(s), float(a), float(b)) for s, a, b in text]
        end = seq[-1][2] if seq else .5
        rests = [(a, b) for s, a, b in seq if s == "sil" and b - a > .15]
        words = [(a, b - a > .09) for s, a, b in seq if s in VOWELS]
        seq = [("sil", 0.0, seq[0][1])] + seq if seq and seq[0][1] > 0 else seq
        if seconds and seconds > end:
            seq.append(("sil", end, seconds))
    T = max(int(math.ceil(seq[-1][2] * FPS)) + 1, 2)
    t = np.arange(T) / FPS
    rng = np.random.default_rng(seed)
    # every sound pulls the mouth toward its shape: it begins before it is heard and fades after it, and firm sounds win over soft neighbours
    num, den = {}, np.full(T, 1e-3)
    for s, a, b in seq:
        m, w = (a + b) / 2 - .015, max(b - a, .04)
        x = np.abs(t - m)
        up, dn = w * .5 + .045, w * .5 + .055
        q = np.where(t < m, x / up, x / dn)
        dom = FIRM[s] * np.exp(-1.3 * q ** 2)
        den += dom
        for k, v in poses.viseme(s).items():
            num[k] = num.get(k, 0) + dom * v
    m = {k: v / den for k, v in num.items()}
    loud = core.soft(.86 + .20 * np.interp(t, np.linspace(0, t[-1], max(int(t[-1] * 2.2), 2)), rng.random(max(int(t[-1] * 2.2), 2))), 2)
    m = {k: np.clip(v * strength * (loud if k in ("jawOpen", "mouthLowerDownLeft", "mouthLowerDownRight") else 1), 0, 1) for k, v in m.items()}
    shut = np.zeros(T)  # lips really meet on p, b and m, however short
    for s, a, b in seq:
        if s == "PP":
            c = (a + b) / 2
            i = int(round(c * FPS))
            if 0 <= i < T:
                shut = np.maximum(shut, np.clip(1 - np.abs(t - i / FPS) / .06, 0, 1))
    for k in ("jawOpen", "mouthFunnel", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight"):
        if k in m:
            m[k] = m[k] * (1 - .92 * shut)
    if "mouthPressLeft" in m:
        for k in ("mouthPressLeft", "mouthPressRight"):
            m[k] = np.maximum(m[k], .45 * shut)
    head = np.zeros((T, 3))
    for a, big in words:  # stressed words: brows go up a little and the head beats time
        if big and rng.random() < .62:
            w = np.exp(-((t - a - .10) / .13) ** 2)
            h = rng.uniform(.5, 1)
            head[:, 0] += 2.6 * h * w
            head[:, 1] += rng.uniform(-1.6, 1.6) * np.exp(-((t - a - .15) / .35) ** 2)
            if rng.random() < .5:
                for k, v in (("browInnerUp", .22), ("browOuterUpLeft", .15), ("browOuterUpRight", .15)):
                    m[k] = np.clip(m.get(k, 0) + v * h * np.exp(-((t - a - .08) / .16) ** 2), 0, 1)
    if isinstance(text, str) and text.strip().endswith("?"):
        w = core.ease((t - (t[-1] - .8)) / .5)
        m["browInnerUp"] = np.clip(m.get("browInnerUp", 0) + .3 * w, 0, 1)
        head[:, 2] += 3 * w
        head[:, 0] -= 1.5 * w
    if mood:
        over(m, poses.mood(mood, .62), np.ones(T))
    out = {"fps": FPS, "seconds": T / FPS, "loop": False, "morphs": m, "head": core.soft(head, 1.2), "sounds": seq}
    if eyes:
        a = alive(T / FPS, seed, at=[r[0] + .05 for r in rests], frames=T)
        merge(m, a["morphs"])
        out["eyes"] = a["eyes"]
    out["morphs"] = {k: np.asarray(v, np.float32) for k, v in m.items() if np.max(v) > .002}
    return out


# ---------------------------------------------------------------- eyes and moods
MOUTH = ("mouth", "jaw", "tongue")


def over(m, weights, w):
    """Lays a mood over other weights: speech keeps the jaw, the mood keeps corners, cheeks and brows"""
    for k, v in weights.items():
        if k in ("jawOpen", "mouthClose", "tongueOut"):
            m[k] = np.maximum(m.get(k, 0), v * w * .35)
        else:
            m[k] = np.clip(m.get(k, 0) + v * w * (.7 if k.startswith("mouth") else 1), 0, 1)
    return m


def merge(m, n):
    for k, v in n.items():
        m[k] = np.maximum(m.get(k, 0), v)
    return m


def alive(seconds, seed=0, at=(), loop=False, blinks=True, frames=None):
    """Blinks (closing takes 80 ms, opening 180 ms) and small jumps of the eyes. -> dict(morphs, eyes (T, 2): radians to the left, up). `at`: moments when a blink is likely."""
    from .. import poses

    T = frames or int(round(seconds * FPS)) + 1
    t = np.arange(T) / FPS
    end = t[-1]
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 11])
    lid = np.zeros(T)
    if blinks and end > 1.0:
        when, x = [a for a in at if a > .1 and rng.random() < .75], rng.uniform(.5, 2.2) if end > 2.6 else end * .5
        while x < end - .35:
            if all(abs(x - w) > .9 for w in when):
                when.append(x)
                if rng.random() < .12:
                    when.append(x + .32)  # now and then twice
            x += float(np.clip(rng.gamma(4, .95), 1.4, 7.5))
        for w in when:
            d = t - w
            s = np.where(d < 0, 0, np.where(d < .08, core.ease(d / .08), np.where(d < .11, 1, 1 - core.ease((d - .11) / .20))))
            lid = np.maximum(lid, s * rng.uniform(.92, 1))
    e = np.zeros((T, 2))
    x = 0.0
    gaze = np.zeros(2)
    while x < end:
        i, k = int(x * FPS), rng.random()
        new = rng.normal(0, 1, 2) * ([.020, .012] if k < .75 else [.075, .035]) + (0 if k > .75 else gaze * .3)
        e[i:] = new
        if i > 0:
            e[i] = (new + gaze) / 2  # a jump takes about 40 ms
        gaze = new
        x += float(np.clip(rng.gamma(2.2, .5), .25, 3.0))
    if loop:
        e -= e[-1]
        n = min(3, T - 1)
        e[:n + 1] *= np.linspace(0, 1, n + 1)[:, None]
    m = {"eyeBlinkLeft": lid, "eyeBlinkRight": lid * .985}
    for a, (pos, neg), g in ((0, ("Out", "In"), poses.GAZE_X), (1, ("Up", "Down"), poses.GAZE_Y)):
        v = e[:, a] / g
        if a == 0:
            m |= {"eyeLookOutLeft": np.maximum(v, 0), "eyeLookInRight": np.maximum(v, 0), "eyeLookInLeft": np.maximum(-v, 0), "eyeLookOutRight": np.maximum(-v, 0)}
        else:
            m |= {f"eyeLook{pos}{s}": np.maximum(v, 0) for s in ("Left", "Right")} | {f"eyeLook{neg}{s}": np.maximum(-v, 0) for s in ("Left", "Right")}
    return {"fps": FPS, "morphs": {k: v.astype(np.float32) for k, v in m.items() if v.max() > 1e-4}, "eyes": e}


def moods(keys, seconds=None, change=.45, seed=0, eyes=True):
    """[(second, mood) or (second, mood, strength)] -> weights over time. A face changes in about half a second; brows and eyes go a little before the mouth."""
    from .. import poses

    keys = sorted((float(k[0]), str(k[1]), float(k[2]) if len(k) > 2 else 1.0) for k in keys)
    seconds = seconds or keys[-1][0] + 2
    T = int(round(seconds * FPS)) + 1
    t = np.arange(T) / FPS
    m = {}
    sets = [poses.mood(n, s) for _, n, s in keys]
    for k in {k for s in sets for k in s}:
        lead = 0 if k.startswith(MOUTH) else -.06
        y = np.full(T, sets[0].get(k, 0.0))
        for (a, _, _), s in zip(keys[1:], sets[1:]):
            w = core.ease((t - a - lead) / change)
            y = y * (1 - w) + s.get(k, 0.0) * w
        m[k] = y * (1 + .05 * np.sin(2 * np.pi * t / 2.7 + hash(k) % 7 * 0))
    out = {"fps": FPS, "seconds": T / FPS, "loop": False, "morphs": m}
    if eyes:
        a = alive(seconds, seed, frames=T)
        merge(m, a["morphs"])
        out["eyes"] = a["eyes"]
    out["morphs"] = {k: np.asarray(np.clip(v, 0, 1), np.float32) for k, v in m.items()}
    return out
