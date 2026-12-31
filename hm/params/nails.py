"""Finger and toe nails: length, form, condition, polish and nail art."""
from ..registry import choice, color, slider, toggle

S = "Makeup"
A = dict(affects=("nails",))
SHAPES = [("auto", "Natural"), ("round", "Round"), ("square", "Square"), ("squoval", "Square with round corners"), ("oval", "Oval"), ("almond", "Almond"), ("coffin", "Coffin (ballerina)"), ("stiletto", "Stiletto, pointed"), ("bitten", "Bitten down")]
CONDITION = [("clean", "Clean"), ("dirty", "Dirty"), ("ridged", "Ridged"), ("brittle", "Brittle, splitting"), ("yellowed", "Yellowed"), ("bruised", "Bruised, black and blue")]
FINISH = [("cream", "Cream"), ("gloss", "High gloss"), ("matte", "Matte"), ("jelly", "Jelly, see-through"), ("metallic", "Metallic"), ("chrome", "Chrome mirror"), ("glitter", "Glitter"), ("holographic", "Holographic"), ("magnetic", "Magnetic cat eye")]
DESIGN = [("plain", "Plain"), ("french", "French tips"), ("half_moon", "Half moon"), ("ombre", "Ombre fade"), ("stripes", "Stripes"), ("dots", "Dots"), ("tips", "Pointed tips"), ("flowers", "Flowers"), ("hearts", "Hearts"), ("flames", "Flames"),
          ("gems", "Rhinestones"), ("galaxy", "Galaxy"), ("checker", "Checkerboard"), ("accent", "One accent nail"), ("all_different", "All different")]


def _set(p, group, one, long):
    f = p == "nails"
    return [
        slider(p + ".length", f"{one} length", S, group, 0, 0, long, "very long", "natural, short", "How far the nail stands past the finger tip. 0 is a natural short nail." if f else "0 is a natural short nail.", ("nail length", "long nails", "fingernail length") if f else ("toe nail length",), unit="mm", **A),
        choice(p + ".shape", f"{one} shape", S, group, "auto", SHAPES, "", ("nail shape", "fingernail shape") if f else ("toe nail shape",), **A),
        choice(p + ".condition", f"{one} condition", S, group, "clean", CONDITION, "", ("dirty nails", "nail condition") if f else ("dirty toe nails",), **A),
        slider(p + ".condition_amount", f"How bad ({one.lower()})", S, group, .7, 0, 1, "extreme", "hardly visible", "Strength of the condition above.", **A),
        color(p + ".color", f"{one} polish", S, group, "", "Empty: no polish.", ("nail polish", "nail polish color", "nail color", "nail varnish", "manicure") if f else ("toenail polish", "pedicure"), **A),
        color(p + ".color2", f"{one} second colour", S, group, "", "For designs. Empty: white or black, whatever stands out.", ("nail art color",) if f else (), **A),
        choice(p + ".finish", f"{one} finish", S, group, "cream", FINISH, "", ("nail polish finish",) if f else (), **A),
        choice(p + ".design", f"{one} design", S, group, "plain", DESIGN, "Works with and without polish.", ("nail art", "nail design", "french manicure") if f else ("toe nail art",), **A),
        slider(p + ".chipped", f"{one} polish chipped", S, group, 0, 0, 1, "almost gone", "fresh", aliases=("chipped nail polish",) if f else (), **A),
        slider(p + ".gel", f"{one} gel shine", S, group, 0, 0, 1, "thick glassy gel", "none", aliases=("gel nails", "nail shine") if f else (), **A),
        slider(p + ".claws", "Claws" if f else "Toe claws", S, group, 0, 0, 1, "huge claws", "none", "For monsters and beasts.", ("claw length", "talons") if f else ("foot claws",), **A),
        color(p + ".claw_color", f"{'Claw' if f else 'Toe claw'} colour", S, group, "", "Empty: dark horn.", **A),
    ]


PARAMS = _set("nails", "Finger nails", "Nail", 30) + [toggle("toenails.same", "Toes match the fingers", S, "Toe nails", True, "Polish, finish and design of the finger nails.", ("matching toe nails",), **A)] + _set("toenails", "Toe nails", "Toe nail", 12)
