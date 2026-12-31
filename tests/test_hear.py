"""Sloppy, foreign and negative sentences (hm/hear.py). Each line: what somebody types | what must come out. Run: python tests/test_hear.py"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import api, hear, registry, words  # noqa: E402

# control=value, control>number, control<number, control~part of the value, !word = this word may not be in a warning
CASES = """
Frank Doyle, 58, has been the night guard of the St. Agnes hospital for twenty years | identity.age=58 identity.sex=1 outfit.look=security_guard
Frank, 58, has worked here for thirty years | identity.age=58
a woman in her mid 40s who looks ten years younger | identity.age=35
a 19 year old student who looks younger than she is | identity.age=19
tall, dark and handsome man, not older than 35 | identity.age=33 body.height>180
A man without a beard, not tall, not fat, no hat | beard.style=none hat.item=none body.bmi<26 body.height<182
clean-shaven man, no glasses, short hair, white shirt | glasses.item=none beard.style=none top.item=dress_shirt
Her hair is not blonde but black. She doesn't wear makeup. | hair.color=black makeup.look=none
priest without a hat and with a black robe | hat.item=none
she isn't wearing shoes, long braid | shoes.item=none hair.style=single_braid
she's got a buzz cut and one blue and one brown eye | eyes.color=blue eyes.right_color=brown hair.style=buzz
her left eye is blue, the right one is green | eyes.color=blue eyes.right_color=green
one-eyed viking warrior with an axe | eyes.blind>.5
gaunt old man of 74, long thin white hair around a bald crown | hair.style=long_men hair.loss=horseshoe hat.item!crown_gold
midle aged man, recedng hairline, mustach, glases, brown swetter | identity.age>40 glasses.item!none beard.style~moustache layer.color~#
Yung woman, blak hair, gren eyes, leather jakcet | eyes.color=green hair.color=black jacket.item=leather_jacket
buff black dude w/ dreads, tank top n camo shorts | body.muscle>.5 identity.african>.5 top.item=tank_top
tatted up biker, bald, long grey beared | hair.style=bald beard.style=long
cop, donut belly, aviators, mustache | belly.size>.3 beard.style=moustache
man in ripped jeans and a t-shirt | bottom.torn>.3 body.muscle<.5
skinny kid, 18, braces, hoodie | teeth.braces=both
alte Frau mit grauen Haaren und Brille | identity.age>65 hair.color=grey glasses.item!none identity.sex=0
grosser muskulöser Mann mit Vollbart, Lederjacke und Stiefeln | body.height>182 beard.style=full jacket.item=leather_jacket
kleine alte Dame mit weißem Dutt, runder Brille und roter Strickjacke | body.height<162 layer.item=cardigan hair.color=white
Punk, grüner Irokese, zerrissene Jeans | hair.style=mohawk bottom.torn>.3
hombre viejo con barba blanca y sombrero de paja | identity.sex=1 identity.age>65 beard.color=white hat.item=hat_straw_wide
mujer joven con pelo rizado negro y vestido rojo | identity.sex=0 hair.color=black dress.item~dress
soldado con cicatriz en la cara | identity.sex=1
ghost bride, barefoot, veil | shoes.item=none hat.color~#f
a woman with a Bart Simpson t-shirt | beard.style!full
vampire in a black cape with red lining | back.color2=#b3161f
astronaut, helmet under his arm | hat.item=none
woman 30, floral dress | identity.age=30 dress.pattern=floral
man (50), dark brown hair, grey temples | identity.age=50 hair.grey<.2 hair.color=dark_brown
old man, long white hair, bald on top | hair.loss=horseshoe hair.style=long_men hair.color=white
an old man, janitor, 71, wisps of white hair around his bald head | hair.loss=horseshoe hair.color=white
a clerk of 55, bald on top | hair.style=horseshoe identity.age=55
a tired nurse of 44 with red hair | identity.age=44
At 55, Marta still runs the bakery | identity.age=55
a man who has just turned 40, six foot four | identity.age=40 body.height>190
Tom is pushing sixty, his hair is tied back in a messy bun | identity.age=59 hair.style~bun
a fifty-something butcher built like an ox | identity.age=55 body.muscle>.8
a petite woman | body.height=156
Jack, 21: lanky guy, long, wavy, chestnut hair, grey eyes | identity.age=21 body.bmi<22 hair.color=chestnut
Sue is 68, lean, with rosy cheeks | identity.age=68 body.bmi<24
Picture a 36-year-old guy with a red beard and freckles: stocky, green-eyed. | identity.age=36 body.bmi>25 eyes.color=green
a mechanic in a white shirt and blue jeans | top.item=dress_shirt bottom.item~jeans
She is 52, thick glasses, a huge hat and a thin scarf | identity.sex=0 identity.age=52 body.bmi<25
Name: Mei. Age: 29. Occupation: nurse. Hair: black, tied back. Height: 163 cm. Backstory: she is 80 in her dreams. | identity.age=29 body.height=163 hair.color=black
She smiles. Her blood-stained dress is torn. | expression.mood=happy outfit.blood>.2
a thin security guard, 50 | hair.style!thin_crown hair.density=0 body.bmi<22
a woman of 30 in a short, black dress with thick, dark hair | body.height=0 body.bmi<24 hair.color~brown
a short, old man in a long, heavy coat | body.height<165 identity.age>65 body.bmi<26
night watchman, 67. Build: tall and thin. | body.bmi<22 body.height=186
Tom, 45, thin, grey hair | body.bmi<22 hair.color=grey hair.density=0
a man of 40 with thick glasses and a chunky sweater | body.bmi<25 body.muscle=0
a tall man in a short jacket and a thin tie | body.height=186 body.bmi>21
a fat old man with a slim black tie | body.bmi>28 identity.age>65
a woman of 30, thick-rimmed glasses, a huge hat | body.bmi<25 glasses.item=glasses_classic
a petite woman, 172 cm | body.height=172
a man in a navy three-piece suit | layer.item=waistcoat jacket.item~jacket
monk, almost bald on top of his head, thin grey hair | hair.loss=horseshoe hair.color=grey
man of 48, a long scar running from his left eyebrow down to his cheek | pose.name=relaxed scar.brow>.5 scar.cheek>.5
woman, mascara running down her cheeks | pose.name=relaxed makeup.wear>.5
man running through the rain | pose.name=run
toon style pirate with low-poly look | hat.item!none
1920s singer | outfit.look=flapper
male 35-40 with beard | identity.age=37 beard.style!none
girl 19, blue jeans | identity.age=19 bottom.item~jeans
man 90 kg | body.bmi>27 identity.age<40
black tears, woman of 40 | eyes.tear_tracks>.5 eyeliner.smudge>.5
naked woman | outfit.look=underwear
base body, man | outfit.look=underwear identity.sex=1
low poly chibi knight | low_poly.style=chibi
"""
EDITS = """
quita el sombrero | hat=none
mach die Nase breiter | nose=wider
red hiar, bigger noze | hair=red hair | nose=bigger
not so big nose | nose=less big
no glasses | glasses=none
"""
CHANGES = """
more wrinkles | wrinkles.amount+
fewer freckles | freckles.amount-
a bit less mud on the boots | outfit.mud-
less dark circles | marks.dark_circles-
more wrinkles and freckles | wrinkles.amount+ freckles.amount+
more muscular and 5 cm taller | body.muscle+ body.height+
make the jacket dark red | jacket.color=#620c11
jeans black, shoes red | bottom.color=#0b0b0c shoes.color=#b3161f
the trousers are too big | bottom.fit-
paint the boots green | shoes.color=#2f7a3b
swap the jacket for a trench coat | jacket.item=trench_coat
take off the jacket | jacket.item=none
"""  # control+ more than before, control- less; nothing else may move
ALONE = ["Batman", "Taylor Swift"]  # a name says nothing about the looks: that has to be told
NAMED = {"Yuki Tanaka": "asian", "Olga": "european", "Amara Okafor": "african", "Diego Hernandez": "latin"}
SAME = ["tall old fisherman, weathered face, grey beard, navy sweater", "woman with a buff coat and a gold hoop", "Bart, a baker from Lagos", "no-nonsense detective in a trench coat", "a girl with a pink tutu and a doublet", "chef with an airpod"]


def test_people():
    bad = []
    for line in CASES.strip().split("\n"):
        text, want = line.rsplit(" | ", 1)
        v = api.create(text).values
        for w in want.split():
            op = next(o for o in ("!", "~", "=", ">", "<") if o in w)
            k, x = w.split(op, 1)
            assert k in registry.params(), k
            got = v[k]
            ok = {"!": lambda: got != x, "~": lambda: x in str(got), "=": lambda: str(got) == x or isinstance(got, (int, float)) and got == float(x), ">": lambda: got > float(x), "<": lambda: got < float(x)}[op]()
            if not ok:
                bad.append(f"{text}: wanted {w}, got {got}")
    assert not bad, "\n".join(bad)


def test_edits():
    for line in EDITS.strip().split("\n"):
        text, *want = line.split(" | ")
        got = words.edit_to_params(text)[0]
        assert got == dict(x.split("=") for x in want), (text, got)


def test_creatures_on_clothes():
    """A zombie on a T-shirt, or one that somebody fights, is not the person; a sentence about a zombie still is"""
    for t in ("a man in a zombie t-shirt", "a woman with a robot backpack", "a man in a vampire cape", "a woman in a mermaid dress", "a man in a t-shirt with an alien on it", "a woman scared of zombies", "a man fighting orcs", "a man in a skeleton print hoodie"):
        assert "species" not in words.describe_to_spec(t)["params"], t
    for t in ("an orc in leather armor", "zombie, torn shirt", "a vampire in a black cape", "a robot with a red scarf", "a king of the goblins", "a mermaid with a shell top", "a man in a fairy costume"):
        assert "species" in words.describe_to_spec(t)["params"], t
    for t in ("give him a zombie t-shirt", "put a robot backpack on him", "make her wear a mermaid dress", "a demon skull helmet", "put a red hat on him"):
        got, notes = words.edit_to_params(t)
        assert "species" not in got and "species" not in str(got) and not any("on him" in n["message"] for n in notes), (t, got)
    assert "zombie" in str(words.edit_to_params("turn him into a zombie")[0])


def test_poses():
    for t, pose in (("a man sitting cross-legged on the ground", "sit_ground"), ("a coach leaning on his knees on a bench", "sit_lean"), ("a woman on a chair with her elbows on her knees", None), ("a man sitting on a bench with his elbows on his knees", "sit_lean"), ("a girl of 19 with scars on her knees", None), ("a crying woman on her knees", "kneel_both")):
        if pose or "scars" in t:
            assert words.describe_to_spec(t)["params"].get("pose") == pose, (t, words.describe_to_spec(t)["params"])


def test_changes():
    """A sentence about somebody who exists changes what it names and nothing else"""
    b = api.create({"name": "Rob", "params": {"description": "man of 34, brown hair, denim jacket, white t-shirt, jeans, brown boots", "freckles.amount": .4, "outfit.mud": .4, "marks.dark_circles": .4}})
    bad = []
    for line in CHANGES.strip().split("\n"):
        text, want = line.split(" | ")
        c = api.change(b, text)
        got = {k: "=" + str(v) if not isinstance(v, (int, float)) else "+" if v > b.values[k] else "-" for k, v in c.values.items() if v != b.values[k]}
        asked = {w.split("=")[0].rstrip("+-"): "=" + w.split("=")[1] if "=" in w else w[-1] for w in want.split()}
        if got != asked:
            bad.append(f"{text}: wanted {asked}, got {got}")
    assert not bad, "\n".join(bad)


def test_names():
    for t in ALONE:
        assert any("was read as a name" in m["message"] for m in api.create(t).notes), t
    for n, a in NAMED.items():
        for spec in ({"name": n, "params": {"age": 40}}, {"name": n, "params": {"description": "grey hair, black jeans"}}, f"{n}, grey hair"):
            v = api.create(spec).values
            assert max((k for k in v if k.startswith("identity.") and k.split(".")[1] in ("african", "asian", "european", "middle_eastern", "south_asian", "latin")), key=v.get) == "identity." + a, (n, spec)


def test_good_english_stays():
    for t in SAME:
        s, p, n = hear.tidy(t)
        assert s == t and not p and not n, (t, s, p, n)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok  ", name)
