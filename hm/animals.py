"""People with the features of animals, and the colour of beings.

    "a white tiger man", "an anthropomorphic fox in a suit", "a crocodile warrior", "half wolf"   -> tidy(): one word per kind, "a white tigerfolk man"
    "a green orc", "a red dragonborn", "a golden robot", "wolf man with white fur"                -> dye(): what it is, and the colour of its skin, coat, scales or shell
    colour("green", values, seed)                                                                -> controls: the colour as something alive has it, not as it comes from a tube of paint

ROWS are further beings for hm/lexicon.py: they build on the peoples of hm/fantasy/races.py. "m" and "f" hold what only he or she has.
"""
from __future__ import annotations

import functools
import math
import re

_FACE = "Head, coat and tail are those of the animal; hands and feet are those of a person."


_BARE = {"shoes.item": "none", "socks.item": "none"}
_SPLIT, _SINGLE = {"hooves.style": "split"} | _BARE, {"hooves.style": "single"} | _BARE


def _cat(coat, markings="none", eyes="gold", ears=-.6, amount=1.0, **more):
    return {"species": "catfolk", "skin.color": coat, "fantasy.markings": markings, "fantasy.markings_amount": amount, "eyes.color": eyes, "animal_ears.size": ears, "fur.length": 0, "fur.ruff": 0, "body.bmi": 22} | more


def _dog(coat, eyes="amber", **more):
    return {"species": "wolfkin", "skin.color": coat, "eyes.color": eyes} | more


def _fox(coat, eyes="amber", **more):
    return {"species": "foxfolk", "skin.color": coat, "eyes.color": eyes} | more


def _lizard(coat, **more):
    return {"species": "lizardfolk", "skin.color": coat} | more


def _bull(coat, **more):
    return {"species": "minotaur", "skin.color": coat, "build": "burly"} | _SPLIT | more


_FAUN = {"hooves.style": "split", "bottom.item": "none", "fantasy.skin": "fur", "fantasy.skin_area": "legs", "fantasy.skin_amount": 1.0, "fantasy.skin_color": "#4d3524", "fur.length": .3, "tail.style": "wolf", "tail.length": -1.0, "tail.color": "#4d3524"} | _BARE


def _hoofed(horns, **more):  # the face stays human, as with a faun
    return {"species": "faun"} | _FAUN | {"horns.style": horns, "ears.elf_length": .55, "note": "The face stays that of a human: ears, horns and legs come from the animal."} | more


def _head(form, ears, coat, eyes="near_black", base="foxfolk", **more):
    """A kind with a head of its own (hm/fantasy/heads.py)"""
    own = {"fantasy.fox_face": 0, "fantasy.muzzle": 0, f"fantasy.{form}_face": 1.0, "animal_ears.style": ears, "animal_ears.size": 0, "skin.color": coat, "eyes.color": eyes, "eyes.tilt": 0, "eyes.size": .3, "fantasy.markings": "none",
           "eyes.sclera": "custom", "eyes.sclera_color": "#2b2019", "eyes.iris_size": .9,
           "teeth.fangs": 0, "teeth.sharp": 0, "tail.style": "none", "back.hunch": 0, "mouth.width": 0}
    return {"species": base} | own | more


def _bird(coat, beak=None, eyes="near_black", wings=None, **more):
    """beak: a kind of hm/fantasy/beak.py"""
    head = {"fantasy.bird_face": 1.0, "beak.style": beak, "fantasy.skin": "fur", "fantasy.skin_amount": 1.0, "skin.color": coat, "fantasy.no_ears": 1.0, "fantasy.beast_nose": 0, "eyes.color": eyes, "eyes.sclera": "custom", "eyes.sclera_color": "#17120f", "eyes.iris_size": 1.5, "eyes.size": .35, "eyes.tilt": 0,
            "eyes.veins": 0, "eyes.corner_redness": -.6, "brows.style": "none", "lashes.style": "none", "hair.style": "bald", "beard.style": "none", "bodyhair.amount": -1, "lips.fullness": -1.0, "lips.dark": 1.0, "nose.bridge_curve": 0, "nose.width": 0, "nose.tip_height": 0, "brows.angle": 0, "cheekbones.prominence": 0,
            "mouth.width": -.6, "chest.bust": -.4, "note": "Head, beak, feathers and wings are those of the bird; arms, hands and legs are those of a person, with claws."}
    return {"species": "bird person", "grown_wings.color": wings or coat} | head | more


def _girl(ears, coat, tail="none", size=-.2, **more):
    return {"species": "catgirl", "animal_ears.style": ears, "animal_ears.color": coat, "animal_ears.size": size, "tail.style": tail} | ({} if tail == "none" else {"tail.color": coat}) | more


_ANTLERS = {"m": {"horns.style": "branches", "horns.length": .4}, "f": {"horns.style": "none"}}
_SEA = {"species": "shark man"}
_NO_TENTACLES = "There are no tentacles: skin, head and eyes come from the sea, arms and legs from a person."
_NO_SNOUT = "There is no snout of a pig: a broad, pressed-in nose and large ears stand for it."
# kind: other words for it | the being with the head of the animal | the girl or boy with its ears and tail (None: the same as the being)
_KINDS = (
    ("lion", "lioness", _cat("#97744a", eyes="amber", m={"fur.ruff": 1.0, "fur.length": .15, "neck.thickness": .7, "body.bmi": 24.5}, f={"skin.color": "#a07e52"}), _girl("cat", "#a07e52", "cat")),
    ("tiger", "tigress", _cat("#a56d3f", "tiger"), _girl("cat", "#a56d3f", "cat")),
    ("leopard", "jaguar,ocelot,leopardess", _cat("#a6855c", "leopard", "light_green"), _girl("cat", "#a6855c", "cat")),
    ("snow leopard", "", _cat("#b3aea4", "leopard", "ice_blue", **{"fur.length": .35, "fur.ruff": .3}), _girl("cat", "#b3aea4", "cat")),
    ("cheetah", "serval,gepard", _cat("#b08a58", "spots", "amber", **{"body.bmi": 20}), _girl("cat", "#b08a58", "cat")),
    ("panther", "black panther,black jaguar,black leopard,pantheress", _cat("#1f1b19"), _girl("cat", "#1f1b19", "cat", **{"hair.color": "black"})),
    ("puma", "cougar,mountain lion", _cat("#9c7a55", eyes="hazel_green"), _girl("cat", "#9c7a55", "cat")),
    ("lynx", "bobcat,caracal", _cat("#94806a", "spots", "gold", -.1, .45, **{"fur.length": .4, "fur.ruff": .5}), _girl("cat", "#94806a", "cat", 0.0)),
    ("cat", "feline,house cat,tom cat,tabby cat,siamese cat", _cat("#857868", "tabby", "green", 0.0), None),
    ("wolf", "", {"species": "wolfkin"}, None),
    ("dog", "hound,mutt,shepherd dog,german shepherd dog,golden retriever,labrador", _dog("#8f6d48", "dark_brown", **{"fantasy.muzzle": .85, "teeth.fangs": .5, "back.hunch": 0, "body.height": 182}), None),
    ("husky", "malamute", _dog("#6f7276", "ice_blue", **{"fur.length": .3, "fur.ruff": .4}), _girl("wolf", "#6f7276", "wolf")),
    ("coyote", "dingo,wild dog", _dog("#8d7a5c", **{"body.bmi": 22}), _girl("wolf", "#8d7a5c", "wolf")),
    ("jackal", "", _dog("#2b2622", "gold", **{"animal_ears.size": .6, "body.bmi": 22, "fur.length": -.4, "fur.ruff": -.6}), _girl("wolf", "#2b2622", "wolf", .4)),
    ("hyena", "", {"species": "gnoll"}, _girl("wolf", "#8c764f", "wolf")),
    ("fox", "", {"species": "foxfolk", "skin.color": "#9c5a34"}, None),
    ("red fox", "", _fox("#9c5a34", "amber"), _girl("fox", "#9c5a34", "fox")),
    ("arctic fox", "snow fox,polar fox", _fox("#cdc8bd", "ice_blue", **{"fur.length": .4, "fur.ruff": .4}), _girl("fox", "#cdc8bd", "fox", **{"hair.color": "white"})),
    ("fennec", "fennec fox,desert fox", _fox("#b8966c", "dark_brown", **{"animal_ears.size": .9, "body.height": 160}), _girl("fox", "#b8966c", "fox", .7)),
    ("raccoon", "tanuki,racoon", _fox("#79746b", "dark_brown", **{"fantasy.markings": "mask", "animal_ears.style": "bear", "animal_ears.size": .1, "fantasy.fox_face": .85, "fur.length": -.3, "body.bmi": 25, "body.height": 164}), _girl("bear", "#5a554e", "fox", 0)),
    ("red panda", "", _fox("#8a4324", "dark_brown", **{"fantasy.markings": "mask", "animal_ears.style": "cat", "animal_ears.size": -.4, "fur.length": .3, "body.height": 162}), _girl("cat", "#8a4324", "fox", -.4)),
    ("badger", "wolverine,honey badger", _head("bear", "bear", "#6d6963", **{"fantasy.bear_face": .85, "fantasy.markings": "mask", "animal_ears.size": -.5, "tail.style": "fox", "tail.length": -.7, "fur.length": -.4, "build": "heavyset", "body.height": 168}), _girl("bear", "#6d6963", "fox", -.4)),
    ("squirrel", "chipmunk", _head("mouse", "fox", "#8a5632", **{"fantasy.mouse_face": .75, "animal_ears.size": -.6, "tail.style": "fox", "tail.length": .7, "eyes.size": .6, "body.height": 158}), _girl("fox", "#8a5632", "fox", -.5, **{"tail.length": .6})),
    ("rabbit", "hare,bunny", _head("rabbit", "rabbit", "#94846f", "dark_brown", **{"eyes.size": .7, "fantasy.big_eyes": .22, "body.height": 168}), None),
    ("rat", "", _head("mouse", "mouse", "#6a635b", **{"animal_ears.size": -.55, "tail.style": "lizard", "tail.thickness": -.8, "tail.color": "#8f7069", "teeth.fangs": .3, "back.hunch": .3, "body.height": 162}), _girl("mouse", "#7d7269", "lizard", -.3, **{"tail.color": "#8f7069", "tail.thickness": -.8})),
    ("mouse", "hamster,gerbil,vole", _head("mouse", "mouse", "#8f8276", **{"fantasy.mouse_face": 1.1, "animal_ears.size": .35, "eyes.size": .8, "fantasy.big_eyes": .15, "tail.style": "lizard", "tail.thickness": -.9, "tail.color": "#a58a80", "body.height": 152}), _girl("mouse", "#8f8276", "lizard", .1, **{"tail.color": "#a58a80", "tail.thickness": -.9})),
    ("opossum", "possum", _head("mouse", "mouse", "#a29b90", **{"fantasy.mouse_face": 1.1, "animal_ears.size": -.45, "animal_ears.color": "#3a3431", "tail.style": "lizard", "tail.thickness": -.6, "tail.color": "#a58a80", "fur.length": .5, "body.height": 164}), _girl("mouse", "#4b443f", "lizard", -.3, **{"tail.color": "#a58a80", "tail.thickness": -.6})),
    ("otter", "weasel,ferret,mink,mongoose,meerkat,marten,beaver", _head("bear", "bear", "#6a4c36", **{"fantasy.bear_face": .62, "animal_ears.size": -1.0, "tail.style": "cat", "tail.thickness": .5, "fur.length": -1.0, "eyes.size": .2, "body.height": 170}), _girl("bear", "#6a4c36", "cat", -.6)),
    ("bat", "flying fox,vampire bat", _fox("#3a2d26", "near_black", **{"animal_ears.style": "bat", "tail.style": "none", "back.item": "wings_dragon", "back.color": "#2a201b", "back.color2": "#3a2d26", "teeth.fangs": .8}), _girl("bat", "#2b2320", back=None)),
    ("bear", "brown bear,grizzly,grizzly bear", _head("bear", "bear", "#4a3527", "dark_brown", "wolfkin", **{"eyes.size": -.45, "teeth.fangs": .7, "build": "heavyset", "body.muscle": .8, "hands.size": .4, "nails.claws": .5}), _girl("bear", "#4a3527")),
    ("polar bear", "ice bear", _head("bear", "bear", "#cfc8b8", "near_black", "wolfkin", **{"eyes.size": -.45, "teeth.fangs": .7, "build": "heavyset", "body.muscle": .8, "hands.size": .4, "nails.claws": .5, "animal_ears.size": -.25, "neck.length": .3}), _girl("bear", "#cfc8b8", **{"hair.color": "white"})),
    ("black bear", "", _head("bear", "bear", "#26211e", "dark_brown", "wolfkin", **{"eyes.size": -.45, "teeth.fangs": .7, "build": "heavyset", "body.muscle": .8, "hands.size": .4, "nails.claws": .5, "fur.length": -.2}), _girl("bear", "#26211e")),
    ("panda", "panda bear,giant panda", _head("bear", "bear", "#cbc6bb", "near_black", "wolfkin", **{"eyes.size": -.45, "teeth.fangs": .7, "build": "heavyset", "body.muscle": .8, "hands.size": .4, "nails.claws": .5, "fantasy.bear_face": .85, "fantasy.markings": "mask", "fantasy.markings_amount": 1.5, "animal_ears.color": "#1f1c1a", "animal_ears.size": .15}), _girl("bear", "#1f1c1a", size=.1, **{"hair.color": "black"})),
    ("koala", "wombat", _head("bear", "bear", "#85868a", "dark_brown", "wolfkin", **{"fantasy.bear_face": .42, "animal_ears.size": .85, "fur.length": -.1, "eyes.size": -.2, "build": "heavyset", "body.height": 162}), _girl("bear", "#85868a", size=.7)),
    ("monkey", "chimpanzee,chimp,baboon,orangutan,macaque", {"species": "ape man", "fantasy.ape_face": 1.0, "fantasy.muzzle": 0, "fantasy.broad_nose": .15, "fantasy.heavy_jaw": .1, "fantasy.flat_nose": .55, "fantasy.low_skull": .15, "eyes.size": -.2, "fantasy.brow": .55, "skin.color": "#7d5f50", "fantasy.skin_color": "#5c4430", "ears.size": .8, "ears.angle": .6, "fur.length": -.2, "body.height": 160, "build": "average", "tail.style": "cat", "teeth.fangs": .3}, _girl("bear", "#5c4430", "cat", -.3)),
    ("gorilla", "ape", {"species": "ape man", "fantasy.ape_face": 1.0, "fantasy.muzzle": 0, "fantasy.broad_nose": .15, "fantasy.heavy_jaw": .1, "fantasy.flat_nose": .55, "fantasy.low_skull": .15, "eyes.size": -.2, "fantasy.brow": 1.0, "fantasy.glower": .4, "fantasy.folds": .5, "skin.color": "#2b2624", "fantasy.skin_color": "#26211e", "fur.length": 0, "ears.size": -.5}, None),
    ("cow", "cattle,heifer", _bull("#6e4a35", **{"fantasy.no_ears": 1.0, "animal_ears.style": "goat", "ears.elf_length": 0, "ears.angle": 0, "ears.size": 0, "horns.length": -.5, "body.height": 184, "build": "heavyset"}), _girl("goat", "#5a3a2a", "cat", -.3, **{"horns.style": "short", "teeth.fangs": 0})),
    ("bull", "", _bull("#4a3222", **{"fantasy.no_ears": 1.0, "animal_ears.style": "goat", "ears.elf_length": 0, "ears.angle": 0, "ears.size": 0, "build": "bodybuilder"}), _girl("goat", "#4a3222", "cat", -.3, **{"horns.style": "bull", "horns.length": -.4, "teeth.fangs": 0})),
    ("bison", "buffalo,yak,wildebeest,musk ox", _bull("#33241a", **{"fantasy.no_ears": 1.0, "animal_ears.style": "goat", "ears.elf_length": 0, "ears.angle": 0, "ears.size": 0, "fur.length": .7, "fur.ruff": .8, "horns.length": -.3}), None),
    ("horse", "stallion,mare,pony", _head("horse", "horse", "#5b3a28", "near_black", "wolfkin", **{"animal_ears.size": -.50, "tail.style": "wolf", "tail.length": .35, "fur.mane": 1.0, "hooves.style": "single", "shoes.item": "none", "socks.item": "none", "eyes.size": .6, "fantasy.big_eyes": .2, "neck.thickness": .7, "neck.length": .3, "hands.size": .2, "nails.claws": 0, "build": "athletic", "note": "Hooves take the place of the feet; the hands are those of a person.", "tail.color": "#1a1412", "m": {"body.height": 196}, "f": {"body.height": 182}}), _girl("horse", "#5b3a28", "wolf", -.1, **{"teeth.fangs": 0, "tail.length": .3})),
    ("donkey", "mule,burro", _head("horse", "horse", "#7a7168", "near_black", "wolfkin", **{"tail.style": "wolf", "tail.length": .35, "fur.mane": 1.0, "hooves.style": "single", "shoes.item": "none", "socks.item": "none", "eyes.size": .6, "fantasy.big_eyes": .2, "neck.thickness": .7, "neck.length": .3, "hands.size": .2, "nails.claws": 0, "build": "athletic", "note": "Hooves take the place of the feet; the hands are those of a person.", "fantasy.horse_face": .92, "animal_ears.size": .85, "fur.mane": -.7, "tail.length": -.1, "body.height": 176}), _girl("horse", "#7a7168", "cat", .7, **{"teeth.fangs": 0})),
    ("zebra", "", _head("horse", "horse", "#b9b3a8", "near_black", "wolfkin", **{"animal_ears.size": -.30, "tail.style": "wolf", "tail.length": .35, "fur.mane": 1.0, "hooves.style": "single", "shoes.item": "none", "socks.item": "none", "eyes.size": .6, "fantasy.big_eyes": .2, "neck.thickness": .7, "neck.length": .3, "hands.size": .2, "nails.claws": 0, "build": "athletic", "note": "Hooves take the place of the feet; the hands are those of a person.", "fantasy.markings": "zebra", "fur.mane": -.8, "tail.length": 0, "body.height": 188}), None),
    ("rhino", "rhinoceros", _head("rhino", "rhino", "#77736c", "dark_brown", "wolfkin", **{"fantasy.skin": "none", "fantasy.hide": 1.1, "fantasy.folds": .6, "horns.style": "nose", "horns.color": "#5c554c", "eyes.size": -.2, "tail.style": "cat", "tail.length": -.7, "nails.claws": 0, "lips.fullness": -1.0, "lips.redness": -1.0, "lips.cupids_bow": -1.0, "neck.thickness": 1.0, "build": "burly", "body.height": 212, "note": "The feet are human."}), None),
    ("hippo", "hippopotamus", _head("rhino", "rhino", "#7f6a69", "dark_brown", "wolfkin", **{"fantasy.skin": "none", "fantasy.hide": 1.1, "fantasy.folds": .6, "horns.style": "none", "mouth.width": .7, "animal_ears.size": -.5, "eyes.size": -.2, "tail.style": "cat", "tail.length": -.9, "nails.claws": 0, "lips.fullness": -1.0, "lips.redness": -1.0, "lips.cupids_bow": -1.0, "neck.thickness": 1.0, "build": "heavyset", "body.height": 212, "note": "The feet are human."}), None),
    ("goat", "", _head("goat", "goat", "#8d8272", "gold", **{"tail.style": "wolf", "tail.length": -1.0, "nails.claws": 0, "hooves.style": "split", "shoes.item": "none", "socks.item": "none", "note": "Hooves take the place of the feet; the hands are those of a person.", "eyes.pupil_shape": "goat", "horns.style": "goat", "m": {"horns.length": .1}, "f": {"horns.length": -.5}}), _girl("goat", "#8d8272", size=-.3, **{"horns.style": "goat", "horns.length": -.4, "teeth.fangs": 0})),
    ("ram", "sheep,ewe,lamb", _head("sheep", "goat", "#bdb5a4", "gold", **{"tail.style": "wolf", "tail.length": -1.0, "nails.claws": 0, "hooves.style": "split", "shoes.item": "none", "socks.item": "none", "note": "Hooves take the place of the feet; the hands are those of a person.", "eyes.pupil_shape": "goat", "animal_ears.size": -.25, "fur.length": -.6, "hair.style": "afro", "hair.length": -.6, "hair.texture": "coily", "hair.color": "white", "m": {"horns.style": "ram"}, "f": {"horns.style": "none"}}), _girl("goat", "#d6cfc0", size=-.4, **{"horns.style": "ram", "horns.length": -.4, "hair.color": "white", "hair.texture": "coily", "teeth.fangs": 0})),
    ("deer", "stag,doe,fawn,elk,moose,caribou,reindeer,buck", _head("deer", "deer", "#8a6242", **{"tail.style": "wolf", "tail.length": -1.0, "nails.claws": 0, "hooves.style": "split", "shoes.item": "none", "socks.item": "none", "note": "Hooves take the place of the feet; the hands are those of a person.", "eyes.size": .7, "fantasy.big_eyes": .25, "neck.length": .2} | _ANTLERS), _girl("deer", "#8a6242", size=-.3, **{"horns.style": "branches", "horns.length": -.5, "teeth.fangs": 0})),
    ("kangaroo", "wallaby", _head("deer", "horse", "#94704f", "dark_brown", **{"animal_ears.size": .25, "tail.style": "wolf", "tail.length": .6, "nails.claws": .2, "note": _FACE}), None),
    ("antelope", "gazelle,impala,ibex,chamois", _head("deer", "deer", "#9c7548", **{"tail.style": "wolf", "tail.length": -1.0, "nails.claws": 0, "hooves.style": "split", "shoes.item": "none", "socks.item": "none", "note": "Hooves take the place of the feet; the hands are those of a person.", "eyes.size": .6, "fantasy.big_eyes": .2, "horns.style": "goat", "horns.length": .3}), None),
    ("pig", "hog,piglet", _head("pig", "pig", "#b58c7e", "dark_brown", "wolfkin", **{"animal_ears.color": "#dcae9f", "fantasy.skin": "none", "fantasy.hide": .22, "fantasy.folds": .35, "eyes.size": -.3, "tail.style": "none", "nails.claws": 0, "neck.thickness": 1.0, "neck.length": -.4, "lips.fullness": -1.0, "lips.redness": -1.0, "lips.cupids_bow": -1.0, "hooves.style": "split", "shoes.item": "none", "socks.item": "none", "build": "heavyset", "body.height": 176, "bodyhair.fuzz": .8, "outfit.look": "villager_him"}), None),
    ("boar", "wild boar,warthog,wild pig", _head("pig", "pig", "#4d3d31", "dark_brown", "wolfkin", **{"animal_ears.size": -.2, "teeth.tusks": .9, "lips.fullness": -1.0, "lips.redness": -1.0, "lips.cupids_bow": -1.0, "hooves.style": "split", "shoes.item": "none", "socks.item": "none", "fantasy.tusk_thickness": .6, "fur.mane": -.6, "eyes.size": -.3, "tail.style": "cat", "tail.length": -.6, "build": "burly", "body.height": 190}), None),
    ("lizard", "gecko,iguana,skink,monitor lizard,komodo dragon,chameleon,basilisk", {"species": "lizardfolk"}, {"fantasy.skin": "fine_scales", "fantasy.skin_amount": .35, "tail.style": "lizard", "eyes.pupil_shape": "cat", "eyes.color": "gold", "outfit.look": "marsh_hunter"}),
    ("crocodile", "alligator,gator,croc,caiman,crocodilian", _lizard("#4a4e3c", **{"fantasy.croc_face": 1.0, "fantasy.low_skull": 0, "fantasy.side_teeth": 1.0, "crest.style": "spikes", "crest.size": 0, "fantasy.skin_size": .6, "fantasy.ridges": .3, "eyes.color": "gold", "build": "burly", "m": {"body.height": 205}, "f": {"body.height": 188}}), {"fantasy.skin": "fine_scales", "fantasy.skin_amount": .4, "skin.color": "", "fantasy.skin_color": "#4a4e3c", "tail.style": "lizard", "eyes.pupil_shape": "cat", "eyes.color": "gold", "outfit.look": "marsh_hunter"}),
    ("dinosaur", "raptor,velociraptor,saurian", _lizard("#6b5b3e", **{"crest.style": "spikes", "crest.size": -.2, "nails.claws": .8, "toenails.same": False, "toenails.claws": .8}), None),
    ("turtle", "tortoise,terrapin", _lizard("#5f6648", **{"fantasy.snout": .35, "fantasy.low_skull": .5, "fantasy.folds": .8, "teeth.sharp": 0, "crest.style": "none", "tail.style": "lizard", "tail.length": -.8, "build": "heavyset", "body.height": 166, "note": "There is no shell: a backpack or shield from your game can stand for it (socket on the back)."}), None),
    ("snake", "serpent,cobra,viper,python,rattlesnake,adder", _lizard("#76714a", **{"fantasy.snout": 1.0, "crest.style": "none", "teeth.fangs": .8, "eyes.size": .1, "tail.style": "none", "fantasy.markings_amount": 1.2, "note": "The head is that of a snake; arms and legs are those of a person."}), None),
    ("frog", "toad,bullfrog,tree frog", {"species": "frog man"}, None),
    ("salamander", "newt,axolotl", {"species": "frog man", "skin.color": "#a88478", "fantasy.warts": 0, "fantasy.shading_color": "#5d4139", "fantasy.gills": .8, "tail.style": "lizard", "body.height": 172}, None),
    ("shark", "", _SEA, None), ("fish", "carp,koi,eel,piranha,angler fish,anglerfish,salmon,trout", _SEA, None),
    ("dolphin", "whale,orca,killer whale,porpoise,narwhal", {"species": "shark man", "skin.color": "#7b868d", "teeth.sharp": 0, "crest.size": -.2, "fantasy.gills": 0}, None),
    ("octopus", "squid,kraken,cuttlefish,cephalopod,jellyfish", {"species": "merfolk", "skin.color": "#94696b", "fantasy.shading_color": "#4e2f36", "fantasy.markings": "spots", "fantasy.markings_amount": .8, "fantasy.tall_skull": .9, "fantasy.long_skull": .5, "crest.style": "none", "animal_ears.style": "none", "fantasy.warts": .3, "note": _NO_TENTACLES}, None),
    ("crab", "lobster,crayfish,crustacean,shrimp,prawn", {"species": "beetle person", "skin.color": "#7d3a28", "antenna.style": "none", "antenna.length": None, "fantasy.sheen": .3, "note": "Every body has two arms with human hands: no pincers and no further legs; the crab shows in plates of shell and dark eyes."}, None),
    ("seal", "sea lion,walrus", {"species": "shark man", "skin.color": "#6d6a66", "teeth.sharp": 0, "crest.style": "none", "fantasy.gills": 0, "build": "heavyset"}, None),
    ("butterfly", "", {"species": "fairy", "grown_wings.style": "none", "back.item": "wings_butterfly", "antenna.style": "feelers", "antenna.length": 0}, None),
    ("raven", "crow,blackbird,magpie,rook", _bird("#1c1b1b", "raven"), None), ("eagle", "hawk,falcon,kestrel,buzzard,condor,griffon", _bird("#4d3826", "eagle", "gold", **{"fur.ruff": .3}), None),
    ("owl", "", _bird("#7a654b", "owl", "amber", **{"eyes.size": .9, "fantasy.big_eyes": .55, "fur.length": .15}), None), ("swan", "goose", _bird("#d2cec4", "duck", **{"neck.length": .8, "beak.size": -.4}), None),
    ("heron", "stork,crane", _bird("#b9b8b2", "heron", **{"neck.length": .7, "beak.size": -.3}), None), ("dove", "white bird,seagull,gull,white dove,pigeon", _bird("#d2cec4", "songbird", **{"beak.color": "#b98d6e", "beak.size": .3}), None),
    ("parrot", "macaw,budgie,parakeet", _bird("#3d7038", "parrot", "gold", wings="#2f6b3a"), None), ("peacock", "", _bird("#1f4f66", "songbird", wings="#1f5a63", **{"neck.length": .7}), None), ("vulture", "", _bird("#3a312a", "eagle", "dark_brown", **{"beak.color": "#8a8272", "neck.length": .8, "fur.length": -.5, "fur.ruff": .8}), None),
    ("phoenix", "fire bird,firebird", _bird("#8f3a18", "eagle", "orange", **{"beak.color": "#b98a35", "eyes.glow": .5, "eyes.glow_color": "#ff8a1a"}), None), ("rooster", "chicken,hen,cockerel,cock,turkey", _bird("#6e4024", "songbird", "orange", **{"beak.color": "#b98f45", "beak.size": .2, "hair.style": "mohawk", "hair.color": "bright_red"}), None),
    ("duck", "penguin,puffin", _bird("#23262b", "duck"), None), ("bird", "sparrow,robin,songbird,avian,hummingbird,finch", _bird("#6d5540", "songbird"), None))
_OLD_GIRLS = {"cat": "cat girl", "wolf": "wolf girl", "dog": "dog girl", "fox": "fox girl", "rabbit": "bunny girl", "snake": "snake woman", "frog": "frog woman", "shark": "shark woman", "bird": "bird woman"}  # there already

_KIN = {n: k.replace(" ", "") for k, more, _, _ in _KINDS for n in (k, *(more.split(",") if more else ()))}
_GIRLS = {k.replace(" ", ""): f"{k.replace(' ', '')}girl" if g else _OLD_GIRLS.get(k) for k, _, _, g in _KINDS} | {"cow": "cattlegirl"}


_ALSO = {"bear": ",bear man,bearman,bear woman,bear folk,bear person,werebear", "rat": ",rat man,ratman,rat woman,rat folk,rat person,wererat", "mouse": ",mouse man,mouse woman", "gorilla": ",gorilla man,gorilla woman", "bird": ",bird woman,bird man,birdman,bird folk,bird person,bird people,avian,avian humanoid"}  # other words for them in hm/lexicon.py


_WILD = {"species": "ape man", "fantasy.ape_face": 1.0, "fantasy.muzzle": 0, "fantasy.broad_nose": .15, "fantasy.heavy_jaw": .1, "fantasy.flat_nose": .55, "fantasy.low_skull": .15, "eyes.size": -.2, "fantasy.brow": .85, "fantasy.glower": .3, "fantasy.folds": .4}
_MORE = (  # beings of hm/lexicon.py that got a head of their own here; (words, the row there that they start from, values)
    ("bigfoot,sasquatch,ape man,apeman,ape person,bugbear", "bigfoot", _WILD | {"skin.color": "#4a382d", "fantasy.skin_color": "#4a3423", "fur.length": .75}),
    # "a grey alien" is a being of its own: a high dome, a tiny jaw, huge black eyes. (An alien without the word is one of several kinds, see hm/fantasy/races.py)
    ("grey alien,gray alien,little grey man,little gray man,grey skinned alien,gray skinned alien,roswell alien,area 51 alien,alien grey,alien gray,grey extraterrestrial", "", {
        "species": "alien", "fantasy.mer_face": .5, "fantasy.newt_face": 0.0, "fantasy.shell_face": 0.0, "fantasy.low_skull": 0.0, "fantasy.tall_skull": .85, "fantasy.long_skull": .5, "fantasy.small_jaw": .85, "fantasy.no_nose": .75, "fantasy.big_eyes": 1.0, "fantasy.hide": .25,
        "fantasy.warts": 0.0, "fantasy.folds": 0.0, "eyes.tilt": 1.0, "mouth.width": -.7, "lips.fullness": -1.0, "body.type_amount": .9, "body.bmi": 17.5, "body.muscle": -.5, "neck.thickness": -.7, "skin.color": "#8c908f", "fantasy.shading": .4, "fantasy.shading_color": "#4a5053",
        "fantasy.markings_amount": .35, "eyes.color_inner": "#0d0d0e", "eyes.color_outer": "#070708", "eyes.sclera_color": "#060607"}),
    ("yeti,abominable snowman,snow ape", "yeti", _WILD | {"skin.color": "#54535a", "fantasy.skin_color": "#cfcac0", "fur.length": .95}),
    ("minotaur,bull man,bullman,ox man", "minotaur", _SPLIT | {"animal_ears.style": "goat", "fantasy.no_ears": 1.0, "ears.elf_length": 0, "ears.angle": 0, "ears.size": 0, "fur.length": -.5}),
    ("faun,satyr", "faun", _FAUN | {"outfit.look": "stone_wrap", "bottom.item": None}),
    ("devil,devil man,devil woman,she devil,devils,satan,lucifer,baphomet,hoofed demon,hooved demon,goat demon", "devil", {"species": "demon", "horns.style": "goat"} | _SPLIT),
    ("spider man,spider woman,spider girl,spider boy,spider lady,spider person,spider people,spider folk,spider creature,spider queen,arachne,arachnid,arachnoid,drider,driders,spiderfolk,spider witch,spider demon", "spider woman",
     {"fantasy.extra_eyes": "six", "fantasy.skin": "scales", "fantasy.skin_area": "limbs", "fantasy.skin_amount": .95, "fantasy.skin_color": "#1c1619", "fantasy.skin_color2": "#0d0a0c", "fantasy.skin_size": .9, "fantasy.sheen": .55,
      "note": "Six small black eyes on the forehead, black plates on forearms, hands and shins, claws and fangs. Every body has two arms and two legs: further legs are not possible."}),
    ("halfwerewolf,half werewolf", "", {"fantasy.muzzle": .42, "fantasy.beast_nose": .45, "fantasy.brow": .25, "fantasy.glower": .45, "fantasy.folds": .2, "ears.pointed": 1.0, "ears.elf_length": .2, "eyes.color": "amber", "eyes.iris_size": .5, "eyes.redness": .45, "eyes.veins": .9, "teeth.fangs": 1.0,
     "nails.claws": .6, "toenails.claws": .6, "fantasy.skin": "fur", "fantasy.skin_area": "patches", "fantasy.skin_amount": .8, "fantasy.skin_color": "#3f3228", "fur.length": -.15, "hair.style": "messy_medium", "hair.color": "dark_brown", "hair.messiness": .9, "brows.style": "coarse", "brows.thickness": .4,
     "bodyhair.amount": .8, "marks.veins": .7, "skin.oil": .7, "skin.redness": .35, "neck.thickness": .5, "neck.trapezius": .5, "body.muscle": .7, "expression.mood": "angry", "expression.strength": .8, "outfit.torn": .6, "outfit.dirt": .4, "hat.item": "none", "identity.attractive": .3}),
    ("skeleton,living skeleton,skeleton man,skeleton woman,bone man,skeletal person,undead skeleton", "", {"species": "skeleton", "hat.item": "auto"}),
    ("gorgon,medusa", "medusa", {"hair.style": "bald", "fantasy.snakes": 1.0, "hat.item": "none", "note": "Living snakes in place of hair. They are fixed to the head and do not move by themselves."}),
    ("shadowfolk,shadow creature,shadow being,shadow person,shadow man,shadow woman", "",  # a matt black body in which only the eyes give light
     {"skin.color": "#0c0c0f", "skin.oil": -1.0, "skin.pores": -.7, "skin.texture": -.6, "skin.redness": -1.0, "skin.blush": 0, "skin.blotchy": 0, "moles.amount": 0, "marks.veins": 0, "marks.dark_circles": 0, "lips.redness": -1.0, "lips.dark": .8, "eyes.color": "custom", "eyes.color_outer": "#0b0c10", "eyes.color_inner": "#8f9bb8",
      "eyes.sclera": "custom", "eyes.sclera_color": "#0a0a0d", "eyes.glow": .55, "eyes.glow_color": "#c9d6ff", "hair.style": "bald", "beard.style": "none", "brows.style": "none", "lashes.style": "none", "bodyhair.amount": -1.0, "hat.item": "none", "nails.color": "#0b0b0d", "makeup.look": "none", "teeth.whiteness": -.4, "outfit.look": "necromancer", "identity.distinct": .4,
      "note": "A solid, matt black body with eyes that glow faintly. Smoke and soft edges come from the effects of your game."}),
    ("lich", "", {"species": "skeleton", "outfit.look": "necromancer", "skin.color": "#a08c68", "fantasy.grave": .8, "eyes.glow": 1.0, "eyes.glow_color": "#7fd4ff", "hat.item": "auto"}),
)


def rows(table, peoples=("catfolk", "foxfolk", "lizardfolk")):
    """Further beings for hm/lexicon.py: [(name, values)]. table: the beings there are already, which some of these build on"""
    out = []
    for k, _, full, girl in _KINDS:
        name = k.replace(" ", "")
        for n, d in ((f"{name}folk" + _ALSO.get(name, ""), full), (f"{name}girl" if name != "cow" else "cattlegirl", girl)):  # a cowgirl rides horses
            if d and n not in peoples:
                base = table.get(d.get("species"))
                d = {"hat.item": "none"} | (base | {a: b for a, b in d.items() if a != "species"} if base is not None else d)  # no cap between the ears unless somebody asks for one
                d = d | ({"nails.claw_color": ""} if d.get("nails.claws") == 0 else {})  # a goat has no claws: their colour would only make a warning
                out.append((n, {a: b for a, b in d.items() if b is not None}))
    for words, old, d in _MORE:
        base = table.get(old, {})
        if "species" in d:
            base, kin = {a: b for a, b in base.items() if a != "species"}, None if d["species"] == "skeleton" else table.get(d["species"])  # the row "skeleton" of the lexicon is older than the bones
            d = ({"species": d["species"]} if kin is None else kin) | base | {a: b for a, b in d.items() if a != "species"}  # a people of hm/fantasy/races.py stays one
        out.append((words, {a: b for a, b in ({"hat.item": "none"} | base | d).items() if b is not None}))
    return out


_SHE = {"lioness", "tigress", "leopardess", "pantheress", "doe", "mare", "ewe", "hen", "heifer", "vixen", "sow"}
_HE = {"stallion", "stag", "buck", "rooster", "cock", "cockerel", "tom cat", "ram", "bull", "boar", "gander"}
_ANY = "|".join(sorted((re.escape(n).replace(r"\ ", "[- ]") for n in _KIN), key=len, reverse=True))
_FOLK = r"m[ae]n|wom[ae]n|male|female|persons?|people|beings?|humanoids?|creatures?|monsters?|beast[- ]?(?:m[ae]n|wom[ae]n|person|folk|kin)|hybrids?|anthro|furry|fursona|mutants?"
_JOBS = (r"(?:warriors?|knights?|guards?|guardsm[ae]n|kings?|queens?|princes?s?|emperor|empress|mages?|wizards?|sorcerers?|sorceress|shamans?|druids?|priests?|priestess|soldiers?|rangers?|rogues?|thief|thieves|bandits?|assassins?|monks?|paladins?|barbarians?|bards?|chief|chieftain|captain|"
         r"lords?|samurai|ninja|ronin|gladiators?|archers?|merchants?|blacksmiths?|innkeeper|pirates?|general|commander|hero|heroine|villain|boss|npc|character|mercenary|spearman|swordsman|swordswoman|berserker|sailor|detective|mechanic|pilot|bartender|butler|chef|scientist|professor|alchemist|librarian|musician|adventurer|raider|sheriff|cowboy|gangster|businessman|lawyer|judge|teacher|wrestler|mayor|god|goddess|deity)")
_BANNERS = {"raven", "eagle", "swan", "phoenix", "duck", "rooster", "parrot", "peacock", "vulture", "bird", "horse", "bull", "ram", "fish", "crab", "seal", "deer", "goat"}  # "a raven queen", "an eagle knight" are people under a banner; a horse merchant sells horses
_GODS = {"anubis": "jackalfolk man, pharaoh", "bastet": "pantherfolk woman, pharaoh", "sekhmet": "lionfolk woman, pharaoh", "sobek": "crocodilefolk man, pharaoh", "horus": "eaglefolk man, pharaoh"}
_AGES = r"(?:old|young|elderly|aged|middle[- ]aged|teenage|adult|male|female|tall|short|small|little|big|huge|large|giant|massive|tiny|muscular|slim|thin|lean|skinny|fat|chubby|stocky|burly|strong|fierce|angry|friendly|happy|sad|wise|noble|wild|savage|cute|pretty|beautiful|handsome|ugly|scary|evil|good|armou?red|scarred|battle[- ]scarred|one[- ]eyed|grizzled|elegant|anthropomorphic|bipedal|humanoid|fluffy|striped|spotted)"
_AGE = rf"(?:{_AGES},? )"
_TINTS = r"(?:red|white|black|gr[ae]y|brown|golden|silver|blue|green|orange|purple|pink|yellow|cream|tan)"
_ADJS = rf"(?:(?:{_AGES}|{_TINTS}),? )*"


def _is(word):
    return _KIN[re.sub(r"[- ]+", " ", word.lower())] + "folk"


def _sex(word, said=""):
    w = word.lower()
    return " woman" if w in _SHE or re.search(r"(?i)\b(?:wom[ae]n|female)$", said) else " man" if w in _HE or re.search(r"(?i)\b(?:m[ae]n|male)$", said) else ""


def _young(m):
    k, boy = _KIN[re.sub(r"[- ]+", " ", m.group(1).lower())], m.group(2).lower().startswith("boy")
    g = _GIRLS.get(k)
    if k == "cow" and boy is False and re.match(r"(?i),? (?:with|and|who has) [^.;]*\b(?:horns|cow ears|tail|udders?|bell)\b", m.string[m.end():]):
        return "cattlegirl"
    if re.fullmatch(r"(?i)(?:cat|bird|fish|dog|chicken|goose|duck) (?:lady|ladies)|cow ?(?:boy|girl)s?|horse ?boys?|bat ?boys?|raven|robin", m.group(0)):  # somebody with many cats
        return m.group(0)
    if not g:
        return f"{k}folk {'man' if boy else 'woman'}"
    return g.replace(" girl", " boy") if boy and " girl" in g else g if " " in g else f"{g} {'man' if boy else 'woman'}"


def _with_job(m):
    w = re.sub(r"[- ]+", " ", m.group(1).lower())
    return m.group(0) if _KIN[w] in _BANNERS or w == "jaguar" else f"{'female ' if w in _SHE else 'male ' if w in _HE else ''}{_KIN[w]}folk "


def _banner(m, notes):
    """'an eagle warrior', 'a raven queen': the animal is a name, a badge or goods, nobody has feathers"""
    from . import roles

    if f"{m.group(1)} {m.group(2)}".lower() in roles.names():  # a horse trader
        return m.group(0)
    if notes is not None:
        w = m.group(1).lower()
        notes.append({"level": "info", "param": "description", "message": f"{w}: read as a name or a badge. Somebody with the head or the wings of one is '{w} man' or '{w} woman'."})
    return m.group(2)


def _alone(m):
    if not re.match(r"(?i)\s*(?:an?|the|one)\b", m.group(1) or "") and m.group(2)[0].isupper():  # Raven, 28, and Buck in a red shirt
        return m.group(0)
    return m.group(1) + _is(m.group(2)) + _sex(m.group(2))


def _demon(m):
    """'a goat demon', 'a wolf demoness': a demon with something of the animal, or the animal's people with something of a demon"""
    k, sex = _KIN[re.sub(r"[- ]+", " ", m.group(1).lower())], " woman" if re.search(r"(?i)ess$|^she", m.group(2)) else ""
    if k in ("goat", "ram", "sheep", "antelope", "deer", "bull", "cow", "buffalo", "yak"):
        return f"demon{sex} with {'ram' if k in ('ram', 'sheep') else 'goat' if k in ('goat', 'antelope') else 'swept' if k != 'deer' else 'antler'} horns"
    if k in ("snake", "lizard", "crocodile", "dinosaur", "turtle", "frog", "fish", "shark", "octopus", "crab", "eel", "seahorse"):
        return f"demon{sex} with scaly skin"
    return f"{k}folk{sex} with small demon horns" + ("" if re.search(r"(?i)\beyes?\b", m.string) else " and glowing red eyes")


_WORDLY = r"(?:anthropomorphi[cz]\w*|anthro|humanoid|bipedal|humani[sz]ed|upright|talking|furry)"
_RULES = tuple((re.compile(a, re.I), f) for a, f in (
    (rf"(?<![\w-])({_ANY})[- ]?(demoness|demons?|devils?|fiends?|she[- ]?devil)\b", _demon),
    (rf"\b({'|'.join(_GODS)})\b(?!'s\b| (?:mask|statue|tattoo|pendant|necklace|priest|cult))", lambda m: _GODS[m.group(1).lower()]),
    (rf"\bhalf[- ]({_ANY})s?(?:,? (?:and )?half[- ](?:human|man|woman))?\b(?! (?:mask|moon|ears?|tail))", lambda m: _is(m.group(1))), (rf"\bhalf[- ](?:human|man|woman),? (?:and )?half[- ]({_ANY})\b", lambda m: _is(m.group(1))),
    (rf"\b(?:human[- /]({_ANY})|({_ANY})[- /]human) (?:hybrid|cross|mix)\b", lambda m: _is(m.group(1) or m.group(2))), (rf"\bwere-?(?!wol[fv])({_ANY})\b", lambda m: _is(m.group(1))),
    (rf"\b{_WORDLY} (?={_ADJS}(?:{_ANY})(?:[- ](?:{_FOLK}|girl|boy|lady)|girl|boy|folk|kin)\b)", lambda m: ""),
    (rf"\b{_WORDLY} ({_ADJS})({_ANY})\b(?! (?:ears?|tail|mask|costume|suit|onesie)\b)", lambda m: f"{m.group(1)}{_is(m.group(2))}{_sex(m.group(2))}"),
    (rf"\b({_ANY})[- ]?(?:like (?:humanoid|creature|being|person|monster|beast[- ]?m[ae]n)|(?:headed|faced) (?:{_FOLK}))\b", lambda m: _is(m.group(1)) + _sex(m.group(1), m.group(0))),
    (rf"\b(?:beast|animal|furry)[- ]?(?:person|man|woman|folk|kin)?,? (?:with the head of|who is|that is) an? ({_ANY})\b", lambda m: _is(m.group(1))),
    (rf"\b((?:wo)?m[ae]n|person|humanoid|body|creature|warrior|god|guard|king|queen) with (?:an? |the )?(?:(?:head|face) of an? ({_ANY})|({_ANY})(?:'s)?[- ](?:head|face))\b(?! (?:tattoo|print|mask|paint|make-?up|on|brooch|pendant))", lambda m: f"{_is(m.group(2) or m.group(3))} {m.group(1)}"),
    (rf"\b((?:turn|chang|transform|morph|mak)\w* (?:him|her|them|it|this person|this|the \w+) (?:in)?to (?:an? )?{_ADJS})({_ANY})(?=\s*(?:$|[,.;]|with\b|in\b|and\b|who\b|wearing\b))", lambda m: m.group(1) + _is(m.group(2)) + _sex(m.group(2))),
    (rf"(?<![\w-])({_ANY})[- ]?(girls?|boys?|ladies|lady|maid)\b", lambda m: _young(m)),
    (rf"(?<![\w-])({_ANY})(?:[- ](?:{_FOLK})|(?:folk|kin|warfolk))\b(?! (?:print|costume|mask|onesie|logo|shirt|t-shirt|comic)\b)", lambda m: _grown(m)),
    (rf"(?<![\w-])({_ANY}) (?={_JOBS}\b)", lambda m: _with_job(m)),
    (rf"^(\s*(?:an? |the |one )?{_ADJS})({_ANY})(?=\s*(?:$|[,.;]|in\b|wearing\b|wears\b|dressed\b|with (?:an? |his |her |their )?(?!ears\b|owner)|who\b|that\b|standing\b|sitting\b|holding\b|as an?\b))", lambda m: _alone(m))))


def _grown(m):
    w = re.sub(r"[- ]+", " ", m.group(1).lower())
    if re.fullmatch(r"(?i)(?:wolfkin|catfolk|foxfolk|lizardfolk|birdfolk|bearfolk|ratfolk|frogfolk|sharkfolk|fishfolk)", m.group(0)):  # names of their own
        return m.group(0)
    return _is(w) + _sex(w, m.group(0))


_BADGE = re.compile(rf"(?i)(?<![\w-])({'|'.join(sorted(_BANNERS | {'jaguar'}))}) ({_JOBS})\b")
_HINT = re.compile(rf"(?i)\b(?:were-?)?(?:{_ANY}|{'|'.join(_GODS)})")


_WERE = r"(?:were[- ]?wol(?:f|ves)|lycan(?:thrope)?s?|wolf[- ]?(?:man|woman|person))"
_CHANGE = r"(?:change|changing|transformation|transforming|turning|shift|shifting|metamorphosis|moonrise)"
_TURNING = re.compile(rf"(?i)\b(?:(?:half|partly|partially|semi)[- ]?(?:way )?(?:turned|transformed|changed|shifted|transforming|changing)[- ]({_WERE})|({_WERE}(?: (?:wo)?man)?),? (?:(?:who|that) is )?(?:(?:right |still )?in the (?:middle|midst|process) of|in|during|mid|half ?way (?:through|into|in)|amid)"
                      rf"[- ]?(?:(?:the|his|her|their|its|a|full) )?(?:full[- ]moon )?{_CHANGE}|((?:wo)?man|person|guy|girl|boy|lady),? (?:(?:who|that) is )?(?:slowly |just |half )?(?:turning|changing|transforming|morphing|shifting) into (?:an? )?(?:{_WERE}|wolf))\b")
_HALF_TURNED = re.compile(rf"(?i)\b(?P<w>{_WERE})(?P<s> (?:wo)?man)?,? (?:(?:who|that) (?:is|has) )?(?:only |just |still |about |already )?(?:half|partly|partially|semi)(?:[- ]?way)?[- ]?(?:changed|turned|transformed|shifted|changing|turning|transforming|shifting|human|man|done|through(?: (?:the|his|her) (?:change|transformation|shift))?)\b")  # "a werewolf half changed"
_HALF_BONES = re.compile(r"(?i)\b(?:half|partly|partially|semi)[- ]?(?=(?:a )?(?:skelet|bare bones\b))")


def _turning(m, notes):
    """'a werewolf in the middle of the change': somebody between the two"""
    said = m.group(0)
    if notes is not None:
        notes.append({"level": "info", "param": "species", "message": f"'{said}': made half way between: a human face with the beginning of a muzzle, coat on temples, shoulders and limbs, fangs and claws. "
                      "For other moments: fantasy.muzzle and fantasy.skin_amount from 0 to 1."})
    return "halfwerewolf" + (" woman" if re.search(r"(?i)wom[ae]n|girl|lady", said) else " man" if re.search(r"(?i)\b(?:m[ae]n|guy|boy)\b|wolf[- ]?man", said) else "")


def _half_bones(m, notes):
    if notes is not None:
        notes.append({"level": "info", "param": "fantasy.bones", "message": "Half a body cannot be bare bones here: the whole body is a skeleton, and the clothes stay. For a living body that rots in places: species=zombie, fantasy.skin=rotten, fantasy.skin_amount."})
    return ""


_SNAKES = re.compile(r"\b(\w+) (?:with|who has|having) (?:(?:living|real|hissing|a|head|full|of|writhing) )*snakes? (?:for|as|instead of|in place of) (?:her |his |their |a )?hair\b", re.I)


_OF_STUFF = re.compile(r"(?i)\b((?:wo)?m[ae]n|person|people|being|creature|figure|humanoid|giant|warrior|statue) of (?:(?:pure|solid|living|clear|blue|black|white|dark|old|green) )*(ice|crystal|stone|rock|marble|granite|obsidian|wood|bark|bronze|gold|silver|iron|glass)(?= *(?:$|[,.;:!]|with|who|that|in|wearing|holding|and (?:a|his|her|with)))")
_SHADOW = re.compile(r"(?i)\b(?:(?:living|walking|breathing|sentient|human) shadows?|shadow (?P<a>creature|being|m[ae]n|wom[ae]n|person|people|monster|demon|spirit|fiend|entity|wraith|humanoid)|(?P<b>(?:wo)?m[ae]n|person|people|being|creature|figure|humanoid|entity|spirit) (?:made )?(?:out )?(?:entirely |only )?of (?:(?:pure|living|solid|deep|black) )*(?:shadows?|darkness))\b")


def _shadow(m):
    q = (m.group("a") or m.group("b") or "").lower()
    return "shadowfolk" + (f" {q}" if q in ("man", "woman", "men", "women") else "")


def tidy(text, notes=None):
    """'a tiger woman in armour' -> 'a tigerfolk woman in armour'"""
    text = _SNAKES.sub(r"gorgon \1", text)  # "a woman with snakes for hair"
    if not isinstance(text, str):
        return text
    text = _OF_STUFF.sub(r"\1 made of \2", _SHADOW.sub(_shadow, text))  # "a woman of ice", "a living shadow"
    text = _HALF_BONES.sub(lambda m: _half_bones(m, notes), text)
    if not _HINT.search(text):
        return text
    text = _TURNING.sub(lambda m: _turning(m, notes), text)
    text = _HALF_TURNED.sub(lambda m: _turning(m, notes), text)
    text = _BADGE.sub(lambda m: _banner(m, notes), text)
    n = len(_RULES)
    for i, (rx, f) in enumerate(_RULES):
        m, new = rx.search(text), rx.sub(f, text)
        if new != text and notes is not None and i >= n - 3:
            k = _KIN[re.sub(r"[- ]+", " ", m.group(2 if i == n - 1 else 1).lower())]
            word = next(a for a, *_ in _KINDS if a.replace(" ", "") == k)
            if f"{k}folk" not in new and "folk" not in new:
                pass
            elif i == n - 1:
                notes.append({"level": "info", "param": "species", "message": f"The {word} is made as a person with the head and the coat of one: animals on four legs come from your game."})
            elif _GIRLS.get(k) and (i == n - 2 or re.search(r"(?i)woman|women|female", m.group(0))):
                notes.append({"level": "info", "param": "species", "message": f"Read as a person with the head and the coat of a {word}. For a human with ears and a tail say '{word} girl' or '{word} boy'" + (", for a human who only bears the name leave the animal out." if i == n - 2 else ".")})
        text = new
    return text


# ---------------------------------------------------------------- what grows on a being, and half a skull: rows for the phrases of hm/parts.py
_GROWS = {"moss": "moss", "algae": "moss", "ivy": "moss", "vines": "moss", "ferns": "moss", "lichen": "lichen", "lichens": "lichen", "frost": "frost", "hoarfrost": "frost", "rime": "frost", "ice crystals": "frost", "slime": "slime", "ooze": "slime", "goo": "slime", "mucus": "slime", "ectoplasm": "slime"}
_GROWN = "|".join(sorted(_GROWS, key=len, reverse=True))
_HIS = r"(?:(?:his|her|their|its|the|a|both|whole|entire) )*"


def _overgrown(m, c=None):
    """"overgrown with moss", "a mossy troll", "covered in slime" -> controls"""
    said = m.group(0)
    k = _GROWS[re.sub(r"(?:y|ed)$", "", m.group("k").replace("slimy", "slime").replace("mossy", "moss").replace("frosty", "frost"))]
    much = .85 if re.search(r"(?i)complete|entire|thick|heav|all over|head to toe|fully", said) else .38 if re.search(r"(?i)\b(?:a (?:bit|little)|some|patch\w*|light\w*|partly|few|slight\w*)\b", said) else .62
    out = {"fantasy.growth": k, "fantasy.growth_amount": much}
    if k == "slime":
        out |= {"marks.wet": .8, "outfit.wet": .6, "outfit.stains": .7, "outfit.stain_color": "#6f8f45"}
    elif k == "frost":
        out |= {"outfit.snow": .35}
    return out


def _half_skull(m, c=None):
    return {"fantasy.skull_side": "right" if re.search(r"(?i)\bright\b", m.group(0)) else "left"}


PHRASES_BEINGS = (  # (regular expression on small letters, meaning), as hm/parts.py has them
    (rf"\b(?:(?:completely|entirely|thickly|heavily|partly|half|lightly|all|fully) )*(?:overgrown|covered|coated|grown over|encrusted|crusted|blanketed|dripping|slick|smeared)(?: all over| from head to toe)? (?:with|in|by) (?:(?:some|patches of|a (?:thick |thin )?(?:coat|layer|blanket|film|crust) of|thick|thin|green|wet|old|soft|sticky|white|dripping) )*(?P<k>{_GROWN})\b"
     rf"(?:(?:,| and|, and) (?:{_GROWN}|mushrooms|flowers|leaves|roots))*(?: (?:all )?(?:on|over|across) {_HIS}(?:body|skin|shoulders?|back|head|arms?|face))?", _overgrown),
    (rf"\b(?:with |has |and )?(?:(?:some|patches of|thick|green|wet|old|soft|a (?:layer|coat) of) )*(?P<k>{_GROWN})(?: and (?:{_GROWN}|mushrooms|flowers|leaves|roots))? (?:(?:is |are )?(?:growing|grown|grows|grow|hanging|covering|covers|dripping|drips) )?(?:all )?(?:on|over|across|from|off|down|between|in)? ?{_HIS}(?:body|skin|shoulders?|back|head|arms?|face|cracks|stones?|horns|limbs)\b(?: and {_HIS}(?:back|head|arms?|shoulders?|horns|face|legs))?", _overgrown),
    (rf"\b(?P<k>mossy|slimy|frosty|(?:moss|lichen|slime|frost)(?=[- ](?:covered|coated|grown|clad|crusted|encrusted)\b))(?:[- ](?:covered|coated|grown|clad|crusted|encrusted))?(?! ?(?:green|gr[ae]y|blue|pink|white|brown|colou?r|hair|eyes?|lips?|lipstick|nails|make-?up|highlight|tips|glass|look|stare|voice|smile|shade|jacket|coat|shirt|dress|cloak|boots|trousers|sweater))\b", _overgrown),
    (rf"\b(?:with )?(?:(?:the|one|a|his|her|its|their) )?(?:left |right )?(?:half|side) (?:of )?{_HIS}(?:left |right )?face (?:(?:is|was|has|being|become|becomes|turned|turning|burn(?:ed|t)|rotted|eaten|melted|torn|missing|gone|showing|down|away|off|in|into|to|just|only|nothing but|like|and|with|of|made of|the|an?|its|his|her) )*(?:(?:bare|exposed|naked|bleached|white|visible|open|grinning) )*(?:skull|bones?|skeletal|skeleton)\b(?: (?:showing|visible|exposed))?(?! (?:paint|make|mask|tattoo))", _half_skull),
    (r"\b(?:with )?(?:an? )?(?:half[- ]skull(?:ed)?[- ]?(?:face|faced|head)|half[- ](?:face|faced)[- ]skull|half[- ](?:flesh|human|living|alive),? (?:and )?half[- ](?:skull|skeleton|skeletal|bone)(?: face)?)\b(?! (?:paint|make|mask|tattoo))", _half_skull),
    (rf"\b(?:with )?(?:the |his |her |a )?(?:bare |white |exposed )*(?:skull|bone) (?:is )?(?:showing|visible|exposed|shows) (?:on|at|through) (?:the |one |his |her )?(?:left |right )?(?:half|side)(?: of {_HIS}face)?\b", _half_skull),
)


# ---------------------------------------------------------------- colours
# hue in degrees, strength, lighter or darker than this people usually is (a number above 0: Lab), or lightness as it is ("=")
_HUES = {"green": (126, 27, 0), "red": (33, 33, -3), "blue": (262, 18, -3), "purple": (312, 19, -1), "violet": (310, 24, 0), "pink": (8, 23, 16), "orange": (56, 42, 8), "yellow": (88, 40, 16), "brown": (62, 20, -4), "teal": (200, 20, 0), "turquoise": (195, 24, 6), "cyan": (215, 23, 8), "gold": (80, 36, 12), "golden": (80, 36, 12),
         "bronze": (66, 27, 2), "copper": (50, 33, 4), "brass": (84, 30, 10), "silver": (250, 3, 20), "grey": (80, 3, 2), "gray": (80, 3, 2), "white": (85, 5, "=81"), "black": (60, 3, "=13"), "olive": (108, 24, -2), "tan": (72, 22, 12), "crimson": (28, 37, -5), "scarlet": (35, 41, 0), "maroon": (24, 30, -8), "lavender": (305, 18, 16),
         "lilac": (308, 18, 18), "magenta": (345, 34, 4), "emerald": (150, 30, 0), "jade": (155, 22, 6), "azure": (255, 21, 4), "indigo": (285, 22, -7), "navy": (275, 20, -10), "amber": (72, 40, 10), "ivory": (88, 9, "=82"), "cream": (85, 10, "=80"), "ash": (80, 3, 4), "ashen": (80, 3, 4), "charcoal": (60, 3, "=26"), "rust": (45, 34, -2)}
METALS = {"gold": "#e3ad45", "golden": "#e3ad45", "silver": "#d6d8da", "bronze": "#a66a35", "copper": "#c8714a", "brass": "#cfa650", "chrome": "#c6cbd1", "steel": "#a3a7ab", "platinum": "#d3d0c9", "titanium": "#958f88", "iron": "#74767a"}  # colours of the metal itself
_ISH = {"greenish": "green", "bluish": "blue", "blueish": "blue", "reddish": "red", "purplish": "purple", "yellowish": "yellow", "brownish": "brown", "greyish": "grey", "grayish": "grey", "pinkish": "pink"}
_SHADES = {"dark": (-9, .9), "deep": (-6, 1.05), "light": (13, .75), "pale": (15, .6), "bright": (6, 1.6), "vivid": (4, 1.7), "neon": (16, 2.0), "dull": (0, .6), "muted": (0, .6), "dusky": (-6, .7), "soft": (6, .7), "metallic": (4, 1.0), "sickly": (4, .8)}
_NAMES = "|".join(sorted((*_HUES, *_ISH), key=len, reverse=True))
_SHADE = "|".join(_SHADES)


def lab_hex(L, a, b):
    fy = (L + 16) / 116
    f = lambda t: t ** 3 if t > .206893 else (t - 16 / 116) / 7.787
    x, y, z = .9505 * f(fy + a / 500), f(fy), 1.089 * f(fy - b / 200)
    c = (3.2406 * x - 1.5372 * y - .4986 * z, -.9689 * x + 1.8758 * y + .0415 * z, .0557 * x - .2040 * y + 1.0570 * z)
    c = [min(max(q, 0.0), 1.0) for q in c]
    return "#" + "".join(f"{round(255 * (12.92 * q if q <= .0031308 else 1.055 * q ** (1 / 2.4) - .055)):02x}" for q in c)


def living(name, own=None, shell=False):
    """'dark green' as the skin or coat of a being that is usually `own` ('#716e56') -> '#rrggbb'. None: no colour in it"""
    from . import registry

    w = re.sub(r"[^a-z ]", " ", str(name).lower()).split()
    hues = list(dict.fromkeys(x for x in w if x in _HUES or x in _ISH))
    if not hues:
        return None
    if len(hues) > 1:  # "grey-green", "greenish brown": between the two
        shades = " ".join(x for x in w if x in _SHADES)
        A, B = (registry._lab(living(f"{shades} {x}", own, shell)) for x in hues[-2:])
        k = .3 if hues[-2] in _ISH else .5
        return lab_hex(*(b + k * (a - b) for a, b in zip(A, B)))
    hue = hues[0]
    h, c, up = _HUES[_ISH.get(hue, hue)]
    if hue in _ISH:
        c *= .6
    L = float(up[1:]) + (6 if shell and up == "=81" else 4 if shell and up == "=13" else 0) if isinstance(up, str) else min(max((registry._lab(own)[0] if own else 47.0) + up, 24 + max(up, 0)), 76)
    for x in w:
        if x in _SHADES:
            L, c = L + _SHADES[x][0] * (.5 if isinstance(up, str) else 1), c * _SHADES[x][1]
    if shell:
        c *= 1.35
    return lab_hex(min(max(L, 8), 90), c * math.cos(math.radians(h)), c * math.sin(math.radians(h)))


HUMAN = frozenset("elf high_elf dwarf halfling gnome vampire angel fairy giant catgirl android cyborg".split())  # peoples with the skin of people
_WITH_IT = ("tail.color", "crest.color", "animal_ears.color", "fantasy.shading_color", "back.color", "back.color2")


def own_colour(vals, seed=0, dyed=False):
    """(the colour this being has by itself or None, everything its people sets). dyed: it has another colour by now, so its people tells"""
    from .fantasy import races

    by = races.defaults(dict(vals), seed)
    now = vals.get("fantasy.skin_color") or vals.get("skin.color")
    return by.get("skin.color") or now if dyed else now or by.get("skin.color"), by


def colour(name, vals, seed=0, dyed=False):
    """Controls that give a being this colour. {} when the words name none"""
    from . import registry

    P, race = registry.params(), vals.get("fantasy.race", "none")
    whole = race == "robot" or vals.get("cyber.body", "none") != "none"
    own, by = own_colour(vals, seed, dyed)
    if isinstance(name, (list, tuple)) or re.fullmatch(r"\s*(?:#[0-9a-fA-F]{3,8}|rgba?\(.*\))\s*", str(name)):
        h = registry.parse_color(name)
    else:
        h = living(name, own, whole)
    if h is None:
        w = next((METALS[x] for x in re.findall(r"[a-z]+", str(name).lower()) if x in METALS), None)
        if w and not whole and vals.get("fantasy.skin") in ("stone", "metal", "crystal"):  # an iron golem
            return {"skin.color": w, "fantasy.skin": "metal", "fantasy.skin_color": w}
        return {"cyber.color": w, "cyber.metal": 1.0, "skin.color": w} if w and whole else {}
    metal = next((METALS[w] for w in re.findall(r"[a-z]+", str(name).lower())[::-1] if w in METALS), None)
    if whole:
        return {"cyber.color": metal, "cyber.metal": 1.0, "skin.color": h} if metal else {"cyber.color": h, "skin.color": h}
    if metal and vals.get("fantasy.skin") in ("stone", "metal", "crystal"):  # a golden golem
        return {"skin.color": h, "fantasy.skin": "metal", "fantasy.skin_color": metal}
    out = {"skin.color": h}
    if vals.get("fantasy.skin_color"):
        out["fantasy.skin_color"] = h
    if metal and bool({vals.get("fantasy.skin"), by.get("fantasy.skin")} & {"scales", "fine_scales"}):  # a golden dragon
        out["fantasy.sheen"] = 1.0
    L0, L1, a1, b1 = registry._lab(own)[0] if own else 47.0, *registry._lab(h)
    for k in _WITH_IT:  # a red demon has a red tail
        c = vals.get(k) or by.get(k)
        if c and k in P and (k.split(".")[0] != "back" or str(vals.get("back.item", "")).startswith("wings_")):
            L = registry._lab(c)[0]
            out[k] = lab_hex(min(max(L + .75 * (L1 - L0), 7), 88), .75 * a1, .75 * b1)
    return out


def of_its_own(vals):
    """Whether this body has a colour that is not a tone of human skin: an orc, a wolf, a golem, a robot"""
    return vals.get("fantasy.race", "none") not in ("none", *HUMAN) or vals.get("fantasy.skin", "none") not in ("none", "auto", "") or vals.get("cyber.body", "none") != "none"


def skin(words, vals, seed=0):
    """The colour in a description of a being's skin -> (controls, the words that are left): 'dark green scaly' -> (.., 'scaly'). Nothing for human skin"""
    if not of_its_own(vals):
        return {}, words
    m = _HUE.search(words)
    if m:
        return colour(m.group(0), vals, seed), " ".join((words[:m.start()] + " " + words[m.end():]).split())
    from . import registry

    w = words.split()
    shade = [x for x in w if x in ("dark", "deep", "light", "pale")]
    own, _ = own_colour(vals, seed)
    if not shade or not own:
        return {}, words
    L, a, b = registry._lab(own)
    up, k = _SHADES[shade[0]]
    h = lab_hex(min(max(L + 1.3 * up, 10), 84), a * k, b * k)
    return {"skin.color": h} | ({"fantasy.skin_color": h} if vals.get("fantasy.skin_color") else {}), " ".join(x for x in w if x not in shade)


@functools.lru_cache(maxsize=1)
def _beings():
    """(expression that finds the name of a being, names that have a colour in them)"""
    from . import words

    names = set(words._species_words()) - {"human"}
    return re.compile(rf"(?i)\b(?:{'|'.join(re.escape(n) for n in sorted(names, key=len, reverse=True))})s?\b"), names


def _nature(being):
    """'tigerfolk' -> (people it builds on, surface of its body)"""
    from . import words

    b = being if being in words._species_words() else being.rstrip("s")
    d = next((d for s, d in words.lx.SPECIES.items() if words._norm(s) == b), {}) if b in words.lx.BEINGS else {}
    race = words._peoples().get(d.get("species", b))
    return race, d.get("fantasy.skin") or {"lizardfolk": "scales", "dragonborn": "scales", "merfolk": "scales", "catfolk": "fur", "wolfkin": "fur", "foxfolk": "fur"}.get(race, "robot" if race == "robot" else "none"), d


_TWO = rf"((?:(?:{_SHADE})[- ])?(?:{_NAMES}))(?:(?: and |[- /])((?:(?:{_SHADE})[- ])?(?:{_NAMES})))?"
_LEAD = re.compile(rf"(?i)\b{_TWO}(?P<how>[- ](?:skinned|scaled|furred|colou?red|hued|coated|feathered|plated|painted))?,? (?=[a-z])")
_TRAIL = re.compile(rf"(?i)[,;]?\s*\b(?:(?P<w>with|has|have|having|and|in|wearing) )?(?:(?:a|an|his|her|their|its|the) )?(?:(?:thick|shaggy|long|short|soft|matted|fluffy|rough|smooth|shiny|glossy|gleaming|polished|metallic|beautiful|natural) )*{_TWO}(?:[- ]colou?red)? "
                    r"(?P<n>coat of fur|fur|pelt|scales|scaly skin|hide|plumage|chitin|carapace|skin)\b(?! (?:coat|jacket|hat|collar|trim\w*|cape|cloak|boots|vest|stole|lined|armou?r|mail|on\b|along\b|over\b|around\b|at\b|round\b|covering\b|down\b|from\b|tone|paint|under\b|suit|gloves|bikini|loincloth))")
_SHELL = re.compile(rf"(?i)[,;]?\s*\b(?:(?P<w>with|has|and|in|made of|of) )?(?:(?:a|an|his|her|its|the) )?(?:(?:shiny|glossy|gleaming|polished|metallic|chipped|worn|rusty|painted) )*{_TWO}(?:[- ]colou?red)? (?:metal )?(?:(?:armou?r )?plat(?:es|ing)|shell|chassis|casing|housing|panels|paint(?: ?job| ?work)?|finish|metal(?: body)?|body|bodywork|exterior|frame)\b|"
                    rf"[,;]?\s*\b(?:painted|coloured|colored|finished|coated)(?: (?:all|entirely|completely|mostly))?(?: in| with)? ((?:(?:{_SHADE})[- ])?(?:{_NAMES}))\b(?! (?:hair|lips|nails|stripes|markings|eyes))")
_HUE = re.compile(rf"(?i)\b(?:(?:{_SHADE}) )*(?:{_NAMES})(?:(?: and | )(?:(?:{_SHADE}) )*(?:{_NAMES}))?\b")
_BODY = r"(?:skin|fur|pelt|scales|hide|plumage|feathers|chitin|carapace|shell|plates|plating|panels|chassis|casing|metal|body|coat of fur|coat)"
_MAKE = re.compile(rf"(?i)\b(?:(?:make|turn|paint|colou?r|dye|change|set) (?:(?:him|her|it|them)(?= )|(?:(?:his|her|its|their|the) )?{_BODY}(?: colou?r)?|the (?P<who>[a-z]+(?: [a-z]+)?)) (?:(?:to|into|in|all|completely|entirely) )*(?:an? )?(?P<c>(?:(?:{_SHADE})[- ])?(?:{_NAMES})(?:[- ](?:{_NAMES}))?)|(?:give|with|has|add) (?:(?:him|her|it|them) )?(?:an? |some )?(?P<d>(?:(?:{_SHADE})[- ])?(?:{_NAMES})(?:[- ](?:{_NAMES}))?) (?P<n>{_BODY}))(?= *(?:$|[,.;!]|and\b|with\b|please\b|instead\b|too\b))")
_NOT_ME = re.compile(r"(?i)\b(?:with|wearing|wears|holding|carrying|riding|rides|fighting|fights|hunting|killing|from|by|on|in|against|like|under|beside|near|and) (?:(?:an?|the|his|her|their|some|two|three|many) )?$")


def _without(text, m):
    rest = text[m.end():]
    if (m.groupdict().get("w") or "").lower() in ("with", "has", "having", "have") and re.match(r"(?i),? and (?!is\b|he\b|she\b|they\b)", rest):  # "with blue skin and tusks"
        rest = " with" + re.sub(r"(?i)^,? and", "", rest)
    return re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s{2,}", " ", text[:m.start()] + (rest if re.match(r"\s|[,.;]|$", rest) else " " + rest))).strip(" ,;")


def dye(text):
    """'a green orc in armour' -> ('an orc in armour', 'green'): the colour of a being, taken out of the sentence. None: nothing about it"""
    if not isinstance(text, str) or not re.search(rf"(?i)\b(?:{_NAMES}|chrome|steel|platinum|titanium|iron)\b", text):
        return text, None
    rx, names = _beings()
    found = rx.search(text)
    if not found:
        return text, None
    race, surface, own = _nature(re.sub(r"[- ]+", " ", found.group(0).lower()))
    if (race == "robot" or "golem" in found.group(0).lower()) and (m := re.search(r"(?i)\b(?:polished |shiny |stainless |gleaming )*(chrome|steel|platinum|titanium|iron)(?:[- ](?:plated|coloured|colored|coated))?,? (?=(?:[a-z]+ ){0,3}[a-z]*(?:robot|droid|automaton|machine|mech|golem)\b)", text)):
        return text[:m.start()] + text[m.end():], m.group(1).lower()
    if race == "robot" and (m := _SHELL.search(text)):
        return _without(text, m), (m.group(2) or m.group(4)).lower()
    if race not in HUMAN and (m := _TRAIL.search(text)):
        noun = m.group("n").lower()
        if noun == "skin" or noun in ("scales", "scaly skin", "hide", "chitin", "carapace") and surface in ("scales", "fine_scales") or noun in ("fur", "coat of fur", "pelt", "hide") and surface == "fur" or noun == "hide" and surface != "none":
            return _without(text, m), m.group(2).lower()
    for m in _LEAD.finditer(text):
        rest = text[m.end():]
        a = re.match(rf"(?i){_AGE}+", rest)
        n = rx.match(rest) or a and rx.match(rest[a.end():])
        if not n or _NOT_ME.search(text[:m.start()]) or re.match(r"(?i)[ -](?:cut|crop|bob|hair\w*|fringe)\b", rest[(a.end() if a and not rx.match(rest) else 0) + n.end():]):  # a pink pixie cut
            continue
        b, c = re.sub(r"[- ]+", " ", n.group(0).lower()), re.sub(r"[- ]+", " ", m.group(1).lower())
        b = b if b in names else b.rstrip("s")
        last = c.split()[-1]
        if f"{last} {b}" in names or f"{last.replace('grey', 'gray')} {b}" in names:  # black angel, gray alien, green slime
            return text, None
        race, _, _ = _nature(b)
        bare = text[:m.start()] + rest
        if (race in HUMAN or race is None and b not in _coloured()) and not m.group("how"):
            if last in ("black", "brown") and race not in ("android", "cyborg"):  # a black elf: black as people are
                return text[:m.start()] + (rest[:a.end()] if a and not rx.match(rest) else "") + f"{n.group(0)} of african descent" + rest[(a.end() if a and not rx.match(rest) else 0) + n.end():], None
            if last in ("white", "tan", "ivory", "cream", "brown", "black", "grey", "gray", "ash", "ashen"):
                return text, None
            if race in ("vampire", "dwarf", "halfling", "gnome", "angel", "fairy", "catgirl", None) or last in ("golden", "gold", "silver", "bronze", "copper", "amber", "brass"):  # a blue fairy, a golden angel: what they wear
                end = len(text[:m.start()]) + (a.end() if a and not rx.match(rest) else 0) + n.end()
                if re.search(r"(?i)\b(?:wear\w*|dressed|clad|in (?:an?|his|her|their|the|some)|armou?r|dress|robes?|gown|suit|uniform|clothes|clothing|outfit)\b", bare[end:]):
                    return text, None  # wears something of its own: what the colour means nobody knows
                return f"{bare[:end]} in {c} clothes{bare[end:]}", None
        return bare, c
    return text, None


def wish(text, has):
    """The same in a wish about somebody who is there: 'make him green', 'paint the robot red', 'give her white fur' -> (what is left of the wish, colour)"""
    out, tint = dye(text)
    if tint or not isinstance(has, dict) or not of_its_own(has):
        return out, tint
    for m in _MAKE.finditer(text):
        part = (m.group("n") or m.group(0)).lower()
        if m.group("who") and not _beings()[0].fullmatch(m.group("who")) and m.group("who").lower() not in ("creature", "monster", "beast", "being", "character", "machine", "animal"):
            continue  # "paint the jacket red"
        if re.search(r"\bcoat\b", part) and "fur" not in part and has.get("jacket.item", "none") != "none":
            continue
        return re.sub(r"\s{2,}", " ", text[:m.start()] + text[m.end():]).strip(" ,;."), (m.group("c") or m.group("d")).lower()
    return text, None


@functools.lru_cache(maxsize=1)
def _coloured():
    """Beings without a people whose skin has a colour of its own: golem, djinn, minotaur"""
    from . import lexicon as lx

    return frozenset(w for ws, d in lx._BEINGS if "skin.color" in d or "fantasy.skin" in d for w in ws.split(","))
