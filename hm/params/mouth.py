"""Teeth, gums, tongue and the inside of the mouth. (Size, position, gap, fangs and tusks are shape controls of the core.)"""
from ..registry import choice, color, items, slider, toggle

S = "Face"
A = ("mouth",)
C, F, D, G, M = "Teeth", "Teeth shape", "Braces and grills", "Gums", "Tongue and mouth"
METAL = [("gold", "Gold"), ("silver", "Silver"), ("rose_gold", "Rose gold"), ("steel", "Steel"), ("black", "Black metal")]
QUARTERS = {"UL": "upper left", "UR": "upper right", "LL": "lower left", "LR": "lower right"}
STATES = ["missing", "gold", "silver", "rose_gold", "steel", "black", "chipped", "broken", "decayed", "pointed", "whole"]
SPECIAL = {"type": "object", "properties": {"tooth": {"type": "string", "enum": [q + str(i) for q in QUARTERS for i in range(1, 9)], "description": "Side as the character sees it, then 1 = front tooth, 2, 3 = canine ... 8 = wisdom tooth."},
                                            "state": {"type": "string", "enum": STATES}, "amount": {"type": "number", "minimum": 0, "maximum": 1}}, "required": ["tooth", "state"]}

PARAMS = [
    slider("teeth.whiteness", "Tooth whiteness", S, C, 0, -1, 1, "bleached film-star white", "dark, discoloured", "0 is a healthy natural shade.", ("white teeth", "bright teeth", "tooth color", "hollywood smile", "veneers"), A),
    slider("teeth.yellowing", "Yellow teeth", S, C, 0, 0, 1, "clearly yellow", "none", "Age adds some by itself.", ("yellow teeth",), A),
    slider("teeth.staining", "Brown stains", S, C, 0, 0, 1, "heavy tobacco and coffee stains", "clean", "Collects at the gums and between the teeth.", ("stained teeth", "smoker teeth", "coffee stains", "dirty teeth"), A),
    slider("teeth.plaque", "Plaque", S, C, 0, 0, 1, "thick yellow film", "brushed", "Matte film along the gum line.", ("tartar", "unbrushed teeth"), A),
    slider("teeth.decay", "Tooth decay", S, C, 0, 0, 1, "rotten", "healthy", "Brown and black holes; the number of bad teeth grows with the slider.", ("rotten teeth", "cavities", "bad teeth", "zombie teeth"), A),
    slider("teeth.translucency", "See-through edges", S, C, .5, 0, 1, "glassy bluish edges", "opaque", aliases=("enamel translucency",), affects=A),
    slider("teeth.variation", "Colour differences", S, C, .5, 0, 1, "every tooth another shade", "all the same", affects=A),
    slider("teeth.cracks", "Hairline cracks", S, C, .2, 0, 1, "many", "none", "Very fine upright lines in the enamel, normal in adults.", ("craze lines",), A),
    slider("teeth.spots", "White flecks", S, C, .15, 0, 1, "clear chalky flecks", "none", aliases=("fluorosis",), affects=A),
    slider("teeth.texture", "Enamel texture", S, C, .5, 0, 1, "clear ridges and lines", "polished smooth", aliases=("tooth ridges",), affects=A),

    slider("teeth.length", "Tooth length", S, F, 0, -1, 1, "long crowns", "short crowns", "How far the teeth reach out of the gums.", ("long teeth", "gummy smile"), A),
    slider("teeth.crooked", "Crooked teeth", S, F, .12, 0, 1, "very crooked", "perfectly straight", aliases=("uneven teeth", "crowded teeth", "straight teeth", "misaligned"), affects=A),
    slider("teeth.wear", "Worn edges", S, F, .15, 0, 1, "ground flat", "fresh", "Age adds some by itself.", ("ground teeth", "worn teeth"), A),
    slider("teeth.sharp", "Pointed teeth", S, F, 0, 0, 1, "every tooth a spike", "normal", "For vampires, demons and sharks. For long canines only, use Fangs.", ("sharp teeth", "shark teeth", "demon teeth", "filed teeth"), A),
    slider("teeth.chipped", "Chipped front tooth", S, F, 0, 0, 1, "large pieces broken off", "none", aliases=("chipped tooth", "broken tooth"), affects=A),
    slider("teeth.missing", "Missing teeth", S, F, 0, 0, 1, "toothless", "none", "Share of the teeth that are gone. To choose which, use Single teeth.", ("toothless", "no teeth", "lost teeth", "gap in teeth"), A),
    slider("teeth.gap_fill", "Close the gaps", S, F, 0, 0, 1, "teeth pressed together, front gap closed", "natural contact", aliases=("gap filler", "no gaps"), affects=A),
    items("teeth.special", "Single teeth", S, F, SPECIAL, (), 'A list such as [{"tooth": "UL3", "state": "gold"}, {"tooth": "UR1", "state": "chipped", "amount": 0.6}].', ("tooth list", "individual teeth"), A),

    choice("teeth.metal", "Metal teeth", S, D, "none", [("none", "None"), ("one", "One canine"), ("canines", "Both upper canines"), ("premolar", "One premolar"), ("front", "Upper six front teeth"), ("lower_front", "Lower six front teeth"), ("all", "All teeth")], "", ("gold tooth", "gold teeth", "silver teeth", "crown"), A),
    choice("teeth.metal_kind", "Metal", S, D, "gold", METAL, affects=A),
    choice("teeth.braces", "Braces", S, D, "none", [("none", "None"), ("upper", "Upper teeth"), ("lower", "Lower teeth"), ("both", "Both")], "Brackets, wire and elastic ties.", ("orthodontic braces", "dental braces"), A),
    choice("teeth.braces_kind", "Braces material", S, D, "steel", [("steel", "Steel"), ("gold", "Gold"), ("ceramic", "Tooth-coloured ceramic"), ("black", "Black metal")], affects=A),
    color("teeth.braces_color", "Colour of the elastic ties", S, D, "#9aa0a6", "", ("elastics", "rubber bands"), A),
    choice("teeth.grill", "Grill", S, D, "none", [("none", "None"), *METAL, ("diamond", "Diamond set")], "Metal cap over the front teeth.", ("grillz", "grills", "mouth jewelry"), A),
    choice("teeth.grill_place", "Grill sits on", S, D, "upper", [("upper", "Upper teeth"), ("lower", "Lower teeth"), ("both", "Both"), ("fangs", "Upper canines only")], affects=A),

    color("gums.color", "Gum colour", S, G, "", "Automatic is a healthy pink that suits the skin.", ("gum colour",), A),
    slider("gums.pigment", "Dark gums", S, G, 0, -1, 1, "evenly brown", "no brown at all", "Natural brown patches. 0 follows the ancestry.", ("gum pigmentation", "brown gums", "black gums"), A),
    slider("gums.inflamed", "Sore gums", S, G, 0, 0, 1, "red and swollen", "healthy", aliases=("gingivitis", "red gums", "bleeding gums"), affects=A),
    slider("gums.receding", "Receding gums", S, G, 0, 0, 1, "far back, roots show", "none", "Age adds some by itself.", ("gum recession", "long in the tooth"), A),
    slider("gums.stipple", "Gum texture", S, G, .6, 0, 1, "clear orange peel", "smooth", affects=A),

    color("tongue.color", "Tongue colour", S, M, "", "Automatic is a natural pink.", ("tongue colour", "blue tongue", "black tongue"), A),
    slider("tongue.coating", "Tongue coating", S, M, .3, 0, 1, "white, furry", "clean and red", aliases=("coated tongue", "white tongue"), affects=A),
    slider("tongue.texture", "Tongue texture", S, M, .6, 0, 1, "rough", "smooth", aliases=("papillae", "taste buds"), affects=A),
    slider("tongue.cracks", "Tongue furrows", S, M, .1, 0, 1, "deep furrows", "none", aliases=("fissured tongue",), affects=A),
    toggle("tongue.forked", "Forked tongue", S, M, False, "Split like a snake's.", ("split tongue", "snake tongue"), A),
    toggle("tongue.piercing", "Tongue piercing", S, M, False, "A steel ball in the middle of the tongue.", ("tongue ring", "tongue stud"), A),
    color("mouth.inner_color", "Inside of the mouth", S, M, "", "Automatic is dark red. Try black or blue for creatures and androids.", ("mouth color", "inner mouth"), A),
    slider("mouth.wetness", "Mouth wetness", S, M, .6, 0, 1, "dripping wet", "dry", aliases=("saliva", "wet mouth", "dry mouth", "spit"), affects=A),
]
