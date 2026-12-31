"""Whole outfits in plain words: 'in elegant clothes', 'dressed for a funeral', 'smartly dressed', 'in warm layers', 'in traditional Indian dress'.

`take` finds such words in a sentence and `wear` turns them into controls (the clothes control calls it too). Both read the tables below: a kind of clothes is worn
as one of several ready outfits, and the seed takes one, so ten women in winter clothes do not all wear the same jacket. What somebody lives in counts as well:
a lady of the middle ages in elegant clothes gets a gown and no cocktail dress."""
from __future__ import annotations

import functools
import re

from . import roles

# name: (words it goes by, what she wears, what he wears). Alternatives are parted by "|". One of them is a ready outfit, single controls ("hat=beanie", "top.color=#fff"), or both.
KINDS = {
    "winter": ("winter,wintry,cold weather,warm,thick,snow,snowy,cold,freezing,frosty,winter weather,warm winter,cosy winter,ice,snowstorm,blizzard,heavy winter", "winter_her|winter_walk|winter_puffer|snow_day_her", "winter_him|winter_walk|winter_coat|snow_day_him"),
    "autumn": ("autumn,fall,autumnal,windy", "autumn_tights|winter_scarf", "field_jacket_him|crew_knit|winter_scarf"),
    "spring": ("spring", "long_cardigan|polka_skirt|breton_stripes", "denim_shirt|crew_knit|navy_blazer"),
    "summer": ("summer,summery,light,airy,hot weather,warm weather,hot,heat,sunny,tropical,summer weather", "floral_sundress|polka_skirt|top=tank_strappy bottom=denim_shorts shoes=sandals_strappy", "top=tshirt bottom=cargo_shorts shoes=sneakers_low|top=polo_shirt bottom=chinos shoes=shoes_deck|top=tshirt_vneck bottom=shorts_denim_dark shoes=sneakers_slipon"),
    "rain": ("rain,rainy,wet weather,rainproof,waterproof,storm,stormy,rainy day,bad weather", "rainy_day", "rainy_day"),
    "ski": ("ski,skiing,snowboard,snowboarding,apres ski,snow sports,mountain winter", "snow_day_her", "snow_day_him"),
    "office": ("office,office work,business casual,smart casual,desk job", "office_her|office_blouse|blazer_and_jeans", "office_him|office_blazer|blazer_turtleneck"),
    "business": ("business,professional,corporate,formal business,interview,job interview,meeting,lawyerly,banker,executive,success", "skirt_suit|pinstripe_trouser_suit|office_her", "navy_suit|slim_suit|double_breasted"),
    "smart": ("smart,neat formal,dressy,tailored,dapper,sharp,refined,sophisticated,polished,nice,good,best,fine", "pinstripe_trouser_suit|shift_dress|office_blouse|skirt_suit", "navy_suit|slim_suit|double_breasted|blazer_turtleneck"),
    "elegant": ("elegant,classy,chic,expensive,luxurious,luxury,posh,wealthy,rich,high end,designer,upper class,high class,stylish and expensive,glamorous,glamourous,fancy,exquisite,lavish,opulent,upscale,sumptuous", "little_black_dress|opera_evening|navy_evening_gown|cocktail_green", "double_breasted|dinner_jacket|slim_suit|navy_suit"),
    "formal": ("formal,evening,black tie,white tie,gala,ball,opera,theatre,theater,prom,red carpet,ballroom,awards,the nines,cocktail", "navy_evening_gown|opera_evening|red_gown|little_black_dress", "dinner_jacket|black_suit|white_tuxedo"),
    "party": ("party,night out,clubbing,club,nightclub,nightlife,going out,date,date night,disco night,dancing,birthday,birthday party,new year,revealing,sexy,skimpy,hot date,sparkly", "party_red|cocktail_green|little_black_dress", "dark_shirt|slim_suit|blazer_turtleneck"),
    "dinner": ("dinner,restaurant,dinner party", "little_black_dress|shift_dress|cocktail_green", "dark_shirt|navy_blazer|slim_suit"),
    "wedding": ("wedding,wedding guest,garden party", "wedding_guest|cocktail_green", "navy_suit|slim_suit"),
    "bridal": ("bridal,her wedding,his wedding,own wedding,her own wedding,his own wedding,wedding day,their wedding", "bride", "groom"),
    "funeral": ("funeral,mourning,a wake,wake,burial", "shift_dress dress.color=#17171b dress.pattern=solid shoes.color=#141416|skirt_suit dress.color=#17171b dress.pattern=solid shoes.color=#141416", "black_suit"),
    "church": ("church,sunday,sunday best,sundays", "shift_dress|skirt_suit|long_cardigan", "navy_suit|black_suit|navy_blazer"),
    "gym": ("gym,workout,exercise,training,fitness,sport,sports,sporty,athletic,crossfit,sportive", "gym_her|runner_her|yoga_her", "gym_him|track_day"),
    "running": ("running,jogging,a run,run,jog,marathon", "runner_her|marathon_her", "track_day|gym_him"),
    "yoga": ("yoga,pilates,stretching", "yoga_her", "gym_him"),
    "dance": ("dance,ballet,dance class,rehearsal", "dancer_her|ballet_class", "acrobat_him"),
    "beach": ("beach,pool,seaside,poolside,swim,swimming", "beach_her|poolside_her", "beach_him|deck_him"),
    "hiking": ("hiking,hike,outdoor,outdoors,trekking,camping,mountain,mountains,backpacking,climbing,forest,woods,practical,rugged,sturdy", "hiker", "hiker"),
    "expedition": ("expedition,safari,jungle,exploration,exploring,adventure,adventuring,explorer", "explorer|archaeologist", "explorer|archaeologist"),
    "desert": ("desert,sandstorm", "desert_nomad", "desert_nomad"),
    "arctic": ("arctic,polar,antarctic", "polar", "polar"),
    "riding": ("riding,horse riding,equestrian,horseback riding", "rider", "rider_him"),
    "cycling": ("cycling,bike ride", "cyclist", "cyclist"),
    "hunting": ("hunting,hunt", "hunter_modern", "hunter_modern"),
    "fishing": ("fishing", "fisherman_oilskin", "fisherman_oilskin"),
    "sailing": ("sailing,nautical,yacht,yachting,boating,maritime", "breton_stripes", "deck_him"),
    "tennis": ("tennis", "tennis_her", "tennis_him"),
    "golf": ("golf,golfing", "golfer", "golfer"),
    "travel": ("travel,travelling,traveling,holiday,vacation,tourist,sightseeing,journey,long journey,trip", "tourist_her", "tourist_him"),
    "sleep": ("sleep,sleeping,bed,bedtime,night,nighttime,sleepover,pyjama,pajama", "pyjamas", "pyjamas"),
    "lounge": ("lounge,lazy sunday,lazy day,cosy,cozy,snug,home,at home,house,comfy,comfortable", "hoodie_and_leggings|soft_knit|top=longsleeve bottom=sweatpants shoes=slippers", "top=longsleeve bottom=sweatpants shoes=slippers|street_hoodie|weekend_tee"),
    "bath": ("bath,spa,sauna,bathroom", "spa_guest", "spa_guest"),
    "hospital": ("hospital,patient,surgery", "patient", "patient"),
    "prison": ("prison,jail,inmate,convict", "prison_inmate", "prison_inmate"),
    "leather": ("leather,all leather,full leather,studded leather", "top=tank_tight jacket=leather_jacket bottom=leggings_leather shoes=boots_ankle", "top=tshirt jacket=leather_jacket bottom=leggings_leather shoes=boots_biker"),
    "suede": ("suede,nubuck,buckskin", "top=tank_tight jacket=leather_jacket jacket.fabric=suede jacket.color=#7a5636 bottom=jeans shoes=boots_ankle", "top=tshirt jacket=leather_jacket jacket.fabric=suede jacket.color=#7a5636 bottom=jeans shoes=boots_chelsea"),
    "velvet": ("velvet,crushed velvet,velour", "navy_evening_gown dress.fabric=velvet|shift_dress dress.fabric=velvet dress.pattern=solid", "blazer_turtleneck jacket.fabric=velvet jacket.color=#4a1524|dinner_jacket jacket.fabric=velvet"),
    "lace": ("lace,black lace", "dress=dress_black_lace shoes=heels_strap|little_black_dress", "dark_shirt"),
    "latex": ("latex,rubber,pvc,vinyl,patent leather", "dress=catsuit dress.fabric=latex dress.color=#121114 shoes=boots_knee", "dress=catsuit dress.fabric=latex dress.color=#121114 shoes=boots_combat"),
    "linen": ("linen,cotton and linen", "floral_sundress dress.pattern=solid dress.fabric=linen dress.color=#ece6da", "top=dress_shirt top.fabric=linen top.color=#f1ede3 bottom=chinos bottom.fabric=linen bottom.color=#d9cdb6 shoes=sandals"),
    "tweed": ("tweed,harris tweed,herringbone", "skirt_suit dress.fabric=tweed dress.color=#7a6a52", "top=dress_shirt neckwear=tie_silk layer=waistcoat layer.fabric=tweed layer.color=#6f6049 jacket=blazer jacket.fabric=tweed jacket.color=#77684f bottom=trousers_wool bottom.fabric=tweed bottom.color=#5f5340 shoes=shoes_brogue"),
    "sequins": ("sequins,sequin,glitter,lame,gold lame", "party_red dress.fabric=sequins dress.color=#b88a3a|navy_evening_gown dress.fabric=sequins dress.color=#8f9399", "dinner_jacket jacket.fabric=sequins jacket.color=#23242a"),
    "denim": ("denim,double denim,all denim", "top=shirt_denim_blue bottom=jeans_skinny_blue shoes=sneakers_low|top=tshirt_tight jacket=denim_jacket bottom=jeans shoes=sneakers_high", "top=shirt_denim_blue bottom=jeans shoes=boots_chelsea|top=tshirt jacket=denim_jacket bottom=jeans shoes=sneakers_high"),
    "knit": ("knit,knitted,wool,woollen,woolen", "soft_knit|turtleneck_and_skirt", "crew_knit|fisherman_knit"),
    "silk": ("silk,silken,satin,silky,chiffon,brocade", "office_blouse|cocktail_green dress.fabric=satin|navy_evening_gown dress.fabric=satin", "top=dress_shirt top.fabric=satin bottom=trousers_wool shoes=shoes_loafer"),
    "furs": ("fur,furs,animal skin,animal skins,animal hides,animal pelts,hides,pelts,skins,caveman,cave man,stone age,prehistoric,neanderthal", "hide_wrap", "hide_wrap"),
    "work": ("work,working,labour,labor,manual work,workshop,factory,mechanic,blue collar,working class,industrial,utility", "mechanic", "mechanic"),
    "job": ("day at work,the job", "office_her|office_blouse|blazer_and_jeans", "office_him|office_blazer|denim_shirt"),
    "farm": ("farm,farming,country,rural,rustic,countryside,barnyard,cottage", "gardener|floral_sundress shoes=boots_ankle|top=shirt_denim_blue bottom=jeans shoes=boots_rain hat=hat_straw_wide", "farmer|denim_shirt|henley_and_boots"),
    "garden": ("garden,gardening", "gardener", "farmer"),
    "kitchen": ("kitchen,cooking,baking", "baker", "baker"),
    "lab": ("lab,laboratory", "laboratory", "laboratory"),
    "medical": ("medical,nursing", "nurse", "nurse"),
    "school": ("school,college,university,campus,student", "student_her|academy_her", "student_him|academy_him"),
    "military": ("military,army,combat,camouflage,camo,war,soldierly,battlefield", "soldier", "soldier"),
    "tactical": ("tactical,special forces,stealth,covert,night mission", "spec_ops_night|swat", "spec_ops_night|swat"),
    "riot": ("riot,riot police,swat", "swat_masked|swat", "swat_masked|swat"),
    "battle": ("battle,fight,fighting,a fight", "soldier", "soldier"),
    "street": ("street,urban,hip hop,streetwear,ghetto,rapper,gangster rap", "hoodie_and_leggings|rapper_her|biker_modern", "street_hoodie|bomber_street|cap_and_tee|street_durag"),
    "skater": ("skater,skate,skateboarding", "skater", "skater"),
    "biker": ("biker,motorcycle,motorbike", "biker_modern", "biker"),
    "rock": ("rock,rocker,rock and roll,heavy metal,metalhead,rock star,concert", "rock_star|biker_modern", "rock_star|biker"),
    "goth": ("goth,gothic", "goth_her", "goth_him"),
    "emo": ("emo,scene", "emo", "emo"),
    "punk": ("punk,punk rock,rebellious", "punk_her", "punk_him"),
    "hippie": ("hippie,hippy,boho,bohemian,festival,free spirited", "hippie_her", "hippie_him"),
    "hipster": ("hipster,indie,alternative", "grunge_her_dark|breton_stripes|student_her", "hipster|grunge_flannel"),
    "grunge": ("grunge", "grunge_her_dark|nineties_her", "grunge_flannel"),
    "preppy": ("preppy,ivy league,country club,collegiate,academic", "turtleneck_and_skirt|knee_socks_retro|academy_her", "crew_knit|navy_blazer|top=polo_shirt layer=sweater_crew bottom=chinos shoes=shoes_loafer"),
    "artsy": ("artsy,artistic,arty,painter,artist", "paris_artist|painter", "paris_artist|painter"),
    "stylish": ("stylish,trendy,fashionable,hip,cool,fashion forward,modern and stylish,on trend,edgy", "blazer_and_jeans|autumn_tights|biker_modern|turtleneck_and_skirt", "blazer_turtleneck|bomber_street|hipster|winter_coat"),
    "vintage": ("vintage,retro,old fashioned,old style,nostalgic,classic", "fifties_her|polka_skirt|forties_her|sixties", "fifties_him|nineteen_thirties|sixties_him|grandfather"),
    "modest": ("modest,conservative,demure,covered up,prim", "turtleneck_and_skirt|long_cardigan|autumn_tights", "crew_knit|denim_shirt|navy_blazer"),
    "royal": ("royal,regal,kingly,queenly,princely", "queen", "king"),
    "noble": ("noble,aristocratic,lordly,courtly,nobleman's,noblewoman's", "court_lady|dark_lady", "nobleman|dark_noble"),
    "holy": ("holy,priestly,religious,clerical,clergy", "priestess", "clergy"),
    "peasant": ("peasant,villager,village,commoner,folk", "villager_her", "villager_him"),
    "futuristic": ("futuristic,sci fi,science fiction,space age,high tech,future", "corpo_her|star_crew|voyager", "corpo_him|star_crew|voyager"),
    "space": ("space,spacewalk,outer space", "astronaut", "astronaut"),
    "superhero": ("superhero,super hero,hero", "hero_classic|hero_dawn", "hero_classic|hero_night"),
    "christmas": ("christmas,xmas,santa", "christmas|santa", "christmas|santa"),
    "halloween": ("halloween,costume party,fancy dress party", "witch|skeleton_king|fairy", "skeleton_king|clown|wizard"),
    "circus": ("circus", "acrobat_her|ringmaster", "ringmaster|clown|acrobat_him"),
    "uniform": ("uniformed", "police_patrol|army_officer|airline_pilot|paramedic|security_guard", "police_patrol|army_officer|airline_pilot|paramedic|security_guard"),
    "parade": ("dress uniform,parade", "army_officer", "army_officer"),
    "rags": ("rags,ragged,tattered,threadbare", "rags outfit.torn=0.5 outfit.fade=0.4 outfit.dirt=0.3", "rags outfit.torn=0.5 outfit.fade=0.4 outfit.dirt=0.3"),
    "casual": ("casual,everyday,every day,normal,ordinary,regular,simple,plain,basic,civilian,civil,comfortable everyday,modern,contemporary,present day,street smart,common,typical,average,relaxed,weekend,off duty,understated,unremarkable,western style,neutral", "auto", "auto"),
}

# what a kind means in another time or world: {time: {kind: (she, he)}}. What is missing here is worn as today when it was asked for by name.
_NOBLE = ("court_lady|dark_lady", "nobleman|dark_noble")
_OLD = {**{k: _NOBLE for k in ("elegant", "formal", "smart", "party", "dinner", "church", "royal_guest", "stylish", "wedding")}, "bridal": ("court_lady dress.color=#efe9dc", "nobleman"), "funeral": ("dark_lady dress.color=#17161a", "dark_noble"),
        "winter": ("villager_her back=cape_fur gloves=mittens", "villager_him back=cape_fur gloves=gloves_leather hat=hat_sherpa"), "arctic": ("warlord_furs", "warlord_furs"), "battle": ("shieldmaiden|man_at_arms", "man_at_arms|guard_captain"), "military": ("man_at_arms", "man_at_arms|guard_captain"),
        "travel": ("wood_ranger|villager_her back=cape_travel", "wood_ranger|villager_him back=cape_travel"), "expedition": ("wood_ranger|ranger", "ranger|wood_ranger"), "hiking": ("wood_ranger", "wood_ranger"), "hunting": ("ranger|wood_ranger", "ranger|wood_ranger"), "work": ("smith_her|villager_her", "blacksmith|villager_him"),
        "farm": ("villager_her", "villager_him"), "rags": ("rags outfit.torn=0.5 outfit.dirt=0.3|town_beggar", "rags outfit.torn=0.5 outfit.dirt=0.3|town_beggar"), "summer": ("villager_her", "villager_him hat=hat_straw_wide"), "rain": ("villager_her back=cape_travel outfit.wet=0.4", "villager_him back=cape_travel outfit.wet=0.4")}
_OLD |= {"leather": ("wood_ranger|ranger", "wood_ranger|ranger"), "noble": _NOBLE, "linen": ("villager_her", "villager_him"), **{k: ("court_lady dress.fabric=" + f, "nobleman layer.fabric=" + f) for k, f in (("velvet", "velvet"), ("silk", "satin"))}}
MADE_OF = {"leather": "leather", "suede": "suede", "velvet": "velvet", "silk": "satin", "latex": "latex", "linen": "linen", "tweed": "tweed", "sequins": "sequins", "denim": "denim", "lace": ""}  # a rogue in black leather keeps the outfit of a rogue
TIMES = {
    "medieval": _OLD, "viking": _OLD | {"winter": ("shieldmaiden|warlord_furs", "viking back=cape_fur|warlord_furs"), "battle": ("shieldmaiden", "viking")},
    "roman": {"battle": ("legionary", "legionary"), "military": ("legionary", "legionary")}, "greek": {"battle": ("spartan", "spartan"), "military": ("spartan", "spartan")}, "egyptian": {"elegant": ("pharaoh_her", "pharaoh"), "royal": ("pharaoh_her", "pharaoh")},
    "japan": {"battle": ("samurai", "samurai|ronin"), "elegant": ("kimono_her", "kimono_him"), "formal": ("kimono_her", "kimono_him"), "rags": ("rags outfit.torn=0.5", "ronin outfit.torn=0.5")},
    "victorian": {k: ("victorian_her", "victorian_him") for k in ("elegant", "formal", "smart", "party", "dinner", "church", "business", "office", "wedding", "stylish")} | {"funeral": ("victorian_her top.color=#17161a bottom.color=#17161a", "victorian_him")},
    "western": {**{k: ("victorian_her", "victorian_him") for k in ("elegant", "smart", "formal", "dinner")}, "party": ("saloon", "gunslinger"), "work": ("ranch_woman", "cowhand"), "farm": ("ranch_woman", "cowhand"), "battle": ("cowgirl", "gunslinger")},
    "georgian": {k: ("lady_1700", "gentleman_1700") for k in ("elegant", "formal", "smart", "party", "dinner", "church", "business", "wedding", "stylish", "royal", "noble")} | {k: ("redcoat|continental_soldier", "redcoat|continental_soldier") for k in ("battle", "military")} | {k: ("colonial_her", "harbour_him_1700") for k in ("work", "farm")},
    "pirate": {"elegant": ("lady_1700", "pirate_captain"), "battle": ("pirate_her", "pirate_him")}, "twenties": {k: ("flapper", "dinner_jacket|gangster_twenties") for k in ("elegant", "formal", "party", "dinner")} | {"smart": ("flapper", "gangster_twenties")},
    "forties": {"smart": ("forties_her", "forties_him"), "battle": ("ww2_infantry", "ww2_infantry"), "military": ("ww2_infantry", "ww2_infantry")}, "sixties": {"party": ("sixties", "sixties_him"), "smart": ("sixties", "sixties_him")},
    "seventies": {"party": ("disco_her", "seventies_him")}, "scifi": {"elegant": ("corpo_her|space_princess", "corpo_him|space_prince"), "royal": ("space_princess", "space_prince"), "business": ("corpo_her", "corpo_him"), "battle": ("space_marine", "space_marine"), "military": ("space_marine|station_guard", "space_marine|station_guard"), "work": ("star_engineer|colonist", "star_engineer|colonist"), "casual": ("star_crew|colonist", "star_crew|colonist"), "travel": ("space_scout|voyager", "space_scout|voyager")},
    "cyberpunk": {"elegant": ("corpo_her", "corpo_him"), "business": ("corpo_her", "corpo_him"), "street": ("netrunner_her|cyber_her", "netrunner_him|cyber_him"), "casual": ("netrunner_her", "netrunner_him")}, "wasteland": {"rags": ("raider_hides outfit.torn=0.5", "raider_hides outfit.torn=0.5"), "battle": ("raider_wasteland", "raider_wasteland")},
}
ELVES = {"battle": ("ranger|wood_ranger", "ranger|wood_ranger"), "travel": ("wood_ranger", "wood_ranger"), "elegant": ("elf_gown|elven_lady", "elf_lord|elf_prince"), "formal": ("elven_lady|elf_gown", "elf_prince|elf_lord"), "royal": ("elf_queen", "elf_prince"), "noble": ("elf_gown|elven_lady", "elf_lord"), "smart": ("elf_gown", "elf_lord")}
BY_TAG = (("cyberpunk", "cyberpunk"), ("post-apocalyptic", "wasteland"), ("sci-fi", "scifi"), ("space", "scifi"), ("western", "western"), ("victorian", "victorian"), ("pirate", "pirate"), ("egyptian", "egyptian"), ("roman", "roman"), ("greek", "greek"), ("japanese", "japan"), ("north", "viking"), ("medieval", "medieval"), ("fantasy", "medieval"))  # what a ready outfit is tagged with -> its time
_ALIKE = {"elegant": {"royal", "court", "noble", "formal", "evening", "elegant"}, "work": None, "job": None, "battle": {"warrior", "soldier", "military", "armour", "superhero", "fight", "tactical"}, "military": {"military", "soldier", "warrior"}, "tactical": {"tactical", "soldier", "military", "stealth"}, "uniform": {"uniform", "police", "military"}, "rain": {"rain", "fisher", "fisherman"},
          "medical": {"medic", "doctor", "hospital"}, "farm": {"farmer", "country"}, "royal": {"royal"}, "noble": {"royal", "court", "noble"}, "space": {"space", "sci-fi"}, "gym": {"sport", "gym"}, "beach": {"beach", "swim"}, "circus": {"circus", "stage"}}
_ALIKE |= {k: _ALIKE["elegant"] for k in ("formal", "smart", "party", "dinner", "wedding", "church", "stylish")}  # a role keeps its own clothes when they are of that kind already; None: always (a nurse dressed for work)
_AS_ERA = {"medieval": "medieval", "fantasy": "medieval", "noir": "forties", "thirties": "forties"}  # eras that share a wardrobe

_VILLAGE = ("villager_her", "villager_him", "There are no national clothes of that country in the wardrobe: plain country clothes of old Europe stand in for them.")
_SLAV = ("top=blouse_laceup undertop=bandeau top.color=#f3efe6 bottom=skirt_full_long bottom.color=#8e2230 hat=headscarf hat.color=#b3322f shoes=boots_ankle belt=belt_leather", "top=shirt_boho top.color=#f3efe6 bottom=trousers_harem bottom.color=#2b2f45 belt=belt_waist belt.color=#a3232b shoes=boots_riding", "")
_ALPS = ("dirndl_her", "lederhosen_him", "")
_NORTH = ("top=blouse_laceup undertop=bandeau top.color=#f6f3ec bottom=skirt_full_long bottom.color=#22304f jacket=apron_floral shoes=flats_buckle", "layer=sweater_fisherman layer.pattern=nordic bottom=breeches bottom.color=#1f2430 bottom.color3=#c3c6ca socks=socks_knee socks.color=#e9e4d8 shoes=shoes_monk_strap", "")
_WEST_AFRICA = ("dress=dress_summer dress.pattern=tribal dress.color=#c8451f dress.pattern_color=#f2c230 hat=hat_turban hat.color=#c8451f earrings=earrings_hoops_large bracelet=bracelet_bangles shoes=sandals|top=top_tied bottom=skirt_full_long bottom.pattern=batik bottom.color=#1d4f7c bottom.pattern_color=#f0b429 top.color=#1d4f7c hat=hat_turban hat.color=#1d4f7c earrings=earrings_hoops_large bracelet=bracelet_bangles shoes=sandals",
                "kurta top.pattern=tribal top.color=#1d5b4f top.pattern_color=#f0b429 bottom=trousers_baggy bottom.color=#1d5b4f|kurta top.pattern=batik top.color=#7a2e1d top.pattern_color=#f2c230", "")
_GULF = ("abaya", "sheikh", "")
_SEA = ("top=top_tied top.color=#b0452f bottom=skirt_full_long bottom.pattern=batik bottom.color=#6b3420 bottom.pattern_color=#e8c070 shoes=sandals", "top=dress_shirt top.pattern=batik top.color=#6b3420 top.pattern_color=#e8c070 bottom=trousers_wool shoes=shoes_loafer", "")
_CLOTH = "The wardrobe has no {}: {}."
LANDS = {  # words: (she, he, what to tell)
    "indian,india,hindu,south asian,bengali,tamil,punjabi,nepali,nepalese,sri lankan,bangladeshi,desi,bollywood,sari,saree": ("top=crop_top top.color=#a3142a bottom=skirt_full_long bottom.color=#a3142a bracelet=bracelet_bangles earrings=earrings_drop shoes=sandals_strappy|top=crop_top top.color=#1c6e5a bottom=skirt_full_long bottom.color=#1c6e5a bracelet=bracelet_bangles earrings=earrings_drop shoes=sandals_strappy|kurta top.color=#c2476b", "kurta|kurta top.color=#c98a1b|kurta top.color=#7a1f2b", ""),
    "pakistani,pakistan,kashmiri,urdu": ("kurta top.color=#2f7f86|kurta top.color=#a14a7f", "kurta|kurta top.color=#e8e2d2 layer=waistcoat", ""),
    "japanese,japan,nippon,edo": ("kimono_her|tea_ceremony", "kimono_him", ""),
    "chinese,china,cantonese,mandarin,taiwanese": ("qipao_evening|dress=qipao_dragon shoes=flats_buckle earrings=earrings_drop", "top=kurta top.color=#20242c bottom=trousers_wool bottom.color=#17181c shoes=shoes_loafer", ""),
    "korean,korea": ("top=shirt_boho top.color=#f3e6ea bottom=skirt_full_long bottom.color=#c2476b shoes=flats_buckle", "top=shirt_boho top.color=#eeeade layer=waistcoat_open layer.color=#6d86a3 bottom=trousers_baggy bottom.color=#d9d4c7 shoes=shoes_loafer", _CLOTH.format("hanbok", "a wide blouse with a long full skirt, or baggy trousers and a waistcoat, stand in for it")),
    "vietnamese,vietnam": ("dress=qipao_midi dress.color=#e9e4da bottom=trousers_wool bottom.color=#f4f1ea hat=hat_straw_wide shoes=flats_buckle", "top=kurta top.color=#26407a bottom=trousers_wool bottom.color=#f0ece2 shoes=sandals", _CLOTH.format("ao dai", "a qipao over trousers stands in for it")),
    "thai,indonesian,malay,malaysian,javanese,balinese,filipino,burmese,cambodian,laotian,singaporean,philippine": _SEA,
    "arab,arabic,arabian,saudi,emirati,gulf,kuwaiti,qatari,omani,middle eastern,muslim,islamic,jordanian,iraqi,syrian,yemeni,palestinian,egyptian arab": _GULF,
    "bedouin,tuareg,berber": ("desert_nomad", "desert_nomad", ""),
    "moroccan,morocco,algerian,tunisian,libyan,north african,maghrebi": ("dress=robe_hooded dress.color=#2f6f73 hat=headscarf shoes=slippers", "dress=robe_hooded dress.color=#d8ccb2 shoes=slippers", ""),
    "turkish,turkey,ottoman": ("top=blouse_laceup undertop=bandeau bottom=trousers_harem layer=waistcoat_open layer.color=#7a1f2b hat=headscarf shoes=flats_buckle", "top=shirt_boho layer=waistcoat_open layer.color=#7a1f2b bottom=trousers_harem belt=belt_waist hat=hat_turban shoes=slippers", ""),
    "persian,iranian,afghan,afghani,uzbek,kurdish,tajik": ("kurta top.color=#7a1f2b hat=headscarf", "top=kurta top.color=#cfc6b2 bottom=trousers_baggy bottom.color=#cfc6b2 layer=waistcoat_open hat=hat_turban shoes=sandals", ""),
    "african,african print,ankara,nigerian,ghanaian,kenyan,senegalese,ivorian,malian,cameroonian,congolese,ugandan,tanzanian,zulu,south african,west african,yoruba,igbo,kente,ethiopian,somali,eritrean,sudanese": _WEST_AFRICA,
    "scottish,scotland,highland,gaelic,celtic,scots": ("top=blouse_laceup undertop=bandeau top.color=#f3efe6 bottom=skirt_full_long bottom.pattern=tartan bottom.color=#1f4d3a back=cape_travel shoes=flats_buckle", "highlander", ""),
    "irish,ireland,welsh": ("top=blouse_laceup undertop=bandeau bottom=skirt_full_long bottom.color=#2f6b46 back=cape_travel shoes=boots_ankle", "top=dress_shirt layer=waistcoat bottom=trousers_wool hat=cap_flat shoes=shoes_brogue", ""),
    "german,germany,bavarian,austrian,austria,alpine,swiss,tyrolean,oktoberfest,tirolean": _ALPS,
    "norwegian,swedish,danish,finnish,icelandic,scandinavian,nordic,norway,sweden,faroese": _NORTH,
    "russian,ukrainian,polish,slavic,romanian,bulgarian,serbian,balkan,hungarian,czech,slovak,croatian,belarusian,cossack,east european,eastern european,gypsy,romani": _SLAV,
    "dutch,holland,flemish,belgian": ("top=blouse_laceup undertop=bandeau bottom=skirt_full_long bottom.color=#22304f jacket=apron_frilled shoes=clogs", "top=dress_shirt layer=waistcoat bottom=trousers_baggy hat=cap_flat shoes=clogs", ""),
    "french,france,parisian,breton": ("breton_stripes hat=hat_beret", "paris_artist top.pattern=breton", ""),
    "spanish,spain,flamenco,andalusian": ("dress=dress_frill_party dress.color=#b3161f earrings=earrings_hoops_large shoes=heels_block", "top=dress_shirt layer=waistcoat layer.color=#17181c bottom=suit_trousers shoes=shoes_oxford", ""),
    "greek,greece": ("goddess", "toga_him", ""), "roman,ancient roman": ("goddess", "toga_him", ""), "ancient egyptian,egyptian": ("egyptian_her", "egyptian_him", ""),
    "mexican,mexico,latin american,colombian,guatemalan,central american,cuban": ("top=top_offshoulder top.color=#f6f3ec bottom=skirt_tiered bottom.color=#c8341f earrings=earrings_hoops_large necklace=necklace_beads shoes=sandals", "top=shirt_boho top.color=#f4f1ea bottom=trousers_baggy bottom.color=#f4f1ea belt=belt_waist belt.color=#a3232b hat=hat_straw_wide shoes=sandals", ""),
    "peruvian,peru,bolivian,andean,inca,quechua,ecuadorian,aztec,mayan,maya,toltec,olmec": ("top=blouse_laceup undertop=bandeau layer=cardigan layer.pattern=aztec bottom=skirt_full_long bottom.color=#a3232b hat=hat_bowler shoes=sandals", "layer=sweater_crew layer.pattern=aztec bottom=trousers_wool hat=hat_sherpa shoes=sandals", ""),
    "argentinian,argentine,gaucho,brazilian,chilean": ("top=blouse_laceup undertop=bandeau bottom=skirt_tiered shoes=boots_ankle", "gaucho_him", ""),
    "native american,american indian,first nations,indigenous american,plains indian,cherokee,sioux,lakota,apache,navajo,indigenous": ("plains_her", "plains_him", ""),
    "hawaiian,polynesian,samoan,tahitian,maori,tongan,fijian,pacific": ("top=tube_top_print bottom=skirt_tiered bottom.pattern=hibiscus shoes=sandals", "top=dress_shirt top.pattern=hibiscus top.color=#1f6f8b top.pattern_color=#f6f3ec bottom=cargo_shorts shoes=sandals", ""),
    "mongolian,mongol,tibetan,kazakh,kyrgyz,siberian": ("steppe_rider", "steppe_rider", ""),
    "inuit,sami,greenlandic": ("jacket=parka bottom=trousers_wool gloves=mittens shoes=boots_fur", "jacket=parka bottom=trousers_wool gloves=mittens shoes=boots_fur", ""),
    "norse": ("shieldmaiden", "viking", ""), "cowboy,texan,american western": ("cowgirl", "cowhand", ""),
    "english,british,italian,italy,portuguese,european,old european,maltese,albanian": _VILLAGE,
}
# Sewn for their own names: these outfits take the place of the stand-ins above (woman, man, what to tell; None: as above)
_SEWN = {"indian": ("sari_red|sari_teal|lehenga_bride|salwar_kameez_her", "salwar_kameez_him|sherwani_black", ""),
         "pakistani": ("salwar_kameez_her", "salwar_kameez_him", ""),
         "chinese": ("qipao_evening|hanfu_her|hanfu_red", None, ""),
         "korean": ("hanbok_her|hanbok_blue", None, ""),
         "vietnamese": ("ao_dai_her|ao_dai_white hat=hat_straw_wide", None, ""),
         "arab": ("abaya_her|abaya_sand", "thobe_him", ""),
         "moroccan": ("kaftan_her", None, ""),
         "german": ("dirndl_her", None, ""),
         "african": (None, "boubou_him", ""),
         "mexican": (None, "serape_traveller", "")}
for _k in list(LANDS):
    if _s := _SEWN.get(_k.split(",")[0]):
        LANDS[_k] = tuple(old if new is None else new if i != 0 or not str(new).startswith("qipao") else str(old).split("|")[0] + "|" + "|".join(new.split("|")[1:]) for i, (new, old) in enumerate(zip(_s, LANDS[_k])))
# A Chinese empress is no queen of the European middle ages. rank: {first word of a row of LANDS: (she, he)}; lands without a row wear what LANDS says
_GOLD = "necklace=necklace_gold earrings=earrings_drop"
_SARI = "top=crop_top bottom=skirt_full_long bracelet=bracelet_bangles shoes=sandals_strappy"
_ROBE_OF_STATE = "dress=robe_wizard belt=belt_waist belt.color=#c9971c shoes=slippers shoes.color=#4a1518"
_ASIAN_ARMS = "top=shirt_boho armor=armor_leather bottom=trousers_harem bottom.color=#2a2522 belt=belt_sword shoes=boots_medieval"
_EASTERN_ARMS = "armor=armor_leather bottom=trousers_harem bottom.color=#3b2c22 belt=belt_sword hat=hat_turban shoes=boots_medieval"
_SUN = ("dress=gown_fluted dress.color=#f0e6d2 belt=belt_waist belt.color=#a3232b back=cape_travel back.color=#a3232b back.pattern=aztec back.pattern_color=#e0b040 hat=tiara " + _GOLD + " bracelet=bracelet_cuff_gold shoes=sandals_gladiator",
        "top=none bottom=wrap_hide bottom.color=#a3232b bottom.pattern=aztec bottom.pattern_color=#e0b040 back=cape_travel back.color=#1d5b4f back.pattern=aztec back.pattern_color=#e0b040 hat=headband hat.color=#e0b040 necklace=necklace_gold bracelet=bracelet_cuff_gold shoes=sandals_gladiator")
OF_RANK = {
    "royal": {
        "japanese": ("dress=kimono dress.color=#7d1530 dress.pattern=asanoha dress.pattern_color=#d9b45a earrings=earrings_drop shoes=sandals|dress=kimono dress.color=#2b2f6b dress.pattern=roses dress.pattern_color=#e3cfa0 earrings=earrings_drop shoes=sandals",
                     "dress=yukata dress.color=#1d2340 dress.pattern=asanoha dress.pattern_color=#a8883f back=cape_travel back.color=#5b1420 belt=belt_sword shoes=sandals"),
        "chinese": (f"dress=hanfu dress.color=#a3142a dress.color2=#d9b45a dress.color3=#c22a2f {_GOLD} hat=tiara shoes=flats_flower|dress=hanfu dress.color=#1c6e5a dress.color2=#e3d29a dress.color3=#2f8f78 {_GOLD} hat=tiara shoes=flats_flower",
                    f"{_ROBE_OF_STATE} dress.color=#c9971c dress.pattern=waves dress.pattern_color=#8c1c1c necklace=necklace_beads"),
        "korean": (f"dress=hanbok dress.color=#a3142a dress.color2=#d9b45a dress.color3=#1c4f3f {_GOLD} hat=tiara shoes=flats_buckle", f"{_ROBE_OF_STATE} dress.color=#8c1c1c dress.fabric=floral_jacquard"),
        "vietnamese": ("top=ao_dai top.color=#c9971c top.pattern=waves top.pattern_color=#a3142a bottom=trousers_palazzo bottom.color=#f4f1ea hat=hat_turban hat.color=#c9971c earrings=earrings_drop shoes=flats_buckle", f"{_ROBE_OF_STATE} dress.color=#c9971c dress.pattern=waves dress.pattern_color=#8c1c1c hat=hat_turban hat.color=#c9971c"),
        "thai": (f"top=tube_top top.color=#c9971c top.fabric=floral_jacquard bottom=skirt_full_long bottom.color=#7a1f2b bottom.pattern=batik bottom.pattern_color=#e0b040 {_GOLD} hat=tiara bracelet=bracelet_cuff_gold shoes=sandals",
                 "top=tunic_sash top.color=#c9971c top.fabric=floral_jacquard bottom=trousers_harem bottom.color=#7a1f2b hat=crown_gold necklace=necklace_gold bracelet=bracelet_cuff_gold shoes=sandals"),
        "indian": (f"dress=sari dress.color=#a3142a dress.color2=#d3a63a dress.color3=#8c1230 {_GOLD} bracelet=bracelet_bangles hat=tiara shoes=sandals_strappy|top=choli bottom=skirt_lehenga top.color=#0f6d6a bottom.color=#0f6d6a {_GOLD} bracelet=bracelet_bangles hat=tiara shoes=sandals_strappy",
                   "sherwani_groom jacket.color=#e9dcc0 jacket.color2=#c9971c hat=hat_turban_jewel hat.color=#7a1f2b necklace=necklace_gold shoes=slippers shoes.color=#7a1f2b"),
        "arab": (f"dress=kaftan dress.color=#1d3f6b dress.color2=#cdaa55 belt=belt_waist belt.color=#c9971c {_GOLD} hat=tiara bracelet=bracelet_bangles shoes=slippers", "sultan|sheikh"),
        "african": ("dress=robe_wizard dress.color=#b8401d dress.pattern=tribal dress.pattern_color=#f2c230 belt=belt_waist hat=hat_turban hat.color=#b8401d necklace=necklace_gold earrings=earrings_hoops_large bracelet=bracelet_bangles shoes=sandals", "chieftain"),
        "peruvian": _SUN, "mongolian": ("steppe_rider hat=hat_ushanka necklace=necklace_gold shoes=boots_riding", "steppe_rider hat=hat_ushanka necklace=necklace_gold shoes=boots_riding"),
        "hawaiian": ("dress=sarong_wrap necklace=necklace_beads shoes=sandals back=cape_red", "top=none bottom=wrap_hide bottom.color=#7a1f14 bottom.pattern=hibiscus bottom.pattern_color=#e0b040 back=cape_red necklace=necklace_beads shoes=sandals"),
        "greek": ("goddess", "toga_him dress.color=#e9e2d2"), "roman": ("goddess", "toga_him"), "ancient egyptian": ("pharaoh_her", "pharaoh")},
    "battle": {
        "japanese": ("samurai", "samurai"), "chinese": (f"{_ASIAN_ARMS} top.color=#8c1c1c", f"{_ASIAN_ARMS} top.color=#8c1c1c|{_ASIAN_ARMS} top.color=#1f3550"), "korean": (f"{_ASIAN_ARMS} top.color=#1f3550", f"{_ASIAN_ARMS} top.color=#1f3550"), "vietnamese": (f"{_ASIAN_ARMS} top.color=#3c4a35 hat=hat_straw_wide", f"{_ASIAN_ARMS} top.color=#3c4a35"),
        "thai": ("top=tunic_sash top.color=#7a1f2b armor=armor_leather bottom=trousers_harem belt=belt_sword shoes=sandals", "top=tunic_sash top.color=#7a1f2b armor=armor_leather bottom=trousers_harem belt=belt_sword shoes=sandals"),
        "indian": (f"top=kurta top.color=#8c1c1c {_EASTERN_ARMS} hat.color=#c98a1b", f"top=kurta top.color=#8c1c1c {_EASTERN_ARMS} hat.color=#c98a1b"),
        "arab": (f"top=shirt_boho {_EASTERN_ARMS} back=cape_travel", f"top=shirt_boho {_EASTERN_ARMS} back=cape_travel"),
        "african": ("top=top_tied top.color=#6b3420 top.pattern=tribal top.pattern_color=#e0b040 bottom=wrap_hide necklace=necklace_beads bracelet=bracelet_cuff_gold earrings=earrings_hoops_large shoes=sandals", "top=none bottom=wrap_hide necklace=necklace_beads bracelet=bracelet_cuff_gold shoes=sandals"),
        "peruvian": ("top=tube_top top.color=#a3232b bottom=kilt bottom.color=#a3232b bottom.pattern=aztec bottom.pattern_color=#e0b040 armor=armor_leather bracelet=bracelet_cuff_gold shoes=sandals_gladiator", "top=none bottom=kilt bottom.color=#a3232b bottom.pattern=aztec bottom.pattern_color=#e0b040 back=cape_travel back.color=#1d5b4f necklace=necklace_beads bracelet=bracelet_cuff_gold shoes=sandals_gladiator"),
        "mongolian": ("steppe_rider shoes=boots_riding", "steppe_rider shoes=boots_riding"), "greek": ("amazon", "spartan"), "roman": ("legionary", "legionary"), "ancient egyptian": ("egyptian_her", "egyptian_him"), "native american": ("plains_her", "plains_him"),
        "hawaiian": ("top=top_tied top.pattern=tribal bottom=wrap_hide necklace=necklace_beads shoes=sandals", "top=none bottom=wrap_hide necklace=necklace_beads bracelet=bracelet_leather shoes=sandals")},
    "holy": {
        "japanese": ("dress=kimono dress.color=#f0ece2 shoes=sandals", "dress=yukata dress.color=#2b2b30 belt=none shoes=sandals"), "chinese": ("saffron_robe", "saffron_robe"), "thai": ("saffron_robe", "saffron_robe"), "korean": ("saffron_robe", "saffron_robe"), "vietnamese": ("saffron_robe", "saffron_robe"), "mongolian": ("saffron_robe", "saffron_robe"),
        "indian": ("saffron_robe", "saffron_robe"), "peruvian": _SUN, "greek": ("goddess", "toga_him"), "roman": ("goddess", "toga_him"), "ancient egyptian": ("egyptian_her", "egyptian_him"), "norse": ("druid", "druid"), "african": ("chieftain", "chieftain"), "native american": ("plains_her", "plains_him")},
    "peasant": {
        "japanese": ("rice_farmer_her", "rice_farmer_him"), "chinese": ("top=tunic_sash top.color=#4a5a6b bottom=trousers_harem bottom.color=#3b3a38 hat=hat_straw_wide shoes=sandals", "top=tunic_sash top.color=#4a4a48 bottom=trousers_harem bottom.color=#3b3a38 hat=hat_straw_wide shoes=sandals"),
        "ancient egyptian": ("nile_worker_her", "nile_worker_him"), "greek": ("gown_her_antique", "tunic_him_antique"), "roman": ("gown_her_antique", "tunic_him_antique"), "arab": ("abaya", "bazaar_merchant")}}
for _k, _of in {"pakistani": "indian", "persian": "arab", "turkish": "arab", "moroccan": "arab", "bedouin": "arab"}.items():
    for _r in OF_RANK.values():
        if _of in _r and _k not in _r:
            _r[_k] = _r[_of]
for _k in ("persian", "turkish"):
    OF_RANK["royal"][_k] = (OF_RANK["royal"]["arab"][0], "sultan")
RANKS = {"royal": {"king", "queen", "prince", "princess", "sultan"}, "noble": {"noble", "dowager"}, "battle": {"warrior", "castle_guard", "warlord", "knight", "squire"}, "holy": {"priest", "priestess", "high_priest", "monk", "nun"}, "peasant": {"villager", "peasant", "servant", "merchant"}}


def ranked(role, land, hue=""):
    """"royal chinese clothes" for the empress of China. None where the usual clothes of the role will do: Europe, or a trade of today"""
    rank = next((k for k, v in RANKS.items() if role in v), None)
    said = rank and land_in(str(land))
    if not said or not (row := next((k for k, v in _rows() if said in k.split(",")), None)):
        return None
    first = row.split(",")[0]
    return " ".join(f"{hue} {rank} {said} clothes".split()) if first in OF_RANK[_LIKE.get(rank, rank)] or rank in ("royal", "noble", "peasant") and first in _FAR else None


_LIKE = {"noble": "royal"}
_FAR = {"indian", "pakistani", "japanese", "chinese", "korean", "vietnamese", "thai", "arab", "bedouin", "moroccan", "turkish", "persian", "african", "peruvian", "native american", "hawaiian", "mongolian", "inuit", "greek", "roman", "ancient egyptian"}


def _rows():
    return LANDS.items()


def _of_rank(way, kinds):
    """The row of OF_RANK for "royal chinese": (she, he, what to tell), else what the land says"""
    first = next((k.split(",")[0] for k, v in LANDS.items() if v is way), None)
    for k in kinds:
        row = OF_RANK.get(_LIKE.get(k, k), {}).get(first)
        if row:
            return (*(re.sub(r" hat=(?:tiara|crown_gold)", "", x) if k == "noble" else x for x in row), "")
    return way


STATES = {  # words about the state of the clothes
    "dirty,grubby,grimy,unwashed,soiled": {"dirt": .55}, "filthy": {"dirt": .9, "stains": .5}, "muddy,mud covered,mud stained": {"mud": .6}, "dusty": {"dust": .6}, "bloody,bloodstained,blood stained,blood soaked,blood covered,bloodied": {"blood": .55}, "wet,damp": {"wet": .55}, "soaked,soaking wet,drenched,dripping,dripping wet,sodden": {"wet": .95},
    "torn,ripped,shredded": {"torn": .55, "frayed": .3}, "worn,worn out,worn down,old,shabby,well worn,cheap,poor,second hand,secondhand,hand me down,used,scruffy,faded,frayed,moth eaten,run down,humble,poor quality": {"fade": .45, "pilling": .4, "frayed": .25, "creases": .3}, "patched,patched up,mended": {"patches": .6}, "stained,spotted,greasy,oily,paint stained": {"stains": .55},
    "burnt,burned,charred,scorched,singed": {"burnt": .55}, "wrinkled,crumpled,creased,rumpled,messy,slept in": {"creases": .75}, "snow covered": {"snow": .55}, "clean,fresh,new,brand new,spotless,pristine,ironed,pressed,freshly washed,neat,tidy": {k: 0.0 for k in ("dirt", "mud", "dust", "stains", "blood", "torn", "creases", "fade", "patches", "frayed")}}
FITS = {"baggy,loose,oversized,too big,wide,ill fitting,loose fitting,roomy,flowing,slouchy": .7, "tight,skin tight,fitted,figure hugging,form fitting,slim fit,close fitting,tight fitting,too small,snug fitting": -.7}
FILL = frozenset("studded supple shiny glossy sheer shimmering flowing crushed soft heavy polished rich fine smooth silky a an the his her their its some of very really quite rather so too fairly pretty slightly somewhat extremely appropriate proper suitable right matching complete full whole set usual own type style styled kind made day season weather traditional national native ethnic cultural ceremonial authentic folk historical period only just nothing but and or all few layers of more much even bit lot completely entirely".split())
_LAND_SAID = frozenset("traditional national native ethnic cultural folk ceremonial authentic".split())
_ADVERBS = {"smartly": "smart", "sharply": "smart", "nicely": "smart", "well": "smart", "impeccably": "smart", "immaculately": "smart", "finely": "elegant", "elegantly": "elegant", "expensively": "expensive", "richly": "elegant", "glamorously": "elegant", "formally": "formal", "casually": "casual", "simply": "simple", "plainly": "plain", "normally": "normal", "comfortably": "comfy",
            "warmly": "warm", "lightly": "summer", "professionally": "professional", "stylishly": "stylish", "fashionably": "stylish", "trendily": "stylish", "modestly": "modest", "conservatively": "modest", "practically": "practical", "poorly": "poor", "shabbily": "shabby", "badly": "shabby", "scruffily": "scruffy", "traditionally": "traditional", "colourfully": "colourful", "colorfully": "colourful"}

_NOUN = "clothes|clothing|outfit|outfits|attire|garments|garment|wear|garb|gear|getup|get-up|fashion|costume|costumes|dress|layers|finery|wardrobe|ensemble|look"
_LEAD = frozenset("in wearing wears wear with and has having likes prefers into put on".split())
_AFTER = frozenset("with who whose on at and but for in by from under over holding carrying standing sitting is has having of that while because covered or before after walking looking smiling near his her".split())


_WEAR = re.compile(r"(?i)\b(sports?|street|swim|beach|work|active|formal|evening|lounge|sleep|night|rain|knit|winter|summer|ski|leisure|gym|casual|office|business)wear\b")
_FOLK = {"african": "african", "south_asian": "indian", "middle_eastern": "arab", "latin": "mexican", "asian": "chinese", "european": "european"}


def _wears(text):
    """'baggy streetwear' -> 'baggy street wear'"""
    return _WEAR.sub(lambda m: {"active": "gym", "leisure": "casual"}.get(m.group(1).lower(), m.group(1)) + " wear", str(text))


def _norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[-_/]+", " ", str(text).lower().replace("\u2019", "'"))).strip(" .,;:!?")


@functools.lru_cache(maxsize=1)
def _names():
    """Every known word -> (table, key), the longest first"""
    out = {}
    for ws, v in LANDS.items():
        out |= {w: ("land", v) for w in ws.split(",")}
    for w, k in roles._era_names().items():
        if k not in ("winter", "desert", "military", "modern"):
            out[w] = ("era", k)
    for ws, v in FITS.items():
        out |= {w: ("fit", v) for w in ws.split(",")}
    for ws, v in STATES.items():
        out |= {w: ("state", v) for w in ws.split(",")}
    for k, (ws, *_) in KINDS.items():
        out |= {w: ("kind", k) for w in ws.split(",")}
    for w in ("gothic", "grunge", "western"):  # both a time and a style: the style is what somebody wears
        if w in out and w in roles._era_names() and w == "western":
            out[w] = ("era", roles._era_names()[w])
    for w, e in (("medieval", "medieval"), ("fantasy", "medieval"), ("futuristic", "scifi")):
        if w != "futuristic":
            out[w] = ("era", e)
    return out


def read(text):
    """'dirty old winter' -> what is known in it: {"kind": [...], "state": [...], "fit": [...], "land": [...], "era": [...], "hue": [...], "left": [...]}"""
    from . import words

    w, T, out = _norm(text).split(), _names(), {k: [] for k in ("kind", "state", "fit", "land", "era", "hue", "left", "fill")}
    i = 0
    while i < len(w):
        for n in range(min(4, len(w) - i), 0, -1):
            hit = T.get(" ".join(w[i:i + n]))
            if hit and not (n == 1 and w[i] in ("a", "the")):
                out[hit[0]].append(hit[1])
                i += n
                break
        else:
            if w[i] in FILL or w[i] in ("coloured", "colored", "toned", "tones"):
                out["fill"].append(w[i])
            else:
                hue = words._one_colour(w[i])
                base = next((b for b in (w[i][:-1], w[i][:-2], w[i][:-3], w[i][:-3] + "y") if len(w[i]) > 5 and w[i].endswith("er") and b in T), None)
                if hue is None and base:  # warmer, looser, dirtier
                    out[T[base][0]].append(T[base][1])
                elif hue is None and w[i] in ("dark", "light", "deep", "pale", "bright") and i + 1 < len(w):
                    out["fill"].append(w[i])
                elif hue:
                    out["hue"] += hue[0]
                else:
                    out["left"].append(w[i])
            i += 1
    return out


def _known(got):
    return any(got[k] for k in ("kind", "state", "fit", "land", "era"))


def _pick(alternatives, seed, *key):
    """'office_him|navy_suit hat=beanie' -> {control: value} of the one this seed takes"""
    from . import registry

    P = registry.params()
    ways = [x.strip() for x in alternatives.split("|") if x.strip()]
    for way in [roles._one(ways, seed, "dressed", *key)] + ways:
        out, good = {}, True
        for part in way.split():
            if "=" not in part:
                good &= part in P["outfit.look"].choice_ids
                out["outfit.look"] = part
                continue
            k, v = part.split("=")
            k = k if "." in k else f"{k}.item"
            if k not in P or P[k].kind == "choice" and v not in P[k].choice_ids:
                good = False
            else:
                out[k] = float(v) if P[k].kind == "slider" else v
        if good and "outfit.look" not in out:  # single garments: nothing of an everyday outfit may come along
            bare = [s for s in ("dress", "layer", "jacket", "hat", "tights", "neckwear", "glasses", "back") if not (s == "dress" and ("top.item" in out or "bottom.item" in out)) or "top.item" in out]
            bare += ["socks"] if not re.search("sneaker|boots", str(out.get("shoes.item"))) else []
            return {"outfit.look": "auto"} | {f"{s}.item": "none" for s in bare if f"{s}.item" in P and not (s == "dress" and "top.item" not in out and "layer.item" not in out)} | out
        if good:
            return out
    return None


def wear(text, male, era=None, race="none", seed=0, mine=None, folk="european"):
    """'elegant clothes', 'a dirty winter outfit', 'traditional Korean dress', 'rags' -> ({control: value}, what to tell, how it fits or None); None when the words say something else.
    mine: the ready outfit somebody's role comes with. folk: where the person comes from, for traditional clothes of no country in particular"""
    from . import words
    from .outfit import looks

    n = _norm(_wears(text))
    m = re.fullmatch(rf"(?:(?:wearing|in|dressed in) )?(.+?)(?: (?:{_NOUN}))?", n)
    if not m:
        return None
    said = m.group(1)
    whole = said != n
    got = read(said)
    if whole and not got["left"] and not got["land"] and not got["kind"] and not got["era"] and _LAND_SAID & set(said.split()):
        got["land"] = read(_FOLK.get(folk, folk))["land"] or read("european")["land"]
    if got["left"] or not _known(got):
        return None
    if not whole and words._head_noun(said)[0]:  # a black tie is a tie
        return None
    if not whole and (got["era"] or got["land"] or got["fit"] or got["hue"] or len(said.split()) > 3 or not got["kind"]):  # one bare word: only what can mean nothing but clothes
        return None
    if n.endswith((" dress", " look", " wear", " costume")) and not (got["land"] or _LAND_SAID & set(n.split()) or set(got["kind"]) & {"funeral"} or n.endswith(" wear")):
        return None  # an elegant dress is a dress
    sx, out, tell = int(bool(male)), {}, []
    own = got["era"][0] if got["era"] else era or (roles.RACE_ERA.get(race, "medieval") if race != "none" else None)
    tags = set(looks.table().get(mine, {}).get("tags", ()))
    own = own or next((e for t, e in BY_TAG if t in tags), None)
    own = _AS_ERA.get(own, own)
    old = own and own != "modern"
    kinds = [k for k in got["kind"]]
    states = list(got["state"])
    if "rags" in kinds and len(kinds) > 1:
        kinds.remove("rags")
        states.append({"torn": .5, "fade": .4})
    if got["land"]:
        way = _of_rank(got["land"][0], got["kind"])
        out = _pick(way[sx], seed, "land") or {}
        tell += [way[2]] if way[2] and "hanbok" not in str(way[sx]) else []  # she has a hanbok, he has none
    elif kinds:
        kinds.sort(key=lambda k: k in ("casual", "smart", "work", "elegant", "lounge"))  # "nice winter clothes" are winter clothes
        k = kinds[0]
        if "elegant" in kinds and k in ("wedding", "party", "dinner"):
            k = "elegant"
        keep = mine and k in _ALIKE and (_ALIKE[k] is None or bool(_ALIKE[k] & tags)) and not got["era"]
        more = None
        if mine and k in ("winter", "ski", "arctic") and not got["era"]:  # a queen in winter clothes stays a queen
            more = "winter_soldier" if "soldier" in tags and "sci-fi" not in tags and not old else f"{mine} back=cape_fur gloves=gloves_leather" if old and own not in ("scifi", "cyberpunk", "wasteland", "roman", "greek", "egyptian") else f"{mine} jacket=parka gloves=gloves_leather" if tags & {"uniform", "police", "military", "rescue", "guard"} else None
        elif mine and k == "battle" and not keep and tags & {"royal", "court", "noble"}:
            more = "guard_captain hat=crown_gold back=cape_fur" if "royal" in tags else "guard_captain"
        table = TIMES.get(own, {}) if old else {}
        way = (ELVES.get(k) if race in ("elf", "high_elf", "dark_elf") and not got["era"] else None) or table.get(k)
        if way is None and old and k in ("casual", "smart", "stylish", "vintage", "modest", "lounge"):
            look = roles.era_look(own, male, seed)
            way = (look, look) if look else None
        way = way or KINDS[k][1:]
        stuff = next((x for x in kinds if x in MADE_OF), None)
        if mine and stuff and not got["era"]:
            out = {f"{s}.fabric": MADE_OF[stuff] for s in _main(mine)[:2] if MADE_OF[stuff] and not (stuff == "leather" and "leather" in str(looks.table()[mine]["wear"].get(_home(s), {}).get("item")))}
            return out | (_dye({"outfit.look": mine}, got["hue"]) if got["hue"] else {}) | {f"outfit.{a}": b for s in states for a, b in s.items()}, [], got["fit"][0] if got["fit"] else None
        if mine and k == "furs" and not got["era"]:
            more = f"{mine} back=cape_fur"
        out = {} if keep else _pick(more or way[sx], seed, k) or {}
    elif got["era"]:
        look = roles.era_look(got["era"][0], male, seed)
        out = {"outfit.look": look} if look else {}
    elif not states and not got["fit"]:
        return None
    if got["hue"]:
        out |= _dye(out or {"outfit.look": mine}, got["hue"])
    for s in states:
        out |= {f"outfit.{k}": max(v, out.get(f"outfit.{k}", 0.0)) for k, v in s.items()}
    return out, [x for x in tell if x], got["fit"][0] if got["fit"] else None


def _home(slot):
    from .outfit import library

    return next((s for s, d in library.SLOTS.items() if d[2] == slot), None)


def _main(look):
    """The controls of the garments one sees first in a ready outfit: ['dress'] or ['layer', 'bottom']"""
    from .outfit import library, looks

    w = looks.table().get(look, {}).get("wear", {})
    return [library.SLOTS[s][2] for s in (("one_piece",) if "one_piece" in w else ("outer", "bottom") if "outer" in w else ("mid", "bottom") if "mid" in w else ("top", "bottom")) if s in w]


def _dye(out, hues):
    """The colour goes to the clothes and not to shoes and belts"""
    from .outfit import library, looks
    from . import registry

    P, wear_ = registry.params(), looks.table().get(out.get("outfit.look"), {}).get("wear", {})
    slots = [library.SLOTS[s][2] for s in (("one_piece",) if "one_piece" in wear_ else ("outer", "mid", "bottom") if "outer" in wear_ else ("mid", "bottom") if "mid" in wear_ else ("top", "bottom")) if s in wear_]
    slots += [k[:-5] for k in out if k.endswith(".item") and k.split(".")[0] in ("dress", "jacket", "bottom", "top") and out[k] not in ("auto", "none")]
    if not slots:
        slots = ["top", "bottom", "dress", "jacket"]
    slots = [s for s in dict.fromkeys(slots) if not (s == "top" and "jacket.fabric" in out or s == "top" and out.get("jacket.item") == "leather_jacket")]
    return {f"{s}.color": hues[min(i, len(hues) - 1)] for i, s in enumerate(slots) if f"{s}.color" in P} | {f"{s}.pattern": "solid" for s in slots if f"{s}.pattern" in P and f"{s}.pattern" not in out}


_TOKEN = re.compile(r"[\w'\u2019&/-]+|[^\w\s]")
_FOR = re.compile(r"(?i)\b(?:(?:all|properly|perfectly|appropriately|suitably|nicely|warmly|smartly)\s+)?(?:dress(?:ed)?|clad|clothed)(?:\s+(?:her|him|them|up|warmly|nicely|smartly|properly|appropriately|perfectly|ready))*\s+for\s+")
_SOFT = re.compile(rf"(?i)\b(?:(?:always|very|quite|rather|really|so|extremely|not)\s+)*(?:(?P<a>{'|'.join(_ADVERBS)})[- ]dressed\b(?!\s+(?:in|as|like|up as)\b)|dressed(?: up)?\s+(?:(?:very|quite|rather|really|so)\s+)*(?P<b>{'|'.join(_ADVERBS)})\b)")
_IDIOMS = tuple((re.compile(a, re.I), b) for a, b in (
    (r"\b(?:all )?dressed (?:up )?(?:to the nines|to kill|to impress|in style)\b", "evening clothes"), (r"\b(?:(?:dressed )?(?:in|wearing) )(?:(?:his|her|their|my) )?(?:sunday best|sunday clothes|best clothes|finest clothes|church clothes)\b", "church clothes"),
    (r"\b(?:(?:dressed )?in )(?:formal )?(?:black|white)[- ]tie\b(?! (?:and|with a))", "formal clothes"), (r"\b(?:dressed )?in (?:deep |full )?mourning\b", "funeral clothes"), (r"\b(?:dressed )?(?:in|wearing) (?:plain clothes|civvies|mufti|street clothes of today)\b", "civilian clothes"),
    (r"\b(?:(?:dressed|clad|clothed) )?(?:in|wearing) (?:(?:some|old|dirty|filthy|nothing but|only|just|poor|simple|torn|tattered) )*(?:rags|tatters)\b", "rags clothes"), ))
_CLOTH_OF = r"(?:leather|suede|buckskin|denim|furs?|animal (?:skins?|hides|pelts)|hides|pelts|silk|satin|velvet|velour|lace|latex|rubber|pvc|vinyl|linen|wool|tweed|sequins?|chiffon|brocade)"
_STUFF = re.compile(r"(?i)\b(?:(?:(?:dressed|clad|clothed|wrapped|decked out)\s+)?(?:up\s+)?(?:(?:all|only|entirely|completely|head to toe|from head to toe)\s+)?(?:in|wearing|wears)\s+((?:[a-z]+(?:,? and)?\s+){0,4}?" + _CLOTH_OF + r"(?:\s+and\s+(?:[a-z]+\s+)?" + _CLOTH_OF + r")?)|((?:black |brown |red |white )?(?:leather|denim|fur|silk|velvet|lace|latex))[- ]clad)(?=\s*(?:$|[,.;:!?)]|(?:and|with|who|whose|on|at|from|that|but|for|by|while|standing|sitting|holding|carrying|he|she|they|has|is|under|over|beneath)\b))")
_UNIFORM = re.compile(r"(?i)\b(?:dressed |clad )?in (?:full |his |her |their |a )?uniform\b")
_OWN = frozenset("matching appropriate suitable proper usual right fitting own corresponding".split())
_SOMETHING = re.compile(r"(?i)\b(?:(?:in|wears|wearing|wear|into)\s+)?something\s+((?:[\w'-]+\s*){1,3}?)(?=\s*(?:$|[,.;!?]|(?:with|and|who|for|on)\b))")


def take(text, folk=None, joint=" with "):
    """The words of a sentence that are about a whole outfit -> (the rest, 'funeral clothes' or None, True if it only counts when nothing else says what is worn).
    folk: finds the country in a sentence, for 'a Japanese woman in traditional clothes'"""
    text = _wears(text)
    for rx, kind in _IDIOMS:
        if m := rx.search(text):
            return _without(text, m.start(), m.end(), joint=joint), kind, False
    for m in _STUFF.finditer(text):
        got = read(m.group(1) or m.group(2))
        if got["kind"] and not got["left"]:
            return _without(text, m.start(), m.end(), joint=joint), f"{_bare(m.group(1) or m.group(2))} clothes", False
    if m := _UNIFORM.search(text):
        return _without(text, m.start(), m.end(), joint=joint), "uniformed clothes", True
    m = _FOR.search(text)
    if m:
        rest = text[m.end():]
        toks = list(_TOKEN.finditer(rest))[:7]
        for n in range(len(toks), 0, -1):
            said = rest[:toks[n - 1].end()]
            if n < len(toks) and not (toks[n].group().lower() in _AFTER or not re.match(r"\w", toks[n].group())) or re.search(r"[,.;:]", said):
                continue
            own = re.match(r"(?i)(?:his|her|their|my)(?: own)? wedding\b", said)
            words_ = "wedding day" if own else re.sub(r"(?i)^(?:going (?:out )?(?:to|for)|a day (?:at|in|on)|an? (?:evening|night|day) (?:at|in|on))\s+(?:an? |the )?", "", said)
            got = read(words_)
            if re.fullmatch(r"(?i)(?:the )?work|(?:a )?day at work", words_.strip()):
                got, words_ = {"kind": ["job"], "left": []}, "a day at work"
            if got["kind"] and not got["left"]:
                return _without(text, m.start(), m.end() + toks[n - 1].end(), joint=joint), f"{_bare(words_)} clothes", False
    m = _SOMETHING.search(text)
    if m and (got := read(m.group(1)))["kind"] and not got["left"]:
        return _without(text, m.start(), m.end(), joint=joint), f"{_bare(m.group(1))} clothes", False
    toks = list(_TOKEN.finditer(text))
    low = [t.group().lower().replace("\u2019", "'") for t in toks]
    for j, w in enumerate(low):
        if w not in _NOUN.split("|") or w == "look" or j + 1 < len(low) and not (low[j + 1] in _AFTER or not re.match(r"\w", low[j + 1])):
            continue
        for i in range(max(0, j - 7), j):
            lead = i == 0 or not re.match(r"\w", low[i - 1]) or low[i - 1] in _LEAD
            said = text[toks[i].start():toks[j].start()]
            if not lead or re.search(r"[.;:!?()]", said) or low[i] in _LEAD or low[j - 1] in ("a", "an", "the", "his", "her", "their", "and"):
                continue
            if "," in said:  # "a painter, dirty clothes": the painter is a person, not a kind of clothes
                from . import roles

                if re.sub(r"(?i)^(?:an?|the)\s+", "", said.split(",")[0].strip()).lower() in roles.names():
                    continue
            got = read(said.replace(",", " "))
            if got["left"]:
                if not (len(got["left"]) == 1 and got["kind"] and j - i <= 3 and not {"and", ","} & set(low[i:j]) and got["left"][0].isalpha()):
                    continue
                from . import words

                if words._head_noun(got["left"][0])[0] or words.role_in(got["left"][0]) or got["left"][0] in ("no", "not", "without"):
                    continue
                said = " ".join(x for x in said.split() if _norm(x) != got["left"][0])
            folkish = _LAND_SAID & set(_norm(said).split())
            if not _known(got) and not folkish and not got["hue"] and _OWN & set(_norm(said).split()) and w in ("clothes", "clothing", "outfit", "attire", "garments", "gear"):  # in matching clothes: nothing to learn from that
                return _without(text, toks[max(i - 1, 0)].start() if low[max(i - 1, 0)] in _LEAD else toks[i].start(), toks[j].end(), joint=joint), None, False
            if not _known(got) and not folkish:
                continue
            if w in ("dress", "costume", "wear", "look") and not (got["land"] or folkish or w == "dress" and set(_norm(said).split()) & {"formal", "evening", "funeral", "mourning", "civilian"} and low[i] not in ("a", "an", "the", "her", "his") or w == "wear" and got["kind"]):
                continue
            if not _known(got):
                where = folk(text) if folk else None
                said = f"traditional {where}" if where and read(where)["land"] else "traditional"
            start = toks[i].start()
            k = i - 1
            while k >= 0 and (low[k] in ("in", "wearing", "wears", "with", "dressed", "clad", "clothed", "has", "on", "into", "having") or low[k] == "and" and k == i - 1 or low[k] in ("up", "all") and k > 0 and low[k - 1] == "dressed"):
                start = toks[k].start()
                k -= 1
            return _without(text, start, toks[j].end(), joint=joint), f"{_bare(said)} clothes", False
    m = _SOFT.search(text)
    if m:
        return _without(text, m.start(), m.end(), joint=joint), f"{_ADVERBS[(m.group('a') or m.group('b')).lower()]} clothes", True
    return text, None, False


_THEM = r"(?:her|him|them|it|the character|the person)"
_ASKED = tuple(re.compile(a, re.I) for a in (
    rf"\b(?:make|turn|paint|dye|colou?r|change|get|have)\s+(?:all\s+)?(?:of\s+)?(?:her|his|their|the|its)\s+(?:clothes|clothing|outfit|garments|attire)\s+(?:(?:to|into|be|look|in|completely|entirely|all)\s+)*(?:(?:something|sth)\s+)?(?P<x>[\w' -]+?)(?=\s*(?:$|[,.;!]|\b(?:and|with|but)\b))",
    rf"\b(?:make|let|have|get)\s+{_THEM}\s+(?:to\s+)?(?:look|appear|seem|dress)\s+(?:like (?:he|she|they) (?:is|are)\s+)?(?P<x>rich|wealthy|posh|elegant|classy|smart|sporty|formal|casual|professional|poor|shabby|stylish|trendy|fashionable|glamorous|fancy|homeless|smarter|more [a-z]+)(?=\s*(?:$|[,.;!]|\b(?:and|with|but)\b))",
    rf"\bdress\s+{_THEM}\s+(?:up\s+)?(?:(?:more|very|a bit|a little more|really)\s+)*(?P<x>{'|'.join(_ADVERBS)})\b(?!\s+(?:in|as|like|for)\b)",
    rf"\b(?:her|his|their|the)\s+(?:clothes|clothing|outfit)\s+(?:should|must|needs? to|ha(?:s|ve) to|could)\s+(?:be|look)\s+(?P<x>[\w' -]+?)(?=\s*(?:$|[,.;!]|\b(?:and|with|but)\b))"))
_ASKING = re.compile(rf"(?i)(?:^|\s*[,;.]\s*|\s*\band\b\s*)(?:(?:then|also|please|now|just|and|can you|could you|i want you to|i want)\s+)*(?:(?:she|he|they)(?:\s+(?:should|must|has to|needs? to|could|is|are|will))?|{_THEM}|(?:put|dress|get|change|give|make|let|have|swap|switch)\b(?:\s+{_THEM})?)(?:\s+(?:to|be|wear|wearing|into|in|on|dressed|with|clothes|outfit|now|instead|please|(?:her|his|their|the) (?:clothes|outfit)(?: to| into| for)?))*\s*(?=$|[,;.]|\band\b)")


def wish(text):
    """What should change about the clothes as a whole: 'make her taller and put her in winter clothes' -> ('make her taller', 'winter clothes'); (text, None) when nothing does"""
    t = _wears(text)
    if re.search(r"(?i)\bless\b", t):
        return text, None
    for rx in _ASKED:
        for m in rx.finditer(t):
            more = re.match(r"(?i)\s+and\s+(?:more\s+)?([a-z]+)(?=\s*(?:$|[,.;!]|\band\b))", t[m.end():])
            if more and not read(more.group(1))["left"]:  # dirty and torn
                got = read(f"{m.group('x')} {more.group(1)}")
                if not got["left"] and _known(got):
                    return _ASKING.sub("", _without(t, m.start(), m.end() + more.end(), ", ")).strip(" ,;"), f"{_bare(m.group('x'))} {more.group(1).lower()} clothes"
            said = re.sub(r"(?i)^(?:(?:a bit|a little|much|more|very|even|all|completely)\s+)+", "", m.group("x").strip())
            said = {"homeless": "shabby", **_ADVERBS}.get(said.lower(), said)
            got = read(said)
            if not got["left"] and (_known(got) or got["hue"]):
                return _ASKING.sub("", _without(t, m.start(), m.end(), ", ")).strip(" ,;"), f"{_bare(said)} clothes"
    rest, outfit, soft = take(t, land_in, ", ")
    if not outfit:
        return text, None
    return _ASKING.sub("", rest).strip(" ,;"), outfit


def _bare(words_):
    w = _norm(words_).split()
    while w and w[0] in ("a", "an", "the", "his", "her", "their", "some", "very", "really", "quite", "rather", "her", "own"):
        w = w[1:]
    return " ".join(w)


def _without(text, a, b, joint=" with "):
    """'a man in winter clothes and a red scarf' -> 'a man with a red scarf'"""
    after = re.sub(r"(?i)^\s*(?:,\s*)?and\s+(?!(?:\w+ing|is|has|was|looks?|holds?|carries|wears?|who|very|he|she|they|then)\b)", joint, text[b:])
    t = re.sub(r"\s{2,}", " ", f"{text[:a]} {after}")
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", t).strip(" ,;:")


def land_in(text):
    """The first country or people named in a sentence"""
    w = _norm(text).split()
    for n in (3, 2, 1):
        for i in range(len(w) - n + 1):
            said = " ".join(w[i:i + n])
            if (hit := _names().get(said)) and hit[0] == "land":
                return said
    return None
