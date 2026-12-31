"""Who is at a place in a time: "street market in 1890", "harbour 1700", "space station", "airport", "fantasy tavern".

hm/people.py asks here for every theme that is not one of its own tables. A place lists occupations (hm/roles.py) with weights; the time says which of them exist
then and what they wear, and everybody else is an ordinary person of that time. A new place needs one line in PLACES, a new time one in data/roles/eras.json."""
from __future__ import annotations

import functools
import re

from . import roles

PLACES = {  # name: (words that mean it, occupations with weights)
    "sports ground": (r"(?:football|soccer|rugby|sports?) (?:team|club|pitch|match|game|field|squad|stadium|academy|training)|stadiums?|(?:locker|changing) room|football|soccer",
                      "footballer 70 coach 9 paramedic 4 photographer 5 security_guard 4 cleaner 2 police_officer 3 civilian 3"),
    "kitchen": (r"cooking (?:show|contest|competition|class|school)|(?:restaurant |hotel |school )?kitchens?|baking (?:show|contest|competition)|culinary school", "chef 46 baker 20 waiter 9 waitress 9 cleaner 3 photographer 5 civilian 8"),
    "heist": (r"heists?(?: (?:crew|team|gang))?|(?:bank )?robber(?:y|ies)|burglar(?:y|ies)|gangs? of (?:thieves|robbers)|(?:gang|thieves) hideout|underworld", "robber 20 burglar 20 hacker 20 gangster 16 spy 10 taxi_driver 5 mafia_boss 4 detective 5"),
    "refugee camp": (r"refugee (?:camp|column|trek|train|ship|shelter|boat|convoy|cent(?:er|re))|refugees|displaced persons?(?: camp)?|relief camp", "refugee 66 nurse 7 army_medic 5 soldier 5 priest 2 grandmother 8 grandfather 7"),
    "heroes": (r"super ?hero(?:es)?(?: (?:team|squad|league|academy|group))?|super ?villains?(?: (?:team|squad|league|group))?", "superhero 72 super_villain 18 villain 6 scientist 4"),
    "polar station": (r"(?:arctic|antarctic|antarctica|polar|ice) (?:research )?(?:station|base|camp|expedition|outpost|crew)|arctic|antarctica?|south pole|north pole", "polar_explorer 62 scientist 12 engineer 9 mechanic 9 chef 4 nurse 4"),
    "space station": (r"space ?stations?|space ?ships?|star ?ships?|spacecraft|orbital|orbit|(?:moon|lunar|mars|martian) (?:base|colony|city|station)|space colony|star ?base|space ?port|bridge crew|colony ship|generation ship",
                      "star_crew 24 star_engineer 13 starship_captain 3 space_medic 8 space_pilot 10 space_scout 6 space_marine 6 scientist 10 security_guard 6 civilian 14 merchant 3 mechanic 5"),
    "market": (r"markets?|bazaars?|souks?|fair|shops?|shopping (?:street|mall|cent(?:er|re))|malls?|stalls?|market ?place|grocery|supermarket",
               "shopkeeper 15 merchant 13 farmer 8 baker 7 butcher 6 fisherman 6 gardener 5 civilian 28 grandmother 6 grandfather 5 housewife 6 street_thug 2 beggar 3 police_officer 3 servant 4 nanny 3 street_musician 3 villager 7 bazaar_merchant 24 cowboy 5 desert_nomad 10 snake_charmer 3 castle_guard 4 monk 2"),
    "harbour": (r"harbou?rs?|ports?|docks?|dockyards?|piers?|quays?|wharf|wharves|waterfront|seaport|marina|fishing (?:village|town|port)",
                "dock_worker 24 sailor 16 fisherman 15 merchant 9 naval_officer 4 pirate 5 pirate_captain 2 civilian 14 tavern_maid 3 smuggler 3 shopkeeper 4 street_thug 3 police_officer 3 carpenter 4"),
    "ship": (r"ships?|deck|sailing ship|galleon|frigate|warship|submarine|boat crew|whaler|ocean liner|cruise", "sailor 46 naval_officer 12 pirate 24 pirate_captain 3 carpenter 4 chef 5 dock_worker 5 merchant 3 viking 40 shieldmaiden 10"),
    "castle": (r"castles?|palaces?|courts? of|royal court|throne(?: room)?|keep|manor|estate|chateau|kingdom|nobility|nobles?|royals?|royalty|fortress",
               "king 3 queen 3 prince 3 princess 3 noble 22 aristocrat 14 castle_guard 18 knight 10 servant 14 butler 4 maid 6 jester 3 bard 3 priest 3 squire 5 chef 3 general 2 musketeer 5 pharaoh 3 pharaoh_queen 3 scribe 6 senator_roman 14 legionary 10 samurai 18 geisha 6 sultan 3 vizier 3 dowager 3"),
    "tavern": (r"taverns?|inns?|pubs?|saloons?|bars?|speakeas(?:y|ies)|alehouse|cantina|beer ?hall|cocktail|night ?club|clubs?|disco|juke joint",
               "tavern_keeper 7 tavern_maid 9 bartender 9 waitress 5 gambler 8 farmer 7 sailor 5 street_musician 5 bard 5 jazz_musician 9 club_singer 3 civilian 28 street_thug 5 mercenary 6 cowboy 13 saloon 9 gangster 9 flapper 11 villager 9 pirate 14 gunslinger 5 prospector 4 disco_dancer 16 greaser 6 hippie 6 punk 4"),
    "village": (r"villages?|hamlet|countryside|rural|settlement|homestead|farms?|farmland|farmers|ranch(?:es)?|plantation|fields?|vineyard|rice (?:field|paddy|paddies)",
                "farmer 26 villager 22 civilian 14 baker 5 blacksmith 7 carpenter 4 gardener 5 priest 3 grandmother 8 grandfather 8 housewife 6 shopkeeper 5 teacher 3 hunter 4 beggar 2 servant 3 lumberjack 3 cowboy 14 cowgirl 6 viking 8 shieldmaiden 5 monk 3 healer 3 buddhist_monk 3"),
    "army": (r"arm(?:y|ies)|battle(?:field|s)?|trench(?:es)?|wars?|barracks|fort|troops|soldiers|military|camp|siege|front ?line|regiment|battalion|legion|platoon",
             "soldier 52 army_officer 9 sergeant 9 army_medic 9 sniper 6 general 2 special_forces 4 legionary 60 union_soldier 40 redcoat 34 continental_soldier 24 knight 22 castle_guard 14 samurai 34 viking 40 shieldmaiden 18 spartan 60 warrior 12 great_war_soldier 40 napoleonic_soldier 26 space_marine 24 raider 16"),
    "station": (r"(?:train|railway|railroad|subway|underground|metro|bus|coach|central|grand) (?:stations?|stop|terminal|platforms?)|trains?|railways?|railroads?|subway|commuters?|stagecoach",
                "civilian 46 business_person 10 office_worker 8 postal_worker 3 police_officer 4 tourist 7 cleaner 3 security_guard 3 secretary 4 grandmother 5 grandfather 4 student 5 nanny 3 soldier 4 street_musician 2 aristocrat 3 cowboy 6"),
    "airport": (r"airports?|airfields?|air(?:line|plane|craft|ship)s?|flights?|aerodrome|hangar", "civilian 36 tourist 14 business_person 12 airline_pilot 6 flight_attendant 11 security_guard 6 cleaner 4 grandmother 3 grandfather 3 student 5 mechanic 4 jet_pilot 6 steampunk 20"),
    "factory": (r"factor(?:y|ies)|workshops?|mills?|foundry|steelworks|shipyard|assembly line|industrial|warehouse|garage|construction|building site|power plant|oil rig|railway construction",
                "construction_worker 20 welder 16 engineer 11 mechanic 14 blacksmith 8 carpenter 10 dock_worker 12 electrician 6 office_worker 4 business_person 3 cleaner 3 steampunk 10"),
    "mine": (r"mines?|mining|quarry|gold ?rush|coal|miners", "miner 58 prospector 24 engineer 6 dock_worker 6 civilian 8 tavern_maid 2 sheriff 2 blacksmith 4"),
    "church": (r"church(?:es)?|cathedral|chapel|monaster(?:y|ies)|abbey|convent|temples?|shrine|mosque|pilgrims?|funerals?|cemetery|graveyard|cult|procession",
               "priest 8 nun 12 monk 18 bishop 3 buddhist_monk 26 choir_singer 6 widow 5 civilian 28 grandmother 9 grandfather 6 villager 10 priestess 8 high_priest 3 gravedigger 2"),
    "school": (r"schools?|colleges?|universit(?:y|ies)|academ(?:y|ies)|classrooms?|campus|lecture|librar(?:y|ies)|students?", "teacher 16 professor 10 student 52 librarian 5 scientist 4 cleaner 3 office_worker 4 scribe 14 mentor 3"),
    "hospital": (r"hospitals?|clinics?|infirmary|field hospital|emergency room|asylum|sanatorium|ward|waiting room", "doctor 20 nurse 32 patient 24 surgeon 6 paramedic 7 army_medic 5 civilian 10 cleaner 3 healer 14 nun 5"),
    "office": (r"offices?|banks?|newsrooms?|newspaper|headquarters|stock exchange|company|corporat(?:e|ion)|meeting|board ?room|law firm", "office_worker 40 secretary 18 business_person 18 lawyer 6 reporter 7 cleaner 3 security_guard 4 corpo 20"),
    "ball": (r"balls?|galas?|operas?|theat(?:re|er)s?|masquerade|banquet|high society|dinner party|dances?|dance hall|premiere|soiree|garden party", "aristocrat 42 noble 20 dowager 4 opera_singer 3 ballroom_dancer 8 waiter 9 butler 3 civilian 18 flapper 24 jazz_musician 6 servant 4 politician 4"),
    "prison": (r"prisons?|jails?|dungeons?|gulag|penitentiary|cell block|inmates|police (?:station|department|precinct)", "prison_inmate 52 prison_guard 24 police_officer 10 doctor 3 priest 2 lawyer 4 castle_guard 14 executioner 2 detective 3 sheriff 5"),
    "restaurant": (r"restaurants?|diners?|caf[eé]s?|coffee ?(?:shop|house)s?|kitchens?|baker(?:y|ies)|canteen|tea ?(?:room|house)s?|food court|ice cream parlou?r", "waiter 11 waitress 15 chef 12 barista 7 baker 5 civilian 46 grandmother 3 grandfather 3 business_person 4 student 4 geisha 8 greaser 8"),
    "casino": (r"casinos?|gambling|card game|poker|las vegas|race ?track", "croupier 12 gambler 28 waitress 9 security_guard 7 civilian 22 business_person 6 mafia_boss 2 bartender 4 bodyguard 3 club_singer 2"),
    "circus": (r"circus(?:es)?|carnivals?|fair ?grounds?|amusement|freak ?show|fun ?fair|big top", "ringmaster 4 clown 14 circus_strongman 4 magician 6 mime 4 fortune_teller 4 gymnast 8 civilian 44 snake_charmer 2 street_musician 3 housewife 3 grandfather 3"),
    "courtroom": (r"court ?(?:rooms?|house)|trials?|jury|tribunal", "judge 4 lawyer 22 police_officer 9 civilian 38 reporter 8 prison_inmate 4 secretary 4 widow 2"),
    "laboratory": (r"lab(?:s|oratory|oratories)?|research(?: (?:center|centre|station|facility))?|nuclear plant", "scientist 42 mad_scientist 2 engineer 14 hazmat_worker 9 security_guard 8 cleaner 4 professor 6 office_worker 6 inventor 8 polar_explorer 10"),
    "museum": (r"museums?|zoos?|theme parks?|galler(?:y|ies)|exhibition|tourists?|sightseeing", "tourist 44 tour_guide 7 security_guard 6 zookeeper 7 civilian 30 student 8 photographer 3"),
    "fire station": (r"fire ?(?:station|house|brigade|department)|firefighters|rescue|disaster|earthquake", "firefighter 58 paramedic 18 police_officer 8 civilian 12"),
    "film set": (r"film (?:set|studio|crew)|movie (?:set|studio)|tv studio|backstage|photo ?shoot|fashion show|red carpet|concert crew", "actor 16 actress 16 stage_crew 22 photographer 10 reporter 8 model 14 security_guard 5 hairdresser 4 pop_star 3 rock_star 3"),
    "stadium": (r"stadiums?|arenas?|sports? (?:event|ground|match)|match|tournaments?|colosseum|coliseum|locker room|olympi\w+", "footballer 22 coach 4 cheerleader 9 reporter 4 civilian 34 security_guard 5 basketball_player 8 tennis_player 5 runner 6 gladiator 60 legionary 8 senator_roman 6 knight 30 squire 8"),
    "forest": (r"forests?|woods|woodland|jungle|safari|expedition|wilderness|national park|campsite|camping|hik(?:ing|ers)", "hiker 28 park_ranger 8 lumberjack 10 hunter 14 explorer 14 ranger 12 trapper 8 photographer 5 tour_guide 5 tribal_hunter 8 druid 6 witch 3 tourist 6 bandit 5"),
    "mountain": (r"mountains?|ski(?:ing| resort| slope)?|alps|glacier|arctic|antarctic\w*|polar|ice", "climber 18 hiker 22 skier 30 polar_explorer 14 civilian 10 tour_guide 4"),
    "slum": (r"slums?|ghetto|back ?(?:streets|alleys?)|alleys?|underworld|gangs?|gangland|hideout|crime|criminals|sewers?|black market", "street_thug 22 street_gang 15 homeless 8 beggar 7 gangster 18 robber 6 hitman 2 civilian 18 detective 3 mafia_boss 1 burglar 5 rogue 9 bandit 6 smuggler 6 hacker 4"),
    "mafia": (r"mafia|mob(?:sters?)?|gangsters?|yakuza|cartel|organi[sz]ed crime", "gangster 46 mafia_boss 3 bodyguard 12 hitman 6 street_thug 12 club_singer 3 lawyer 3 smuggler 6"),
    "hotel": (r"hotels?|lobby|resort|spa|motel", "civilian 28 tourist 14 business_person 12 butler 5 maid 11 waiter 8 office_worker 6 chef 3 security_guard 3 aristocrat 8"),
    "desert": (r"deserts?|oas[ie]s|caravans?|dunes|nomads?|sahara", "desert_nomad 40 bazaar_merchant 18 snake_charmer 3 vizier 3 sultan 2 belly_dancer 5 mercenary 6 merchant 8 explorer 4 sheikh 5"),
    "street": (r"streets?|cit(?:y|ies)|towns?|squares?|downtown|neighbou?rhood|parks?|pedestrians|crowds?|people|population|citizens?|passers[- ]?by|townsfolk|townspeople|inhabitants|locals|everyday life|life|world|suburbs?|avenue|plaza|residents|folk",
               "civilian 44 office_worker 6 shopkeeper 7 police_officer 4 business_person 5 postal_worker 3 construction_worker 5 housewife 5 nanny 3 grandmother 5 grandfather 5 reporter 2 street_thug 3 aristocrat 3 beggar 2 servant 3 doctor 2 street_musician 2 secretary 3 dock_worker 2 merchant 4 villager 5 cowboy 11 sheriff 2 saloon 4 victorian 5 chimney_sweep 2 greaser 5 hippie 5 disco_dancer 3 flapper 6 gangster 3 geisha 4 samurai 5 viking 5 cyberpunk 10 netrunner 4 corpo 6 street_gang 4 star_crew 4 wastelander 12 survivor 12 raider 5 steampunk 24 legionary 4 senator_roman 3 egyptian 8 scribe 3 desert_nomad 12 bazaar_merchant 8 blacksmith 3 baker 3 castle_guard 4 monk 2"),
}
HOME = {  # occupations that belong to one time: their usual outfit is the right one there, and only there
    "medieval": "knight squire monk nun priest bishop castle_guard king queen prince princess jester bard blacksmith villager peasant tavern_keeper tavern_maid merchant healer noble beggar executioner crusader ranger rogue warrior mercenary bandit servant baker crone black_knight chieftain",
    "roman": "legionary gladiator senator_roman high_priest priestess", "greek": "spartan priestess high_priest", "egyptian": "pharaoh pharaoh_queen egyptian high_priest priestess scribe", "viking": "viking shieldmaiden", "japan": "samurai geisha ronin ninja sumo buddhist_monk",
    "victorian": "victorian chimney_sweep aristocrat maid butler nun priest opera_singer circus_strongman ringmaster magician judge dowager choir_singer widow bishop monk ballroom_dancer fortune_teller clown jester gravedigger great_war_soldier",
    "western": "cowboy cowgirl sheriff gunslinger saloon outlaw prospector union_soldier nun priest widow circus_strongman ringmaster fortune_teller plains",
    "pirate": "pirate pirate_captain redcoat continental_soldier highwayman musketeer puritan duelist nun priest bishop monk judge fortune_teller",
    "twenties": "flapper gangster jazz_musician club_singer nun priest butler maid judge chauffeur ringmaster clown magician circus_strongman fortune_teller waiter mafia_boss ballroom_dancer opera_singer widow bishop monk great_war_soldier",
    "thirties": "gangster jazz_musician club_singer nun priest butler maid judge chauffeur ringmaster clown magician circus_strongman fortune_teller waiter mafia_boss ballroom_dancer opera_singer widow bishop monk",
    "forties": "gangster jazz_musician club_singer nun priest butler maid judge chauffeur ringmaster clown magician circus_strongman fortune_teller waiter mafia_boss ballroom_dancer opera_singer widow bishop monk choir_singer",
    "fifties": "greaser nun priest butler maid judge ringmaster clown magician circus_strongman fortune_teller waiter mafia_boss club_singer ballroom_dancer opera_singer widow bishop monk choir_singer chef bartender jazz_musician",
    "sixties": "hippie nun priest butler maid judge ringmaster clown magician fortune_teller waiter mafia_boss club_singer opera_singer bishop monk choir_singer chef bartender",
    "seventies": "disco_dancer hippie nun priest judge ringmaster clown magician fortune_teller waiter mafia_boss club_singer opera_singer bishop monk choir_singer chef bartender punk",
    "eighties": "aerobics punk nun priest judge clown magician waiter waitress mafia_boss chef bartender rock_star", "nineties": "skater rapper nun priest judge clown magician waiter waitress mafia_boss chef bartender raver",
    "scifi": "star_crew star_engineer starship_captain space_medic space_pilot space_scout space_marine exo_worker", "cyberpunk": "cyberpunk netrunner corpo ripperdoc infiltrator exo_worker", "steampunk": "steampunk butler maid", "wasteland": "wastelander survivor raider",
    "desert": "bazaar_merchant snake_charmer sultan vizier desert_nomad sheikh belly_dancer", "winter": "polar_explorer skier",
}
OLD_ONLY = frozenset(x for e, t in HOME.items() if e not in ("scifi", "cyberpunk") for x in t.split()) - set(  # not in a street of today
    "nun priest bishop monk butler maid judge ringmaster clown magician circus_strongman fortune_teller waiter waitress chef bartender ballroom_dancer opera_singer club_singer choir_singer widow baker blacksmith beggar skier skater rapper punk raver aerobics rock_star polar_explorer mafia_boss gangster jazz_musician buddhist_monk belly_dancer".split()) | {"victorian", "great_war_soldier", "villager", "servant", "aristocrat", "merchant"}
LATE = frozenset("jazz_musician bartender waitress waiter police_officer reporter secretary business_person office_worker postal_worker construction_worker engineer mechanic security_guard scientist paramedic nurse lawyer street_musician student detective electrician cleaner paramedic army_medic sergeant sniper prison_guard park_ranger burglar politician librarian".split())  # words of the last two centuries
COMMON = frozenset(("baker butcher blacksmith carpenter farmer fisherman gardener merchant shopkeeper miner dock_worker grandmother grandfather housewife beggar servant villager hunter lumberjack tavern_keeper tavern_maid gambler street_thug robber sailor healer teacher "
                    "smuggler postal_worker trapper horse_rider student business_person office_worker secretary reporter tourist taxi_driver homeless musician street_musician photographer actor actress stage_crew model politician detective lawyer hairdresser librarian professor inventor tour_guide explorer nanny refugee mentor").split())  # they wear what everybody wears
SAME = {"late": frozenset("doctor nurse surgeon paramedic police_officer firefighter construction_worker welder mechanic electrician scientist prison_inmate prison_guard soldier army_officer sergeant army_medic airline_pilot flight_attendant security_guard hiker climber skier footballer coach cheerleader basketball_player "  # what they wear today fits the 1970s to 1990s
                          "archaeologist explorer tennis_player cleaner croupier bodyguard engineer lifeguard hazmat_worker zookeeper park_ranger street_gang runner gymnast mime rapper dj".split()), "early": frozenset("archaeologist explorer doctor scientist mechanic welder chef baker butcher croupier bartender cleaner bodyguard mime circus_strongman".split())}  # and the 1920s to 1960s
FUTURE = frozenset(x for e in ("scifi", "cyberpunk", "steampunk", "wasteland") for x in HOME[e].split()) - {"butler", "maid"}
ONCE = frozenset("king queen prince princess judge ringmaster pirate_captain starship_captain tavern_keeper bishop mafia_boss general jester high_priest pharaoh pharaoh_queen sheriff sultan vizier circus_strongman executioner dowager opera_singer club_singer".split())
PEOPLES = {  # where most people of that time and place come from, unless the words say something else
    "medieval": (("european", 1),), "roman": (("italian", 1),), "greek": (("greek", 1),), "egyptian": (("egyptian", 1),), "viking": (("scandinavian", 1),), "japan": (("japanese", 1),), "desert": (("middle eastern", 1),), "steampunk": (("european", 9), ("south asian", 1), ("african", 1)),
    "victorian": (("european", 12), ("african", 1), ("south asian", 1)), "pirate": (("european", 60), ("african", 20), ("latino", 14), ("east asian", 3)), "western": (("european", 62), ("african american", 13), ("mexican", 14), ("native american", 6), ("chinese", 5)),
}
_UP = "chignon low_bun crown_braid messy_bun half_up"
STYLE = {  # hair and beards of a time: women, men, beards. Nobody had a fade before the clippers
    "medieval": ("single_braid double_braids crown_braid low_bun long_straight half_up_braid long_layered side_braid", "bowl messy_medium long_men bedhead shoulder_layers shag", "none none stubble heavy_stubble short full full long"),
    "roman": ("chignon low_bun crown_braid half_up single_braid", "caesar crew textured_crop tapered_curls", "none none none shadow stubble short"), "greek": ("chignon low_bun crown_braid half_up single_braid", "tapered_curls messy_medium caesar crew", "none short short full stubble"),
    "egyptian": ("bob hime long_straight box_braids", "shaved buzz crew bald", "none none none shadow"), "viking": ("single_braid double_braids side_braid half_up_braid crown_braid long_layered", "long_men man_bun top_knot undercut shaved messy_medium", "viking full long short full heavy_stubble"),
    "japan": ("low_bun chignon hime long_straight low_ponytail", "top_knot man_bun low_ponytail crew buzz", "none none none stubble goatee moustache"),
    "victorian": (_UP, "side_part slick_back ivy_league messy_medium crew", "none mutton_chops friendly_chops moustache handlebar chevron full walrus shadow"), "steampunk": (_UP + " long_curly", "side_part slick_back messy_medium quiff", "none mutton_chops handlebar moustache van_dyke chevron"),
    "western": ("low_bun single_braid half_up chignon long_layered side_braid", "long_men messy_medium side_part slick_back bedhead", "stubble heavy_stubble moustache handlebar horseshoe walrus full none"), "pirate": ("long_curly low_bun side_braid messy_bun half_up", "low_ponytail long_men messy_medium shaved bedhead", "none stubble heavy_stubble short full"),
    "twenties": ("bob french_bob low_bun chignon side_swept", "slick_back side_part ivy_league crew", "none none none moustache pencil shadow"), "thirties": ("bob side_swept low_bun chignon big_curls", "slick_back side_part ivy_league crew", "none none none moustache pencil shadow"),
    "forties": ("big_curls chignon low_bun side_swept long_bob", "side_part slick_back crew pompadour ivy_league", "none none none moustache shadow stubble"), "fifties": ("big_curls high_ponytail bob low_bun long_bob", "pompadour slick_back crew side_part flat_top", "none none none shadow"),
    "sixties": ("bob blowout half_up long_fringe high_ponytail pixie", "side_part bowl curtains crew ivy_league", "none none none shadow moustache"), "seventies": ("long_straight long_layered shag big_curls afro curtains", "long_men shag afro messy_medium side_part", "none moustache horseshoe full stubble mutton_chops"),
    "eighties": ("big_curls high_ponytail side_ponytail shag blowout curly_ponytail", "mullet flat_top messy_medium high_top side_part spiky", "none none moustache stubble shadow"), "nineties": ("long_layered bob pixie high_ponytail half_up space_buns box_braids long_straight", "curtains bowl flat_top buzz high_top cornrows", "none none goatee shadow soul_patch stubble"),
}
OLD = frozenset("medieval roman greek egyptian viking japan victorian steampunk western pirate twenties thirties forties".split())
COATS, TOPS, LEGS, GOWNS = "#2c2b2d #3d3128 #39414d #4a3a2c #514b44 #2f3a33 #4b2f2c", "#e6dfce #cfc3a6 #b9a98a #8a8f93 #6d7a84 #7a5c48 #7c3d37 #4f5b46 #43506a", "#3b3a3c #4d4238 #5a5148 #2f3542 #6b6258 #4a4f45", "#5a4a3c #4a5560 #6a3c3c #3f4a38 #7a6a4c #4a3b55 #2f3a4c #6f5a62"
POSES = {"army": "relaxed attention hands_on_hips arms_crossed", "ball": "relaxed hands_clasped one_hand_on_hip present contrapposto", "church": "hands_clasped prayer relaxed", None: "relaxed contrapposto hands_on_hips arms_crossed idle_look walk hands_clasped one_hand_on_hip"}
BUSY = "dock_worker construction_worker farmer servant villager miner sailor merchant shopkeeper cleaner".split()
FANTASY = ("elf", "elf", "dwarf", "halfling", "gnome", "half orc", "orc", "goblin", "tiefling", "catfolk", "foxfolk", "dragonborn")
ALIENS = ("alien", "alien", "android", "cyborg", "robot", "lizardfolk", "insectoid")
MADE = {}  # the themes that were put together here, by name


@functools.lru_cache(maxsize=1)
def _names():
    """What the times are called in an answer"""
    return {k: (d["names"] or [k])[0] for k, d in roles.eras().items()} | {"pirate": "17th and 18th century", "victorian": "19th century", "japan": "old Japan", "roman": "ancient Rome", "greek": "ancient Greece", "egyptian": "ancient Egypt", "viking": "Viking age", "western": "Wild West", "scifi": "far future"}


def _table(t):
    w = t.split()
    return {w[i]: float(w[i + 1]) for i in range(0, len(w), 2)}


def _dressed(role, era):
    """Who this occupation can be in that time: "him", "her", both or nobody"""
    return _own(role, era) or ({"him", "her"} if era and role in COMMON | {"civilian"} and roles.table().get(role) and any(roles.era_look(era, m) for m in (True, False)) else set())


def _own(role, era):
    """Which of "him" and "her" this occupation has clothes of its own for in that time"""
    d = roles.table().get(role)
    if d is None:
        return set()
    usual = {s for s in ("him", "her") if "look" in d or f"look.{s}" in d}
    if era in (None, "modern"):
        return usual if role not in OLD_ONLY | FUTURE else set()
    if role in HOME.get(era, "").split():
        return usual
    then = {s for s in ("him", "her") if f"look@{era}" in d or f"look@{era}.{s}" in d}
    return then or (usual if role in SAME["late" if era in ("seventies", "eighties", "nineties") else "early" if era in ("twenties", "thirties", "forties", "fifties", "sixties") else ""] else set()) if era in ("twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties") else then


def place_in(text):
    """(place, the words that said so), or (None, ""). "train station" wins over "station", what stands last over what stands first: "castle market" is a market"""
    t = re.sub(r"[^a-z0-9é ]+", " ", str(text).lower().replace("_", " "))
    best = None
    for k, (rx, _) in PLACES.items():
        for m in re.finditer(rf"\b(?:{rx})\b", t):
            rank = (k != "street", k != "village" or m.group(0) != "farmers", len(m.group(0).split()), m.start())
            if best is None or rank > best[0]:
                best = (rank, k, m.group(0))
    return best[1:] if best else (None, "")


def folk_in(text):
    """A people or a country in the text: "market in Marrakesh" -> "moroccan", "Japanese village" -> "japanese". None when nothing says it"""
    from . import lexicon, origins

    w = re.findall(r"[a-zé]+", str(text).lower().replace("_", " "))
    where, skip = origins._table("place"), {"western", "roman", "viking", "spartan", "american", "human", "any", "mixed", "black", "white", "bohemian", "old", "nice", "bath", "reading"}
    for n in (3, 2, 1):
        for i in range(len(w) - n + 1):
            t = " ".join(w[i:i + n])
            if t in skip:
                continue
            if t in lexicon.ANCESTRY and lexicon.ANCESTRY[t]:
                return t
            if t in where:
                return where[t]
    return None


def read(text, era=None):
    """"street market in 1890" -> (place, era, folk, beings), or None when neither a place nor a time is known"""
    text = str(text or "")
    found, _ = roles.era_in(f"in {era}" if re.fullmatch(r"\s*\d{4}s?\s*", str(era)) else str(era)) if era not in (None, "") else roles.era_in(text)
    low = text.lower()
    if found is None and re.search(r"\b(?:ancient|antiquity|antique)\b", low):
        found = "roman"
    if found is None and re.search(r"\b(?:futuristic|future|space|galactic|interstellar|alien|aliens|star ?ships?|space ?ships?|space ?ports?|mars|martian|moon ?base|lunar|orbital|sci-?fi)\b", low):
        found = "scifi"
    if found is None:
        found = next((e for e, rx in (("viking", r"vikings?|norse|northmen|longhouse|longship"), ("egyptian", r"pharaohs?|nile|egyptians?"), ("japan", r"samurai|shogun|edo|feudal japan|ninjas?"), ("roman", r"romans?|colosseum|legion"), ("greek", r"spartans?|athens|agora")) if re.search(rf"\b(?:{rx})\b", low)), None)
    if found is None and re.search(r"\b(?:old[- ]time|olden|historical?|19th|industrial revolution|gaslight)\b", low):
        found = "victorian"
    beings = "aliens" if re.search(r"\baliens?\b", low) else "fantasy" if re.search(r"\b(?:fantasy|magical?|elves|elven|dwarven|orcs?|rpg|d ?& ?d|dnd|dungeons and dragons|mixed races?|many races)\b", low) else None
    found = {"fantasy": "medieval", "noir": "forties", "military": None, "modern": None, "georgian": "pirate"}.get(found, found)
    if beings == "fantasy" and found is None:
        found = "medieval"
    (place, said), folk = place_in(text), folk_in(text)
    if found is None and place in ("castle", "tavern") and not re.search(r"\b(?:modern|today|contemporary|bars?|pubs?|(?:night ?)?clubs?|disco|cocktail|hotel|estate|now)\b", low):
        found = "medieval"
    if found is None and re.search(r"\b(?:gold rush|saloon|stagecoach|frontier)\b", low):
        found = "western"
    if folk in ("japanese", "japan") and found == "medieval":
        found = "japan"
    if found == "winter":  # snow is no time
        found = None
        if place in (None, "street"):
            place, said = "mountain", "snow"
    if found == "desert" and place is None:
        place, said = "desert", "desert"
    if place is None and found is None:
        return None
    return place, found, folk, beings, said


def label(scene):
    place, era, folk, beings, said = scene
    return ", ".join(x for x in (f"{folk.title() + ' ' if folk else ''}{said or 'street'}", _names().get(era, "today") if era else "today", {"fantasy": "with fantasy peoples", "aliens": "with aliens"}.get(beings)) if x)


def make(scene):
    """The scene as a theme in the form of hm/people_tables.py THEMES. Returns its name"""
    name = label(scene)
    if name in MADE:
        return name
    place, era, folk, beings, _ = scene
    T, rows = roles.table(), []
    for role, w in _table(PLACES[place or "street"][1]).items():
        have = _dressed(role, era)
        if not have or role not in T or role in LATE and era in ("medieval", "roman", "greek", "egyptian", "viking", "japan", "pirate"):
            continue
        women = 0.0 if "her" not in have else 1.0 if "him" not in have else 1 - T[role]["man"]
        if era in OLD and role in ("soldier", "legionary", "sailor", "dock_worker", "construction_worker", "miner", "police_officer"):
            women = min(women, .06)
        if women in (0.0, 1.0) and T[role]["man"] == 1.0 - women or women not in (0.0, 1.0) or min(w, 6) == w:
            rows.append((w, role, women))
        else:  # clothes for one sex only
            rows.append((w * (.6 if women == 0 else .4), role, women))
    if not any(r == "civilian" for _, r, _ in rows) and era in OLD | {"fifties", "sixties", "seventies", "eighties", "nineties"} and sum(w for w, _, _ in rows) < 60:
        rows.append((30.0, "civilian", .5))
    if len(rows) < 3 and not any(r == "civilian" for _, r, _ in rows):  # nobody of that time belongs there: ordinary people
        rows.append((30.0, "civilian", .5))
    hair = STYLE.get(era)
    out = []
    for w, role, women in rows:
        more = {"job": role, "era": era} | ({"old": 1, "makeup": "bare"} if era in OLD else {}) | ({"once": 1} if role in ONCE else {})
        if role in ("aristocrat", "noble", "flapper", "saloon", "club_singer", "opera_singer", "geisha", "queen", "princess"):
            more.pop("makeup", None)
        if hair:
            more |= {"hair_f": hair[0].split(), "hair_m": hair[1].split(), "beard": hair[2].split()}
        poses = POSES.get(place, POSES[None]).split() + (["carry_box"] if role in BUSY else [])
        out.append((w, T[role]["label"].lower() if role != "civilian" else "passer-by" if (place or "street") in ("street", "market", "station", "airport") else "visitor", women, tuple(T[role]["age"]) if role != "civilian" else (18, 78), {}, more | {"pose": poses, "uniform": 1}))
    MADE[name] = {"words": "", "roles": out, "home": ((folk, 1),) if folk else PEOPLES.get(era), "beings": {"fantasy": FANTASY, "aliens": ALIENS}.get(beings)}
    return name


@functools.lru_cache(maxsize=1)
def _checked():
    """The looks that are uniforms: they keep their colours"""
    from .outfit import looks

    fixed = {"job", "uniform", "police", "hospital", "medic", "soldier", "army", "sport", "costume", "beings", "armor", "armour", "royal", "sci_fi", "cyberpunk"}
    return {k for k, d in looks.table().items() if fixed & set(d.get("tags", ()))}


def dress(r, v, q, given=()):
    """What this occupation of that time wears and looks like: controls for hm/people.py `randomize`. `given`: controls the user has chosen"""
    from . import registry
    from .outfit import library, looks

    role, era, male = q["job"], q.get("era"), v["identity.sex"] >= .5
    seed, race = int(r.integers(2**31)), v.get("fantasy.race", "none")
    fits = ("him" if male else "her") in _own(role, era)
    look = (roles.look(role, era, male, seed, race) if fits else None) or (roles.era_look(era, male, seed) if era else None) or roles.look("civilian", era, male, seed, race)
    out = {"outfit.look": look}
    more = roles.person(role, era, male, seed, race, age=v["identity.age"], african=v.get("identity.african", 0.0))
    for k in ("build", "ethnicity", "identity.age", "outfit.look", "clothes", "fantasy.race"):
        more.pop(k, None)
    if q.get("hair_f") and re.search(r"fade|undercut|hawk|bangs|ponytail" if era in OLD else r"^$", str(more.get("hair", ""))):  # not in that time
        more.pop("hair", None)
    if more:
        base = registry.defaults() | {k: x for k, x in v.items() if k.startswith("identity.")}
        vals, _ = registry.resolve({"params": more}, base=base)
        out |= {k: x for k, x in vals.items() if x != base[k] and not k.startswith("identity.")}
        out["outfit.look"] = look
    wear = looks.table().get(look, {}).get("wear", {})
    if look not in _checked():  # two dock workers do not share one coat
        cat = library.catalogue()
        for s, hues in (("outer", COATS), ("top", TOPS), ("bottom", LEGS), ("one_piece", GOWNS), ("mid", COATS)):
            d = wear.get(s)
            if not d or s not in library.SLOTS or r.random() < .45:
                continue
            m = cat.get(d["item"] if isinstance(d, dict) else d, {}).get("maps") or {}
            if "color" in m and "mask" not in m:  # a photographed cloth cannot be dyed
                continue
            hues = hues.split() if era in OLD else (hues + " #a8b7c4 #c9a86a #9c4a3c #5f7f8c #b7b0a2").split()
            out[f"{library.SLOTS[s][2]}.color"] = hues[int(r.integers(len(hues)))]
    P = registry.params()
    return {k: x for k, x in out.items() if k in P and k not in given}
