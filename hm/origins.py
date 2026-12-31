"""Where somebody probably comes from, when only a name or a place says it: "Yuki Tanaka, 27", "a baker from Lagos".

A guess and nothing more: it is used only while nobody states an ancestry, and the notes always say so. Names that are at home in many places are left out."""
from __future__ import annotations

import functools
import pathlib
import re

FAMILY = {  # ancestry (hm/lexicon.py, ANCESTRY) -> family names
    "japanese": "tanaka sato suzuki takahashi watanabe ito yamamoto nakamura kobayashi kato yoshida yamada sasaki yamaguchi matsumoto inoue kimura hayashi shimizu saito ikeda hashimoto ishikawa ogawa okada fujita kuroda miyamoto kurosawa nakajima fujiwara tokugawa minamoto takeda uesugi hattori kojima aoki endo murakami",
    "chinese": "wang zhang liu chen yang huang zhao zhou xu zhu guo lin luo zheng liang xie tang deng feng peng cao xiao jiang wong cheung leung zhen zhuang tsai hsu",
    "korean": "kim choi jung kang yoon jang seo kwon hwang ahn hong moon baek", "vietnamese": "nguyen tran pham phan huynh duong truong", "thai": "srisai wongsakul chaiyasit saetang", "filipino": "macaraeg dimaculangan pangilinan magsaysay bautista", "indonesian": "suharto wibowo santoso wijaya susanto hidayat",
    "indian": "patel sharma singh kumar gupta reddy iyer nair chopra kapoor mehta joshi desai rao banerjee mukherjee chatterjee agarwal bhatt malhotra verma mishra pillai menon krishnan", "pakistani": "qureshi chaudhry bhutto siddiqui", "bengali": "chowdhury begum akhter",
    "arab": "hassan mohammed muhammad khalil haddad khoury mansour nasser farouk abdullah hamdan alrashid almasri saleh darwish", "iranian": "ahmadi hosseini tehrani shirazi mohammadi karimi rahimi esfahani", "turkish": "yilmaz kaya demir ozturk aydin arslan dogan celik", "israeli": "peretz mizrahi", "ashkenazi": "cohen goldberg rosenberg katz goldstein weinstein",
    "nigerian": "okafor okonkwo adeyemi adebayo chukwu nwosu balogun okoro eze obi afolabi", "ghanaian": "mensah asante owusu boateng appiah osei", "kenyan": "otieno wanjiru kamau mwangi odhiambo njoroge kimani", "ethiopian": "tesfaye bekele abebe tadesse gebre selassie", "south african": "dlamini nkosi mbeki mandela ndlovu khumalo", "senegalese": "diop ndiaye diallo", "congolese": "ilunga mutombo kabila",
    "mexican": "hernandez martinez gonzalez rodriguez sanchez ramirez morales ortiz gutierrez chavez jimenez vargas", "latin american": "garcia lopez perez torres rivera gomez diaz reyes ramos ruiz mendoza castillo vasquez fernandez guerrero medina", "brazilian": "oliveira souza pereira ferreira almeida ribeiro carvalho",
    "italian": "rossi russo ferrari esposito bianchi romano colombo ricci marino gallo conti moretti barbieri corleone lombardi gambino", "russian": "ivanov petrov volkov sokolov popov smirnov kuznetsov romanov orlov morozov ivanova petrova volkova sokolova smirnova romanova", "polish": "kowalski nowak wojcik lewandowski zielinski kaminski kowalska",
    "scandinavian": "larsen hansen johansson andersson nilsson eriksson olsen jensen nielsen lindqvist bergstrom haraldsson svensson", "finnish": "virtanen korhonen nieminen makinen", "german": "muller schmidt schneider fischer hoffmann schulz krause zimmermann baumgartner von_stein", "dutch": "de_vries van_dijk jansen bakker", "french": "dubois moreau lefebvre leroy beaumont delacroix rousseau dupont",
    "irish": "murphy obrien oconnor sullivan byrne doyle gallagher mccarthy oneill flanagan", "scottish": "macleod mackenzie mcgregor macgregor macdonald maclean mctavish", "greek": "papadopoulos nikolaidis stavros pappas", "hawaiian": "kealoha kahananui kamaka", "samoan": "tuiasosopo leota", "maori": "ngata parata",
}
FIRST = {  # -> first names
    "japanese": "yuki sakura hiroshi kenji takeshi haruto naoko aiko keiko yoko haruka hiro hikaru kaori noriko satoshi shinji tomoko yumi akane ryu ryota daichi kazuo michiko", "chinese": "mei xiaoming jing fang xiaomei zhiwei meiling", "korean": "minjun seoyeon sujin hyunwoo eunji jisoo minho jihoon soyeon", "vietnamese": "linh thuy minh",
    "indian": "priya ananya arjun raj rahul amit sanjay vikram deepak pooja anjali aarav rohan kavita lakshmi ravi suresh", "arab": "mohammed omar khalid fatima aisha leila yusuf ibrahim mustafa layla abdul", "iranian": "reza behrouz parisa shirin farhad", "turkish": "mehmet emre elif",
    "nigerian": "chioma ngozi emeka chinedu oluwaseun tunde folake adaeze", "ghanaian": "kwame kofi akosua kwesi", "south african": "thandi sipho zanele themba", "kenyan": "wanjiku kipchoge", "ethiopian": "haile selam",
    "latin american": "alejandro guadalupe miguel carlos diego luis pedro javier mateo esperanza xiomara consuelo", "italian": "giovanni giuseppe luca francesca chiara matteo alessandro vito vincenzo lorenzo", "russian": "dmitri sergei vladimir natasha svetlana nikolai tatiana irina yuri",
    "scandinavian": "bjorn olaf sven lars astrid ingrid freya leif gunnar ragnar sigrid torsten", "german": "klaus hans jurgen heinrich wolfgang greta helga dieter gunther", "irish": "siobhan niamh aoife seamus declan ciaran", "scottish": "angus fergus hamish eilidh", "french": "pierre amelie genevieve jacques francois celine", "greek": "yiannis kostas eleni dimitrios", "polish": "wojciech agnieszka zbigniew", "hawaiian": "leilani kai_nalu", "samoan": "sefa tavita",
}
PLACES = {  # -> countries, regions and cities. Cities where people from everywhere live are left out
    "japanese": "japan tokyo osaka kyoto hokkaido okinawa", "chinese": "china beijing shanghai taiwan hong_kong", "korean": "korea south_korea seoul busan", "vietnamese": "vietnam hanoi saigon", "thai": "thailand bangkok", "filipino": "philippines manila", "indonesian": "indonesia jakarta bali", "malaysian": "malaysia", "cambodian": "cambodia", "mongolian": "mongolia", "tibetan": "tibet", "kazakh": "kazakhstan",
    "indian": "india mumbai delhi bangalore kolkata punjab kerala", "pakistani": "pakistan karachi lahore", "bangladeshi": "bangladesh dhaka", "nepali": "nepal kathmandu", "sri lankan": "sri_lanka colombo", "afghan": "afghanistan kabul", "iranian": "iran tehran persia", "iraqi": "iraq baghdad", "saudi": "saudi_arabia riyadh mecca", "emirati": "dubai abu_dhabi", "yemeni": "yemen", "syrian": "syria damascus aleppo", "lebanese": "lebanon beirut", "jordanian": "jordan amman", "palestinian": "palestine gaza", "israeli": "israel tel_aviv jerusalem", "turkish": "turkey istanbul ankara anatolia",
    "egyptian": "egypt cairo alexandria", "moroccan": "morocco marrakesh casablanca", "algerian": "algeria algiers", "tunisian": "tunisia tunis", "nigerian": "nigeria lagos abuja", "ghanaian": "ghana accra", "senegalese": "senegal dakar", "kenyan": "kenya nairobi", "tanzanian": "tanzania zanzibar", "ugandan": "uganda kampala", "ethiopian": "ethiopia addis_ababa", "somali": "somalia mogadishu", "sudanese": "sudan khartoum", "congolese": "congo kinshasa", "zimbabwean": "zimbabwe harare", "south african": "south_africa soweto",
    "jamaican": "jamaica kingston", "haitian": "haiti", "cuban": "cuba havana", "dominican": "dominican_republic", "puerto rican": "puerto_rico san_juan", "mexican": "mexico oaxaca tijuana guadalajara", "guatemalan": "guatemala", "colombian": "colombia bogota medellin", "venezuelan": "venezuela caracas", "peruvian": "peru lima cusco", "bolivian": "bolivia", "brazilian": "brazil rio rio_de_janeiro sao_paulo", "argentinian": "argentina buenos_aires", "chilean": "chile",
    "russian": "russia moscow siberia st_petersburg", "ukrainian": "ukraine kyiv odessa", "polish": "poland warsaw krakow", "hungarian": "hungary budapest", "romanian": "romania bucharest transylvania", "bulgarian": "bulgaria", "serbian": "serbia belgrade", "czech": "prague", "norwegian": "norway oslo", "swedish": "sweden stockholm", "danish": "denmark copenhagen", "finnish": "finland helsinki lapland", "icelandic": "iceland reykjavik",
    "german": "germany bavaria hamburg", "dutch": "netherlands holland", "french": "france normandy provence", "italian": "italy rome naples sicily venice tuscany milan", "spanish": "spain madrid seville andalusia", "portuguese": "portugal lisbon", "greek": "greece athens crete", "irish": "ireland dublin cork galway", "scottish": "scotland glasgow edinburgh highlands", "welsh": "wales cardiff", "hawaiian": "hawaii", "samoan": "samoa", "fijian": "fiji", "tongan": "tonga",
}

for _k, _v in {
    "austrian": "austria vienna salzburg innsbruck graz tyrol", "swiss": "switzerland zurich geneva basel bern", "belgian": "belgium brussels antwerp ghent bruges", "danish": "denmark copenhagen aarhus", "swedish": "sweden stockholm gothenburg malmo", "norwegian": "norway oslo bergen tromso trondheim",
    "french": "paris marseille lyon bordeaux toulouse nantes strasbourg alsace brittany burgundy versailles corsica quebec monaco", "german": "berlin munich cologne frankfurt dresden leipzig stuttgart nuremberg prussia saxony heidelberg", "dutch": "amsterdam rotterdam utrecht the_hague hague",
    "finnish": "finland helsinki lapland", "icelandic": "iceland reykjavik", "italian": "florence turin bologna genoa pisa verona palermo calabria sardinia lombardy pompeii bari", "spanish": "barcelona valencia bilbao granada toledo catalonia galicia andorra mallorca ibiza", "portuguese": "porto algarve azores madeira",
    "english": "england yorkshire cornwall liverpool manchester birmingham leeds newcastle sheffield bristol oxford cambridge nottingham devon essex kent sussex lancashire norfolk", "scottish": "scotland edinburgh glasgow aberdeen highlands scottish_highlands inverness orkney skye", "irish": "ireland belfast galway cork limerick dublin",
    "welsh": "wales cardiff swansea", "ukrainian": "kiev lviv kharkiv odesa crimea", "russian": "novosibirsk vladivostok kazan leningrad", "belarusian": "belarus minsk", "polish": "gdansk wroclaw lodz poznan lublin", "czech": "prague bohemia moravia brno czechia czech_republic", "slovak": "slovakia bratislava", "hungarian": "debrecen",
    "romanian": "moldova wallachia", "bulgarian": "sofia plovdiv", "croatian": "croatia zagreb dubrovnik", "balkan": "bosnia sarajevo slovenia ljubljana albania tirana kosovo montenegro macedonia skopje", "greek": "athens crete sparta thessaloniki corinth rhodes mykonos santorini",
    "lithuanian": "lithuania vilnius", "latvian": "latvia riga", "estonian": "estonia tallinn", "georgian": "tbilisi", "armenian": "armenia yerevan", "azerbaijani": "azerbaijan baku", "turkish": "turkey istanbul ankara izmir anatolia constantinople", "iranian": "isfahan shiraz persia tabriz mashhad",
    "iraqi": "baghdad mosul basra", "syrian": "aleppo damascus", "lebanese": "beirut", "jordanian": "amman", "israeli": "tel_aviv haifa", "palestinian": "gaza ramallah", "saudi": "riyadh mecca medina jeddah", "emirati": "dubai abu_dhabi united_arab_emirates emirates uae", "arab": "qatar doha oman muscat bahrain", "kuwaiti": "kuwait",
    "yemeni": "sanaa aden", "egyptian": "luxor giza aswan", "libyan": "libya tripoli benghazi", "moroccan": "rabat tangier", "algerian": "oran", "sudanese": "khartoum", "south sudanese": "south_sudan juba", "ethiopian": "addis_ababa", "eritrean": "eritrea asmara", "somali": "mogadishu djibouti",
    "kenyan": "mombasa kisumu", "tanzanian": "dar_es_salaam zanzibar arusha", "ugandan": "kampala", "east african": "rwanda kigali burundi", "nigerian": "kano ibadan", "ghanaian": "kumasi", "west african": "ivory_coast abidjan mali bamako guinea conakry burkina_faso ouagadougou benin togo lome niger niamey sierra_leone freetown liberia monrovia gambia cape_verde",
    "cameroonian": "cameroon yaounde douala", "congolese": "kinshasa brazzaville", "angolan": "angola luanda", "south african": "johannesburg cape_town durban soweto pretoria", "zimbabwean": "harare", "african": "zambia lusaka malawi mozambique maputo botswana namibia madagascar chad gabon lesotho eswatini africa west_africa east_africa",
    "indian": "hyderabad jaipur rajasthan goa varanasi lucknow calcutta bombay new_delhi ahmedabad gujarat", "tamil": "chennai madras tamil_nadu jaffna", "pakistani": "islamabad peshawar", "bhutanese": "bhutan", "bangladeshi": "chittagong", "afghan": "kandahar herat", "kazakh": "almaty astana",
    "uzbek": "uzbekistan samarkand tashkent", "kyrgyz": "kyrgyzstan bishkek", "turkmen": "turkmenistan", "central asian": "tajikistan dushanbe", "chinese": "guangzhou canton chengdu sichuan wuhan shenzhen nanjing manchuria harbin macau chinatown", "taiwanese": "taipei", "korean": "pyongyang incheon daegu jeju north_korea",
    "japanese": "kobe nagoya sapporo fukuoka hiroshima nagasaki nara edo yokohama", "vietnamese": "ho_chi_minh_city da_nang", "thai": "chiang_mai phuket", "cambodian": "phnom_penh", "laotian": "laos vientiane", "burmese": "burma myanmar yangon rangoon", "malaysian": "kuala_lumpur penang borneo", "singaporean": "singapore",
    "indonesian": "jakarta bali java sumatra surabaya", "filipino": "cebu davao quezon_city", "mexican": "mexico_city monterrey cancun chihuahua veracruz juarez yucatan", "honduran": "honduras tegucigalpa", "salvadoran": "el_salvador san_salvador", "central american": "nicaragua managua costa_rica belize",
    "panamanian": "panama", "colombian": "medellin cali cartagena", "venezuelan": "caracas maracaibo", "ecuadorian": "ecuador quito guayaquil", "peruvian": "lima cusco", "bolivian": "la_paz", "chilean": "santiago valparaiso", "argentinian": "buenos_aires patagonia", "uruguayan": "uruguay montevideo",
    "south american": "paraguay asuncion", "brazilian": "rio_de_janeiro sao_paulo bahia brasilia recife rio", "haitian": "port_au_prince", "trinidadian": "trinidad tobago port_of_spain", "barbadian": "barbados", "bahamian": "bahamas nassau", "hawaiian": "honolulu maui oahu", "polynesian": "tahiti", "papuan": "papua_new_guinea",
    "inuit": "greenland nunavut", "south asian": "mauritius", "maldivian": "maldives", "bruneian": "brunei", "guinean": "equatorial_guinea", "maltese": "malta valletta", "cypriot": "cyprus nicosia", "luxembourgish": "luxembourg", "caribbean": "grenada guyana suriname caribbean martinique guadeloupe saint_lucia", "european": "europe", "asian": "asia", "latin american": "latin_america south_america central_america", "middle eastern": "middle_east"}.items():
    PLACES[_k] = f"{PLACES.get(_k, '')} {_v}".strip()
WEST = re.compile(r"(?i)\b(?:london|new york(?: city)?|nyc|brooklyn|manhattan|the bronx|harlem|queens, new york|los angeles|chicago|boston|philadelphia|detroit|seattle|san francisco|las vegas|new orleans|houston|texas|california|florida|ohio|kansas|nevada|oregon|virginia|maryland|michigan|minnesota|iowa|nebraska|oklahoma"
                  r"|arkansas|louisiana|mississippi|alabama|tennessee|kentucky|montana|wyoming|arizona|vermont|alaska|colorado|utah|wisconsin|indiana|illinois|missouri|the (?:usa?|states|midwest|deep south|east coast|west coast)|united states|usa|america|canada|toronto|vancouver|montreal|ottawa|australia|sydney|melbourne"
                  r"|brisbane|new zealand|auckland|britain|united kingdom|the uk)\b")  # people from everywhere live there, in the shares of hear._WEST


@functools.lru_cache(maxsize=1)
def people() -> dict:
    """{first name: (ancestry, 0 woman or 1 man)} of data/words/names.txt"""
    out = {}
    for l in (pathlib.Path(__file__).resolve().parents[1] / "data" / "words" / "names.txt").read_text(encoding="utf8").splitlines():
        if l.strip() and not l.startswith("#"):
            k, *ws = (x.strip() for x in l.split("|"))
            for sex, w in enumerate(ws):
                for n in w.split():
                    out.setdefault(n, (k, sex))
    return out


@functools.lru_cache(maxsize=None)
def _table(which):
    out = {w: k for w, (k, _) in people().items()} if which == "first" else {}
    return out | {w.replace("_", " "): k for k, ws in {"family": FAMILY, "first": FIRST, "place": PLACES}[which].items() for w in ws.split()}


HERS = frozenset("mrs ms miss mlle mme madam madame mademoiselle signora signorina senora senorita frau fraulein lady dame queen princess duchess countess baroness empress tsarina mother sister aunt auntie grandma granny nana mama marchioness".split())
HIS = frozenset("mr mister sir lord duke count baron king prince emperor father brother uncle grandpa papa don monsieur senor signor herr tsar squire".split())
ERA_FOLK = {"egyptian": "egyptian", "japan": "japanese", "roman": "italian", "greek": "greek", "viking": "scandinavian"}  # hm/roles.py, eras


def title_sex(name):
    """0 for "Queen Mab", 1 for "Lord Varn", None when no title says it"""
    from . import words

    w = words._norm(str(name)).split()
    return next((s for x in w[:2] if len(w) > 1 for s, names in ((0.0, HERS), (1.0, HIS)) if x in names), None)


def leading_name(text):
    """"Jean-Luc Moreau, french chef" -> ("Jean-Luc Moreau", "french chef"). Only a first name that people really have, with a capital letter at the very start: the Jean, Rose and
    Olive in it order no clothes and no colours. (None, text) otherwise"""
    from . import lexicon, roles, words

    m = re.match(r"\s*([A-Z][\w'\u2019-]*[a-z](?:\s+(?:(?:de|la|le|du|van|von|der|den|del|di|da|al|el|bin|ibn)\s+)*[A-Z][\w'\u2019.-]*){0,3})\s*(?=[,:(;.\n\u2013\u2014]|-\s|$|(?:is|the|a|an)\s)", text)
    if not m:
        return None, text
    w = [x.strip(".'\u2019") for x in m.group(1).split()]
    first = w[0].split("-")[0].lower()
    known = roles.names().keys() | set(words._species_words())
    if first not in lexicon.NAMES[0] | lexicon.NAMES[1] or first in known and len(w) < 2 or any(words._norm(x) in known and words._norm(x) not in roles.SURNAMES for x in w[1:]):
        return None, text
    return m.group(1).strip(), re.sub(r"^\s*(?:[,:;.\u2013\u2014-]|is\s)\s*", "", text[m.end():]).strip()


# what the end of an unknown surname says: Grimsson, al-Rimal, O'Dowd
_ENDS = ((r"(?:sson|d[o\u00f3]ttir|ssen|qvist|gaard)$", "scandinavian"), (r"(?:^|\s)(?:al-|Al-|bin |ibn |bint )[A-Z]", "arab"), (r"\bO['\u2019][A-Z]", "irish"), (r"\bMa?c[A-Z][a-z]", "scottish"), (r"[a-z](?:ovich|evich|enko|ovsky|evsky|ovskaya|evskaya)$", "russian"),
         (r"[a-z](?:owski|owska|ewski|ewska|wicz|czyk)$", "polish"), (r"[a-z](?:opoulos|opoulou|idis|akis)$", "greek"), (r"[a-z](?:etti|elli|ucci|acci|ellini)$", "italian"), (r"[a-z]oglu$", "turkish"))
_HERS = re.compile(r"(?:[^aeiou\W]a|ia|ea|ua|elle|ette|issa|wen|wyn|wynn|lynn|ynne|hild|hilde)$")
_HIS = re.compile(r"(?:us|dor|gar|ric|rick|rik|mund|ulf|olf|bert|rok|grim|thor|mir|slav|wald|helm|[^kn]o|ok|win)$")
_NO_SOUND = frozenset("luca joshua nikita ezra elisha sasha misha santa dracula gorilla panda cobra mafia alpha beta gamma delta omega sigma zeta ninja yoda bubba koda akira kota sota data extra ultra mega nova terra lava robo turbo echo juno cleo margo calypso "
                      "solo nano dino rhino combo demo photo video hero zero one two three virus lotus focus venus status campus circus genus iris".split())


def sex_of_sound(name):
    """Vexra and Elowen sound like women, Haldor and Brannok like men: 0, 1 or None. For a first name that is in no list, when nothing else says it"""
    from . import roles, words

    w = words._norm(str(name)).split()
    while len(w) > 1 and w[0] in words._TITLES | HERS | HIS:
        w = w[1:]
    if re.search(r"d[o\u00f3]ttir$", str(name).strip()):
        return 0.0
    if not w or len(w[0]) < 4 or not str(name).strip()[:1].isupper() or w[0] in _NO_SOUND or w[0] in roles.names() or w[0] in words._species_words() or w[0] in roles.SURNAMES:
        return 1.0 if re.search(r"[a-z]sson$", str(name).strip()) else None
    return 0.0 if _HERS.search(w[0]) else 1.0 if _HIS.search(w[0]) or re.search(r"[a-z]sson$", str(name).strip()) else None


def of_name(name):
    """'Yuki Tanaka' -> 'japanese', 'Kenji Rodriguez' -> 'half japanese half mexican', 'Sarah Hale' -> None"""
    from . import words

    w = re.sub(r"[^a-z ]+", " ", words._norm(re.sub(r"['\u2019]", "", str(name)))).split()
    while len(w) > 1 and w[0] in words._TITLES | HERS | HIS | {"sensei", "sifu", "grandmaster"}:
        w = w[1:]
    if not w:
        return None
    if len(w) == 1 and w[0] not in _table("first"):  # Master Chen, Dr. Patel
        return _table("family").get(w[0])
    family = next((_table("family")[t] for t in (" ".join(w[-2:]), w[-1]) if len(w) > 1 and t in _table("family")), None)
    if family is None and len(w) > 1 and w[0] in _table("family") and (len(w[1]) < 6 or w[1] in _table("first")) and _table("family")[w[0]] in ("chinese", "korean", "vietnamese"):  # Kim Minjun, Chen Wei
        family = _table("family")[w[0]]
    if family is None:
        family = next((k for rx, k in _ENDS if re.search(rx, str(name).strip())), None)
    first = _table("first").get(w[0])
    near = {frozenset(x) for x in (("mexican", "latin american"), ("brazilian", "latin american"), ("japanese", "chinese"), ("arab", "pakistani"), ("arab", "iranian"), ("indian", "pakistani"), ("indian", "bengali"), ("irish", "scottish"), ("german", "scandinavian"), ("italian", "latin american"))}
    if family and first and family != first and frozenset((family, first)) not in near:
        return f"half {first} half {family}"
    return family or first


# "from Lagos", "born and raised in the slums of Naples", "in rural Vietnam", "queen of Egypt", "a Texas rancher"
_ROAD = r"(?:(?:an?|the|some)\s+(?:(?:small|little|tiny|poor|remote|quiet|old|fishing|mountain|rich)\s+)*(?:village|town|farm|city|island|port|slums?|suburbs?|countryside|jungles?|part|place|ranch)\s+(?:in|near|of|on|outside)\s+)?(?:the\s+)?(?:(?:(?:back\s*)?streets|slums|suburbs|coast|mountains|hills|jungles?|north|south|east|west|shores?|outskirts|heart|middle|countryside|highlands|deserts?|plains|islands?|city)\s+(?:of|in|near)\s+)?(?:(?:the|rural|northern|southern|eastern|western|central|downtown|sunny|snowy|rainy|busy|upstate|inner city|modern[- ]day|present[- ]day|todays?)\s+)*"
_THERE = re.compile(rf"(?i)(?P<way>\b(?:(?:who|that|and|he|she|they)\s+)*(?:(?:is|comes|came|was|hails?|hailing|lives?|living|grew\s+up|grown\s+up|based|working|works|originally|just|born(?:\s+and\s+(?:raised|bred))?|raised|native)\s+)*(?:from|in|near|of)\s+){_ROAD}(?P<place>[a-z][\w'.-]*(?:[ -][a-z][\w'.-]*){{0,3}})")
_AHEAD = re.compile(r"(?i)\b(?P<art>an?|the|some|typical|modern|young|old|rich|poor|tough)\s+(?P<place>new york(?: city)?|brooklyn|manhattan|bronx|harlem|los angeles|chicago|boston|philadelphia|detroit|seattle|san francisco|las vegas|new orleans|houston|texas|california|florida|ohio|kansas|nevada|oregon|virginia|michigan|minnesota|oklahoma|louisiana|mississippi|alabama|tennessee|kentucky|montana"
                    r"|wyoming|arizona|alaska|colorado|utah|miami|hollywood|broadway|london|toronto|sydney|melbourne|tokyo|osaka|seoul|beijing|shanghai|hong kong|bangkok|mumbai|delhi|moscow|berlin|paris|milan|madrid|barcelona|naples|dublin|glasgow|lagos|nairobi|cairo|istanbul|havana)\s+(?=[a-z])")
_NOT_THERE = {"turkey", "china", "jersey", "chile", "java", "bath", "reading", "nice", "cork", "polish", "georgia", "jordan", "chad", "florence", "sofia", "sydney", "india", "virginia", "paris", "porto", "bari", "goa", "aden", "oran", "canton", "madeira", "nara", "essen", "cologne", "burgundy", "champagne", "limerick", "bologna", "galicia", "basel", "wales", "kent", "oxford", "panama", "cali", "medina", "santiago", "lima", "man", "van", "split"}
OF_OLD = {"king", "queen", "prince", "princess", "emperor", "empress", "ruler", "goddess", "god", "warrior", "warriors", "swordsman", "swordswoman", "archer", "gladiator", "senator", "general", "hero", "heroine", "maiden", "noble", "nobleman", "noblewoman", "slave", "soldier", "fighter", "guard", "guards", "soldiers", "priestess", "priest", "clan", "chieftain"}
_ADJ = {"rome": "roman", "sparta": "spartan", "athens": "greek", "crete": "greek", "corinth": "greek", "edo": "japanese"}
_GUESTS = re.compile(r"(?i)\b(?:tourists?|travell?ers?|expats?|missionar(?:y|ies)|explorers?|backpackers?|holiday|vacation|soldiers?|marines?|troops|veterans?|vet|war|ambassador|colonial|journalist|reporter|correspondent|english teacher|aid worker|archa?eologist|american|british|english|german|french|western|foreign(?:er)?)\b")


def placed(text):
    """"a warrior from Japan" -> ("a japanese warrior", None); "a baker from lagos in a red shirt" -> ("a baker in a red shirt", "nigerian"); "a cop from Chicago" -> ("a cop", "west").

    What is the name of a place is no garment and no illness: spain is no stain, sicily not sickly, mali no mail and a cape verdean wears no cape"""
    from . import words

    T, home, text = _table("place"), None, str(text)
    at = 0
    while m := _THERE.search(text, at):
        at = m.start("place")
        way = m.group("way").lower().split()
        w = re.findall(r"[ -]?[\w'.-]+?(?=[ -]|$)", m.group("place"))
        known = None
        for n in range(len(w), 0, -1):
            raw = "".join(w[:n]).rstrip(".")
            p = " ".join(re.sub(r"[-']", " ", raw.lower()).split())
            k = T.get(p) or T.get(words._norm(p)) or ("west" if WEST.fullmatch(p) or p in _WESTERN else None)
            if k and not (p in _NOT_THERE and (raw[:1].islower() or p == "reading") and way[-1] != "from"):
                known = k, p, m.start("place") + len(raw)
                break
        if not known:
            continue
        k, p, end = known
        if (q := re.match(r"\s*,\s*(?:the\s+)?([a-z][\w.]*(?: [a-z][\w.]*){0,2}?)(?=\s*(?:[,.;:]|$))", text[end:], re.I)) and (T.get(q.group(1).lower()) or q.group(1).lower() in _WESTERN or WEST.fullmatch(q.group(1))):  # Paris, France
            end += q.end()
        after = text[end:]
        if re.match(r"(?i)\s+(?!(?:in|on|at|with|and|who|that|wearing|wears|dressed|from|of|for|is|has|has|but|or|aged|a|an|the|he|she|to|during|about|around|now|today|by)\b)[a-z]", after) and way[-1] not in ("from",):  # "in paris fashion"
            continue
        before = text[:m.start()].rstrip()
        last = re.search(r"([\w'-]+)$", before)
        noun = last.group(1).lower() if last else ""
        if way[-1] == "of" and noun not in OF_OLD and not re.search(r"(?i)\b(?:of\s+)", m.group(0)[len(m.group("way")):]) and noun not in ("native", "citizen", "man", "woman", "girl", "boy", "daughter", "son", "people"):
            continue
        if way[-1] == "near" and len(way) < 2:
            continue
        adj = _ADJ.get(p, k)
        if noun in OF_OLD and k != "west" and len(way) == 1 and way[-1] in ("from", "of") and not (noun in ("priest", "guard", "soldier", "soldiers") and p in ("rome", "athens") and noun == "priest"):
            text = before[:last.start()] + adj + " " + noun + after
            text = re.sub(rf"(?i)\ba (?={adj} )" if adj[0] in "aeiou" else rf"(?i)\ban (?={adj} )", "an " if adj[0] in "aeiou" else "a ", text)
            at = last.start() + len(adj)
            continue
        if way[-1] == "in" and len(way) == 1 and _GUESTS.search(text):
            k = None
        home = home or k
        text = before + after
        at = len(before)
    if m := _AHEAD.search(text):
        p = m.group("place").lower()
        home = home or T.get(p) or "west"
        text = text[:m.start("place")] + text[m.end():]
        text = re.sub(r"(?i)\ban? (?=\w)", lambda q: q.group(0) if q.start() != m.start("art") else ("an " if text[q.end():q.end() + 1].lower() in "aeio" else "a "), text)
    return re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s{2,}", " ", text)).strip(), home


_WESTERN = {"uk", "u.k.", "the uk", "us", "u.s.", "usa", "u.s.a.", "the us", "states", "the states", "new jersey", "jersey city", "new mexico", "new hampshire", "north carolina", "south carolina", "north dakota", "south dakota", "west virginia", "rhode island", "massachusetts", "pennsylvania", "connecticut", "delaware", "idaho", "maine", "washington", "washington dc", "georgia", "hawaii", "miami", "dallas",
            "austin", "denver", "phoenix", "atlanta", "baltimore", "pittsburgh", "cleveland", "memphis", "nashville", "san diego", "portland", "salt lake city", "hollywood", "broadway", "queens", "staten island", "midwest", "deep south", "east coast", "west coast", "bayou", "appalachia", "outback", "tasmania", "queensland", "perth", "wellington", "calgary", "alberta", "ontario", "british columbia", "nova scotia", "newfoundland", "yukon", "winnipeg"}


def of_place(text):
    """'a baker from Lagos' -> 'nigerian'"""
    from . import words

    T = _table("place")
    for m in re.finditer(r"\b(?:from|born in|raised in|native of|girl of|boy of)\s+(?:a\s+(?:\w+\s+)?(?:village|town|farm|city)\s+(?:in|near)\s+)?(?:the\s+)?(?:(?:streets|slums|coast|mountains|hills|north|south|east|west|shores|outskirts|heart)\s+of\s+)?(?:the\s+)?([A-Za-z]+(?:\s+[A-Za-z]+){0,2})", str(text)):
        w = words._norm(m.group(1)).split()
        for n in range(len(w), 0, -1):
            if " ".join(w[:n]) in T:
                return T[" ".join(w[:n])]
    return None
