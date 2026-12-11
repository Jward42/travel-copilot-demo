"""Which codes are real airports, and which words in a message name a country.

`services/planner/data/` holds a filtered copy of the OurAirports data (public domain,
https://ourairports.com/data/): airports with scheduled passenger service and an IATA code,
their ISO 3166-2 region, and the countries they are in. Intake uses it so that a code like ITA
(a country, not an airport) becomes a question before confirmation instead of a failed search
after it, and so that a state or island group ("Hawaii") is settled by an airport inside it.
"""
import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
# OurAirports keywords are mostly phrases like "Canadian airports"; only plain aliases are kept.
AIRPORT_WORDS = re.compile(r"airport|aéroport|aeroport|aeropuert|flughäfen|の空港|공항|机场|аэропорт", re.I)

# ISO alpha-3 -> alpha-2, Unicode CLDR supplemental territory aliases.
# https://github.com/unicode-org/cldr-json/blob/main/cldr-json/cldr-core/supplemental/aliases.json
ISO3 = dict(pair.split(":") for pair in """
AAA:AA ABW:AW AFG:AF AGO:AO AIA:AI ALA:AX ALB:AL AND:AD ARE:AE ARG:AR ARM:AM ASC:AC
ASM:AS ATA:AQ ATF:TF ATG:AG AUS:AU AUT:AT AZE:AZ BDI:BI BEL:BE BEN:BJ BES:BQ BFA:BF
BGD:BD BGR:BG BHR:BH BHS:BS BIH:BA BLM:BL BLR:BY BLZ:BZ BMU:BM BOL:BO BRA:BR BRB:BB
BRN:BN BTN:BT BUR:MM BVT:BV BWA:BW CAF:CF CAN:CA CCK:CC CHE:CH CHL:CL CHN:CN CIV:CI
CMR:CM COD:CD COG:CG COK:CK COL:CO COM:KM CPT:CP CPV:CV CRI:CR CUB:CU CUW:CW CXR:CX
CYM:KY CYP:CY CZE:CZ DDR:DE DEU:DE DGA:DG DJI:DJ DMA:DM DNK:DK DOM:DO DZA:DZ ECU:EC
EGY:EG ERI:ER ESH:EH ESP:ES EST:EE ETH:ET FIN:FI FJI:FJ FLK:FK FRA:FR FRO:FO FSM:FM
FXX:FR GAB:GA GBR:GB GEO:GE GGY:GG GHA:GH GIB:GI GIN:GN GLP:GP GMB:GM GNB:GW GNQ:GQ
GRC:GR GRD:GD GRL:GL GTM:GT GUF:GF GUM:GU GUY:GY HKG:HK HMD:HM HND:HN HRV:HR HTI:HT
HUN:HU IDN:ID IMN:IM IND:IN IOT:IO IRL:IE IRN:IR IRQ:IQ ISL:IS ISR:IL ITA:IT JAM:JM
JEY:JE JOR:JO JPN:JP KAZ:KZ KEN:KE KGZ:KG KHM:KH KIR:KI KNA:KN KOR:KR KWT:KW LAO:LA
LBN:LB LBR:LR LBY:LY LCA:LC LIE:LI LKA:LK LSO:LS LTU:LT LUX:LU LVA:LV MAC:MO MAF:MF
MAR:MA MCO:MC MDA:MD MDG:MG MDV:MV MEX:MX MHL:MH MKD:MK MLI:ML MLT:MT MMR:MM MNE:ME
MNG:MN MNP:MP MOZ:MZ MRT:MR MSR:MS MTQ:MQ MUS:MU MWI:MW MYS:MY MYT:YT NAM:NA NCL:NC
NER:NE NFK:NF NGA:NG NIC:NI NIU:NU NLD:NL NOR:NO NPL:NP NRU:NR NZL:NZ OMN:OM PAK:PK
PAN:PA PCN:PN PER:PE PHL:PH PLW:PW PNG:PG POL:PL PRI:PR PRK:KP PRT:PT PRY:PY PSE:PS
PYF:PF QAT:QA QMM:QM QNN:QN QPP:QP QQQ:QQ QRR:QR QSS:QS QTT:QT QUU:EU QVV:QV QWW:QW
QXX:QX QYY:QY QZZ:QZ REU:RE ROU:RO RUS:RU RWA:RW SAU:SA SDN:SD SEN:SN SGP:SG SGS:GS
SHN:SH SJM:SJ SLB:SB SLE:SL SLV:SV SMR:SM SOM:SO SPM:PM SRB:RS SSD:SS STP:ST SUR:SR
SVK:SK SVN:SI SWE:SE SWZ:SZ SXM:SX SYC:SC SYR:SY TAA:TA TCA:TC TCD:TD TGO:TG THA:TH
TJK:TJ TKL:TK TKM:TM TLS:TL TMP:TL TON:TO TTO:TT TUN:TN TUR:TR TUV:TV TWN:TW TZA:TZ
UGA:UG UKR:UA UMI:UM URY:UY USA:US UZB:UZ VAT:VA VCT:VC VEN:VE VGB:VG VIR:VI VNM:VN
VUT:VU WLF:WF WSM:WS XAA:XA XBB:XB XCC:XC XDD:XD XEE:XE XFF:XF XGG:XG XHH:XH XII:XI
XJJ:XJ XKK:XK XLL:XL XMM:XM XNN:XN XOO:XO XPP:XP XQQ:XQ XRR:XR XSS:XS XTT:XT XUU:XU
XVV:XV XWW:XW XXX:XX XYY:XY XZZ:XZ YEM:YE YMD:YE ZAF:ZA ZAR:CD ZMB:ZM ZWE:ZW ZZZ:ZZ
""".split())


@lru_cache(maxsize=1)
def airports() -> dict[str, dict[str, str]]:
    with open(DATA / "airports.csv", newline="", encoding="utf-8") as f:
        return {row["iata"]: row for row in csv.DictReader(f)}


@lru_cache(maxsize=1)
def _countries() -> tuple[dict[str, str], dict[str, str]]:
    """ISO code -> country name, and a lowercased name or alias -> country name."""
    by_code: dict[str, str] = {}
    by_word: dict[str, str] = {}
    with open(DATA / "countries.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_code[row["code"]] = row["name"]
            for word in [row["name"], *row["keywords"].split(",")]:
                word = word.strip()
                if len(word) >= 4 and not AIRPORT_WORDS.search(word):
                    by_word.setdefault(word.casefold(), row["name"])
    return by_code, by_word


def is_airport(code: str | None) -> bool:
    return bool(code) and code in airports()


def country_of(code: str | None) -> str | None:
    """The country an airport is in, or None for an unknown code."""
    row = airports().get(code or "")
    return _countries()[0].get(row["country"]) if row else None


def is_country(place: str | None) -> bool:
    return bool(place) and place.strip().casefold() in _countries()[1]


def countries_named(text: str) -> list[str]:
    """Countries a message names, in the order they appear ("Boston to Italy" -> ["Italy"])."""
    folded, found = text.casefold(), []
    for word, name in _countries()[1].items():
        match = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", folded)
        if match:
            found.append((match.start(), name))
    return list(dict.fromkeys(name for _, name in sorted(found)))


def city_of(code: str | None) -> str | None:
    row = airports().get(code or "")
    return row["city"] if row else None


def region_of(code: str | None) -> str | None:
    """The ISO 3166-2 region an airport is in ("US-HI"), or None for an unknown code."""
    row = airports().get(code or "")
    return row.get("region") or None if row else None


# Region names a traveler writes as a destination: the 50 US states and the District of Columbia.
# Only full names are matched; "CA", "GA", and "IN" collide with countries or words, and the
# "City, ST" form is settled by intake's state table. Names that are also a country (Georgia) or a
# curated metro (Washington, New York) are left to those rules; the "... state" forms are kept.
# Puerto Rico and Guam are countries in the OurAirports data and follow the country rules.
REGIONS = {name: f"US-{code}" for name, code in {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "florida": "FL", "hawaii": "HI",
    "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY",
    "louisiana": "LA", "maine": "ME", "maryland": "MD", "massachusetts": "MA", "michigan": "MI",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE",
    "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york state": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR",
    "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC", "south dakota": "SD",
    "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA",
    "washington state": "WA", "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
    "district of columbia": "DC",
}.items()}
REGION_ALIASES = {"the hawaiian islands": "US-HI", "hawaiian islands": "US-HI", "the aloha state": "US-HI"}
REGION_NAMES = {code: name.title() for name, code in REGIONS.items()} | {"US-NY": "New York State", "US-WA": "Washington State"}
# A state name followed by these words names a city or another place instead ("Kansas City", "Virginia Beach").
REGION_NOT_FOLLOWED_BY = r"(?!\s+(?:city|beach|springs|falls)\b)"


def is_region(place: str | None) -> bool:
    return region_code(place) is not None


def region_code(place: str | None) -> str | None:
    """The region code a place name means ("Hawaii" -> "US-HI"), or None."""
    key = re.sub(r"^the\s+", "", (place or "").strip().casefold())
    return REGIONS.get(key) or REGION_ALIASES.get(key) or REGION_ALIASES.get("the " + key)


def region_name(code: str | None) -> str | None:
    return REGION_NAMES.get(code or "")


def regions_named(text: str) -> list[str]:
    """Region codes a message names by full name, in order ("SFO to Hawaii" -> ["US-HI"])."""
    folded, found = text.casefold(), []
    for word, code in {**REGIONS, **REGION_ALIASES}.items():
        match = re.search(rf"(?<!\w){re.escape(word)}(?!\w){REGION_NOT_FOLLOWED_BY}", folded)
        if match:
            found.append((match.start(), code))
    return list(dict.fromkeys(code for _, code in sorted(found)))


def region_airports(code: str | None) -> list[str]:
    """A region's large airports (or medium ones when it has no large one), in catalog order."""
    rows = [(iata, row) for iata, row in airports().items() if row.get("region") == code]
    large = [iata for iata, row in rows if row["size"] == "large"]
    return large or [iata for iata, row in rows if row["size"] == "medium"]


# English names supplement catalog municipalities; keep homonyms for country filtering.
ENGLISH_CITIES = {
    "florence": ["FLR"], "venice": ["VCE"], "naples": ["NAP"],
    "cologne": ["CGN"], "milan": ["MXP", "LIN"],
    # Catalog municipalities that name a suburb or the local spelling instead.
    "frankfurt": ["FRA"], "athens": ["ATH"], "delhi": ["DEL"], "marrakech": ["RAK"], "kuala lumpur": ["KUL"],
    "bali": ["DPS"], "denpasar": ["DPS"], "taipei": ["TPE"], "los cabos": ["SJD"], "maui": ["OGG"],
    "krakow": ["KRK"], "santorini": ["JTR"],
}
# Municipality parts that are also everyday words ("somewhere nice", "split the cost") never name a city.
COMMON_WORDS = {"nice", "split", "mobile"}


def _city_key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def _cities() -> dict[str, list[str]]:
    """A lowercased city name -> its large airports, or its medium ones when it has no large one."""
    by_city: dict[str, dict[str, list[str]]] = {}
    for code, row in airports().items():
        if row["size"] not in ("large", "medium"):
            continue
        # "Sydney (Mascot)" is Sydney; "Ingliston, Edinburgh" is also Edinburgh.
        base = row["city"].split(" (")[0]
        for name in dict.fromkeys([row["city"], base, *(part.strip() for part in base.split(","))]):
            key = _city_key(name)
            if len(key) >= 4 and key not in COMMON_WORDS:
                by_city.setdefault(key, {}).setdefault(row["size"], []).append(code)
    cities = {city: sizes.get("large") or sizes["medium"] for city, sizes in by_city.items()}
    for city, codes in ENGLISH_CITIES.items():
        cities[city] = list(dict.fromkeys([*codes, *cities.get(city, [])]))
    return cities


def cities_named(text: str) -> list[tuple[str, list[str]]]:
    """Cities with a major airport that a message names, in order: [("toronto", ["YYZ"])]."""
    folded, found = _city_key(text), []
    for city, codes in _cities().items():
        match = re.search(rf"(?<!\w){re.escape(city)}(?!\w)", folded)
        if match:
            found.append((match.start(), city, codes))
    return [(city, codes) for _, city, codes in sorted(found)]


def major_airports(city: str | None) -> list[str]:
    """A city's large airports (or medium ones when it has no large one); empty for an unknown city."""
    return _cities().get(_city_key((city or "").strip()), [])


def airport_named(place: str | None) -> str | None:
    """The one major airport whose name contains this word or phrase ("Kansai" -> KIX), else None."""
    words = (place or "").strip().casefold()
    if len(words) < 4:
        return None
    pattern = re.compile(rf"(?<!\w){re.escape(words)}(?!\w)")
    found = [code for code, row in airports().items()
             if row["size"] in ("large", "medium") and pattern.search(row["name"].casefold())]
    return found[0] if len(found) == 1 else None


def country_code_name(code: str) -> str | None:
    """The country represented by an ISO-3 code, even when it is also an airport."""
    return _countries()[0].get(ISO3.get(code.upper(), ""))
