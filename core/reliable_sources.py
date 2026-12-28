"""Which pages may prove that a place is linked to a film or a series (storyland-ai-private#140).

Olga, 2026-12-26: "each needs a reliable source". A list of bad sites was not enough: on 2026-12-27
the only page behind the FRIENDS Experience was a personal blog that no such list knows. So the rule is
the other way round. A page counts when its site is

* one of the publishers below, printed under its own name;
* a government, a university or a museum (.gov, .edu, .ac.uk, .museum), whose endings are not for sale;
* the place's own site (friendstheexperience.com for The FRIENDS Experience).

Anything else is no proof, and the stop is left out. A missing publisher costs a stop, never a false one:
add it here when a journey loses a good place (log line ``linked_stop_without_proof``).
"""

import re
from typing import Optional

PUBLISHERS = {
    # Newspapers, magazines, broadcasters
    "nationalgeographic.com": "National Geographic", "nationalgeographic.co.uk": "National Geographic",
    "nytimes.com": "The New York Times", "washingtonpost.com": "The Washington Post", "latimes.com": "Los Angeles Times",
    "wsj.com": "The Wall Street Journal", "theguardian.com": "The Guardian", "bbc.com": "BBC", "bbc.co.uk": "BBC",
    "npr.org": "NPR", "cnn.com": "CNN", "cbsnews.com": "CBS News", "nbcnews.com": "NBC News", "abcnews.go.com": "ABC News",
    "apnews.com": "AP News", "reuters.com": "Reuters", "time.com": "Time", "theatlantic.com": "The Atlantic",
    "newyorker.com": "The New Yorker", "vanityfair.com": "Vanity Fair", "vogue.com": "Vogue", "telegraph.co.uk": "The Telegraph",
    "independent.co.uk": "The Independent", "thetimes.com": "The Times", "ft.com": "Financial Times", "economist.com": "The Economist",
    "irishtimes.com": "The Irish Times", "scotsman.com": "The Scotsman", "japantimes.co.jp": "The Japan Times",
    "smh.com.au": "The Sydney Morning Herald", "abc.net.au": "ABC News (Australia)", "cbc.ca": "CBC", "usatoday.com": "USA Today",
    "ajc.com": "The Atlanta Journal-Constitution", "chicagotribune.com": "Chicago Tribune", "bostonglobe.com": "The Boston Globe",
    "sfgate.com": "SFGATE", "seattletimes.com": "The Seattle Times", "elpais.com": "El País", "lemonde.fr": "Le Monde",
    "repubblica.it": "la Repubblica", "corriere.it": "Corriere della Sera", "spiegel.de": "Der Spiegel", "dw.com": "DW",
    # Film, design, travel, history
    "variety.com": "Variety", "hollywoodreporter.com": "The Hollywood Reporter", "deadline.com": "Deadline",
    "indiewire.com": "IndieWire", "empireonline.com": "Empire", "ew.com": "Entertainment Weekly", "rollingstone.com": "Rolling Stone",
    "criterion.com": "The Criterion Collection", "bfi.org.uk": "BFI", "afi.com": "American Film Institute", "oscars.org": "The Academy",
    "architecturaldigest.com": "Architectural Digest", "dezeen.com": "Dezeen", "dwell.com": "Dwell",
    "cntraveler.com": "Condé Nast Traveler", "travelandleisure.com": "Travel + Leisure", "lonelyplanet.com": "Lonely Planet",
    "timeout.com": "Time Out", "atlasobscura.com": "Atlas Obscura", "smithsonianmag.com": "Smithsonian Magazine",
    "britannica.com": "Britannica", "wikipedia.org": "Wikipedia", "nationaltrust.org.uk": "National Trust",
    "english-heritage.org.uk": "English Heritage", "unesco.org": "UNESCO",
    # Studios
    "warnerbros.com": "Warner Bros.", "wbstudiotour.com": "Warner Bros. Studio Tour", "wbstudiotour.co.uk": "Warner Bros. Studio Tour",
    "universalstudioshollywood.com": "Universal Studios Hollywood", "ghibli.jp": "Studio Ghibli", "ghibli-museum.jp": "Ghibli Museum",
    # Tourist boards, by address: "tourism" or "visit" in a name proves nothing, anyone can register it (Codex on ai#412)
    "visitbritain.com": "VisitBritain", "visitengland.com": "VisitEngland", "visitscotland.com": "VisitScotland", "visitwales.com": "Visit Wales",
    "visitlondon.com": "Visit London", "visitdublin.com": "Visit Dublin", "visitcalifornia.com": "Visit California",
    "visittheusa.com": "Visit The USA", "visitsavannah.com": "Visit Savannah", "discoverlosangeles.com": "Discover Los Angeles",
    "choosechicago.com": "Choose Chicago", "visitseattle.org": "Visit Seattle", "visitnorway.com": "Visit Norway",
    "visitsweden.com": "Visit Sweden", "visitstockholm.com": "Visit Stockholm", "visitdenmark.com": "VisitDenmark",
    "visitcopenhagen.com": "VisitCopenhagen", "visitfinland.com": "Visit Finland", "visiticeland.com": "Visit Iceland",
    "visitberlin.de": "visitBerlin", "wien.info": "Vienna Tourist Board", "austria.info": "Austrian National Tourist Office",
    "myswitzerland.com": "Switzerland Tourism", "holland.com": "Netherlands Board of Tourism", "visitflanders.com": "VISITFLANDERS",
    "visitbruges.be": "Visit Bruges", "spain.info": "Spain.info", "visitportugal.com": "Visit Portugal", "italia.it": "Italia.it",
    "france.fr": "Explore France", "visitgreece.gr": "Visit Greece", "croatia.hr": "Croatian National Tourist Board",
    "newzealand.com": "Tourism New Zealand", "australia.com": "Tourism Australia",
    "exploregeorgia.org": "Explore Georgia", "iloveny.com": "I LOVE NY", "nyctourism.com": "New York City Tourism + Conventions",
    "ireland.com": "Tourism Ireland", "discovernorthernireland.com": "Discover Northern Ireland", "japan.travel": "Japan National Tourism Organization",
    "gotokyo.org": "GO TOKYO", "germany.travel": "German National Tourist Board", "czechtourism.com": "CzechTourism",
    "karlovyvary.cz": "Karlovy Vary",
}

_PUBLIC = re.compile(r"\.(?:gov|edu|museum|gov\.[a-z]{2}|edu\.[a-z]{2}|ac\.[a-z]{2})$")
_SMALL = ("the", "a", "an", "of", "and", "in", "at")


def _own_label(domain: str) -> str:
    """The part of the address that its owner registered: "wbstudiotour" for www.wbstudiotour.co.uk, "blogspot"
    for savannahhistorymuseum.blogspot.com, whose first part anyone could pick."""
    parts = domain.split(".")
    shared = len(parts) > 2 and len(parts[-1]) == 2 and parts[-2] in ("co", "com", "org", "net", "or", "ne", "go", "gov", "ac", "edu")
    return parts[-3 if shared else -2].replace("-", "") if len(parts) > 1 else ""


def _is_site_of(domain: str, name: str, fold) -> bool:
    """Is the address made of the name's own words, all of them? "Time" does not make nytimes.com."""
    words = [w for w in fold(name).split() if w not in _SMALL]
    rest = _own_label(domain) if words else "?"
    for word in sorted(words, key=len, reverse=True):
        rest = rest.replace(word, " ", 1) if word in rest else "?"
    return set(rest.split()) <= set(_SMALL)


def reliable_name(domain: str, place: object, said: object, fold) -> Optional[str]:
    """The name to print beside a link to ``domain``, or None when the site is no proof.

    ``place`` is the stop's name and ``said`` the source's name in the research. A name is printed only
    when it is the site's own; otherwise the site is named as it is. ``fold`` is the caller's text folding.
    """
    for known, name in PUBLISHERS.items():
        if domain == known or domain.endswith("." + known):
            return name
    # "The FRIENDS Experience: The One in New York City" is friendstheexperience.com.
    for own in (place, re.split(r"[:(,–—]", place)[0]) if isinstance(place, str) else ():
        if _is_site_of(domain, own, fold):
            return own.strip()
    if _PUBLIC.search(domain):
        return said.strip() if isinstance(said, str) and said.strip() and _is_site_of(domain, said, fold) else domain
    return None
