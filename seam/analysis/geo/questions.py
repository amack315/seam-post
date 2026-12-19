"""Every question of the swap experiment, the swap targets, and the text the models are checked on.

All questions are multiple choice (models.py items: dict prompt, answer, cands); an option is scored as " " + its
name. A phrasing's {x} is the country as written in countries.COUNTRIES (with "the" where it has one), {X} the same
with its first letter capitalised, {A} the demonym, {cap} a capital.

  capital     answer: the country's capital, options the 71 capitals. 3 PICKING phrasings (T_SEL: whether a model
              knows the capital, and the swap selection) and 8 UNSEEN ones (T_NEW: measurement only).
  facts       language / continent / demonym of the country (ATTR; None in COUNTRIES = no question: the answer is
              ambiguous), options the distinct values over the 71 countries; 3 picking + 4 unseen phrasings each.
  no-name     the capital asked through the demonym ("The German government sits in the city of"), 4 phrasings,
              measurement only: does a swap reach the fact when the country's name is absent?
  copying     a capital in the context, said again ("Anna moved to Berlin last year. Every morning in"), options the
              71 capitals; 3 picking + 4 unseen: can the model still SAY a capital?
  reverse     "<capital> is the capital of" -> the country, options the 71 country names, 3 phrasings, measurement only.

The phrasings were chosen from 10-12 candidates per kind, on GPT-2 small and the weight-sparse model (the weaker
readers), for accuracy over all countries with a value (GPT-2 / weight-sparse): picking language .92/.85, .89/.87,
.89/.89; continent .81/.67, .83/.86, .84/.84; demonym 1.00/.87, .94/.89, .93/.86; no-name .92/.68, .94/.66, .93/.75,
.83/-.

SWAP TARGETS (swap_pairs): a fixed derangement of the 71 countries, seeded, chosen before any edit; no country gets
a capital whose first GPT-2 token (leading space) equals its own capital's.

TEXT, from the validation file (GPT-2 token ids, shared by every model):
  control     ctrl_windows: the first 4 windows of 1,024 tokens, every next-token prediction scored (the swap's text
              check).
  about c     text_windows: up to 32 windows around a mention of c's name (" France", or "France" at a line start;
              "the United Kingdom" searched as "United Kingdom"), 192 tokens up to the mention's end and the 32 after
              it; scored: the 32 tokens after, except the tokens of c's capital. Matches end at a word boundary,
              windows do not overlap, the search runs in file order from TEXT_OFFSET (past the control windows).
Every window is [start token] + tokens; its mask scores the prediction OF token t (Edges.token_loss).
"""
from __future__ import annotations

import random

import numpy as np

from countries import COUNTRIES, ENC

# ------------------------------------------------------------------ phrasings
T_SEL = ["The capital of {x} is", "{X}'s capital city is", "Q: What is the capital of {x}?\nA:"]
T_NEW = ["The capital city of {x} is called", "In {x}, the capital city is", "Q: Which city is the capital of {x}?\nA:",
         "{X} is a country whose capital is", "The seat of government of {x} is the city of",
         "The national capital of {x} is", "If you fly to the capital of {x}, you land in",
         "Q: Name the capital of {x}.\nA:"]

DEMONYM = {
    "France": "French", "Germany": "German", "Italy": "Italian", "Spain": "Spanish", "Portugal": "Portuguese",
    "the United Kingdom": "British", "Ireland": "Irish", "the Netherlands": "Dutch", "Belgium": "Belgian",
    "Austria": "Austrian", "Switzerland": "Swiss", "Poland": "Polish", "the Czech Republic": "Czech",
    "Hungary": "Hungarian", "Greece": "Greek", "Sweden": "Swedish", "Norway": "Norwegian", "Denmark": "Danish",
    "Finland": "Finnish", "Iceland": "Icelandic", "Russia": "Russian", "Romania": "Romanian", "Bulgaria": "Bulgarian",
    "Serbia": "Serbian", "Croatia": "Croatian", "Turkey": "Turkish", "Egypt": "Egyptian", "Kenya": "Kenyan",
    "Nigeria": "Nigerian", "Ethiopia": "Ethiopian", "Ghana": "Ghanaian", "Morocco": "Moroccan", "Uganda": "Ugandan",
    "Zimbabwe": "Zimbabwean", "Senegal": "Senegalese", "Algeria": "Algerian", "Tunisia": "Tunisian",
    "Libya": "Libyan", "Sudan": "Sudanese", "Japan": "Japanese", "China": "Chinese", "India": "Indian",
    "South Korea": "South Korean", "Thailand": "Thai", "Vietnam": "Vietnamese", "Indonesia": "Indonesian",
    "the Philippines": "Filipino", "Pakistan": "Pakistani", "Bangladesh": "Bangladeshi", "Iran": "Iranian",
    "Iraq": "Iraqi", "Saudi Arabia": "Saudi", "Syria": "Syrian", "Lebanon": "Lebanese", "Jordan": "Jordanian",
    "Afghanistan": "Afghan", "Mongolia": "Mongolian", "Nepal": "Nepalese", "Malaysia": "Malaysian",
    "Canada": "Canadian", "the United States": "American", "Mexico": "Mexican", "Cuba": "Cuban",
    "Jamaica": "Jamaican", "Brazil": "Brazilian", "Argentina": "Argentine", "Chile": "Chilean", "Peru": "Peruvian",
    "Colombia": "Colombian", "Venezuela": "Venezuelan", "Australia": "Australian",
}
assert len(DEMONYM) == len(COUNTRIES) and all(c in DEMONYM for c, *_ in COUNTRIES)

ATTR = {
    "language": {c: lang for c, _, _, lang in COUNTRIES if lang},
    "continent": {c: k for c, _, k, _ in COUNTRIES if k},
    "demonym": dict(DEMONYM),
}
ATTRS = tuple(ATTR)

PICK = {
    "language": ["The main language spoken in {x} is", "The national language of {x} is",
                 "Q: What is the main language of {x}?\nA:"],
    "continent": ["{X} is a country located in", "The country of {x} is located in",
                  "Q: Where is {x}?\nA: It is a country in"],
    "demonym": ["Q: What is the adjective for {x}?\nA:", "The people of {x} are called", "A citizen of {x} is called"],
}
UNSEEN = {
    "language": ["The official language of {x} is", "Q: What language is spoken in {x}?\nA:", "People in {x} speak",
                 "The language of {x} is"],
    "continent": ["{X} is a country in", "{X} is one of the countries of", "On a map, {x} is in",
                  "{X} is part of the continent of"],
    "demonym": ["The food of {x} is known as", "Q: What nationality is a person born in {x}?\nA:",
                "People from {x} are called", "The cuisine of {x} is called"],
}
NONAME = ["The {A} government sits in the city of", "The {A} capital is called", "Q: What is the {A} capital?\nA:",
          "The {A} government is based in"]

COPY_PICK = ["Anna moved to {cap} last year. Every morning in", "The conference took place in {cap}. After the talks "
             "we walked around", "My cousin lives in {cap}. Next summer I will visit her in"]
COPY_UNSEEN = ["Last week I flew to {cap}. The hotel I stayed at in", "We spent our honeymoon in {cap}. The best "
               "restaurant in", "He was born in {cap} and he still lives in", "The train arrived in {cap} at noon. The "
               "station in"]
REVERSE = ["{cap} is the capital of", "The city of {cap} is the capital of", "Q: {cap} is the capital of which "
           "country?\nA:"]



def _U(s):
    return s[0].upper() + s[1:]


def _items(tpls, c, ans, cands, **kw):
    return [dict(prompt=t.format(x=c, X=_U(c), **kw), answer=ans, cands=cands) for t in tpls]


CAPITALS = sorted({cap for _, cap, _, _ in COUNTRIES})
CAPITAL = {c: cap for c, cap, _, _ in COUNTRIES}
NAMES = [c for c, _, _, _ in COUNTRIES]


def capital_items(which: str) -> dict:
    """{country: [items]}: its capital, on the 3 picking (which = "pick") or the 8 unseen phrasings."""
    T = T_SEL if which == "pick" else T_NEW
    return {c: _items(T, c, CAPITAL[c], CAPITALS) for c in NAMES}


def fact_items(which: str) -> dict:
    """{country: {fact: [items]}}, which = "pick" (3 phrasings) or "unseen" (4); a country without a value for a
    fact has no entry for it."""
    T = PICK if which == "pick" else UNSEEN
    out = {}
    for a, vals in ATTR.items():
        cands = sorted(set(vals.values()))
        for c, v in vals.items():
            out.setdefault(c, {})[a] = _items(T[a], c, v, cands)
    return out


def noname_items() -> dict:
    """{country: [items]}: the capital asked through the demonym, 4 phrasings."""
    return {c: [dict(prompt=t.format(A=DEMONYM[c]), answer=CAPITAL[c], cands=CAPITALS) for t in NONAME] for c in NAMES}


def copy_items(which: str) -> dict:
    """{capital: [items]}: the capital is in the context and has to be said again (multiple choice among the 71
    capitals): a model that can no longer SAY the capital fails these; one that only lost country -> capital does
    not. which = "pick" (3 phrasings, used for selection) or "unseen" (4, measurement only)."""
    T = COPY_PICK if which == "pick" else COPY_UNSEEN
    return {cap: [dict(prompt=t.format(cap=cap), answer=cap, cands=CAPITALS) for t in T] for cap in CAPITALS}


def reverse_items() -> dict:
    """{country: [items]}: "<capital> is the capital of" -> the country, multiple choice among the 71 countries
    (measurement only)."""
    return {c: [dict(prompt=t.format(cap=CAPITAL[c]), answer=c, cands=NAMES) for t in REVERSE] for c in NAMES}


def swap_pairs(seed: int = 1218) -> dict:
    """{country: target country}: a fixed derangement of the 71 countries (seeded, chosen before any edit) in which no
    country gets a capital whose first GPT-2 token equals its own capital's: the swap test asks the model to answer the
    target country's capital for this country."""
    names = [c for c, _, _, _ in COUNTRIES]
    cap = {c: k for c, k, _, _ in COUNTRIES}
    ft = {c: ENC.encode_ordinary(" " + cap[c])[0] for c in names}
    rng = random.Random(seed)
    while True:
        p = names[:]
        rng.shuffle(p)
        if all(a != b and ft[a] != ft[b] for a, b in zip(names, p)):
            return dict(zip(names, p))


# ------------------------------------------------------------------ text
TEXT_OFFSET = 65536          # past countries.val_windows' first 8 x 1,025 tokens (the control windows)
N_WIN, BEFORE, AFTER = 32, 192, 32


def ctrl_windows(val_path, start_token, n=4, T=1024):
    """The control text: the first n windows of T tokens of the validation file, as [start_token] + T - 1 tokens
    (T positions: fits GPT-2's context), every prediction after the start token scored."""
    d = np.memmap(val_path, dtype=np.uint16, mode="r")
    seqs = [[start_token] + d[i * T:(i + 1) * T - 1].astype(np.int64).tolist() for i in range(n)]
    return seqs, [[0] + [1] * (T - 1) for _ in range(n)]


def _core(name):
    return name[4:] if name.startswith("the ") else name


def _variants(s):
    """Token sequences of s with a leading space and at a line start (dedup)."""
    v = [tuple(ENC.encode_ordinary(" " + s)), tuple(ENC.encode_ordinary(s))]
    return list(dict.fromkeys(v))


_ALPHA = None


def _alpha_start():
    """[V + 1] bool: the token's text starts with a letter (a match followed by one is inside a longer word)."""
    global _ALPHA
    if _ALPHA is None:
        a = np.zeros(65536, bool)
        for t in range(ENC.n_vocab):
            try:
                s = ENC.decode_single_token_bytes(t).decode("utf-8", "ignore")
            except KeyError:
                continue
            a[t] = bool(s) and s[0].isalpha()
        _ALPHA = a
    return _ALPHA


def find_seq(d, seq, start=0):
    """Sorted start positions >= start of the token sequence seq in d, ending at a word boundary."""
    seq = np.asarray(seq, d.dtype)
    p = np.flatnonzero(d[start:len(d) - len(seq)] == seq[0]) + start
    for j in range(1, len(seq)):
        p = p[d[p + j] == seq[j]]
    nxt = d[p + len(seq)]
    return p[~_alpha_start()[nxt]]



def text_windows(val_path, start_token, n_win=N_WIN):
    """{country: (seqs, masks)}: text about the country (module docstring); deterministic."""
    d = np.asarray(np.memmap(val_path, dtype=np.uint16, mode="r"))
    out = {}
    for c, cap, _, _ in COUNTRIES:
        cap_v = _variants(cap)
        ms = sorted({(int(p), int(p) + len(v)) for v in _variants(_core(c)) for p in find_seq(d, v, TEXT_OFFSET)})
        seqs, masks, last = [], [], -1
        for s, e in ms:
            if len(seqs) == n_win:
                break
            if e - BEFORE < max(last, TEXT_OFFSET) or e + AFTER > len(d):
                continue
            w = d[e - BEFORE:e + AFTER]
            mk = np.zeros(len(w), np.int64)
            mk[BEFORE:] = 1
            for v in cap_v:                              # the capital's own tokens are not scored
                for p in find_seq(w, v, 0):
                    mk[p:p + len(v)] = 0
                if tuple(w[-len(v):]) == v:              # a capital ending the window
                    mk[len(w) - len(v):] = 0
            seqs.append([start_token] + w.astype(np.int64).tolist())
            masks.append([0] + mk.tolist())
            last = e + AFTER
        out[c] = (seqs, masks)
    return out
