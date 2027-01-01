"""Decides without a language model whether a sentence asks for exactly one known thing. A sentence passes only if it
contains one known name, and every other word in it is either neutral or was taught for the same relation, in the same
role, and the name must not look like a part of a longer one. One word it cannot explain is enough to pass it on."""
import re
from collections import defaultdict, namedtuple

PREPOSITIONS = set("as at by for in of on to".split())
NEUTRAL = PREPOSITIONS | set("a an the is are be am do does has have had its it that person project , "
                             "currently now nowadays exactly again actually please".split())
ASK = {w: w for w in "what who where when how why".split()} | {"which": "what", "whom": "who", "whose": "whose"}
OPENERS = re.compile(r"^(?:(?:hey|hi|hello|ok|okay|and|so|please|also) )*(?:(?:can|could|would|will) you )?(?:please )?"
                     r"(?:tell me|remind me(?: of)?|show me|give me|i must know|i want to know|do you (?:know|remember)|i wonder) ")
PHRASES = [(re.compile(a), b) for a, b in [
    (r"\b(what|who|where|when|how)'?s\b", r"\1 is"), (r"n't\b", " not"), (r"\bcannot\b", "can not"), (r"'(?!s\b)", " "),
    (r"\b(what|which) (?:kind|sort|type) of\b", r"\1"), (r"\b(?:these days|right now|at the moment|by the way)\b", "now"),
    (r"\b(\w+)our(ite)?\b", r"\1or\2"), (r"\bfirst name\b", "name"), (r"\bline of work\b", "job"),
    (r"\b(?:city|town|place) of birth\b", "birthplace"), (r"\b(?:date of birth|birth date)\b", "birthday"),
    (r"\bhome town\b", "hometown"), (r"\b(?:needs? to|ha(?:ve|s) to)\b", "must")]]
WORD = re.compile(r"'s\b|[\w@]+(?:-\w+)*|,")
WHAT_IS = re.compile(rf"\b(?:is|are) (?:(?:{'|'.join(PREPOSITIONS)}) )?@ $")
SIGN = r"""[^\w\s"'\u201c\u201d\u2018\u2019\u00ab\u00bb()\[\],.:;?!\u2026-]|(?<!\w)-|-(?!\w)"""  # C++, Atlas #: not punctuation
SUFFIX = re.compile(r"(?<=\w{2})ing$|(?<=\w{3})(?:ed|es|s)$")
# Plain synonyms only: each group is read as its first word. Words that are merely related would cause wrong answers.
SYNONYMS = """job occupation profession career vocation trade|company employer firm business organization organisation
workplace|city town village|live reside dwell|home house residence|birthday birthdate|food dish meal cuisine|like love enjoy
prefer adore|most best|own keep hold possess store|day date|write written code program implement|finish done complete ready
deliver|lead leader manage manager run head boss direct supervise oversee|client customer|order commission|database db
datastore|allergic intolerant|can able"""

# words: {(stem, role)}. last: a preposition at the end or moved to the front. near: the two words on each side of the name
Parsed = namedtuple("Parsed", "ask words last near")


def tokens(text):
    text = " ".join(text.lower().replace("\u2019", "'").split())
    for pattern, to in PHRASES:
        text = pattern.sub(to, text)
    return WORD.findall(text)


def stem(word):
    if not word.endswith("ss"):
        word = re.sub(r"ies$", "y", word) if len(word) > 4 else word
        word = re.sub(r"(?<=\w{2})e$", "", re.sub(r"([b-df-hj-np-tv-z])\1$", r"\1", SUFFIX.sub("", word)))
    return SAME.get(word, word)


SAME = {}
SAME.update({stem(w): stem(group.split()[0]) for group in SYNONYMS.split("|") for w in group.split()})


def parse(words):
    """words: tokens with @ in place of the name. The role says how a word relates to the name: "of" (job of @, @ 's job,
    employs @, @ is employed), "by" (@ works), "now" (is @ eating) or "other" (does the sister of @ work), so that who does
    what to whom is never mixed up. None: not a question about @."""
    line = " ".join(words) + " "
    line = line[opener.end():] if (opener := OPENERS.match(line)) else line
    words = line.split()
    at, first = words.index("@"), next((i for i, w in enumerate(words) if w in ASK), None)
    lead_in = words[:first] if first is not None else []
    if first is None and not opener or "@" not in lead_in and not set(lead_in) <= PREPOSITIONS | {"from", "with"}:
        return None
    if words[:2] == ["@", ","] or words[-2:] == [",", "@"] or not lead_in and WHAT_IS.search(line):
        return None  # spoken to @, or asking what @ is
    be, owned = not {"is", "are", "be"}.isdisjoint(words), words[at + 1:at + 2] == ["'s"] or words[at - 1:at] == ["of"]
    helper, negated, found = not {"do", "does"}.isdisjoint(words[:at]), "", []
    for i, word in enumerate(words):
        main = i > at and word in ("do", "does", "doing", "has", "have")  # a main verb, not a helper
        if word == "not":
            negated = "not "
        elif i != first and word not in ("@", "'s") and (main or word not in NEUTRAL):
            role = "of" if i < at or owned else "by"
            if owned and i > at and (helper and words[i - 2] != "@" or word.endswith("ed")):
                role = "other"
            elif role == "by" and be and re.search("ed$|written$|done$", word):
                role = "of"
            elif role == "by" and be and i == at + 1 and word.endswith("ing"):
                role = "now"
            found.append((negated + (word[:2] if main else stem(word)), role))
            negated = ""
    once = NEUTRAL - {"a", "the", "of"} | {"not"}  # twice in: who is @ 's sister is
    if len(dict(found)) < len(found) or any(words.count(w) > 1 for w in once):  # the client of the customer of @
        return None
    last = words[-1] if words[-1] in PREPOSITIONS - {"by"} else lead_in[0] if lead_in and lead_in[0] in PREPOSITIONS else ""
    far, left, _, right, beyond = ["", "", *words, "", ""][at:at + 5]
    blur = lambda w: w if w in NEUTRAL or w in ("", "can", "able", "must") else "ask" if w in ASK else "word"
    near = far if left in PREPOSITIONS else blur(far), left, right, "" if right == "'s" else blur(beyond)
    return Parsed(ASK[words[first]] if first is not None else "what", frozenset(found), last, near)


def capitals(text, name):
    """Do capital letters show where the name ends? True: yes. False: no, "does ann an live" may be about Ann or Ann An. None: a
    capital word or a sign next to it may belong to it: Ann An, Ann+. The first word of a text always has a capital letter."""
    text, name = " ".join(text.split()), re.escape(name)
    found = re.search(rf"(?:\w\W+(\w+)\W+)?(?<!\w)({name})(?!\w)(?:\W+(\w+))?", text, re.IGNORECASE)
    sign = re.search(rf"(?:{SIGN})\s*{name}(?!\w)|(?<!\w){name}\s*(?:{SIGN})" if found else SIGN, text, re.IGNORECASE)
    before, own, after = found.groups("") if found and not text.isupper() else ("", "", "")
    return None if sign or before[:1].isupper() or after[:1].isupper() else own[:1].isupper()


class Names:
    def __init__(self):
        self.rows, self.longest = defaultdict(set), 1  # one text may mean several nodes: C, C++ and C# read the same

    def add(self, text, row):
        key = tuple(tokens(text))
        self.rows[key].add(row)
        self.longest = max(self.longest, len(key))

    def find(self, words):
        """[(start, end, rows)] of the known names, from the left, longest first."""
        found, i = [], 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 0, -1):
                if rows := self.rows.get(tuple(words[i:i + n])):
                    found.append((i, i + n, rows))
                    i += n - 1
                    break
            i += 1
        return found


class Reflex:
    def __init__(self):
        self.rules, self.taught, self.exact = {}, defaultdict(set), {}  # exact: tokens of a wording -> relation

    def teach(self, relation, wordings):
        """wordings: questions with {0} for the name."""
        for text in wordings:
            parsed = parse(tokens(text.replace("{0}", "@"))) if text.count("{0}") == 1 else None
            if parsed is None or not parsed.words:
                raise ValueError(f"not a question about one {{0}}: {text!r}")
            self.taught[relation].add(parsed)
            self.exact[tuple(tokens(text.replace("{0}", "@")))] = relation

    def match(self, parsed):
        """(relation or None, reason, surprise): surprise is the share of words that no single relation explains."""
        if parsed is None:
            return None, "not a question", 1.0
        best, fits = 1.0, {}
        for relation, taught in self.taught.items():
            odd = parsed.words - {w for t in taught for w in t.words}
            best = min(best, len(odd) / max(len(parsed.words), 1))
            whole = [len(t.words) for t in taught if t.ask == parsed.ask and t.words <= parsed.words
                     and (len(parsed.words) > 1 or t.last == parsed.last)]  # work as, work on: one word is not enough
            if not odd and whole:
                fits[relation] = max(whole)
        top = [r for r, size in fits.items() if size == max(fits.values())]
        if len(top) == 1 and (parsed.ask, parsed.near) in {(t.ask, t.near) for t in self.taught[top[0]]}:  # not "leads of Ann"
            return top[0], "", 0.0
        return None, "could mean several things" if len(top) > 1 else "unknown wording", best
