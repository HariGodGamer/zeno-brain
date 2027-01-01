"""Phase 2B-1b: propose, then confirm. For a question in a new wording, a small language model sees the question with X in place of
the name and only chooses which taught fact is asked for, or none. Code checks that choice and asks back: "Do you mean: Where does
Ann live?" Only after a yes does the memory answer. Nothing the model says is ever stored in the memory."""
import json
import re
import time
from collections import defaultdict, namedtuple
from pathlib import Path

from memory import Answer
from memory.reflex import ASK, NEUTRAL, SIGN, parse, stem, tokens

MODEL = Path(__file__).parent / "models" / "Qwen2.5-1.5B-Instruct"
MAX_GB, MAX_CHARS, LETTERS = 4.0, 300, "ABCDEFGHIJKLMOPQRSTUVWXYZ"  # no N: that means none
SURE = 0.5  # the least confidence for a proposal, chosen like the checks on question sets that were used up, never on "third"
YES, NO = {"yes", "y", "yeah", "yep"}, {"no", "n", "nope"}
MINE = set("my mine your yours our ours".split())
LATER = set("will would could might may going longer last next ever never ago yesterday tomorrow before after".split())
SMALL = NEUTRAL | set("""'s i me my we us our you your he him his she her they no so or and but if than then this these those there here
may might must can could should with from into about up out off all any been being did was were will would used before first last next
ever never not until ago""".split())
TITLES = set("""von van der den de del della di da dos das la le el al bin ibn bint ben st saint jr sr junior senior mr mrs ms dr prof sir
lady ii iii iv vi vii viii ix""".split())  # parts of names that are often written in small letters, and roman numbers
FIRST = {*ASK, *"""is are do does did has have had can could will would should may might must was were and but so if or for of in on at by to with
from about""".split()}  # words that may stand before a name at the start of a question: Does Ann ..., but not An Ann ...
OWNS, WORDS = r"^['\u2019]s\b", re.compile(r"\w+(?:['\u2019](?!s\b)\w+)*")
Proposal = namedtuple("Proposal", "question name relation template kind confidence")


class Translator:
    """One conversation. ask(text) takes the next message of the user, and only of the user: never pass text from elsewhere. It answers
    like Memory.ask(), and adds kind "ask": a question back, "Do you mean: Where does Ann live?". If the very next message is a yes, the
    memory answers that question. Any other message ends the proposal: a no, or a new question, which is then answered as usual.
    model: has choose(question, kind, {relation: [wordings]}) -> (relation or None, confidence).
    log: a file that gets one JSON object for every yes and no. It is a hook for a later phase, nothing reads it yet."""

    def __init__(self, memory, model, log=None):
        self.memory, self.model, self.log, self.pending = memory, model, log, None
        self.wordings, self.words, self.asks = defaultdict(list), defaultdict(set), defaultdict(set)
        for words, relation in memory.reflex.exact.items():
            self.wordings[relation].append(" ".join(words).replace("@ 's", "@'s"))
        for relation, taught in memory.reflex.taught.items():
            self.words[relation] = {word.removeprefix("not ") for t in taught for word, _ in t.words}
            self.asks[relation] = {t.ask for t in taught}

    def ask(self, text):
        proposal, self.pending = self.pending, None  # first of all: a proposal lives for one message, whatever that is
        reply = " ".join(text.lower().split()).rstrip(" .!")
        if proposal and reply in YES | NO:
            return self.decide(proposal, reply in YES)
        answer = self.memory.ask(text)
        return answer if answer.kind != "route" or answer.reason.endswith(" is not known") else self.propose(text, answer)

    def decide(self, proposal, yes):
        if self.log and proposal.template:
            line = {"time": time.time(), "template": proposal.template, "kind": proposal.kind, "relation": proposal.relation,
                    "confidence": round(proposal.confidence, 3), "event": "confirmed" if yes else "rejected", "by": "user_direct"}
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        if not yes:
            return Answer("route", None, "not confirmed", None, 1.0)
        answer, what = self.memory.ask(proposal.question), proposal.relation.replace("_", " ")
        if answer.kind != "memory":
            return answer  # forgotten since
        return answer._replace(text=f"{proposal.name}, {what}: {answer.text}",  # says what was confirmed, in case the yes was careless
                               reason="; ".join(filter(None, [f"confirmed as {what}", answer.reason])))

    def propose(self, text, answer):
        """A question back, or the answer of the memory with the reason why there is none."""
        memory, no = self.memory, lambda reason: answer._replace(reason=reason)
        found = memory.subjects.find(tokens(text))
        if len(found) != 1 or len(found[0][2]) > 1:
            return answer
        name = memory.graph.nodes[min(found[0][2])]["text"]
        parts = re.split(rf"(?<!\w){re.escape(name)}(?!\w)", " ".join(text.split()), flags=re.IGNORECASE)
        if len(parts) != 2 or len(text) > MAX_CHARS or "@" in text:
            return no("not a question about one name")
        if self.longer(*parts):
            return no("maybe a longer name")
        words = tokens("@".join(parts))
        question = parse(words) if "@" in words else None
        if question is None or not {*words}.isdisjoint(MINE | LATER):
            return no("not a question about a known fact")
        kind = next((k for r, k in memory.kinds.items() if (name.casefold(), r) in memory.current), None)
        allowed = {r: w for r, w in self.wordings.items() if memory.kinds[r] == kind}
        template, relation, confidence = "", memory.reflex.exact.get(tuple(words)), 1.0  # taught, only the name was unclear
        if not relation and any(self.fits(question, words, r) for r in allowed):
            template = "X".join(parts).strip(" ?.!")
            template = f"{template[:1].upper()}{template[1:]}?"
            relation, confidence = self.model.choose(template, kind, allowed)
        if relation not in allowed or not confidence >= SURE or template and not self.fits(question, words, relation):
            return no("not one taught fact")
        again = allowed[relation][0].replace("@", name)
        again = f"{again[:1].upper()}{again[1:]}?"
        if (known := memory.ask(again)).kind != "memory":
            return known  # never propose what has no answer
        self.pending = Proposal(again, name, relation, template, kind, confidence)
        return Answer("ask", f"Do you mean: {again}", "a new wording" if template else answer.reason, None, 1 - confidence)

    def fits(self, question, words, relation):
        """Code can veto the model, never the other way round."""
        known = lambda word: word in SMALL or word in ASK or stem(word) in self.words[relation]
        return question.ask in self.asks[relation] and all(map(known, self.things(words)))

    @staticmethod
    def things(words):
        """The words that decide what is asked for: after which or what, after "Ann's", in "the ... of Ann", after "does Ann"."""
        at, asked = words.index("@"), [b for a, b in zip(words, words[1:]) if a in ("what", "which") and b != "@"]
        owned = words[at + 2:] if words[at + 1:at + 2] == ["'s"] else words[at + 1:at + 2] if at and words[at - 1] in ("do", "does") else []
        before = words[:at - 1] if at and words[at - 1] in ("of", "for") else []
        return asked + owned + (before[len(before) - before[::-1].index("the"):] if "the" in before else [])

    @staticmethod
    def longer(before, after):
        """Does the text right before or after a name show that it is a part of a longer one? Miller Ann, Ann-Lee, Ann 2, Ann jr, Ann+.
        An unknown word in small letters does not: it may be a verb. So the proposal spells out the name it means."""
        rest = re.sub(OWNS, "", after)
        if re.search(rf"(?:{SIGN})\s*$|\w[^\w\s]$", before) or re.match(rf"\s*(?:{SIGN})|[^\w\s]\w", rest if rest == after else " "):
            return True
        before = re.sub(r"['\u2019]s\b", "", before)  # What's Ann's ...
        normal = any(w[0].islower() for w in WORDS.findall(f"{before} {rest}"))  # not In Title Case, where capitals say nothing
        if before.lower().strip(" \"'([\u201c\u2018") in FIRST:
            before = before.lower()  # Is Ann ..., What's Ann's ...: the first word of a text always has a capital letter
        beside = WORDS.findall(before)[-1:] + (WORDS.findall(after)[:1] if rest == after else [])
        return any(re.search(r"\d", w) or len(w) == 1 and w != "a" or w.lower() in TITLES or normal and w[0].isupper() for w in beside)


EXAMPLES = {  # for the second look: question, is it directly about X, relation. Not from any question set.
    "person": [("Where is X resident?", "yes", "home"), ("How tall is X?", "yes", None), ("What does X earn money with?", "yes", "job"),
               ("What is X's favorite color?", "yes", None), ("Which illness-causing food must X never touch?", "yes", "allergy"),
               ("Which school does X go to?", "yes", None), ("Where did X first see the light of day?", "yes", "birthplace"), ("Who taught X to cook?", "no", None)],
    "project": [("Who steers X?", "yes", "lead"), ("How big is X?", "yes", None), ("Until when must X be ready?", "yes", "deadline"),
                ("Which framework does X need?", "yes", None), ("Who placed the order for X?", "yes", "client"), ("When was X started?", "no", None),
                ("On which port can X be reached?", "yes", "port"), ("Who wrote the manual of X?", "no", None)]}


class Qwen:
    """Chooses a relation in two looks at the question, with different examples and the list of facts in opposite orders, and
    averages them. The instructions are kept as key-value caches, and instead of writing text the model is asked how likely each allowed
    answer is. So it writes 0 tokens and cannot say anything else."""

    def __init__(self, path=MODEL, max_gb=MAX_GB):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.caches = torch, {}
        torch.cuda.set_per_process_memory_fraction(max_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)  # more is an error
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        if {p.dtype for p in self.model.parameters()} != {torch.bfloat16}:
            raise RuntimeError("the weights must be bfloat16")
        self.yes, self.no, *self.letters = (self.ids(f" {x}")[0] for x in ("yes", "no", *LETTERS, "N"))
        self.end, self.last = self.ids("<|im_end|>\n<|im_start|>assistant\ndirect_subject:"), self.ids(" yes, letter:")

    def ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    @staticmethod
    def instructions(kind, allowed, relations, second):
        letter = dict(zip(relations, LETTERS)) | {None: "N"}
        facts = "\n".join(f"{letter[r]}. {r.replace('_', ' ')}: {' / '.join(w.replace('@', 'X') + '?' for w in allowed[r][:3])}" for r in relations)
        examples = [("Where does X's brother live?", "no", None), ("How tall is X?", "yes", None)]
        examples += EXAMPLES.get(kind, []) if second else [(allowed[relations[0]][-1].replace("@", "X") + "?", "yes", relations[0])]
        return (f"You sort questions about X, a {kind or 'name'}. These are the only facts stored about X:\n{facts}\nN. none of them\n\n"
                "First decide direct_subject: yes only if the question asks for a fact of X itself as it is today. No if it asks about "
                "somebody or something else, such as the sister, boss, company, pet or client of X, or about another time, a reason, "
                "a wish, or what others do.\nThen give the letter of the fact whose value is the complete answer to the question. If the "
                "answer is not exactly one of these facts, the letter is N.\n\nExamples:\n"
                + "\n".join(f"{text} -> direct_subject: {yes}, letter: {letter[r]}" for text, yes, r in examples if r in letter))

    def look(self, question, kind, allowed, second):
        """{relation: likelihood of direct_subject: yes, times the likelihood of its letter after that}"""
        torch, relations = self.torch, list(allowed)[::-1 if second else 1]
        system = self.instructions(kind, allowed, relations, second)
        cache = self.caches.pop(system, None)  # put back only if all goes well
        if cache is None:
            ids = self.ids(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n")
            cache = self.model(torch.tensor([ids], device="cuda"), use_cache=True, logits_to_keep=1).cache
        tail = self.ids(question.replace("<|", "< |")) + self.end + self.last
        out = self.model(torch.tensor([tail], device="cuda"), cache=cache, use_cache=True, logits_to_keep=len(self.last) + 1)
        first, letter = out.logits[0, [0, -1]].float().softmax(-1)
        cache.crop(-len(tail))
        self.caches[system] = cache
        direct = first[self.yes] / (first[self.yes] + first[self.no])
        return dict(zip(relations, (direct * letter[self.letters[:len(relations)]]).tolist()))

    def choose(self, question, kind, allowed):
        """(relation, confidence): the most likely relation, by the geometric mean of both looks."""
        if len(allowed) > len(LETTERS):
            raise ValueError(f"at most {len(LETTERS)} relations of one kind")
        with self.torch.inference_mode():
            one, two = (self.look(question, kind, allowed, second) for second in (False, True))
        best = max(allowed, key=lambda r: one[r] * two[r])
        return best, (one[best] * two[best]) ** 0.5
