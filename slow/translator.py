"""Phase 2B-1: understands new wordings of questions the memory was taught. A small language model sees the question with X in
place of the name and only chooses which taught fact is asked for, or none. Code checks that choice, asks the memory again in a
taught wording, and the memory answers or refuses as always. Nothing the model says is ever stored in the memory."""
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from memory import Answer
from memory.reflex import ASK, NEUTRAL, OPENERS, PREPOSITIONS, capitals, parse, stem, tokens

MODEL = Path(__file__).parent / "models" / "Qwen2.5-1.5B-Instruct"
MAX_GB, MAX_CHARS, LETTERS = 4.0, 300, "ABCDEFGHIJKLMOPQRSTUVWXYZ"  # no N: that means none
SURE = 0.5  # the least confidence that is good enough, chosen on the tuning questions and generated tricks, never on the final ones
OTHER_TIME = set("did was were will would should used before first last next ever never not until ago".split())
WEAK = {stem("can"), stem("with"), "ha"}  # taught words that say nothing about which fact is meant
SMALL = NEUTRAL | OTHER_TIME | set("'s i me my we us our you your he him his she her they no so or and but if than then this these those "
                                   "there here may might must can could with from into about up out off all any been being".split())


QUIET = {stem(w) for w in SMALL}


class Translator:
    """ask() answers like Memory.ask(), and adds kind "ask": the text is a question back, "Do you mean Ann?". After a yes, call
    ask(text, sure=True). model: has choose(question, kind, {relation: [wordings]}) -> (relation or None, confidence).
    log: a file for new wordings that were understood, one JSON object per line. Nothing reads it yet."""

    def __init__(self, memory, model, log=None):
        self.memory, self.model, self.log, self.logged = memory, model, log, set()
        self.wordings, self.words, self.roles, self.asks, self.lasts = defaultdict(list), *(defaultdict(set) for _ in range(4))
        for words, relation in memory.reflex.exact.items():
            self.wordings[relation].append(" ".join(words).replace("@ 's", "@'s"))
        self.near = {self.around(words) for words in memory.reflex.exact}
        for relation, taught in memory.reflex.taught.items():
            self.roles[relation] = {(word.removeprefix("not "), role) for t in taught for word, role in t.words}
            self.words[relation] = {word for word, _ in self.roles[relation]}
            self.asks[relation], self.lasts[relation] = {t.ask for t in taught}, {t.last for t in taught} | {""}

    @staticmethod
    def around(words):
        """The three words before the name and the two after it. Openers such as "tell me" do not count."""
        line = OPENERS.sub("", " ".join(words) + " ").split()
        at, padded = line.index("@") + 3, ["", "", "", *line, "", ""]
        return *padded[at - 3:at], *padded[at + 1:at + 3]

    def crowded(self, words):
        """Is there a small word next to the name that no taught wording has there? It may belong to the name: does Ann an live."""
        if words[1:2] == ["@"] and words[0] not in ASK and words[0] not in SMALL:
            return True  # Miller Ann lives where: the first word of a text always has a capital letter
        (first, far, left, right, beyond), near = self.around(words), self.near
        blur = lambda w: w if w in SMALL or not w else "ask" if w in ASK else "word"
        before, after = {w[2] for w in near}, {stem(w[3]) for w in near}
        if (blur(left), blur(right)) not in {(blur(w[2]), blur(w[3])) for w in near} or {words[0], words[-1]} <= PREPOSITIONS:
            return True  # the second case: for which client is Ann on
        if left in SMALL and (far, left) not in {w[1:3] for w in near}:  # which firm employs of Ann, what triggers is Ann's allergy
            if far in SMALL or (far, right) in {w[2:4] for w in near} or left in PREPOSITIONS and (first == "who" or far in before) or not far:
                return True
        if right in NEUTRAL and (right, beyond) not in {w[3:] for w in near if beyond or w[2] == left}:  # where is Ann for based, who employs Ann has
            if not beyond or right in PREPOSITIONS or beyond in SMALL or stem(beyond) in after or (left, beyond) in {w[2:4] for w in near}:
                return True
        return left in SMALL and right.endswith("s") and stem(right) in after and (left, right) not in {w[2:4] for w in near}  # does Ann lives

    def ask(self, text, sure=False):
        memory, answer = self.memory, self.memory.ask(text)
        found = memory.subjects.find(tokens(text))
        if answer.kind != "route" or answer.reason.endswith(" is not known") or len(found) != 1 or len(found[0][2]) > 1:
            return answer
        name = memory.graph.nodes[min(found[0][2])]["text"]
        parts = re.split(rf"(?<!\w){re.escape(name)}(?!\w)", " ".join(text.split()), flags=re.IGNORECASE)
        words = tokens("@".join(parts))
        question = parse(words) if len(parts) == 2 and len(text) <= MAX_CHARS and "@" not in text and "@" in words else None
        if question is None:
            return answer._replace(reason="not a question about a known name")
        kind = next(k for r, k in memory.kinds.items() if (name.casefold(), r) in memory.current)
        allowed = {r: w for r, w in self.wordings.items() if memory.kinds[r] == kind}
        if not any(self.fits(question, words, r) for r in allowed):
            return answer._replace(reason="not one taught fact")
        if sure:  # the owner of the name was confirmed, so write it as it should be
            text = f"{parts[0].lower()}{name}{parts[1].lower()}"
            if (again := memory.ask(text)).kind != "route" or again.reason.endswith(" is not known"):
                return again
        elif not capitals(text, name) or self.crowded(words):
            return Answer("ask", f"Do you mean {name}?", answer.reason, None, answer.surprise)
        masked = "X".join(parts).strip(" ?.!")
        masked = f"{masked[:1].upper()}{masked[1:]}?"
        relation, confidence = self.model.choose(masked, kind, allowed)
        if relation not in allowed or not confidence >= SURE or not self.fits(question, words, relation):
            return answer._replace(reason="not one taught fact", surprise=1.0)
        self.candidate(masked, relation, confidence)
        answer = memory.ask(allowed[relation][0].replace("@", name))
        return answer._replace(reason="; ".join(filter(None, [f"understood as {relation}", answer.reason])), surprise=1 - confidence)

    def fits(self, question, words, relation):
        """Code can veto the model, never the other way round. Everything here only makes the translator say less."""
        taught, roles = self.words[relation], {(word.removeprefix("not "), role) for word, role in question.words}
        stems = {word for word, _ in roles}
        known = stems & taught - WEAK
        return (not (known and stems - taught - QUIET)  # who wants to lead Atlas, Ann asked what I do for a living
                and all((w, role) in self.roles[relation] for w, role in roles if w in known)  # who works for Ann
                and not stems & (set().union(*self.words.values()) - taught - WEAK)  # Ann's sister + live: two facts in one question
                and question.ask in self.asks[relation]  # who forgot Ann's birthday
                and question.last in self.lasts[relation]  # what is Atlas a database for
                and not {stem(w) for w in words if w in OTHER_TIME} - taught  # where did Ann live
                and all(w in SMALL or w in ASK or stem(w) in taught for w in self.things(words)))  # Ann's favorite movie, which cache

    @staticmethod
    def things(words):
        """The words that decide what is asked for: after which or what, after "Ann's", in "the ... of Ann", after "does Ann"."""
        at, asked = words.index("@"), [b for a, b in zip(words, words[1:]) if a in ("what", "which") and b != "@"]
        owned = words[at + 2:] if words[at + 1:at + 2] == ["'s"] else words[at + 1:at + 2] if at and words[at - 1] in ("do", "does") else []
        before = words[:at - 1] if at and words[at - 1] in ("of", "for") else []
        return asked + owned + (before[len(before) - before[::-1].index("the"):] if "the" in before else [])

    def candidate(self, question, relation, confidence):
        """A wording that was understood, for a later phase. It stays a candidate until a person confirmed it."""
        if self.log and (question, relation) not in self.logged:
            self.logged.add((question, relation))
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "question": question, "relation": relation, "confidence": round(confidence, 3),
                                    "state": "candidate"}, ensure_ascii=False) + "\n")


EXAMPLES = {  # for the second look: question, is it directly about X, relation. Not from any question set.
    "person": [("Where is X resident?", "yes", "home"), ("How tall is X?", "yes", None), ("What does X earn money with?", "yes", "job"),
               ("What is X's favorite color?", "yes", None), ("Which illness-causing food must X never touch?", "yes", "allergy"),
               ("Which school does X go to?", "yes", None), ("Where did X first see the light of day?", "yes", "birthplace"), ("Who taught X to cook?", "no", None)],
    "project": [("Who steers X?", "yes", "lead"), ("How big is X?", "yes", None), ("Until when must X be ready?", "yes", "deadline"),
                ("Which framework does X need?", "yes", None), ("Who placed the order for X?", "yes", "client"), ("When was X started?", "no", None),
                ("On which port can X be reached?", "yes", "port"), ("Who wrote the manual of X?", "no", None)]}


class Qwen:
    """Chooses a relation in two looks at the question, with different examples and the list of facts in opposite orders. Both must
    agree. The instructions are kept as key-value caches, and instead of writing text the model is asked how likely each allowed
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
        """(relation or None, confidence): the relation both looks find likely."""
        if len(allowed) > len(LETTERS):
            raise ValueError(f"at most {len(LETTERS)} relations of one kind")
        with self.torch.inference_mode():
            looks = [self.look(question, kind, allowed, second) for second in (False, True)]
        best = max(allowed, key=lambda r: min(look[r] for look in looks))
        return best, min(look[best] for look in looks)
