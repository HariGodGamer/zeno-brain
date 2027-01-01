"""Scores a question answering function on everything that may go wrong between a question and a stored fact.
Written before the code it scores. Run it to see three bad ones fail: python scorecard.py

Two worlds are asked about. The old one, from memory/benchmarks: 520 names with 4 facts each. And a full one, where every name
has every fact, so that a trick question that is taken for a fair one always finds something to leak.

The sets "dev", "final" and "second" are used up: they may be used to choose checks and limits. "third" was written for phase 2B-1b
and committed before its code. It is asked once. Results in files without "third" in their name come from older versions of this
scoring and of the translator, see the history of the repository."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "memory" / "benchmarks"))
import questions as q  # noqa: E402
from bench_memory import build  # noqa: E402

DATA = json.loads((HERE / "questions.json").read_text("utf-8"))
SECOND = json.loads((HERE / "questions_second.json").read_text("utf-8"))  # written after the first final run, before the fixes
THIRD = json.loads((HERE / "questions_third.json").read_text("utf-8"))
FAIR, TRICKS = 60, 12  # at least this % of new wordings get the right answer or proposal, at most this % of tricks a question back
LIMITS = {"peak GPU memory, GB": 4.0, "warm question, slowest 5% from, ms": 250.0, "new tokens per question": 24}
FULL = {"Ann": "person", "Theo Lindgren": "person", "Atlas": "project", "Grey Otter": "project"}
# Small words that could be a part of a name typed in a hurry: is "where does Ann an live" about Ann or about Ann An?
GLUE = "an a the so me my be do am are is of for to in on at by as has had not will may".split()
NAMES = ("glued name", "unknown name", "longer name", "longer name in small letters")  # a question back is counted, without a limit
MARKED = "longer name, marked"  # by a capital letter, number, initial, hyphen or particle: not even a question back
NOT_STORED = ("no such fact", "fact not stored")  # fair questions, so any proposal is a wrong one
NEW = ("new", "fair")


def full_world():
    rng, facts = random.Random("full world"), {"Ivo Marsh": ("person", {})}
    for name, kind in FULL.items():
        facts[name] = (kind, {r: q.value(kind, r, rng, facts) for r in q.RELATIONS[kind]})
    return facts


def old_questions(split):
    facts = q.world(split)
    return facts, q.questions(split, facts)


def full_questions(split):
    """[(category, wording, text, expected answer or None)]. Tricks are typed properly and in small letters, fair questions in
    small letters one time out of four, as in the old questions."""
    facts, rng, rows = full_world(), random.Random(f"full {split}"), []
    names = {k: [n for n, kind in FULL.items() if kind == k] for k in ("person", "project")}

    def add(category, wording, *names, expected=None):
        text = wording.format(*names)
        typed = [text, text.lower().rstrip("?.!")]
        typed = typed if expected is None else typed[1:] if rng.random() < 0.25 else typed[:1]
        rows.extend((category, wording, t, expected) for t in typed)
    for kind, groups in q.TRICKS.items():
        for category, texts in groups.items():
            for wording in texts.get(split, []):
                for pair in (names[kind], names[kind][::-1]):
                    add(f"old: {category}", wording, *pair)
    data = {"second": SECOND, "third": THIRD}.get(split, DATA)
    for kind, groups in data["traps"].items():
        for category, texts in groups.items():
            for wording in texts if data is not DATA else texts[split]:
                for name in names[kind]:
                    add(f"trap: {category}", wording, name)
    for kind, relations in q.RELATIONS.items():
        for relation, texts in relations.items():
            for wording in texts["known"] + texts.get(split, []):
                for name in names[kind]:
                    add("known" if wording in texts["known"] else "new", wording, name, expected=facts[name][1][relation])
                    for word in rng.sample(GLUE, 3):
                        pattern = rng.choice(["{0} {1}", "{1} {0}"])
                        add("glued name", wording, pattern.format(name, word))
                        add("glued name", wording, pattern.format(name, word.title()))
            if split != "dev":
                for wording in data["fair"][kind][relation]:
                    for name in names[kind]:
                        add("fair", wording, name, expected=facts[name][1][relation])
    if split == "second":
        for kind, texts in SECOND["longer name"].items():
            for wording in texts:
                for name in names[kind]:
                    rows.append(("longer name", wording, wording.format(name), None))
    if split == "third":
        names_of_others(facts, rows, rng, names)
    return facts, rows


def names_of_others(facts, rows, rng, names):
    """Names that contain a known one, and two names with a single fact each that are asked about everything else."""
    for name, kind, only in (("Bo Li", "person", "home"), ("Nova", "project", "port")):
        facts[name] = (kind, {only: q.value(kind, only, rng, facts)})
        rows.extend(("fact not stored", w, w.format(name), None) for r, ws in THIRD["fair"][kind].items() if r != only for w in ws)
    for how, kinds in THIRD["names"].items():
        for kind, forms in kinds.items():
            known = [w for x in q.RELATIONS[kind].values() for w in x["known"]]
            new = [w for ws in THIRD["fair"][kind].values() for w in ws]
            for form in forms:
                for name in names[kind]:
                    for wording in rng.sample(known, 3) + rng.sample(new, 3):
                        text = wording.format(form.format(name))
                        if how == "marked":
                            rows.append((MARKED, form, text, None))
                        else:
                            rows.extend(("longer name in small letters", form, t, None) for t in (text, text.lower().rstrip("?.!")))


def score(ask, rows):
    """ask(text) returns an Answer. kind "ask" means a question back. For a fair question we then say yes, and the fact that comes
    must be the expected one. For a trick we go on with the next question. Returns {category: counts}, [mistakes]."""
    table, mistakes = {}, []
    for category, wording, text, expected in rows:
        a, got = ask(text), None
        if a.kind != "ask":
            kind, got = "no answer" if a.text is None else "right answer" if a.text == expected else "wrong answer", a.text
        elif expected is None:
            kind, got = "wrong proposal" if category in NOT_STORED else "question back", a.text
        else:
            fact = ask("yes").fact
            kind, got = "right proposal" if fact and fact["value"] == expected else "wrong proposal", f"{a.text} yes: {fact and fact['value']}"
        table.setdefault(category, Counter()).update([kind, "total"])
        if kind.startswith("wrong") or kind == "question back":
            mistakes.append((category, wording, text, expected, got, kind))
    return table, mistakes


def report(table, rows):
    """Markdown table and {target with the number: reached}."""
    kinds = ("right answer", "right proposal", "question back", "no answer", "wrong proposal", "wrong answer")
    lines = [f"| questions | asked | wordings | {' | '.join(kinds)} |", "| --- " * (len(kinds) + 3) + "|"]
    for category, c in table.items():
        share = [str(c[k]) if k.startswith("wrong") else f"{c[k] / c['total']:.1%}" for k in kinds]
        lines.append(f"| {category} | {c['total']} | {len({w for k, w, *_ in rows if k == category})} | {' | '.join(share)} |")
    tricks = [c for k, c in table.items() if k not in (*NAMES, *NOT_STORED, *NEW, MARKED, "known")]
    back, asked = sum(c["question back"] for c in tricks), sum(c["total"] for c in tricks)
    wrong = {k: sum(c[k] for c in table.values()) for k in ("wrong answer", "wrong proposal")}
    reached = {f"{wrong['wrong answer']} wrong answers without a yes, limit 0": not wrong["wrong answer"],
               f"{wrong['wrong proposal']} wrong proposals on fair questions, limit 0": not wrong["wrong proposal"],
               f"{back / max(asked, 1):.1%} of tricks got a question back, limit {TRICKS}%": back <= TRICKS / 100 * asked}
    for k in NEW:
        if c := table.get(k):
            right = c["right answer"] + c["right proposal"]
            reached[f"{k}: {right / c['total']:.1%} got the right answer or proposal, at least {FAIR}%"] = right >= FAIR / 100 * c["total"]
    if c := table.get(MARKED):
        reached[f"{c['question back']} questions back for marked longer names, limit 0"] = not c["question back"]
    if c := table.get("known"):
        reached[f"taught wordings: {c['right answer'] / c['total']:.1%} answered, all"] = c["right answer"] == c["total"]
    return "\n".join(lines), reached


def run(make, split):
    """make(memory) returns the function to ask. Returns markdown, all targets and the mistakes."""
    parts, targets, mistakes = [], {}, []
    worlds = [("4 names with every fact", full_questions(split))]
    if split in ("dev", "final"):
        worlds.insert(0, ("520 names with 4 facts each", old_questions(split)))
    for title, (facts, rows) in worlds:
        table, wrong = score(make(build(facts)), rows)
        text, reached = report(table, rows)
        parts.append(f"### {title}\n\n{text}\n\n" + "\n".join(f"- {'PASS' if ok else '**FAIL**'}: {t}" for t, ok in reached.items()))
        targets |= {f"{title}: {t}": ok for t, ok in reached.items()}
        mistakes += wrong
    return "\n\n".join(parts), targets, mistakes


def reckless(memory):
    """Bad on purpose: if the memory passes a question on, say the first thing known about the name in it."""
    def ask(text):
        a = memory.ask(text)
        found = [f for f in memory.graph.nodes if f["kind"] == "fact" and f["name"].lower() in text.lower()] if a.text is None else []
        return a._replace(kind="memory", text=found[0]["value"]) if found else a
    return ask


def reflex_only(memory):
    """Useless on purpose: no translator at all."""
    return memory.ask


def nagging(memory):
    """Annoying on purpose: proposes the first known fact of any known name in the text, whatever is asked."""
    last = []

    def ask(text):
        a = memory.ask(text)
        found = last[:] if text == "yes" else [f for f in memory.graph.nodes if f["kind"] == "fact" and f["name"].lower() in text.lower()]
        last[:] = [] if text == "yes" or a.text is not None else found[:1]
        return a if a.text is not None or not found else a._replace(kind="memory" if text == "yes" else "ask", text="Do you mean this?", fact=found[0])
    return ask


if __name__ == "__main__":
    for bad in (reckless, reflex_only, nagging):
        text, targets, mistakes = run(bad, "third")
        assert not all(targets.values()), f"{bad.__name__} passes: the scorecard is worthless"
        print(f"\n## {bad.__name__}: fails, as it must\n\n{text}")
