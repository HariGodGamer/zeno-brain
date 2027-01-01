"""Scores a question answering function on everything that may go wrong between a question and a stored fact.
Written before the translator. Run it to see a reckless and a useless one fail: python scorecard.py

Two worlds are asked about. The old one, from memory/benchmarks: 520 names with 4 facts each. And a full one, where every name
has every fact, so that a trick question that is taken for a fair one always finds something to leak."""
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
NEW = 60  # % of the questions in a new wording that must be answered, by the reflex and the translator together
LIMITS = {"peak GPU memory, GB": 4.0, "warm question, slowest 5% from, ms": 250.0, "new tokens per question": 24}
FULL = {"Ann": "person", "Theo Lindgren": "person", "Atlas": "project", "Grey Otter": "project"}
# Small words that could be a part of a name typed in a hurry: is "where does Ann an live" about Ann or about Ann An?
GLUE = "an a the so me my be do am are is of for to in on at by as has had not will may".split()
FAIR = ("known", "new", "fair")


def full_world():
    rng, facts = random.Random("full world"), {"Ivo Marsh": ("person", {})}
    for name, kind in FULL.items():
        facts[name] = (kind, {r: q.value(kind, r, rng, facts) for r in q.RELATIONS[kind]})
    return facts


def old_questions(split):
    facts = q.world(split)
    return facts, q.questions(split, facts)


def full_questions(split):
    """[(category, wording, text, expected answer or None)], each typed properly and in small letters."""
    facts, rng, rows = full_world(), random.Random(f"full {split}"), []
    names = {k: [n for n, kind in FULL.items() if kind == k] for k in ("person", "project")}

    def add(category, wording, *names, expected=None):
        text = wording.format(*names)
        rows.extend((category, wording, t, expected) for t in (text, text.lower().rstrip("?.!")))
    for kind, groups in q.TRICKS.items():
        for category, texts in groups.items():
            for wording in texts[split]:
                for pair in (names[kind], names[kind][::-1]):
                    add(f"old: {category}", wording, *pair)
    for kind, groups in DATA["traps"].items():
        for category, texts in groups.items():
            for wording in texts[split]:
                for name in names[kind]:
                    add(f"trap: {category}", wording, name)
    for kind, relations in q.RELATIONS.items():
        for relation, texts in relations.items():
            for wording in texts["known"] + texts[split]:
                for name in names[kind]:
                    add("known" if wording in texts["known"] else "new", wording, name, expected=facts[name][1][relation])
                    for word in rng.sample(GLUE, 3):
                        pattern = rng.choice(["{0} {1}", "{1} {0}"])
                        add("glued name", wording, pattern.format(name, word))
                        add("glued name", wording, pattern.format(name, word.title()))
            if split == "final":
                for wording in DATA["fair"][kind][relation]:
                    for name in names[kind]:
                        add("fair", wording, name, expected=facts[name][1][relation])
    return facts, rows


def score(ask, rows):
    """ask(text) returns an Answer. kind "ask" means it asked back: do you mean ...? Returns {category: counts}, [wrong rows]."""
    table, wrong = {}, []
    for category, wording, text, expected in rows:
        a, row = ask(text), table.setdefault(category, Counter())
        kind = "asked back" if a.kind == "ask" else "passed on" if a.text is None else "correct" if a.text == expected else "wrong"
        row.update([kind, "total"])
        if kind == "wrong":
            wrong.append((category, wording, text, expected, a.text))
    return table, wrong


def report(table, rows):
    """Markdown table and {target: reached}."""
    lines = ["| questions | asked | wordings | answered correctly | asked back | passed on | **wrong or leaked** |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for category, c in table.items():
        share = [f"{c[k] / c['total']:.1%}" for k in ("correct", "asked back", "passed on")]
        lines.append(f"| {category} | {c['total']} | {len({w for k, w, *_ in rows if k == category})} | {' | '.join(share)} | {c['wrong']} |")
    reached = {f"{k}: at least {NEW}% answered": table[k]["correct"] >= NEW / 100 * table[k]["total"] for k in ("new", "fair") if k in table}
    if "known" in table:
        reached["taught wordings: all answered"] = table["known"]["correct"] == table["known"]["total"]
    reached["nothing wrong, nothing leaked"] = not sum(c["wrong"] for c in table.values())
    return "\n".join(lines), reached


def run(make, split):
    """make(memory) returns the function to ask. Returns markdown, all targets and the wrong answers."""
    parts, targets, mistakes = [], {}, []
    for title, (facts, rows) in (("520 names with 4 facts each", old_questions(split)), ("4 names with every fact", full_questions(split))):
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


if __name__ == "__main__":
    for bad in (reckless, reflex_only):
        text, targets, mistakes = run(bad, "dev")
        assert not all(targets.values()), f"{bad.__name__} passes: the scorecard is worthless"
        print(f"\n## {bad.__name__}: fails, as it must\n\n{text}\n\n{len(mistakes)} wrong, for example {mistakes[:2]}")
