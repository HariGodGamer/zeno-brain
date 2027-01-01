"""Turns questions.json into worlds (520 names with 4 facts each) and questions, and scores a memory on them.
Written before the matcher. Run it to see two deliberately bad memories fail: python questions.py"""
import json
import random
import re
from collections import Counter
from pathlib import Path

DATA = json.loads((Path(__file__).parent / "questions.json").read_text("utf-8"))
RELATIONS, TRICKS, NAMES = DATA["relations"], DATA["tricks"], DATA["names"]
SPLITS = ("dev", "final", "blind")  # every split has its own names, facts and random choices
MUST_ROUTE = ("no such fact", "unknown name", "unrelated", "other_fact", "twisted", "two_names")
TARGETS = {"known": 95, "new": 60}  # % answered correctly, for taught wordings and for wordings never seen before


def world(split, people=400, projects=120):
    """{name: (kind, {relation: value})}. No name is in two splits."""
    at, rng, facts = SPLITS.index(split), random.Random(f"world {split}"), {}
    for kind, count, a, b in (("person", people, "first", "last"), ("project", projects, "project_first", "project_last")):
        pool = [f"{x} {y}" for x in NAMES[a] for y in NAMES[b]]
        random.Random("names").shuffle(pool)
        size = len(pool) // 2 if split != "blind" else 0
        names = pool[at * size:][:count] if size else pool[-count:]
        for name in names:
            facts[name] = (kind, {r: value(kind, r, rng, facts) for r in rng.sample(list(RELATIONS[kind]), 4)})
    return facts


def value(kind, relation, rng, facts):
    values = RELATIONS[kind][relation]["values"]
    if values == "date":
        return f"{rng.randint(1, 28)} {rng.choice('January February March April May June July August September October November December'.split())}"
    if values == "port":
        return str(rng.randint(1024, 65535))
    return rng.choice([n for n, (k, _) in facts.items() if k == "person"] if values == "person" else values)


def unknown(name, known, rng):
    """A name the memory has never heard of, made to look like one it knows."""
    first, last = name.split()
    while True:
        i = rng.randrange(len(name))
        other = rng.choice([
            f"{first} {rng.choice(list(known)).split()[1]}",                         # both halves known, the pair is not
            name[:i] + rng.choice("aeiourstln") + name[i + 1:],                      # one letter changed
            f"{rng.choice(NAMES['extra'])} {name}", f"{name} {rng.choice(NAMES['extra'])}",  # contains a known name
            first])                                                                  # shared by several names
        shared = sum(n.split()[0] == other for n in known)
        if other.lower() not in {n.lower() for n in known} and " " not in (other[0], other[-1]) and "  " not in other and (" " in other or shared > 1):
            return other


def questions(split, facts):
    """[(category, wording, text, expected answer or None)]"""
    rng, rows = random.Random(f"questions {split}"), []

    def add(category, wording, expected, *names):
        text = wording.format(*names)
        if rng.random() < 0.25:  # typed in a hurry
            text = text.lower().rstrip("?.!")
        rows.append((category, wording, text, expected))

    def wordings(kind, relation):
        return RELATIONS[kind][relation]["known"] + RELATIONS[kind][relation][split]
    for name, (kind, known) in facts.items():
        for relation, answer in known.items():
            add("known", rng.choice(RELATIONS[kind][relation]["known"]), answer, name)
            add("new", rng.choice(RELATIONS[kind][relation][split]), answer, name)
    everyone = list(facts)
    for _ in range(1500):
        name = rng.choice(everyone)
        kind, known = facts[name]
        other = kind if rng.random() < 0.9 else ({"person", "project"} - {kind}).pop()
        add("no such fact", rng.choice(wordings(other, rng.choice([r for r in RELATIONS[other] if r not in known]))), None, name)
        name = rng.choice(everyone)
        kind = facts[name][0]
        add("unknown name", rng.choice(wordings(kind, rng.choice(list(RELATIONS[kind])))), None, unknown(name, facts, rng))
    for kind, groups in TRICKS.items():
        names = [n for n in everyone if facts[n][0] == kind]
        for category, texts in groups.items():
            for wording in texts[split]:
                for _ in range(12):
                    add(category, wording, None, *rng.sample(names, 2))
    return rows


def score(ask, rows):
    """ask(text) returns the answer, or None to pass the question on. One row per category."""
    table, bad = {}, []
    for category, wording, text, expected in rows:
        got, row = ask(text), table.setdefault(category, Counter())
        kind = "passed on" if got is None else "correct" if got == expected else "wrong"
        row[kind] += 1
        row["total"] += 1
        if kind == "wrong" or category == "new" and got is None:
            bad.append((category, wording, text, expected, got))
    return table, bad


def report(table, rows):
    """Markdown table and {target: reached}."""
    lines = ["| questions | asked | wordings | correct | passed on | wrong |", "| --- | --- | --- | --- | --- | --- |"]
    for category, c in table.items():
        lines.append(f"| {category} | {c['total']} | {len({w for k, w, *_ in rows if k == category})} | {c['correct'] / c['total']:.1%} "
                     f"| {c['passed on'] / c['total']:.1%} | {c['wrong']} |")
    reached = {f"{k} wordings: at least {v}% correct": table[k]["correct"] >= v / 100 * table[k]["total"] for k, v in TARGETS.items()}
    reached["no wrong answer to an answerable question"] = not sum(table[k]["wrong"] for k in TARGETS)
    reached["no answer to a question that must be passed on"] = not sum(table[k]["wrong"] for k in MUST_ROUTE)
    return "\n".join(lines), reached


def name_only(facts):
    """Bad on purpose: like GPT-2 in v0.3, it says something it knows as soon as it sees a name."""
    index = {name.lower(): next(iter(known.values())) for name, (_, known) in facts.items()}
    find = re.compile("|".join(map(re.escape, index)))
    return lambda text: index[m[0]] if (m := find.search(text.lower())) else None


def always_route(facts):
    """Bad on purpose: never wrong, and useless."""
    return lambda text: None


if __name__ == "__main__":
    for split in ("dev", "final"):
        facts = world(split)
        rows = questions(split, facts)
        for bad in (name_only, always_route):
            text, reached = report(score(bad(facts), rows)[0], rows)
            assert not all(reached.values()), f"{bad.__name__} passes: the benchmark is worthless"
            print(f"\n{split}, {bad.__name__}: fails, as it must\n{text}")
            print("\n".join(f"{'PASS' if ok else 'FAIL'}  {target}" for target, ok in reached.items()))
