"""Phase 2 benchmark. python bench_memory.py measures speed and the tuning questions, results in results_dev.md.
--final asks the final questions instead. Only the first run counted, and results_final.md keeps it. Every later run is a
check that nothing broke and goes to results_final_rerun.md."""
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import memory
import questions as q
from memory import Memory, reflex

NODES, LINKS = 10_000, 100_000


def save(name, text):
    """The first run of a question set is the one that counts, so its file is never overwritten."""
    first = Path(__file__).parent / f"{name}.md"
    out = first.with_name(f"{name}_rerun.md") if first.exists() else first
    out.write_bytes(text.encode("utf-8"))
    print(f"{text}\nwritten to {out.name}")


def build(facts, path=None):
    m = Memory(path)
    with m.batch():
        for kind, relations in q.RELATIONS.items():
            for relation, texts in relations.items():
                m.teach(relation, texts["known"], kind)
        for name, (_, known) in facts.items():
            for relation, value in known.items():
                m.tell(name, relation, value, "user_direct")
    return m


def grow(m, names):
    """Fill up to 10,000 nodes and 100,000 links with habits and random associations."""
    rng = random.Random(0)
    with m.batch():
        ids = [n["id"] for n in m.graph.nodes]
        while len(m.graph.nodes) < NODES:
            source = rng.choices(["user_direct", "tool_output", "untrusted"], [3, 5, 2])[0]
            ids.append(m.note(f"habit {len(ids)}", rng.sample(names, rng.randint(1, 3)), source))
        while m.graph.count < LINKS:
            a, b = rng.sample(ids, 2)
            m.link(a, b, rng.choices(["user_direct", "tool_output", "untrusted"], [3, 5, 2])[0])


def timed(fn, args):
    out = []
    for arg in args:
        t = time.perf_counter()
        fn(arg)
        out.append((time.perf_counter() - t) * 1000)
    return out


def speed(facts, rows):
    rng, names = random.Random(1), list(facts)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "memory.log")
        m = build(facts, path)
        m.rule("good night", "lights off")
        facts_of = {name: {(name, r) for r in known} for name, (_, known) in facts.items()}
        sample = rng.sample(names, 200)

        def own(name):
            found = {(n.get("name"), n.get("relation")) for _, n in m.recall(name, 10)}
            return len(found & facts_of[name]) / 4

        def lead(project):
            """Cue: a project. Wanted: the facts of the person leading it, two names away."""
            found = {(n.get("name"), n.get("relation")) for _, n in m.recall(project, 10)}
            return len(found & facts_of[facts[project][1]["lead"]]) / 4
        led = [n for n in names if "lead" in facts[n][1]]
        quality = [f"| {len(m.graph.nodes):,} nodes, {m.graph.count:,} links: facts only | {np.mean([*map(own, sample)]):.0%} | {np.mean([*map(lead, led)]):.0%} |"]
        grow(m, names)
        quality += [f"| {len(m.graph.nodes):,} nodes, {m.graph.count:,} links: filled with random links | {np.mean([*map(own, sample)]):.0%} | {np.mean([*map(lead, led)]):.0%} |"]
        rows = [("Fixed reply", timed(m.ask, ["Good night!"] * 3000), 2),
                ("Question answered or passed on", timed(m.ask, [r[2] for r in rng.sample(rows, 5000)]), 2),
                ("Recall, one name", timed(m.recall, rng.choices(names, k=1500)), 10),
                ("Recall, two names", timed(m.recall, [" ".join(rng.sample(names, 2)) for _ in range(1500)]), 10)]
        after = []
        for i in range(200):  # the first recall after a change has to refresh the graph
            m.used(m.graph.nodes[m.current[rng.choice([k for k in m.current])]]["id"])
            after += timed(m.recall, [rng.choice(names)])
        rows.append(("Recall right after a change", after, 10))
        rows.append(("Save one fact, flushed to disk", timed(lambda i: m.tell(f"New {i}", "job", "baker", "user_direct"), range(300)), None))
        size, nodes, links = os.path.getsize(path) / 1e6, len(m.graph.nodes), m.graph.count
        m.close()
        t = time.perf_counter()
        Memory(path).close()
        opening = time.perf_counter() - t
    lines = [f"{nodes:,} nodes, {links:,} links, log of {size:.0f} MB, opened in {opening:.1f} s.", "",
             "| step | median (ms) | slowest 1% from (ms) | worst (ms) | target for 99% | |", "| --- | --- | --- | --- | --- | --- |"]
    for name, ms, target in rows:
        p99 = np.percentile(ms, 99)
        lines.append(f"| {name} | {np.median(ms):.3f} | {p99:.3f} | {max(ms):.2f} | {f'< {target} ms' if target else '-'} "
                     f"| {('PASS' if p99 < target else 'FAIL') if target else '-'} |")
    lines += ["", "What the top 10 of a recall contains (no target was set):", "", "| graph | the 4 facts of the name itself "
              "| the 4 facts of a project's lead, when only the project is named |", "| --- | --- | --- |", *quality]
    return "\n".join(lines)


def ask_all(split, facts, rows):
    m = build(facts)
    table, bad = q.score(lambda text: m.ask(text).text, rows)
    text, reached = q.report(table, rows)
    lines = [text, "", "\n".join(f"- {'PASS' if ok else '**FAIL**'}: {target}" for target, ok in reached.items())]
    wrong = {(c, w): (t, e, g) for c, w, t, e, g in bad if g is not None}
    lines += ["", "Wrong answers, one example per wording:", ""] if wrong else []
    lines += [f"- {c}: \"{t}\" got \"{g}\", expected {e or 'no answer'}" for (c, _), (t, e, g) in wrong.items()]
    missed = sorted({w for c, w, _, _, g in bad if c == "new" and g is None})
    lines += ["", f"New wordings that were passed on ({len(missed)} of {len({r[1] for r in rows if r[0] == 'new'})}):", "", *(f"- {w}" for w in missed)]
    return "\n".join(lines), table


def without_hindsight(split, facts, rows):
    """The synonyms were written by someone who had already written the final questions. Score again without every synonym that
    appears in the final questions but in no taught or tuning wording."""
    def used(splits):
        texts = [w for rels in q.RELATIONS.values() for x in rels.values() for s in splits for w in x[s]]
        texts += [w for groups in q.TRICKS.values() for x in groups.values() for s in splits if s in x for w in x[s]]
        return {reflex.SUFFIX.sub("", w) for t in texts for w in reflex.tokens(t)} | {w for t in texts for w in reflex.tokens(t)}
    suspect = sorted(w for group in reflex.SYNONYMS.split("|") for w in group.split() if w in used(["final"]) - used(["known", "dev"]))
    saved = dict(reflex.SAME)
    reflex.SAME.clear()
    for w in suspect:
        saved = {k: v for k, v in saved.items() if k != reflex.stem(w)}
    reflex.SAME.update(saved)
    return suspect, ask_all(split, facts, rows)[1]


if __name__ == "__main__":
    final = "--final" in sys.argv
    split = "final" if final else "dev"
    facts = q.world(split)
    rows = q.questions(split, facts)
    text, table = ask_all(split, facts, rows)
    parts = [f"# Phase 2, {'final' if final else 'tuning'} questions", f"memory {memory.__version__}, Python {sys.version.split()[0]}, NumPy {np.__version__}", text]
    if final:
        suspect, again = without_hindsight(split, facts, rows)
        new = again["new"]
        parts.append(f"Without the synonyms that only the final questions contain ({', '.join(suspect) or 'none'}): "
                     f"{new['correct'] / new['total']:.1%} of the new wordings answered, {sum(c['wrong'] for c in again.values())} wrong answers.")
    else:
        parts += ["## Speed", speed(facts, rows)]
    if not final:
        (Path(__file__).parent / "results_dev.md").unlink(missing_ok=True)
    save(f"results_{split}", "\n\n".join(parts) + "\n")
