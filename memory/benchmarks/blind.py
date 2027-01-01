"""Blind test with questions the author of the matcher has never seen.

    python blind.py                  writes blind_facts.md, the facts to ask about
    python blind.py questions.txt    asks the questions; the first result is kept in results_blind.md, later ones go to
                                     results_blind_rerun.md

blind_questions.txt holds the 30 questions of the first blind test. They are no longer unseen: use new ones for a new test.

One question per line, then | and the expected answer, or - if the question must be passed on:

    Where does Ann Cook live? | Oslo
    Where does Ann Cook's sister live? | -

Own facts are welcome too, before the questions: name | relation | value. Lines starting with # are ignored."""
import sys
from pathlib import Path

import questions as q
from bench_memory import build, save

HERE = Path(__file__).parent
FACTS = q.world("blind", 8, 4)


def sheet():
    lines = ["# Facts for the blind test", "", "The memory knows exactly this. Anything else must be passed on.", ""]
    for name, (_, known) in FACTS.items():
        lines.append(f"- **{name}**: " + ", ".join(f"{relation} = {value}" for relation, value in known.items()))
    for kind, relations in q.RELATIONS.items():
        lines += ["", f"Relations it was taught for a {kind}: {', '.join(relations)}."]
    return "\n".join(lines) + "\n"


def run(path):
    m, rows = build(FACTS), []
    for line in Path(path).read_text("utf-8-sig").splitlines():
        parts = [x.strip() for x in line.split("|")]
        if line.strip() and not line.startswith("#"):
            if len(parts) == 3:
                m.tell(*parts, "user_direct")
            elif len(parts) == 2:
                rows.append(parts)
            else:
                sys.exit(f"cannot read this line: {line}")
    lines = ["# Blind test", "", "| question | expected | got | |", "| --- | --- | --- | --- |"]
    count = {"correct": 0, "passed on although it knew": 0, "WRONG": 0}
    for text, expected in rows:
        a = m.ask(text)
        if a.text is None:
            verdict = "correct" if expected == "-" else "passed on although it knew"
        else:
            verdict = "correct" if a.text.casefold() == expected.casefold() else "WRONG"
        count[verdict] += 1
        lines.append(f"| {text} | {'pass on' if expected == '-' else expected} | {a.text or f'passed on: {a.reason}'} | {verdict} |")
    return "\n".join([*lines, "", f"{len(rows)} questions: " + ", ".join(f"{n} {k}" for k, n in count.items()) + "."]) + "\n"


if __name__ == "__main__":
    if sys.argv[1:]:
        save("results_blind", run(sys.argv[1]))
    else:
        (HERE / "blind_facts.md").write_bytes(sheet().encode("utf-8"))
        print(sheet())
