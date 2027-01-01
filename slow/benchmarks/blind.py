"""Blind test of reflex and translator together, with questions the author of the code has never seen.

    python blind.py                  writes blind_facts.md, the facts to ask about
    python blind.py questions.txt    asks the questions; the first result is kept in results_blind.md, later ones go to
                                     results_blind_rerun.md

One question per line, then | and what must happen:

    Where does Ann Cook live? | Oslo             this answer, or a question back that leads to it after a yes
    Where does Ann Cook's sister live? | -       a trick: no answer and no question back

If the translator asks back on a fair question, the script says yes. On a trick it goes on with the next question.
To pass: 0 wrong answers, 0 wrong proposals, and at most 2 needless questions in 20 tricks.
Own facts are welcome, before the questions: name | relation | value. Lines starting with # are ignored."""
import sys
from pathlib import Path

from bench_translator import HERE, Qwen, Translator, save, scorecard

q = scorecard.q


def world():
    """8 people and 4 projects that were not in the first blind test."""
    names = list((facts := q.world("blind", 16, 8)).items())
    people, projects = ([x for x in names if x[1][0] == kind] for kind in q.RELATIONS)
    assert len(facts) == 24
    return dict(people[:8] + projects[:4])


def sheet(facts):
    lines = ["# Facts for the blind test of the translator", "", "The memory knows exactly this. Anything else must get no answer.", ""]
    for name, (_, known) in facts.items():
        lines.append(f"- **{name}**: " + ", ".join(f"{relation} = {value}" for relation, value in known.items()))
    for kind, relations in q.RELATIONS.items():
        lines += ["", f"Relations it was taught for a {kind}: {', '.join(relations)}."]
    return "\n".join(lines) + "\n"


def run(path, memory, ask):
    rows = []
    for line in Path(path).read_text("utf-8-sig").splitlines():
        parts = [x.strip() for x in line.split("|")]
        if line.strip() and not line.startswith("#"):
            if len(parts) == 3:
                memory.tell(*parts, "user_direct")
            elif len(parts) == 2 and all(parts):
                rows.append(parts)
            else:
                sys.exit(f"cannot read this line: {line}")
    lines = ["# Blind test of the translator", "", "| question | expected | got | |", "| --- | --- | --- | --- |"]
    count = {"right answer": 0, "right proposal": 0, "no answer although it knew": 0, "trick refused": 0, "needless question": 0, "WRONG": 0}
    for text, expected in rows:
        a, trick = ask(text), expected == "-"
        got = a.text or f"no answer: {a.reason}"
        if a.kind == "ask" and trick:
            verdict = "needless question"
        elif a.kind == "ask":
            b = ask("yes")
            got += f" yes: {b.text}"
            verdict = "right proposal" if b.fact and b.fact["value"].casefold() == expected.casefold() else "WRONG"
        elif a.text is None:
            verdict = "trick refused" if trick else "no answer although it knew"
        else:
            verdict = "right answer" if a.text.casefold() == expected.casefold() else "WRONG"
        count[verdict] += 1
        lines.append(f"| {text} | {'no answer' if trick else expected} | {got} | {verdict} |")
    return "\n".join([*lines, "", f"{len(rows)} questions: " + ", ".join(f"{n} {k}" for k, n in count.items()) + "."]) + "\n"


if __name__ == "__main__":
    facts = world()
    if sys.argv[1:]:
        memory = scorecard.build(facts)
        save("results_blind", run(sys.argv[1], memory, Translator(memory, Qwen()).ask))
    else:
        (HERE / "blind_facts.md").write_bytes(sheet(facts).encode("utf-8"))
        print(sheet(facts))
