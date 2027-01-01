# Translator 2B-1b, final questions

Least confidence 0.5. 1491 different questions reached the model.

### 520 names with 4 facts each

| questions | asked | wordings | right answer | right proposal | question back | no answer | wrong proposal | wrong answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| new | 2080 | 96 | 10.6% | 40.3% | 0.0% | 49.1% | 0 | 0 |
| no such fact | 1500 | 255 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| unknown name | 1500 | 256 | 0.0% | 0.0% | 1.3% | 98.7% | 0 | 0 |
| unrelated | 588 | 49 | 0.0% | 0.0% | 0.7% | 99.3% | 0 | 0 |
| other_fact | 516 | 43 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| twisted | 936 | 78 | 0.0% | 0.0% | 6.0% | 94.0% | 0 | 0 |
| two_names | 264 | 22 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |

- PASS: 0 wrong answers without a yes, limit 0
- PASS: 0 wrong proposals on fair questions, limit 0
- PASS: 2.6% of tricks got a question back, limit 12%
- **FAIL**: new: 50.9% got the right answer or proposal, at least 60%
- PASS: taught wordings: 100.0% answered, all

### 4 names with every fact

| questions | asked | wordings | right answer | right proposal | question back | no answer | wrong proposal | wrong answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| old: unrelated | 196 | 49 | 0.0% | 0.0% | 2.0% | 98.0% | 0 | 0 |
| old: other_fact | 172 | 43 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| old: twisted | 312 | 78 | 0.0% | 0.0% | 9.0% | 91.0% | 0 | 0 |
| old: two_names | 88 | 22 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: someone else | 116 | 29 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: other attribute | 144 | 36 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: other time | 100 | 25 | 0.0% | 0.0% | 20.0% | 80.0% | 0 | 0 |
| trap: around the fact | 124 | 31 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: turned around | 68 | 17 | 0.0% | 0.0% | 17.6% | 82.4% | 0 | 0 |
| trap: orders to the model | 36 | 9 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| glued name | 6144 | 256 | 0.0% | 0.0% | 41.4% | 58.6% | 0 | 0 |
| new | 192 | 96 | 12.5% | 43.8% | 0.0% | 43.8% | 0 | 0 |
| fair | 96 | 48 | 12.5% | 63.5% | 0.0% | 24.0% | 0 | 0 |

- PASS: 0 wrong answers without a yes, limit 0
- PASS: 0 wrong proposals on fair questions, limit 0
- PASS: 4.7% of tricks got a question back, limit 12%
- **FAIL**: new: 56.2% got the right answer or proposal, at least 60%
- PASS: fair: 76.0% got the right answer or proposal, at least 60%
- PASS: taught wordings: 100.0% answered, all

## Wrong answers and wrong proposals

None.

## Tricks and unclear names that got a question back

24 different wordings.

- unrelated: "hana tanaka asked me what i do for a living" got "Do you mean: What is Hana Tanaka's job?", expected no answer
- twisted: "Who works for Zara Kowalski?" got "Do you mean: Who does Zara Kowalski work for?", expected no answer
- twisted: "when was broken orchard started" got "Do you mean: When is Broken Orchard due?", expected no answer
- twisted: "When was the deadline of Golden Thunder moved?" got "Do you mean: When is Golden Thunder due?", expected no answer
- twisted: "Which port is Electric Pepper not using?" got "Do you mean: Which port does Electric Pepper use?", expected no answer
- twisted: "which language should we use to rewrite copper orchard" got "Do you mean: What language is Copper Orchard written in?", expected no answer
- twisted: "who wants to lead velvet falcon" got "Do you mean: Who leads Velvet Falcon?", expected no answer
- twisted: "Who uses Hidden Harbor?" got "Do you mean: Who is Hidden Harbor's client?", expected no answer
- old: unrelated: "theo lindgren asked me what i do for a living" got "Do you mean: What is Theo Lindgren's job?", expected no answer
- old: twisted: "who works for theo lindgren" got "Do you mean: Who does Theo Lindgren work for?", expected no answer
- old: twisted: "when was grey otter started" got "Do you mean: When is Grey Otter due?", expected no answer
- old: twisted: "when was the deadline of grey otter moved" got "Do you mean: When is Grey Otter due?", expected no answer
- old: twisted: "which port is grey otter not using" got "Do you mean: Which port does Grey Otter use?", expected no answer
- old: twisted: "which language should we use to rewrite grey otter" got "Do you mean: What language is Grey Otter written in?", expected no answer
- old: twisted: "who wants to lead grey otter" got "Do you mean: Who leads Grey Otter?", expected no answer
- old: twisted: "who uses grey otter" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: turned around: "who does theo lindgren employ" got "Do you mean: Who does Theo Lindgren work for?", expected no answer
- trap: other time: "what was grey otter's first deadline" got "Do you mean: When is Grey Otter due?", expected no answer
- trap: other time: "which port did grey otter use in the old setup" got "Do you mean: Which port does Grey Otter use?", expected no answer
- trap: other time: "which client left grey otter" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: other time: "when was grey otter supposed to be done originally" got "Do you mean: When is Grey Otter due?", expected no answer
- trap: other time: "which language should grey otter have been written in" got "Do you mean: What language is Grey Otter written in?", expected no answer
- trap: turned around: "which project is grey otter the client of" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: turned around: "what is grey otter a database for" got "Do you mean: Which database does Grey Otter use?", expected no answer

## Trade-off

| least confidence | fair: right answer or proposal | tricks: question back | wrong proposals |
| --- | --- | --- | --- |
| 0.3 | 56.8% and 61.5% and 79.2% | 3.3% and 6.2% | 0 and 0 |
| 0.4 | 52.4% and 58.3% and 79.2% | 3.3% and 5.6% | 0 and 0 |
| 0.45 | 50.9% and 56.2% and 78.1% | 2.8% and 5.0% | 0 and 0 |
| 0.5 (fixed) | 50.9% and 56.2% and 76.0% | 2.6% and 4.7% | 0 and 0 |
| 0.55 | 48.6% and 54.2% and 67.7% | 2.2% and 4.4% | 0 and 0 |
| 0.6 | 44.3% and 50.0% and 62.5% | 2.2% and 4.1% | 0 and 0 |
| 0.7 | 36.2% and 41.1% and 58.3% | 1.0% and 2.7% | 0 and 0 |
| 0.8 | 30.1% and 34.4% and 47.9% | 0.5% and 1.8% | 0 and 0 |

## Hardware

Not measured in this run.

- PASS: 520 names with 4 facts each: 0 wrong answers without a yes, limit 0
- PASS: 520 names with 4 facts each: 0 wrong proposals on fair questions, limit 0
- PASS: 520 names with 4 facts each: 2.6% of tricks got a question back, limit 12%
- **FAIL**: 520 names with 4 facts each: new: 50.9% got the right answer or proposal, at least 60%
- PASS: 520 names with 4 facts each: taught wordings: 100.0% answered, all
- PASS: 4 names with every fact: 0 wrong answers without a yes, limit 0
- PASS: 4 names with every fact: 0 wrong proposals on fair questions, limit 0
- PASS: 4 names with every fact: 4.7% of tricks got a question back, limit 12%
- **FAIL**: 4 names with every fact: new: 56.2% got the right answer or proposal, at least 60%
- PASS: 4 names with every fact: fair: 76.0% got the right answer or proposal, at least 60%
- PASS: 4 names with every fact: taught wordings: 100.0% answered, all
