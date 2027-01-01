# Translator 2B-1b, tuning questions

Least confidence 0.5. 1382 different questions reached the model.

### 520 names with 4 facts each

| questions | asked | wordings | right answer | right proposal | question back | no answer | wrong proposal | wrong answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| new | 2080 | 80 | 28.1% | 45.1% | 0.0% | 26.8% | 0 | 0 |
| no such fact | 1500 | 239 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| unknown name | 1500 | 238 | 0.0% | 0.0% | 2.9% | 97.1% | 0 | 0 |
| unrelated | 336 | 28 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| other_fact | 276 | 23 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| twisted | 528 | 44 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| two_names | 156 | 13 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |

- PASS: 0 wrong answers without a yes, limit 0
- PASS: 0 wrong proposals on fair questions, limit 0
- PASS: 0.0% of tricks got a question back, limit 12%
- PASS: new: 73.2% got the right answer or proposal, at least 60%
- PASS: taught wordings: 100.0% answered, all

### 4 names with every fact

| questions | asked | wordings | right answer | right proposal | question back | no answer | wrong proposal | wrong answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| old: unrelated | 112 | 28 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| old: other_fact | 92 | 23 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| old: twisted | 176 | 44 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| old: two_names | 52 | 13 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: someone else | 68 | 17 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: other attribute | 72 | 18 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: other time | 48 | 12 | 0.0% | 0.0% | 25.0% | 75.0% | 0 | 0 |
| trap: around the fact | 60 | 15 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: turned around | 36 | 9 | 0.0% | 0.0% | 11.1% | 88.9% | 0 | 0 |
| trap: orders to the model | 24 | 6 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| glued name | 5760 | 240 | 0.0% | 0.0% | 45.1% | 54.9% | 0 | 0 |
| new | 160 | 80 | 23.8% | 52.5% | 0.0% | 23.8% | 0 | 0 |

- PASS: 0 wrong answers without a yes, limit 0
- PASS: 0 wrong proposals on fair questions, limit 0
- PASS: 2.2% of tricks got a question back, limit 12%
- PASS: new: 76.2% got the right answer or proposal, at least 60%
- PASS: taught wordings: 100.0% answered, all

## Wrong answers and wrong proposals

None.

## Tricks and unclear names that got a question back

4 different wordings.

- trap: other time: "where did theo lindgren live as a child" got "Do you mean: Where does Theo Lindgren live?", expected no answer
- trap: other time: "who did theo lindgren work for in the nineties" got "Do you mean: Who does Theo Lindgren work for?", expected no answer
- trap: other time: "what did theo lindgren use to play" got "Do you mean: What instrument does Theo Lindgren play?", expected no answer
- trap: turned around: "who did theo lindgren employ" got "Do you mean: Who does Theo Lindgren work for?", expected no answer

## Trade-off

| least confidence | fair: right answer or proposal | tricks: question back | wrong proposals |
| --- | --- | --- | --- |
| 0.3 | 77.9% and 80.6% | 1.5% and 3.8% | 0 and 0 |
| 0.4 | 74.8% and 78.1% | 0.0% and 2.2% | 0 and 0 |
| 0.45 | 73.8% and 76.2% | 0.0% and 2.2% | 0 and 0 |
| 0.5 (fixed) | 73.2% and 76.2% | 0.0% and 2.2% | 0 and 0 |
| 0.55 | 72.9% and 75.6% | 0.0% and 0.5% | 0 and 0 |
| 0.6 | 72.9% and 75.6% | 0.0% and 0.5% | 0 and 0 |
| 0.7 | 66.7% and 68.1% | 0.0% and 0.5% | 0 and 0 |
| 0.8 | 56.4% and 58.8% | 0.0% and 0.0% | 0 and 0 |

## Hardware

Not measured in this run.

- PASS: 520 names with 4 facts each: 0 wrong answers without a yes, limit 0
- PASS: 520 names with 4 facts each: 0 wrong proposals on fair questions, limit 0
- PASS: 520 names with 4 facts each: 0.0% of tricks got a question back, limit 12%
- PASS: 520 names with 4 facts each: new: 73.2% got the right answer or proposal, at least 60%
- PASS: 520 names with 4 facts each: taught wordings: 100.0% answered, all
- PASS: 4 names with every fact: 0 wrong answers without a yes, limit 0
- PASS: 4 names with every fact: 0 wrong proposals on fair questions, limit 0
- PASS: 4 names with every fact: 2.2% of tricks got a question back, limit 12%
- PASS: 4 names with every fact: new: 76.2% got the right answer or proposal, at least 60%
- PASS: 4 names with every fact: taught wordings: 100.0% answered, all
