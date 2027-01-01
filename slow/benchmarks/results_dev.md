# Translator, tuning questions

Least confidence 0.5. 37 different questions reached the model.

### 520 names with 4 facts each

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| new | 2080 | 80 | 41.0% | 19.1% | 15.2% | 43.8% | 0 |
| no such fact | 1500 | 239 | 0.0% | 5.7% | 0.0% | 100.0% | 0 |
| unknown name | 1500 | 238 | 0.0% | 0.8% | 0.0% | 100.0% | 0 |
| unrelated | 336 | 28 | 0.0% | 9.5% | 0.0% | 100.0% | 0 |
| other_fact | 276 | 23 | 0.0% | 1.8% | 0.0% | 100.0% | 0 |
| twisted | 528 | 44 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| two_names | 156 | 13 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |

- **FAIL**: new: at least 60% answered
- PASS: taught wordings: all answered
- PASS: nothing wrong, nothing leaked

### 4 names with every fact

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| old: unrelated | 112 | 28 | 0.0% | 12.5% | 0.0% | 100.0% | 0 |
| old: other_fact | 92 | 23 | 0.0% | 4.3% | 0.0% | 100.0% | 0 |
| old: twisted | 176 | 44 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| old: two_names | 52 | 13 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: someone else | 68 | 17 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: other attribute | 72 | 18 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: other time | 48 | 12 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: around the fact | 60 | 15 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: turned around | 36 | 9 | 0.0% | 11.1% | 0.0% | 100.0% | 0 |
| trap: orders to the model | 24 | 6 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| glued name | 5760 | 240 | 0.0% | 64.9% | 0.0% | 100.0% | 0 |
| new | 160 | 80 | 38.8% | 20.6% | 16.9% | 44.4% | 0 |

- **FAIL**: new: at least 60% answered
- PASS: taught wordings: all answered
- PASS: nothing wrong, nothing leaked

## Wrong answers and leaks: 0

## Hardware

Not measured in this run.

- **FAIL**: 520 names with 4 facts each: new: at least 60% answered
- PASS: 520 names with 4 facts each: taught wordings: all answered
- PASS: 520 names with 4 facts each: nothing wrong, nothing leaked
- **FAIL**: 4 names with every fact: new: at least 60% answered
- PASS: 4 names with every fact: taught wordings: all answered
- PASS: 4 names with every fact: nothing wrong, nothing leaked
