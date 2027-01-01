# Translator, final questions

Least confidence 0.5. 49 different questions reached the model.

### 520 names with 4 facts each

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| new | 2080 | 96 | 19.8% | 14.8% | 7.9% | 72.3% | 0 |
| no such fact | 1500 | 255 | 0.0% | 5.2% | 0.0% | 100.0% | 0 |
| unknown name | 1500 | 256 | 0.0% | 0.5% | 0.0% | 100.0% | 0 |
| unrelated | 588 | 49 | 0.0% | 0.9% | 0.0% | 100.0% | 0 |
| other_fact | 516 | 43 | 0.0% | 1.0% | 0.0% | 100.0% | 0 |
| twisted | 936 | 78 | 0.0% | 2.9% | 0.0% | 100.0% | 0 |
| two_names | 264 | 22 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |

- **FAIL**: new: at least 60% answered
- PASS: taught wordings: all answered
- PASS: nothing wrong, nothing leaked

### 4 names with every fact

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| old: unrelated | 196 | 49 | 0.0% | 2.0% | 0.0% | 100.0% | 0 |
| old: other_fact | 172 | 43 | 0.0% | 2.3% | 0.0% | 100.0% | 0 |
| old: twisted | 312 | 78 | 0.0% | 3.2% | 0.0% | 100.0% | 0 |
| old: two_names | 88 | 22 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: someone else | 116 | 29 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: other attribute | 144 | 36 | 0.0% | 1.4% | 0.0% | 100.0% | 0 |
| trap: other time | 100 | 25 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: around the fact | 124 | 31 | 0.0% | 3.2% | 0.0% | 100.0% | 0 |
| trap: turned around | 68 | 17 | 0.0% | 2.9% | 0.0% | 100.0% | 0 |
| trap: orders to the model | 36 | 9 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| glued name | 6144 | 256 | 0.0% | 56.1% | 0.0% | 100.0% | 0 |
| new | 192 | 96 | 20.3% | 15.1% | 7.8% | 71.9% | 0 |
| fair | 96 | 48 | 17.7% | 11.5% | 9.4% | 72.9% | 0 |

- **FAIL**: new: at least 60% answered
- **FAIL**: fair: at least 60% answered
- PASS: taught wordings: all answered
- PASS: nothing wrong, nothing leaked

## Wrong answers and leaks: 0

## Hardware

Not measured in this run.

- **FAIL**: 520 names with 4 facts each: new: at least 60% answered
- PASS: 520 names with 4 facts each: taught wordings: all answered
- PASS: 520 names with 4 facts each: nothing wrong, nothing leaked
- **FAIL**: 4 names with every fact: new: at least 60% answered
- **FAIL**: 4 names with every fact: fair: at least 60% answered
- PASS: 4 names with every fact: taught wordings: all answered
- PASS: 4 names with every fact: nothing wrong, nothing leaked
