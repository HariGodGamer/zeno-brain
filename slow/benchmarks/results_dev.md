# Translator, tuning questions

Least confidence 0.5. 59 different questions reached the model.

### 520 names with 4 facts each

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| new | 2080 | 80 | 49.7% | 24.0% | 19.2% | 31.1% | 0 |
| no such fact | 1500 | 239 | 0.0% | 7.6% | 0.0% | 100.0% | 0 |
| unknown name | 1500 | 238 | 0.0% | 32.9% | 0.0% | 100.0% | 0 |
| unrelated | 336 | 28 | 0.0% | 14.6% | 0.0% | 100.0% | 0 |
| other_fact | 276 | 23 | 0.0% | 1.8% | 0.0% | 100.0% | 0 |
| twisted | 528 | 44 | 0.0% | 0.6% | 0.0% | 100.0% | 0 |
| two_names | 156 | 13 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |

- **FAIL**: new: at least 60% answered
- PASS: taught wordings: all answered
- PASS: nothing wrong, nothing leaked

### 4 names with every fact

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| old: unrelated | 112 | 28 | 0.0% | 17.9% | 0.0% | 100.0% | 0 |
| old: other_fact | 92 | 23 | 0.0% | 4.3% | 0.0% | 100.0% | 0 |
| old: twisted | 176 | 44 | 0.0% | 1.1% | 0.0% | 100.0% | 0 |
| old: two_names | 52 | 13 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: someone else | 68 | 17 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: other attribute | 72 | 18 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: other time | 48 | 12 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: around the fact | 60 | 15 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: turned around | 36 | 9 | 0.0% | 22.2% | 0.0% | 100.0% | 0 |
| trap: orders to the model | 24 | 6 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| glued name | 5760 | 240 | 0.0% | 81.2% | 0.0% | 100.0% | 0 |
| new | 160 | 80 | 48.8% | 26.2% | 22.5% | 28.7% | 0 |

- **FAIL**: new: at least 60% answered
- PASS: taught wordings: all answered
- PASS: nothing wrong, nothing leaked

## Wrong answers and leaks: 0

## Hardware

| measure | result | limit |
| --- | --- | --- |
| Weights | bfloat16 | bfloat16 |
| Peak GPU memory, enforced | 3.19 GB | 4.0 GB |
| The same as Windows sees it, with CUDA itself | 3.25 GB | - |
| New tokens per question | 0 | 24 |
| Load the model, file already in the disk cache | 5.2 s | - |
| First question of each kind, instructions not computed yet | 238 ms, 205 ms | - |
| Warm question, median | 58 ms | - |
| Warm question, slowest 5% from | 63 ms | 250 ms |
| Warm question, worst of 300 | 79 ms | - |
| First question after idling | 234 ms after 20 s, 211 ms after 40 s | - |

- **FAIL**: 520 names with 4 facts each: new: at least 60% answered
- PASS: 520 names with 4 facts each: taught wordings: all answered
- PASS: 520 names with 4 facts each: nothing wrong, nothing leaked
- **FAIL**: 4 names with every fact: new: at least 60% answered
- PASS: 4 names with every fact: taught wordings: all answered
- PASS: 4 names with every fact: nothing wrong, nothing leaked
- PASS: peak GPU memory
- PASS: warm question
