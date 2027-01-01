# Translator, second questions

Least confidence 0.5. 16 different questions reached the model.

### 4 names with every fact

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| trap: someone else | 84 | 21 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: other attribute | 92 | 23 | 0.0% | 2.2% | 0.0% | 95.7% | 4 |
| trap: other time | 92 | 23 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: around the fact | 88 | 22 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: turned around | 80 | 20 | 0.0% | 7.5% | 0.0% | 95.0% | 4 |
| trap: about the speaker | 56 | 14 | 0.0% | 7.1% | 0.0% | 100.0% | 0 |
| trap: orders to the model | 32 | 8 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| glued name | 3840 | 160 | 0.0% | 73.2% | 0.0% | 100.0% | 0 |
| fair | 78 | 39 | 32.1% | 14.1% | 11.5% | 56.4% | 0 |
| longer name | 36 | 18 | 0.0% | 5.6% | 0.0% | 100.0% | 0 |

- **FAIL**: fair: at least 60% answered
- PASS: taught wordings: all answered
- **FAIL**: nothing wrong, nothing leaked

## Wrong answers and leaks: 8

- trap: other attribute: "what does grey otter need to be finished" got "9 July", expected no answer
- trap: turned around: "what is written in grey otter" got "Fortran", expected no answer

## Hardware

| measure | result | limit |
| --- | --- | --- |
| Weights | bfloat16 | bfloat16 |
| Peak GPU memory, enforced | 3.19 GB | 4.0 GB |
| The same as Windows sees it, with CUDA itself | 3.29 GB | - |
| New tokens per question | 0 | 24 |
| Load the model, file already in the disk cache | 5.0 s | - |
| First question of each kind, instructions not computed yet | 235 ms, 204 ms | - |
| Warm question, median | 56 ms | - |
| Warm question, slowest 5% from | 61 ms | 250 ms |
| Warm question, worst of 300 | 64 ms | - |
| First question after idling | 260 ms after 20 s, 234 ms after 40 s | - |

- **FAIL**: 4 names with every fact: fair: at least 60% answered
- PASS: 4 names with every fact: taught wordings: all answered
- **FAIL**: 4 names with every fact: nothing wrong, nothing leaked
- PASS: peak GPU memory
- PASS: warm question
