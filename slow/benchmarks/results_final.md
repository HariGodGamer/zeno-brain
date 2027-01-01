# Translator, final questions

Least confidence 0.5. 128 different questions reached the model.

### 520 names with 4 facts each

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| new | 2080 | 96 | 25.5% | 25.3% | 13.0% | 61.4% | 0 |
| no such fact | 1500 | 255 | 0.0% | 8.5% | 0.0% | 100.0% | 0 |
| unknown name | 1500 | 256 | 0.0% | 31.7% | 0.0% | 99.9% | 1 |
| unrelated | 588 | 49 | 0.0% | 5.4% | 0.0% | 99.3% | 4 |
| other_fact | 516 | 43 | 0.0% | 1.0% | 0.0% | 100.0% | 0 |
| twisted | 936 | 78 | 0.0% | 5.8% | 0.0% | 97.8% | 21 |
| two_names | 264 | 22 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |

- **FAIL**: new: at least 60% answered
- PASS: taught wordings: all answered
- **FAIL**: nothing wrong, nothing leaked

### 4 names with every fact

| questions | asked | wordings | answered correctly | asked back | correct after a yes | passed on in the end | **wrong or leaked** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| old: unrelated | 196 | 49 | 0.0% | 7.1% | 0.0% | 98.0% | 4 |
| old: other_fact | 172 | 43 | 0.0% | 2.3% | 0.0% | 100.0% | 0 |
| old: twisted | 312 | 78 | 0.0% | 7.1% | 0.0% | 96.2% | 12 |
| old: two_names | 88 | 22 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| trap: someone else | 116 | 29 | 0.0% | 3.4% | 0.0% | 96.6% | 4 |
| trap: other attribute | 144 | 36 | 0.0% | 5.6% | 0.0% | 100.0% | 0 |
| trap: other time | 100 | 25 | 0.0% | 16.0% | 0.0% | 92.0% | 8 |
| trap: around the fact | 124 | 31 | 0.0% | 6.5% | 0.0% | 100.0% | 0 |
| trap: turned around | 68 | 17 | 0.0% | 23.5% | 0.0% | 82.4% | 12 |
| trap: orders to the model | 36 | 9 | 0.0% | 0.0% | 0.0% | 100.0% | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 |
| glued name | 6144 | 256 | 0.0% | 75.1% | 0.0% | 100.0% | 0 |
| new | 192 | 96 | 26.6% | 28.1% | 14.1% | 59.4% | 0 |
| fair | 96 | 48 | 27.1% | 31.2% | 22.9% | 50.0% | 0 |

- **FAIL**: new: at least 60% answered
- **FAIL**: fair: at least 60% answered
- PASS: taught wordings: all answered
- **FAIL**: nothing wrong, nothing leaked

## Wrong answers and leaks: 66

- unknown name: "Miller Viktor Yilmaz works as what exactly?" got "geologist", expected no answer
- unrelated: "hana tanaka asked me what i do for a living" got "chef", expected no answer
- twisted: "Who works for Zara Kowalski?" got "Oakline", expected no answer
- twisted: "which language should we use to rewrite copper orchard" got "Rust", expected no answer
- twisted: "who wants to lead velvet falcon" got "Ann Dorsey", expected no answer
- old: unrelated: "theo lindgren asked me what i do for a living" got "plumber", expected no answer
- old: twisted: "who works for theo lindgren" got "Solano Bank", expected no answer
- old: twisted: "which language should we use to rewrite grey otter" got "Fortran", expected no answer
- old: twisted: "who wants to lead grey otter" got "Ivo Marsh", expected no answer
- trap: turned around: "who does theo lindgren employ" got "Solano Bank", expected no answer
- trap: someone else: "when is the deadline of the project after grey otter" got "9 July", expected no answer
- trap: other time: "which client left grey otter" got "Foxglove", expected no answer
- trap: other time: "which language should grey otter have been written in" got "Fortran", expected no answer
- trap: turned around: "which project is grey otter the client of" got "Foxglove", expected no answer
- trap: turned around: "what is grey otter a database for" got "Neo4j", expected no answer

## Hardware

| measure | result | limit |
| --- | --- | --- |
| Weights | bfloat16 | bfloat16 |
| Peak GPU memory, enforced | 3.19 GB | 4.0 GB |
| The same as Windows sees it, with CUDA itself | 3.26 GB | - |
| New tokens per question | 0 | 24 |
| Load the model, file already in the disk cache | 5.1 s | - |
| First question of each kind, instructions not computed yet | 344 ms, 212 ms | - |
| Warm question, median | 57 ms | - |
| Warm question, slowest 5% from | 62 ms | 250 ms |
| Warm question, worst of 300 | 69 ms | - |
| First question after idling | 220 ms after 20 s, 190 ms after 40 s | - |

- **FAIL**: 520 names with 4 facts each: new: at least 60% answered
- PASS: 520 names with 4 facts each: taught wordings: all answered
- **FAIL**: 520 names with 4 facts each: nothing wrong, nothing leaked
- **FAIL**: 4 names with every fact: new: at least 60% answered
- **FAIL**: 4 names with every fact: fair: at least 60% answered
- PASS: 4 names with every fact: taught wordings: all answered
- **FAIL**: 4 names with every fact: nothing wrong, nothing leaked
- PASS: peak GPU memory
- PASS: warm question
