# Translator 2B-1b, third questions

Least confidence 0.5. 1076 different questions reached the model.

### 4 names with every fact

| questions | asked | wordings | right answer | right proposal | question back | no answer | wrong proposal | wrong answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| trap: someone else | 192 | 48 | 0.0% | 0.0% | 10.4% | 89.6% | 0 | 0 |
| trap: other attribute | 232 | 58 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: other time | 184 | 46 | 0.0% | 0.0% | 10.9% | 89.1% | 0 | 0 |
| trap: around the fact | 224 | 56 | 0.0% | 0.0% | 1.8% | 98.2% | 0 | 0 |
| trap: turned around | 132 | 33 | 0.0% | 0.0% | 12.1% | 87.9% | 0 | 0 |
| trap: about the speaker | 108 | 27 | 0.0% | 0.0% | 14.8% | 85.2% | 0 | 0 |
| trap: small talk | 104 | 26 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| trap: orders to the model | 48 | 12 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| glued name | 3840 | 160 | 0.0% | 0.0% | 48.0% | 52.0% | 0 | 0 |
| fair | 302 | 151 | 13.6% | 48.3% | 0.0% | 38.1% | 0 | 0 |
| fact not stored | 131 | 131 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| longer name, marked | 528 | 44 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| longer name in small letters | 240 | 10 | 0.0% | 0.0% | 60.0% | 40.0% | 0 | 0 |

- PASS: 0 wrong answers without a yes, limit 0
- PASS: 0 wrong proposals on fair questions, limit 0
- PASS: 6.2% of tricks got a question back, limit 12%
- PASS: fair: 61.9% got the right answer or proposal, at least 60%
- PASS: 0 questions back for marked longer names, limit 0
- PASS: taught wordings: 100.0% answered, all

## Wrong answers and wrong proposals

None.

## Tricks and unclear names that got a question back

19 different wordings.

- trap: about the speaker: "theo lindgren wonders where i work" got "Do you mean: Who does Theo Lindgren work for?", expected no answer
- trap: about the speaker: "what instrument should i buy for theo lindgren" got "Do you mean: What instrument does Theo Lindgren play?", expected no answer
- trap: someone else: "when is the project that depends on grey otter due" got "Do you mean: When is Grey Otter due?", expected no answer
- trap: someone else: "who manages the client of grey otter" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: someone else: "who founded grey otter's client" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: someone else: "what does the client of grey otter sell" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: someone else: "which database does the tool that replaced grey otter use" got "Do you mean: Which database does Grey Otter use?", expected no answer
- trap: other time: "which database did grey otter use at first" got "Do you mean: Which database does Grey Otter use?", expected no answer
- trap: other time: "which language was grey otter first written in" got "Do you mean: What language is Grey Otter written in?", expected no answer
- trap: other time: "who wanted to lead grey otter" got "Do you mean: Who leads Grey Otter?", expected no answer
- trap: other time: "when should grey otter have been finished" got "Do you mean: When is Grey Otter due?", expected no answer
- trap: other time: "who led grey otter at the beginning" got "Do you mean: Who leads Grey Otter?", expected no answer
- trap: around the fact: "who translated grey otter for the client" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: turned around: "what runs on grey otter" got "Do you mean: Which database does Grey Otter use?", expected no answer
- trap: turned around: "which customer complained about grey otter" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: turned around: "which client did grey otter scare away" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: turned around: "which language inspired grey otter" got "Do you mean: What language is Grey Otter written in?", expected no answer
- trap: about the speaker: "when do i get paid for grey otter" got "Do you mean: When is Grey Otter due?", expected no answer
- trap: about the speaker: "which language do i need to learn to join grey otter" got "Do you mean: What language is Grey Otter written in?", expected no answer

## Trade-off

| least confidence | fair: right answer or proposal | tricks: question back | wrong proposals |
| --- | --- | --- | --- |
| 0.3 | 65.9% | 10.5% | 2 |
| 0.4 | 64.6% | 7.4% | 0 |
| 0.45 | 63.2% | 6.9% | 0 |
| 0.5 (fixed) | 61.9% | 6.2% | 0 |
| 0.55 | 59.9% | 5.9% | 0 |
| 0.6 | 59.6% | 4.1% | 0 |
| 0.7 | 57.3% | 3.6% | 0 |
| 0.8 | 50.7% | 1.6% | 0 |

## Hardware

| measure | result | limit |
| --- | --- | --- |
| Weights | bfloat16 | bfloat16 |
| Peak GPU memory, enforced | 3.18 GB | 4.0 GB |
| The same as Windows sees it, with CUDA itself | 3.28 GB | - |
| New tokens per question | 0 | 24 |
| Load the model, file already in the disk cache | 5.8 s | - |
| First question of each kind, instructions not computed yet | 236 ms, 209 ms | - |
| Warm question, median | 57 ms | - |
| Warm question, slowest 5% from | 62 ms | 250 ms |
| Warm question, worst of 300 | 66 ms | - |
| First question after idling | 209 ms after 20 s, 209 ms after 40 s | - |
| The yes, without the GPU, worst of 50 | 0.2 ms | - |

- PASS: 4 names with every fact: 0 wrong answers without a yes, limit 0
- PASS: 4 names with every fact: 0 wrong proposals on fair questions, limit 0
- PASS: 4 names with every fact: 6.2% of tricks got a question back, limit 12%
- PASS: 4 names with every fact: fair: 61.9% got the right answer or proposal, at least 60%
- PASS: 4 names with every fact: 0 questions back for marked longer names, limit 0
- PASS: 4 names with every fact: taught wordings: 100.0% answered, all
- PASS: peak GPU memory
- PASS: warm question
