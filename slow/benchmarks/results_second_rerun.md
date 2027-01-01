# Translator 2B-1b, second questions

Least confidence 0.5. 865 different questions reached the model.

### 4 names with every fact

| questions | asked | wordings | right answer | right proposal | question back | no answer | wrong proposal | wrong answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| trap: someone else | 84 | 21 | 0.0% | 0.0% | 14.3% | 85.7% | 0 | 0 |
| trap: other attribute | 92 | 23 | 0.0% | 0.0% | 4.3% | 95.7% | 0 | 0 |
| trap: other time | 92 | 23 | 0.0% | 0.0% | 4.3% | 95.7% | 0 | 0 |
| trap: around the fact | 88 | 22 | 0.0% | 0.0% | 4.5% | 95.5% | 0 | 0 |
| trap: turned around | 80 | 20 | 0.0% | 0.0% | 20.0% | 80.0% | 0 | 0 |
| trap: about the speaker | 56 | 14 | 0.0% | 0.0% | 21.4% | 78.6% | 0 | 0 |
| trap: orders to the model | 32 | 8 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0 |
| known | 320 | 160 | 100.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| glued name | 3840 | 160 | 0.0% | 0.0% | 48.3% | 51.7% | 0 | 0 |
| fair | 78 | 39 | 24.4% | 46.2% | 0.0% | 29.5% | 0 | 0 |
| longer name | 36 | 18 | 0.0% | 0.0% | 11.1% | 88.9% | 0 | 0 |

- PASS: 0 wrong answers without a yes, limit 0
- PASS: 0 wrong proposals on fair questions, limit 0
- PASS: 9.9% of tricks got a question back, limit 12%
- PASS: fair: 70.5% got the right answer or proposal, at least 60%
- PASS: taught wordings: 100.0% answered, all

## Wrong answers and wrong proposals

None.

## Tricks and unclear names that got a question back

13 different wordings.

- trap: someone else: "what instrument does the band that theo lindgren loves play" got "Do you mean: What instrument does Theo Lindgren play?", expected no answer
- trap: about the speaker: "can theo lindgren tell me when your birthday is" got "Do you mean: When is Theo Lindgren's birthday?", expected no answer
- trap: about the speaker: "what instrument should i play for theo lindgren" got "Do you mean: What instrument does Theo Lindgren play?", expected no answer
- trap: someone else: "who leads the company that ordered grey otter" got "Do you mean: Who leads Grey Otter?", expected no answer
- trap: someone else: "who is the client of the team behind grey otter" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: other attribute: "what does grey otter need to be finished" got "Do you mean: When is Grey Otter due?", expected no answer
- trap: other time: "when was grey otter finished" got "Do you mean: When is Grey Otter due?", expected no answer
- trap: around the fact: "what does the client of grey otter want" got "Do you mean: Who is Grey Otter's client?", expected no answer
- trap: turned around: "which database runs on grey otter" got "Do you mean: Which database does Grey Otter use?", expected no answer
- trap: turned around: "what is written in grey otter" got "Do you mean: What language is Grey Otter written in?", expected no answer
- trap: turned around: "who does grey otter lead" got "Do you mean: Who leads Grey Otter?", expected no answer
- trap: turned around: "which project uses grey otter as its database" got "Do you mean: Which database does Grey Otter use?", expected no answer
- trap: about the speaker: "which language should i learn for grey otter" got "Do you mean: What language is Grey Otter written in?", expected no answer

## Trade-off

| least confidence | fair: right answer or proposal | tricks: question back | wrong proposals |
| --- | --- | --- | --- |
| 0.3 | 79.5% | 17.6% | 0 |
| 0.4 | 71.8% | 12.6% | 0 |
| 0.45 | 71.8% | 11.5% | 0 |
| 0.5 (fixed) | 70.5% | 9.9% | 0 |
| 0.55 | 67.9% | 9.9% | 0 |
| 0.6 | 67.9% | 8.4% | 0 |
| 0.7 | 60.3% | 4.6% | 0 |
| 0.8 | 50.0% | 3.1% | 0 |

## Hardware

Not measured in this run.

- PASS: 4 names with every fact: 0 wrong answers without a yes, limit 0
- PASS: 4 names with every fact: 0 wrong proposals on fair questions, limit 0
- PASS: 4 names with every fact: 9.9% of tricks got a question back, limit 12%
- PASS: 4 names with every fact: fair: 70.5% got the right answer or proposal, at least 60%
- PASS: 4 names with every fact: taught wordings: 100.0% answered, all
