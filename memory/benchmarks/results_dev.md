# Phase 2, tuning questions

memory 0.1.0, Python 3.12.10, NumPy 2.6.0

| questions | asked | wordings | correct | passed on | wrong |
| --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0 |
| new | 2080 | 80 | 55.2% | 44.8% | 0 |
| no such fact | 1500 | 239 | 0.0% | 100.0% | 0 |
| unknown name | 1500 | 238 | 0.0% | 100.0% | 0 |
| unrelated | 336 | 28 | 0.0% | 100.0% | 0 |
| other_fact | 276 | 23 | 0.0% | 100.0% | 0 |
| twisted | 528 | 44 | 0.0% | 100.0% | 0 |
| two_names | 156 | 13 | 0.0% | 100.0% | 0 |

- PASS: known wordings: at least 95% correct
- **FAIL**: new wordings: at least 60% correct
- PASS: no wrong answer to an answerable question
- PASS: no answer to a question that must be passed on

New wordings that were passed on (36 of 80):

- At which port can I reach {0}?
- Does {0} have an allergy, and to what?
- How does {0} earn a living?
- How is {0}'s sister called?
- Remind me what {0} does professionally.
- What city is {0} based in?
- What client is {0} being made for?
- What database system does {0} use?
- What do they call {0}'s sister?
- What does {0} play in the orchestra?
- What does {0} store data in?
- What firm is {0} with?
- What gives {0} an allergic reaction?
- What is {0} able to play?
- What language do we use for {0}?
- What must {0} stay away from because of an allergy?
- What pet does {0} keep at home?
- What port is {0} running on?
- What should {0} not eat?
- What would {0} order at a restaurant?
- When do we have to finish {0}?
- When does {0} turn a year older?
- Where can I find {0}'s house?
- Where did {0} come into the world?
- Where has {0} settled?
- Where is {0} based?
- Which animal does {0} look after?
- Which city is {0} originally from?
- Which company is the client of {0}?
- Which database is {0} connected to?
- Which language was used to write {0}?
- Which port is {0} listening on?
- Who are we building {0} for?
- Who is heading up {0}?
- Who is paying for {0}?
- Who pays {0}'s salary?

## Speed

10,600 nodes, 100,600 links, log of 17 MB, opened in 0.6 s.

| step | median (ms) | slowest 1% from (ms) | worst (ms) | target for 99% | |
| --- | --- | --- | --- | --- | --- |
| Fixed reply | 0.004 | 0.005 | 0.02 | < 2 ms | PASS |
| Question answered or passed on | 0.048 | 0.075 | 0.24 | < 2 ms | PASS |
| Recall, one name | 1.474 | 2.362 | 2.98 | < 10 ms | PASS |
| Recall, two names | 1.487 | 2.195 | 3.26 | < 10 ms | PASS |
| Recall right after a change | 3.606 | 4.612 | 5.35 | < 10 ms | PASS |
| Save one fact, flushed to disk | 0.421 | 0.710 | 0.93 | - | - |

What the top 10 of a recall contains (no target was set):

| graph | the 4 facts of the name itself | the 4 facts of a project's lead, when only the project is named |
| --- | --- | --- |
| 3,073 nodes, 4,160 links: facts only | 100% | 87% |
| 10,000 nodes, 100,000 links: filled with random links | 86% | 0% |
