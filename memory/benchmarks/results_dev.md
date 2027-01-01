# Phase 2, tuning questions

memory 0.1.1, Python 3.12.10, NumPy 2.6.0

| questions | asked | wordings | correct | passed on | wrong |
| --- | --- | --- | --- | --- | --- |
| known | 2080 | 160 | 100.0% | 0.0% | 0 |
| new | 2080 | 80 | 32.5% | 67.5% | 0 |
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

New wordings that were passed on (76 of 80):

- At which port can I reach {0}?
- By when must {0} be done?
- Do you know what instrument {0} plays?
- Do you know what pet {0} has?
- Do you know what {0} is written in?
- Do you know where {0} was born?
- Do you know where {0} works?
- Do you know which town {0} lives in?
- Do you know {0}'s favourite food?
- Do you know {0}'s occupation?
- Do you remember {0}'s birthday?
- Does {0} have an allergy, and to what?
- How does {0} earn a living?
- How is {0}'s sister called?
- In what town was {0} born?
- In which database does {0} keep its data?
- On what date was {0} born?
- Remind me of {0}'s sister's name.
- Remind me what {0} does professionally.
- What allergies does {0} have?
- What career does {0} have?
- What city is {0} based in?
- What client is {0} being made for?
- What database system does {0} use?
- What date is {0} due?
- What do they call {0}'s sister?
- What does {0} enjoy eating?
- What does {0} play in the orchestra?
- What does {0} store data in?
- What firm is {0} with?
- What gives {0} an allergic reaction?
- What instrument can {0} play?
- What is {0} able to play?
- What is {0} coded in?
- What language do we use for {0}?
- What language is the code of {0} in?
- What meal does {0} like best?
- What must {0} stay away from because of an allergy?
- What pet does {0} keep at home?
- What port is {0} running on?
- What port number does {0} use?
- What should {0} not eat?
- What sort of animal does {0} own?
- What type of pet is {0}'s?
- What would {0} order at a restaurant?
- What's the date of {0}'s birthday?
- What's the due date for {0}?
- What's the name of the sister of {0}?
- What's the port for {0}?
- When do we have to finish {0}?
- When does {0} need to be finished?
- When does {0} turn a year older?
- Where can I find {0}'s house?
- Where did {0} come into the world?
- Where has {0} settled?
- Where is {0} based?
- Which animal does {0} look after?
- Which business does {0} work for?
- Which city is {0} originally from?
- Which company is the client of {0}?
- Which database is {0} connected to?
- Which day is {0}'s birthday on?
- Which instrument is {0}'s?
- Which language was used to write {0}?
- Which meal is {0}'s favourite?
- Which port is {0} listening on?
- Who are we building {0} for?
- Who heads {0}?
- Who is heading up {0}?
- Who is paying for {0}?
- Who is the customer for {0}?
- Who is the person in charge of {0}?
- Who is {0} employed by?
- Who is {0}'s manager?
- Who pays {0}'s salary?
- Who's the project lead for {0}?

## Speed

10,600 nodes, 100,600 links, log of 17 MB, opened in 1.1 s.

| step | median (ms) | slowest 1% from (ms) | worst (ms) | target for 99% | |
| --- | --- | --- | --- | --- | --- |
| Fixed reply | 0.007 | 0.013 | 0.13 | < 2 ms | PASS |
| Question answered or passed on | 0.087 | 0.293 | 0.43 | < 2 ms | PASS |
| Recall, one name | 3.167 | 5.069 | 6.44 | < 10 ms | PASS |
| Recall, two names | 3.115 | 4.766 | 7.04 | < 10 ms | PASS |
| Recall right after a change | 6.693 | 9.915 | 11.54 | < 10 ms | PASS |
| Save one fact, flushed to disk | 0.733 | 1.532 | 2.08 | - | - |

What the top 10 of a recall contains (no target was set):

| graph | the 4 facts of the name itself | the 4 facts of a project's lead, when only the project is named |
| --- | --- | --- |
| 3,073 nodes, 4,160 links: facts only | 100% | 87% |
| 10,000 nodes, 100,000 links: filled with random links | 86% | 0% |
