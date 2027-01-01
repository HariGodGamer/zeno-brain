# memory v0.1

Phase 2 of [zeno-brain](../README.md).

**A memory in RAM that answers only when it is sure, in well under 2 ms, and passes everything else on.**

In phase 1 we trained facts into GPT-2's weights. It learned them, and then said them about names it had never been taught.
Here facts stay outside the model. A question is answered directly only if it contains exactly one known name and every other
word in it is explained by one kind of fact. Otherwise you get "route" and a reason, and a language model can take over.
That model is not part of this phase.

It is about 600 lines of Python and NumPy, with no database server.

## Use

From the root of the repository, after `pip install -e .`:

```python
from memory import Memory

m = Memory("brain.log")                                     # or Memory() to keep everything in RAM
m.teach("job", ["What is {0}'s job?", "What does {0} do for a living?"])
m.teach("home", ["Where does {0} live?"])
m.rule("good night", "lights off")                          # a fixed reply

_, job = m.tell("Ann Cook", "job", "baker", "user_direct", source="chat")
m.tell("Ann Cook", "job", "spy", "untrusted")               # kept as a claim, never believed
habit = m.note("Ann Cook buys bread on Mondays", ["Ann Cook"], "user_direct")

print(m.ask("what's ann cook's job").text)                  # baker
print(m.ask("What does Ann Cook's sister do for a living?").reason)   # unknown wording
print(m.ask("Where does Ann Cook live?").reason)            # home is not known

for score, node in m.recall("Ann Cook"):                    # everything connected to the name, strongest first
    print(round(score, 3), node["state"], node["authority"], node["text"])

for _ in range(3):
    m.used(job)                                             # it really helped: strengthen it
facts, meta = m.promotable()[0]                             # meta is ready for NPAFile.append_delta(..., meta=meta)
print(meta["authority"], len(meta["node_ids"]))             # user_direct 1
m.close()
```

## How it works

- **[reflex.py](reflex.py)** decides whether a sentence asks for one known fact. It checks each word and its role, so "Who
  does Ann work for?" and "Who works for Ann?" are different questions. One unexplained word is enough to pass a question on.
- **[graph.py](graph.py)** holds names, facts and habits as nodes. A cue activates its node and activation spreads over up to
  3 hops. Links get stronger by confirmed use and lose half their extra strength every 30 days.
- **[provenance.py](provenance.py)** ranks sources: `user_direct` > `verified_test` > `tool_output` > `untrusted`. A weaker
  source never replaces a stronger one: its statement is kept and flagged, see `conflicts()`. A derived fact is worth no more
  than its weakest source. Only the top two can be promoted into an `.npa` file.
- **[store.py](store.py)** writes every change to a checksummed log and flushes it to disk before the call returns.

## Results

One laptop (Windows 11, Python 3.12), 520 names with 4 facts each. The questions and the scoring were committed before the
matcher was written. The final set was asked once, on finished code.

| Final questions | Asked | Different wordings | Result | Target | |
| --- | --- | --- | --- | --- | --- |
| Taught wordings | 2,080 | 160 | 100% answered | at least 95% | reached |
| **New wordings** | 2,080 | 96 | **31% answered**, the rest passed on | at least 60% | **missed** |
| Known name, but that fact is not stored | 1,500 | 255 | 0 answered | 0 | reached |
| Unknown or misspelled name | 1,500 | 256 | 0 answered | 0 | reached |
| Name in an unrelated sentence, other facts, twisted questions, two names | 2,304 | 192 | 0 answered | 0 | reached |
| Wrong answers in all 9,464 questions | | | 0 | 0 | reached |

| Speed with 10,000 nodes and 100,000 links | Median | Slowest 1% from | Target |
| --- | --- | --- | --- |
| Fixed reply | under 0.01 ms | 0.01 ms | < 2 ms, reached |
| Question answered or passed on | 0.05 ms | 0.09 ms | < 2 ms, reached |
| Recall, one name | 1.62 ms | 2.54 ms | < 10 ms, reached |
| Recall, two names | 1.57 ms | 2.37 ms | < 10 ms, reached |
| Recall right after a change | 4.24 ms | 5.74 ms | < 10 ms, reached |
| Save one fact, flushed to disk | 0.46 ms | 0.74 ms | none |

Read these with care:

- **Two out of three new wordings are passed on.** "What does Ann do?" and "What should I cook for Ann?" are not understood.
  On the tuning questions it was 55%, so the matcher fits the wordings it was developed with better than new ones. Without 8
  synonyms that the author may have picked because of the final questions, it is 27%.
- **Zero wrong answers is not proof of zero.** The trick questions are 192 wordings by the same author who wrote the matcher.
  Zero out of 192 still allows about 1.5% for new ones. Before they were fixed, two rounds of deliberate attacks got through
  with 19 of 126 and 15 of 199 sentences. They are now in [tests/red_team.txt](tests/red_team.txt).
- **Distant associations drown in a dense graph.** With facts only, the top 10 contains 87% of the facts about a project's
  lead when only the project is named. With 20 random links on every node it contains none.

Full tables: [final questions](benchmarks/results_final.md), [tuning questions and speed](benchmarks/results_dev.md).

## Limits

| Situation | What happens |
| --- | --- |
| Two people with the same name | **They are treated as one person.** Give them different names. |
| A source with the wrong tag | The tag comes from your code and is trusted. A web page tagged `user_direct` is believed. |
| Free text | Not understood. Facts must arrive as name, relation and value. |
| Other languages than English | Not supported. |
| Program killed while saving | Nothing confirmed is lost: 8 of 8 kills. An unfinished last line is cut off, with a warning and a copy in `<file>.damaged`. |
| Power loss | **Never tested.** Every change is flushed to disk first. |
| A damaged log | It refuses to open and names the line. There is no repair tool. Log cut exactly between two lines: **not detected.** |
| `forget()` | The fact is no longer used, but **its text stays in the log**, which is not encrypted. |
| Size | The log only grows. The graph keeps at most 10 links per node on average and gives up the weakest. |
| Several programs or threads | One program at a time; a second one is refused. Not safe to share between threads. |

## Reproduce

```
pip install -e .[test]
pytest memory/tests
cd memory/benchmarks
python questions.py             # two deliberately bad memories fail
python bench_memory.py          # tuning questions and speed
python bench_memory.py --final  # the final questions
python blind.py                 # the facts for a blind test with your own questions
```
