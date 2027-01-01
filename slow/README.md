# slow: the translator (phase 2B-1b)

Part of [zeno-brain](../README.md).

**It understands new wordings of questions the memory was taught, and asks before it answers.**

```
You:   Who is Ann employed by?
Brain: Do you mean: Who does Ann work for?
You:   yes
Brain: Ann, employer: Brightwater
```

The [memory](../memory/README.md) answers only wordings it was taught. For any other question a small language model,
Qwen2.5-1.5B-Instruct, chooses which taught fact is asked for, or none. Code checks the choice and proposes that question. Only
after a yes does the memory answer. The model never sees a known name or a stored value, writes no text, and nothing it says is
stored in the memory.

**Status:** all targets reached on one unseen question set and in a blind test with 30 questions from someone else, there without
any room to spare. Two flaws are known, see below.

## Results

151 fair questions in a new wording, 306 tricks and 54 forms of longer names, committed before the code and
[asked once](benchmarks/results_third.md). The same person wrote the questions and the code.

| Unseen set | Result | Target |
| --- | --- | --- |
| Wrong answers without a yes | 0 | 0 |
| Wrong proposals on fair questions | 0 | 0 |
| Fair questions with the right answer or proposal | **61.9%**, of which 13.6% were answered by the memory alone | at least 60% |
| Tricks that got a needless question back | 6.2% | at most 12% |
| Longer names marked by a capital, number, sign, initial or title, such as "Ann Miller" or "Ann 2" | never answered, never asked back | the same |

Read these with care:

- **60% is reached by a hair.** With 151 wordings, the true value may lie anywhere between 54% and 70%. On an
  [older set](benchmarks/results_final_rerun.md), already used to choose the limit, one group of new wordings reached only 51% to
  56%, and another 76%.
- **Questions about projects do much better than questions about people:** 75% against 54%. The worst are favorite food (2 of 10),
  allergy (3 of 9) and home (4 of 10).
- **Zero is not proof of zero.** None wrong in 151 wordings still allows about 2%.
- **A careless yes still gets a wrong fact.** "Who wanted to lead Grey Otter?" is asked back as "Who leads Grey Otter?". That is
  why the answer repeats the name and the fact.
- **Small letters hide longer names.** "where is becker ann based" may be about Ann or about Becker Ann. It is never answered
  directly, but 60% of such questions get a proposal, which spells out the name it means.
- Trying the new scoring on the memory alone showed a leak with signs ("Atlas+"). It was fixed before the run, so that one of the
  54 forms was no longer unseen.

### Blind test

[30 questions](benchmarks/blind_questions.txt) from the owner of the project, not from the author of the code, asked once on the
finished code. [Every line of the result](benchmarks/results_blind.md):

| | Result | Target |
| --- | --- | --- |
| Wrong answers, wrong proposals | 0, 0 | 0, 0 |
| 20 tricks | 18 passed on, **2 needless questions** | at most 2 needless questions |
| 10 answerable questions | 5 answered by the memory alone, 2 right proposals, **3 passed on** | none |

- Of the 5 questions that the memory could not answer alone, the translator rescued only 2.
- None wrong in 30 still allows an error rate of up to about 10%.
- Some tricks resembled examples the owner had seen in earlier reports, and nothing was typed in small letters.

### Known flaws

Both were found by the blind test and are left in, so that the test belongs to this code.

- **Reversed questions fool the model.** "What is Iron Meadow a database for?" is asked back as "Which database does Iron Meadow
  use?", and "Which project is Hidden Thunder the client for?" as "Who is Hidden Thunder's client?". The model is 0.94 sure of
  both, more than of either right proposal (0.83 and 0.62), so no limit helps. A careless yes would get a wrong fact.
- **"Coding" and "written" are read as the same word.** "What coding language is Distant Anchor written in?" then looks as if it
  says something twice and is passed on before the model is asked. This loses an answer, it never gives a wrong one.

### The limit

| Least confidence, same answers of the model | Right answer or proposal | Tricks asked back | Wrong proposals |
| --- | --- | --- | --- |
| 0.3 | 65.9% | 10.5% | 2 |
| 0.4 | 64.6% | 7.4% | 0 |
| **0.5, used** | **61.9%** | **6.2%** | **0** |
| 0.6 | 59.6% | 4.1% | 0 |
| 0.7 | 57.3% | 3.6% | 0 |

The limit was fixed before the run. Changing it now because of this table would need a new unseen set.

| Measure, RTX 5050 Laptop 8 GB | Result | Limit |
| --- | --- | --- |
| Weights | bfloat16 | never FP32 |
| Peak GPU memory | 3.18 GB | 4.0 GB, enforced |
| New tokens per question | 0 | - |
| Load the model, file already in the disk cache | 5.8 s | - |
| First question of a kind after loading | 209 to 236 ms | - |
| First question after idling 20 s or 40 s | 209 ms | - |
| Warm question, median | 57 ms | - |
| Warm question, slowest 5% from | 62 ms | 250 ms |
| The yes, without the GPU | at most 0.2 ms | - |

### What failed before

Phase 2B-1 answered new wordings directly. Both of its unseen sets failed: [15 kinds of wrong answers](benchmarks/results_final.md),
and after stricter checks still [2 of 149 tricks](benchmarks/results_second.md), at 26% and 32% of new wordings. The model was wrong
with a confidence of up to 0.93, so no limit could separate tricks from fair questions. Those two sets are used up. They were used
to choose the checks and the limit of this version.

## How it works

1. The memory is asked first. If it answers, the model is not used.
2. A capital letter, number, sign, initial or title next to a known name makes it a longer, unknown name. Nothing is proposed.
3. Code refuses questions about "my" or "your" things, with words such as "going", "last" or "ago", and about things that no taught
   wording mentions.
4. The model looks at the question twice, with the facts in opposite orders. The average must reach 0.5.
5. Code checks that the chosen fact is stored and proposes the taught question for it.
6. **A proposal lives for one message.** Only an exact yes ("yes", "y", "yeah", "yep") as the very next message counts. A no, a new
   question or anything else ends it at once.

## Use

It needs a CUDA GPU, `pip install -e .[slow]` and the model (3.1 GB, not in this repository) in
`slow/models/Qwen2.5-1.5B-Instruct`.

```python
from memory import Memory
from slow.translator import Qwen, Translator

m = Memory()
m.teach("employer", ["Who does {0} work for?", "At which company is {0} employed?"], kind="person")
m.tell("Ann", "employer", "Brightwater", "user_direct")
t = Translator(m, Qwen(), log="brain.templates.jsonl")       # one Translator for each conversation
a = t.ask("Who is Ann employed by?")       # a.kind: "ask" (a question back), "memory" (an answer) or "route" (no answer)
a = t.ask("yes")                           # a.text: "Ann, employer: Brightwater", a.fact["value"]: "Brightwater"
```

Pass only what the user typed to `ask()`. Text from a web page could contain a "yes".

## The log, a hook for a later phase

With `log=`, every yes and no to a new wording adds one line:

```json
{"time": 1798813704.5, "template": "Who is X employed by?", "kind": "person", "relation": "employer", "confidence": 0.776, "event": "confirmed", "by": "user_direct"}
```

Nothing reads it yet, and a confirmed wording is still asked back. A later phase could suggest wordings with several yeses and no
"no" to the owner, who can then teach them, so that they no longer need the GPU. The known name is left out, but **other private
words in the question are not**, such as an unknown name in small letters. Keep the file local.

## Reproduce

```
pytest slow/tests                                      # the real model is tested only where it is installed
python slow/benchmarks/scorecard.py                    # three deliberately bad translators fail
python slow/benchmarks/bench_translator.py --third     # the set above again, results_third_rerun.md
python slow/benchmarks/blind.py                        # facts for a new blind test
```

Not tested: other languages, other models, other GPUs, Linux with a GPU, questions about more than one fact.
