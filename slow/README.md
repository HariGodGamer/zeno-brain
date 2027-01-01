# slow: the translator (phase 2B-1)

Part of [zeno-brain](../README.md).

**Status: not good enough yet. It misses both main targets: zero wrong answers and 60% of new wordings.**

The [memory](../memory/README.md) answers only wordings it was taught. The translator is meant to understand new ones. A small
language model, Qwen2.5-1.5B-Instruct, sees the question with X in place of the name and chooses which taught fact is asked
for, or none. Code checks that choice, and the memory gives the answer. The model never sees a name or a stored value, writes no
text, and nothing it says is stored in the memory.

## Results

Every set was written and committed before the code it tested, and asked once. That first result is in the table. The code was
made stricter after the first final run failed, so the two rows come from different versions. The author of the code also wrote
the questions.

| Unseen questions | Trick wordings answered wrongly | New wordings answered | Asked back first, then right | Targets |
| --- | --- | --- | --- | --- |
| [First final set](benchmarks/results_final.md), 520 names | **15**, counting both worlds (66 wrong answers) | 25.5% | 13.0% | **both missed** |
| [Second set](benchmarks/results_second.md), stricter code | **2 of 149** (8 wrong answers) | 32.1% | 11.5% | **both missed** |

The targets were 0 wrong and at least 60% answered. Taught wordings were all answered. On the questions used for tuning, nothing
was wrong in either version, which shows how little a tuning set proves.

The two that are still wrong: "What does Grey Otter need to be finished?" is taken for the deadline, and "What is written in Grey
Otter?" for the language. They are left in, so that the code is the code that was measured.

| Measure, RTX 5050 Laptop 8 GB | Result | Limit |
| --- | --- | --- |
| Weights | bfloat16 | never FP32 |
| Peak GPU memory | 3.19 GB | 4.0 GB, enforced |
| New tokens per question | 0 | 24 |
| Load the model, file already in the disk cache | 5.0 s | - |
| First question of a kind after loading | 204 to 235 ms | - |
| First question after idling 20 s or 40 s | 260 ms, 234 ms | - |
| Warm question, median | 56 ms | - |
| Warm question, slowest 5% from | 61 ms | 250 ms |

## Why it fails

- **The model is wrong with confidence.** "What is Grey Otter a database for?" got 0.93, more than most fair questions. No limit
  separates the two. In the second set, 4 tricks got past the code checks, and the model stopped only 2 of them.
- **Code checks cost answers.** With a perfect model, the present checks would still let through only 42% of the new wordings in
  the second set. Loosening them lets tricks through.
- **Each new set found new holes.** More checks would fix the known ones and say nothing about the next.

## How it works

1. The memory is asked first. If it answers, the model is not used.
2. If the name could be part of a longer one, or has no capital letter, the answer is a question back: "Do you mean Ann?"
3. Code refuses questions that mention a word of another fact, another time, an unknown thing, or who does what the wrong way
   round.
4. The model looks at the question twice, with the facts in opposite orders. Both looks must agree with a confidence of at least
   0.5. That limit was chosen on tuning questions and generated tricks.
5. Code checks the chosen fact again, and the memory is asked in a taught wording.

Understood wordings can be logged, without names, as candidates for a later phase. Nothing reads that log.

## Use

It needs a CUDA GPU, `pip install -e .[slow]` and the model (3.1 GB, not in this repository) in
`slow/models/Qwen2.5-1.5B-Instruct`.

```python
from memory import Memory
from slow.translator import Qwen, Translator

m = Memory()
m.teach("employer", ["Who does {0} work for?", "At which company is {0} employed?"], kind="person")
m.tell("Ann", "employer", "Brightwater", "user_direct")
t = Translator(m, Qwen(), log="brain.templates.jsonl")
a = t.ask("Who is Ann employed by?")       # a.kind: "memory", "ask" (a.text is a question back) or "route" (no answer)
```

The more wordings are taught, the less it asks back. After a yes to "Do you mean Ann?", call `t.ask(text, sure=True)`.

## Reproduce

```
pytest slow/tests                                      # the real model is tested only where it is installed
python slow/benchmarks/bench_translator.py             # tuning questions, results_dev.md
python slow/benchmarks/bench_translator.py --second    # the second set again, results_second_rerun.md
```

Not tested: other languages, other models, other GPUs, Linux with a GPU, questions about more than one fact.
