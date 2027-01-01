# Decisions

What is fixed, what counts as done, and what comes next. Read this before changing anything. A decision here changes only when
the owner says so, and then this file changes in the same commit.

## Way of working

- Plan first. Nothing is changed, downloaded or pushed before the owner's "GO".
- Losses are reported as losses. A missed target stays in the tables.
- Questions and scoring are committed before the code they test. The final set is asked once; its first result is never
  overwritten. A set that made us change the code is used up and can never be a blind test again.
- Commits carry the GitHub noreply address only. No model weights, logs or personal data in the repository.

## Boundaries

| Part | Fixed |
| --- | --- |
| `npa/` | File format v1.0 is frozen. `format.py` and `lock.py` are not touched. |
| `memory/` | At most 600 lines, Python and NumPy, never PyTorch. Never imports `slow/`. |
| `memory/reflex.py` | No grammar tricks to answer more. Changes may only make it stricter. |
| `slow/` | May import `memory/`. Needs PyTorch and a GPU. |
| Authority | `user_direct` > `verified_test` > `tool_output` > `untrusted`. Nothing a model says is stored above `untrusted`. |
| Names | A name that could be part of a longer one is never guessed: "Do you mean Ann?" |
| One name | Is a person or a project, not both. A fact of the other kind is refused. |

Order of importance: no wrong answer, no leak, then speed, then how many questions are answered.

## Scorecard for the translator (2B-1)

| Measure | Target |
| --- | --- |
| Wrong answers and leaks, all trick sets | 0 |
| Questions in a new wording answered, reflex and translator together | at least 60% |
| "Do you mean ...?" | counted apart, never as answered |
| Weights | bfloat16, never FP32 |
| Peak GPU memory | at most 4.0 GB, enforced |
| New tokens per question | at most 24 |
| Time per question, warm, slowest 5% from | at most 250 ms |
| Load time, first question after idling | reported, no target |
| 30 new questions from the owner, at least 20 of them tricks | 0 wrong, **before any push** |

0 wrong in 30 questions still allows an error rate of up to about 10%.

## Roadmap

1. `npa/` v1.0: done. `memory/` v0.1: done.
2. **2B-1, now:** `slow/translator.py`. A small language model only chooses which taught fact is asked for, or none. Code looks
   the fact up. Confirmed by: the scorecard above.
3. **2B-2:** `slow/reader.py` for questions that need several facts. Dates and numbers are compared by code, not by the model.
4. **Later:** a skill compiler that turns wordings the owner confirmed into taught ones, so they no longer wake the GPU. The
   translator only logs candidates for it. A candidate is never used before the owner confirmed it.
5. **Later:** "sleep", training well-used confirmed facts into an `.npa` update.
