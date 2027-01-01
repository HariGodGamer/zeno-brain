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
| Names | A name that could be part of a longer one is never guessed. With a capital letter, number, initial, hyphen, symbol or particle next to it, it is an unknown name. |
| New wordings | Never answered without a yes to "Do you mean: Where does Ann live?" Only an exact yes as the very next message counts. |
| Log of wordings | Local, never in the repository. Nothing reads it in 2B-1b, nothing is promoted without the owner. |
| One name | Is a person or a project, not both. A fact of the other kind is refused. |

Order of importance: no wrong answer, no leak, then speed, then how many questions are answered.

## Scorecard for the translator (2B-1b, propose and confirm)

2B-1 answered new wordings directly and failed: wrong answers on both unseen sets. In 2B-1b the unseen set "third" is asked
once. If a target is missed, we stop and report. No patching.

| Measure | Target |
| --- | --- |
| Wrong answers without a yes, all questions | 0 |
| Wrong proposals on fair questions, also when the fact is not stored | 0 |
| Trick questions that get any question back | at most 12% |
| Fair questions in a new wording that get the right answer or proposal | at least 60% |
| Longer names marked as in "Names" above | no answer and no question back |
| Weights, peak GPU memory | bfloat16, at most 4.0 GB, enforced |
| Time per question, warm, slowest 5% from | at most 250 ms |
| 30 new questions from the owner, at least 20 of them tricks | 0 wrong answers, 0 wrong proposals, at most 2 needless questions in 20 tricks, **before any push** |

0 wrong in 30 questions still allows an error rate of up to about 10%.

## Roadmap

1. `npa/` v1.0: done. `memory/` v0.1: done.
2. **2B-1b: done,** blind test passed with 0 wrong and 2 of 2 allowed needless questions: `slow/translator.py`. A small language model only
   chooses which taught fact is asked for, or none. Code proposes that question, and after a yes the memory answers. Confirmed by:
   the scorecard above.
3. **2B-2:** `slow/reader.py` for questions that need several facts. Dates and numbers are compared by code, not by the model.
4. **Later:** a skill compiler that turns wordings the owner confirmed into taught ones, so they no longer wake the GPU. The
   translator only logs each yes and no for it.
5. **Later:** "sleep", training well-used confirmed facts into an `.npa` update.
