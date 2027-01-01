# zeno-brain

A modular AI brain that runs on your own computer, built in phases. Each phase has its own folder, tests and documented
limits. [DECISIONS.md](DECISIONS.md) records what is fixed and what comes next.

| Phase | Folder | Status |
| --- | --- | --- |
| 1. Weight archive: `.npa` | [npa/](npa/README.md) | v1.0, file format frozen |
| 2. Memory graph in RAM and a reflex layer | [memory/](memory/README.md) | v0.1.3, answers few new wordings by itself |
| 2B-1. Translator for new wordings, with a small language model | [slow/](slow/README.md) | **not good enough yet**: 2 of 149 unseen tricks answered wrongly, 32% of new wordings answered |

## Phase 1: .npa v1.0

**Single-file, crash-safe versioned LoRA updates at raw speed.**

An `.npa` file holds a model's weights and a journal of small updates behind them. Each save appends one update. You can
load any version, roll back in a few milliseconds, and attach a note to each update saying where it came from. "Raw"
means what you would otherwise write by hand: one safetensors file for the base and one per update.

```
pip install -e .
```

```python
import torch
from npa import NPAFile

f = NPAFile.save_base("model.npa", {"layer.weight": torch.randn(512, 256)})
A, B = 0.01 * torch.randn(512, 8), torch.randn(8, 256)                                # W += A @ B
one = f.append_delta({"layer.weight": (A, B)}, "lora_factor", meta={"source": "chat"})
two = f.append_delta({"layer.weight": (A, -B)}, "lora_factor")
weights = f.load_snapshot(one, device="cpu")                                          # any version
f.rollback(one)                                                                       # nothing is deleted
```

### Where it wins and loses

Qwen2.5-1.5B with five rank-8 updates on one Windows laptop (RTX 5050 8 GB), median of 5 runs in milliseconds. Lower is
better.

| Task | .npa | raw safetensors | Hugging Face PEFT | .npa against raw |
| --- | --- | --- | --- | --- |
| Save one update | 38.0 | 34.3 | 221 | tie |
| Cold load, base + 5 updates | **1,309** | 1,707 | 4,233 | wins |
| Cold load after compaction | **1,065** | 1,619 | - | wins |
| Switch version on the GPU | 88.7 | 80.0 | **17.5** | **loses** |
| Compaction | 7,673 | **4,338** | - | **loses, 1.8x** |

The cold-load lead is a loading trick that a custom safetensors loader could copy, not a property of the format. These
times come from v0.3; v1.0 was checked side by side on saves and cold loads and is as fast within the spread of the runs.

### Main limits

- Linux: tests pass on GitHub's Ubuntu machine, CPU only. **Linux with a GPU and macOS are untested.**
- **Power loss was never tested.** Killing the program during a save was: 40 of 40 kills left the previous version intact.
- A damaged base is not detected by default, only with `verify=True`.
- Damage to only the last update looks like an interrupted save, and updates wiped to zeros go unnoticed.
- A second writer is refused, not merged.
- Everything is stored in FP16.

[npa/README.md](npa/README.md) has the GPT-2 results, the complete table of limits, the file format and how to reproduce
the benchmarks.

## Phase 2: memory v0.1.3

**A memory in RAM that answers only when it is sure, in well under 2 ms, and passes everything else on.**

Facts stay outside the model, each with a permanent id, a time and a source rank. Untrusted text can be remembered, but never
believed.

- **Good:** 0 wrong answers in 9,464 test questions, 5,304 of them tricks, and 0 in a blind test with 30 questions from someone
  else. Recall from 10,000 nodes takes a few milliseconds.
- **Bad:** only 11% of questions in a new wording are answered directly. The target was 60%. It was 31% until we closed a leak
  with names that contain another name. The rest is passed on. [slow/](slow/README.md) is
  the first try at a language model for it.

[memory/README.md](memory/README.md) has the results, the limits and an example.

## Tests

```
pip install -e .[test]
pytest
```

They take about 40 seconds and need no downloads. GPU tests are skipped without a CUDA GPU, and the test with the language model
without that model.

## Licence

MIT, see [LICENSE](LICENSE).
