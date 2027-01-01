# .npa v1.0

Phase 1 of [zeno-brain](../README.md).

**Single-file, crash-safe versioned LoRA updates at raw speed.**

An `.npa` file holds a model's weights in FP16 and a journal of small updates behind them. Each save appends one
update. You can load any version, roll back in a few milliseconds, and attach a note to each update saying where it
came from. "Raw" means what you would otherwise write by hand: one safetensors file for the base and one per update.

It is not faster than safetensors across the board, and it loses some comparisons below. Use it if you want versions,
damage detection and history in one file without paying for them in load time.

## Use

From the root of the repository:

```
pip install -e .
```

```python
import torch
from npa import NPAFile, StaleFileError

f = NPAFile.save_base("model.npa", {"layer.weight": torch.randn(512, 256)})

A, B = 0.01 * torch.randn(512, 8), torch.randn(8, 256)          # W += A @ B; put any LoRA scaling in the factors
one = f.append_delta({"layer.weight": (A, B)}, "lora_factor",
                     meta={"source": "chat", "timestamp": "2027-01-01T12:00:00Z", "label": "first lesson", "authority": 0.9})
two = f.append_delta({"layer.weight": (A, -B)}, "lora_factor")

weights = f.load_snapshot(device="cpu")                         # the current version, as {name: FP16 tensor}
older = f.load_snapshot(one, device="cpu", verify=True)         # any version; verify=True also checks the base
print(f.info(one)["label"], f.info(two))                        # first lesson {}
f.rollback(one)                                                 # make an older version current; nothing is deleted

del weights, older                                              # CPU tensors can be views of the file: free them first
f.compact()                                                     # merge into a new base; drops versions, keeps merged notes
print(f.merged, f.info(one)["source"])                          # [1] chat

other = NPAFile("model.npa")                                    # a second writer
f.append_delta({"layer.weight": (A, B)}, "lora_factor")
try:
    other.append_delta({"layer.weight": (A, B)}, "lora_factor")
except StaleFileError:                                          # the file changed: reopen it and redo the update
    other = NPAFile("model.npa")
```

Two lossy modes, `bitdelta_1bit` and `sparse_topk`, take full tensors instead of factors. They are smaller but not
exact: in the tests behind [benchmarks/data/results.md](benchmarks/data/results.md) they lost 15% to 73% of each update. `SnapshotSwitcher`
switches versions on the GPU without touching the disk.

## Results

One laptop (Windows 11, RTX 5050 8 GB, NVMe SSD), five rank-8 updates, median of 5 runs in milliseconds. Cold loads use
a new process with the files evicted from the cache. Lower is better.

| Model | Task | .npa | raw safetensors | Hugging Face PEFT | .npa against raw |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | save one update | 38.0 | 34.3 | 221 | tie |
| | cold load, base + 5 updates | **1,309** | 1,707 | 4,233 | wins |
| | cold load after compaction | **1,065** | 1,619 | - | wins |
| | switch version on the GPU | 88.7 | 80.0 | **17.5** | **loses** |
| | compaction | 7,673 | **4,338** | - | **loses, 1.8x** |
| GPT-2 | save one update | **5.1** | 6.2 | 30.4 | wins, by 1 ms |
| | cold load, base + 5 updates | **178** | 194 | 588 | wins |
| | cold load after compaction | **137** | 163 | - | wins |
| | switch version on the GPU | 6.9 | 4.6 | **4.0** | **loses** |
| | compaction | 669 | **309** | - | **loses, 2.2x** |

Read these with care:

- **The cold-load lead is a loading trick, not a property of the format.** On Windows, `.npa` reads straight into pinned
  memory. A custom safetensors loader could do the same.
- **PEFT switches versions 5x faster and needs less GPU memory** (3.4 GB instead of 6.0 GB on Qwen), because it keeps
  updates separate from the weights. It pays at run time: a 256-token pass took 125 ms instead of 45 ms with 5 updates.
- **Rare slow saves happen:** the worst of 25 took 134 ms on Qwen (raw: 116) and 37 ms on GPT-2 (raw: 8).
- Save, load and compaction times for `.npa` come from v0.3. v1.0 added the writer lock and metadata, and was only
  checked side by side with v0.3: see below. The raw compaction, compacted-load and switching times and all PEFT times
  are from an earlier session on the same laptop.

| v0.3 against v1.0, same files, alternating runs | v0.3 | v1.0 | v1.0 with metadata |
| --- | --- | --- | --- |
| Qwen: save one update (12 x 5 saves) | 31.2 | 30.7 | 31.0 |
| Qwen: cold load, base + 5 updates (5 runs) | 1,354 | 1,344 | - |
| GPT-2: save one update (12 x 5 saves) | 5.0 | 5.2 | 5.2 |
| GPT-2: cold load, base + 5 updates (11 runs) | 181 | 185 | - |

All of these differences are within the spread of the runs.

Full tables: [.npa v0.3](benchmarks/data/peft_npa_v03.md), [raw and PEFT](benchmarks/data/peft.md), [the lossy modes](benchmarks/data/results.md).

## Limits

| Situation | What happens |
| --- | --- |
| Program killed during a save | The previous version stays intact: 40 of 40 kills. |
| Power loss | **Never tested.** Each save is flushed to disk first, but the folder entry is not flushed after a compaction. |
| A damaged update | Reported by name. The file becomes read-only, versions that do not need it still load, and `repair()` drops the rest after copying the journal to `<file>.damaged`. |
| Damage to only the *last* update | Looks like an interrupted save: you get a warning and the version before it, and the next save replaces it. |
| Last updates wiped to zeros, or file cut exactly between two updates | **Not detected.** It looks as if they were never written. |
| A damaged base | **Not detected by default**, like raw safetensors and PEFT. `verify=True` or `verify_base()` catches it, but has to hash the whole base. |
| `repair()` itself interrupted | The file may lose updates. The full copy is in `<file>.damaged`. |
| Two writers | The second one gets `StaleFileError` and nothing is lost. There is no merging: it must reopen and redo its update. |
| Network drives | Locks may not work there. Keep to one writer. |
| One handle shared between threads | Not supported. Open the file once per thread. |
| Opening a file while it is being written | Can warn about an unfinished save. The versions already finished load normally. |
| Compaction | Drops every version that is not part of the current one. On Windows it fails safely while anyone else has the file open. |
| Metadata | Checked for damage, not for truth: `authority` is whatever the writer claims. At most 64 KB per update. |
| Update ids | Unique within a file at any time, but reused after `repair()`, or after compacting a rolled-back file. Put your own id in the metadata if you need a permanent one. |
| Precision | Everything is stored in FP16. Converting an FP32 model changes almost every weight slightly. |
| Linux and macOS | **Untested so far.** The code is there, and `.github/workflows/tests.yml` is set up to run the tests on Linux. |

Besides the `.npa` file you will see an empty `<file>.lock`. It is safe to delete while nobody is writing.

## File format

Version 3, frozen with v1.0. The layout is described at the top of [format.py](format.py). Files of version 1 and
2 still load and can be written to; `compact()` upgrades them, which metadata needs. Older releases refuse version 3
files instead of misreading them. `tests/data/` holds sample files that every later release must still read.

## Reproduce

From the root of the repository:

```
pip install -e .[test]
pytest
```

The tests take about 15 seconds and need no downloads. GPU tests are skipped without a CUDA GPU.

The benchmarks need Windows (they evict files from its cache and read its disk counters), an NVIDIA GPU with 8 GB and
about 25 GB of free disk space:

```
cd npa/benchmarks
pip install -r requirements-bench.txt
python fetch_data.py                  # 3.6 GB, checked by SHA-256
python bench_peft.py --npa-only       # .npa against the saved raw and PEFT results, about 10 minutes
python bench_peft.py                  # everything again, including raw and PEFT
python bench.py                       # the lossy modes
python bench_remember.py              # teaching GPT-2 facts
```

They overwrite the result files in `npa/benchmarks/data/`. Keep the laptop plugged in and otherwise idle.

## Licence

MIT, see [LICENSE](../LICENSE). The downloaded models and texts have their own licences.
