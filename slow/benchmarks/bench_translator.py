"""The scorecard with the real model. python bench_translator.py asks the tuning questions and writes results_dev.md.
--final and --second ask those questions instead: the first result is kept in results_final.md or results_second.md, later ones
go to results_final_rerun.md or results_second_rerun.md. --quick leaves out the hardware measurements."""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import scorecard  # noqa: E402
from slow.translator import SURE, Qwen, Translator  # noqa: E402

q = scorecard.q


class Remember:
    """The model never sees a name, so the same question always gets the same answer. Ask each one only once."""
    def __init__(self, model):
        self.model, self.known, self.ms = model, {}, []

    def choose(self, question, kind, allowed):
        if (question, kind) not in self.known:
            t = time.perf_counter()
            self.known[question, kind] = self.model.choose(question, kind, allowed)
            self.ms.append((time.perf_counter() - t) * 1000)
        return self.known[question, kind]


def gpu_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.split()[0])


def hardware(idle=(20, 40)):
    """Markdown and {target: reached}. Times are for Translator.ask(), from the text to the answer, without remembering anything."""
    import torch
    before, start = gpu_mb(), time.perf_counter()
    model = Qwen()
    loaded = time.perf_counter() - start
    memories = {k: scorecard.build({n: f for n, f in scorecard.full_world().items() if f[0] == k}) for k in q.RELATIONS}
    asks = {k: Translator(m, model).ask for k, m in memories.items()}
    texts = [(kind, t.format({"person": "Ann", "project": "Atlas"}[kind])) for kind, rs in q.RELATIONS.items() for x in rs.values() for t in x["dev"]]
    calls, choose = [], model.choose
    model.choose = lambda *a: calls.append(1) or choose(*a)
    texts = [(k, t) for k, t in texts if (calls.clear(), asks[k](t), len(calls))[2]]  # only questions that need the model

    def ms(kind, text):
        t = time.perf_counter()
        asks[kind](text)
        return (time.perf_counter() - t) * 1000
    warm = [ms(*texts[i % len(texts)]) for i in range(300)]
    after = []
    for seconds in idle:
        time.sleep(seconds)
        after.append(f"{ms(*texts[0]):.0f} ms after {seconds} s")
    peak, whole, limits = torch.cuda.max_memory_reserved() / 2**30, (gpu_mb() - before) / 1024, scorecard.LIMITS
    model.caches.clear()
    first = {k: ms(k, next(t for kind, t in texts if kind == k)) for k in asks}
    p95 = float(np.percentile(warm, 95))
    reached = {"peak GPU memory": peak <= limits["peak GPU memory, GB"], "warm question": p95 <= limits["warm question, slowest 5% from, ms"]}
    rows = [("Weights", "bfloat16", "bfloat16"), ("Peak GPU memory, enforced", f"{peak:.2f} GB", "4.0 GB"),
            ("The same as Windows sees it, with CUDA itself", f"{whole:.2f} GB", "-"), ("New tokens per question", "0", "24"),
            ("Load the model, file already in the disk cache", f"{loaded:.1f} s", "-"),
            ("First question of each kind, instructions not computed yet", ", ".join(f"{v:.0f} ms" for v in first.values()), "-"),
            ("Warm question, median", f"{np.median(warm):.0f} ms", "-"), ("Warm question, slowest 5% from", f"{p95:.0f} ms", "250 ms"),
            ("Warm question, worst of 300", f"{max(warm):.0f} ms", "-"), ("First question after idling", ", ".join(after), "-")]
    return "| measure | result | limit |\n| --- | --- | --- |\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows), reached, model


def save(name, text):
    first = HERE / f"{name}.md"
    out = first.with_name(f"{name}_rerun.md") if not name.endswith("dev") and first.exists() else first
    out.write_bytes(text.encode("utf-8"))
    print(f"{text}\nwritten to {out.name}")


if __name__ == "__main__":
    split = next((s for s in ("final", "second") if f"--{s}" in sys.argv), "dev")
    table, fast, model = ("Not measured in this run.", {}, Qwen()) if "--quick" in sys.argv else hardware()
    remember = Remember(model)
    text, targets, wrong = scorecard.run(lambda m: Translator(m, remember).ask, split)
    lines = [f"- {c}: \"{t}\" got \"{g}\", expected {e or 'no answer'}" for c, t, e, g in {(c, w): (c, t, e, g) for c, w, t, e, g in wrong}.values()]
    save(f"results_{split}", "\n\n".join([
        f"# Translator, {'tuning' if split == 'dev' else split} questions", f"Least confidence {SURE}. {len(remember.known)} different questions reached the model.",
        text, f"## Wrong answers and leaks: {len(wrong)}", *(["\n".join(lines)] if lines else []), "## Hardware", table,
        "\n".join(f"- {'PASS' if ok else '**FAIL**'}: {t}" for t, ok in (targets | fast).items())]) + "\n")
