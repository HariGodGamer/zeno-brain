"""NPA v0.3 remembering benchmark: GPT-2 learns 5 batches of invented facts, one LoRA frame each.
Every score comes from weights loaded back from the .npa file, never from the training process."""
import functools
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import bench
from bench import logits
from npa import NPAFile, SnapshotSwitcher

SEEDS, PILOT, BATCHES, RANK, STOP = (0, 1, 2), 99, 5, 8, 0.05
# anchor: weight of KL(original GPT-2 || model) on ordinary text. wordings: training wordings per fact.
# Training stops once the mean fact loss of the last `smooth` steps is below STOP, or after `steps`.
# "both" was chosen on the pilot seed; the two middle arms are "both" with one ingredient removed.
Arm = namedtuple("Arm", "anchor wordings steps smooth replay lr")
ARMS = {"v0.2 replay": Arm(0, 2, 100, 1, 20, 3e-4), "anchor only": Arm(5, 2, 150, 10, 20, 1e-3),
        "wordings only": Arm(0, 12, 150, 10, 20, 1e-3), "both": Arm(5, 12, 150, 10, 20, 1e-3)}
TRAINED, UNSEEN, TUNING = (0, 1, *range(7, 17)), (2, 3, 4), (5, 6)  # positions in a fact, see make_facts
DATA, TMP = Path(bench.DATA), Path(bench.DATA) / "tmp"


class Tokenizer:  # GPT-2 byte-pair encoding
    def __init__(self):
        self.vocab = json.loads((DATA / "vocab.json").read_text("utf-8"))
        merges = (DATA / "merges.txt").read_text("utf-8").split("\n")[1:-1]
        self.ranks = {tuple(line.split()): i for i, line in enumerate(merges)}
        keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
        self.byte = {b: chr(b) for b in keep}
        self.byte |= {b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in keep)}
        self.split = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")
        self.word = functools.lru_cache(None)(self._word)

    def _word(self, word):
        parts = [self.byte[b] for b in word.encode()]
        while known := [(self.ranks[p], i) for i, p in enumerate(zip(parts, parts[1:])) if p in self.ranks]:
            i = min(known)[1]
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.vocab[p] for p in parts]

    def __call__(self, text):
        return [t for word in self.split.findall(text) for t in self.word(word)]


def held_out(tok, split, windows=64):  # all 280 test windows give 29.95 for plain GPT-2
    ids = torch.tensor(tok("\n\n".join(json.loads((DATA / f"wikitext2_{split}.json").read_text("utf-8")))))
    return ids[:len(ids) // 1024 * 1024].view(-1, 1024)[:windows].cuda()


def perplexity(w, windows):
    loss = [F.cross_entropy(logits(w, x)[:, :-1].flatten(0, 1), x[:, 1:].flatten()) for x in windows.split(2)]
    return torch.stack(loss).mean().exp().item()


def make_facts(tok, seed):
    """[batch][fact] = 17 (prompt tokens, answer tokens), one per wording: see TRAINED, UNSEEN, TUNING."""
    rng, source = random.Random(seed), json.loads((DATA.parent / "facts.json").read_text("utf-8"))
    names, batches = [p + s for p in source["prefixes"] for s in source["suffixes"]], [[] for _ in range(BATCHES)]
    rng.shuffle(names)
    for relation in source["relations"]:
        rng.shuffle(relation["answers"])
        wordings = [w for kind in ("wordings", "unseen", "tuning", "extra") for w in relation[kind]]
        for i, answer in enumerate(relation["answers"]):
            name = names.pop()
            batches[i % BATCHES].append([(tok(p.format(name)), tok(" " + answer)) for p in wordings])
    return batches


def run_prompts(w, pairs):
    """Logits at every answer position, with the targets and the index of the pair they belong to."""
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(p + a) for p, a in pairs], True, 50256).cuda()
    where = [(i, len(p) + j) for i, (p, a) in enumerate(pairs) for j in range(len(a))]
    row, col = torch.tensor(where).cuda().T
    return logits(w, ids)[row, col - 1], ids[row, col], row


def measure(w, facts, windows, kinds):
    """Exact-match recall and answer perplexity per batch and wording, plus held-out perplexity."""
    out = {"sha": hashlib.sha256(b"".join(w[k].cpu().numpy().tobytes() for k in sorted(w))).hexdigest()}
    w = {k: v.float() for k, v in w.items()}
    for kind, picks in kinds.items():
        out[kind], out[kind + "_nll"] = [], []
        for batch in facts:
            pairs = [fact[i] for fact in batch for i in picks]
            scores, target, row = run_prompts(w, pairs)
            miss = torch.zeros(len(pairs), device="cuda").index_add_(0, row, (scores.argmax(-1) != target).float())
            out[kind].append((miss == 0).float().mean().item())
            out[kind + "_nll"].append(F.cross_entropy(scores, target).item())
    out["wiki"] = perplexity(w, windows)
    return out


class LoraWeight(namedtuple("LoraWeight", "base a b")):
    """Stands in for a weight matrix in bench.logits: x @ (W + A @ B) without building the sum."""
    def __rmatmul__(self, x):
        return x @ self.base + x @ self.a @ self.b


def gpt2():
    weights = load_file(DATA / "gpt2.safetensors").items()
    return {k: v.half() for k, v in weights if not k.endswith(".attn.bias")}


@torch.no_grad()
def anchor_text(rounds=8, n=128, length=256):
    """Ordinary text sampled once from the original GPT-2, using a key/value cache."""
    if not (path := DATA / "anchor.json").exists():
        w, out = {k: v.cuda().float() for k, v in gpt2().items()}, []
        lin = lambda x, name: x @ w[name + ".weight"] + w[name + ".bias"]
        norm = lambda x, name: F.layer_norm(x, (768,), w[name + ".weight"], w[name + ".bias"])
        torch.manual_seed(0)
        for _ in range(rounds):
            ids, cache = torch.full((n, length), 50256, device="cuda"), torch.empty(12, 3, n, 12, length, 64, device="cuda")
            for t in range(length - 1):
                x = w["wte.weight"][ids[:, t]] + w["wpe.weight"][t]
                for i, p in enumerate(f"h.{i}." for i in range(12)):
                    cache[i, :, :, :, t] = lin(norm(x, p + "ln_1"), p + "attn.c_attn").view(n, 3, 12, 64).transpose(0, 1)
                    q, k, v = cache[i, 0, :, :, t:t + 1], cache[i, 1, :, :, :t + 1], cache[i, 2, :, :, :t + 1]
                    x = x + lin(F.scaled_dot_product_attention(q, k, v).reshape(n, 768), p + "attn.c_proj")
                    x = x + lin(F.gelu(lin(norm(x, p + "ln_2"), p + "mlp.c_fc"), approximate="tanh"), p + "mlp.c_proj")
                ids[:, t + 1] = torch.multinomial((norm(x, "ln_f") @ w["wte.weight"].T).softmax(-1), 1)[:, 0]
            out += ids.tolist()
        path.write_text(json.dumps(out))
    return torch.tensor(json.loads(path.read_text())).cuda()


def train_lora(head, new, old, rng, seed, arm, teacher, anchor):
    """Fit a fresh rank-8 adapter on 48 matrices, on top of the frozen weights `head`."""
    g, base = torch.Generator("cuda").manual_seed(seed), {k: v.float() for k, v in head.items()}
    lora = {k: ((0.02 * torch.randn(v.shape[0], RANK, generator=g, device="cuda")).requires_grad_(),
                torch.zeros(RANK, v.shape[1], device="cuda", requires_grad=True))
            for k, v in base.items() if v.dim() == 2 and k[0] == "h"}
    opt, losses = torch.optim.Adam([t for pair in lora.values() for t in pair], lr=arm.lr), []
    w, head = base | {k: LoraWeight(base[k], *ab) for k, ab in lora.items()}, None  # free the FP16 copy
    torch.backends.cuda.matmul.allow_tf32 = bool(arm.anchor)  # fast FP32: bf16 logits are too coarse for KL
    for _ in range(arm.steps):
        pairs = (new if len(new) <= 40 else rng.sample(new, 40)) + rng.sample(old, min(len(old), arm.replay))
        with torch.autocast("cuda", torch.bfloat16):
            scores, target, _ = run_prompts(w, pairs)
        loss = F.cross_entropy(scores.float(), target)
        losses.append(loss.item())
        if len(losses) >= arm.smooth and sum(losses[-arm.smooth:]) / arm.smooth < STOP:
            break
        if arm.anchor:
            x = anchor[torch.randint(len(anchor), (4,), generator=g, device="cuda")]
            with torch.no_grad():
                want = logits(teacher, x).log_softmax(-1).flatten(0, 1)
            got = logits(w, x).log_softmax(-1).flatten(0, 1)
            loss = loss + arm.anchor * F.kl_div(got, want, log_target=True, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.backends.cuda.matmul.allow_tf32 = False
    return lora, len(losses)


def learn(name, seed, path, phase):
    """Phase 1: learn v1..v5, score every snapshot from the file, roll back to v2. Phase 2, in a new
    process: score the reopened file, go forward to v5 again, compact a copy and score that."""
    tok, rng, pilot, arm = Tokenizer(), random.Random(seed), seed == PILOT, ARMS[name]
    facts, windows = make_facts(tok, seed), held_out(tok, "validation" if pilot else "test")
    kinds = {"trained": (0, 1)} | ({"tuning": TUNING} if pilot else {"unseen": UNSEEN[:1], "unseen3": UNSEEN})
    score = torch.no_grad()(lambda f: measure(f.load_snapshot(), facts, windows, kinds))
    if phase == 2:
        f = NPAFile(path)
        assert f.head == 2, "the rollback was not durable"
        rows = [score(f)]
        f.rollback(5)
        f = NPAFile(shutil.copy(path, path + ".compact"))
        f.compact()
        return [*rows, score(f)]
    f = NPAFile.save_base(path, gpt2())
    teacher, anchor = {k: v.float() for k, v in f.load_snapshot().items()}, anchor_text()
    texts = lambda batch: [(fact[i][0], fact[i][1] + tok(".")) for fact in batch for i in TRAINED[:arm.wordings]]
    rows = [score(f)]
    for step, batch in enumerate(facts, 1):
        old = [pair for b in facts[:step - 1] for pair in texts(b)] if arm.replay else []
        lora, steps = train_lora(f.load_snapshot(), texts(batch), old, rng, seed * 10 + step, arm, teacher, anchor)
        f.append_delta(lora, "lora_factor")
        torch.cuda.empty_cache()  # two runs share the GPU
        rows.append(score(f) | {"steps": steps})
    f.rollback(2)
    return rows


def timed(action):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    action()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


@torch.no_grad()
def speed(path):
    """Append, switch and cold-load times, using the LoRA frames that were really learned."""
    src, out, name = NPAFile(path), {}, lambda n: str(TMP / n)
    updates = [{src.tensors[i]["name"]: (a.cuda(), b.cuda()) for i, (*_, a, b) in src._records(f, src._read(f), "cpu")}
               for f in src.frames.values()]
    base, full = src.load_snapshot(0), src.load_snapshot(5)
    out["rewrite"] = [timed(lambda: bench.save_synced(full, name("full.safetensors"))) for _ in range(5)]
    out["append"], files = [], [name(f"v{k}.npa") for k in range(BATCHES + 1)]
    for _ in range(5):
        f = NPAFile.save_base(name("grow.npa"), base)
        out["append"].append([timed(lambda: f.append_delta(u, "lora_factor")) for u in updates])
        out["size"] = [len(f._map), *(frame.offset + frame.length + 4 for frame in f.frames.values())]
        f.close()
    for file, size in zip(files, out["size"]):  # the file as it was after each append
        Path(file).write_bytes((TMP / "grow.npa").read_bytes()[:size])

    switcher = SnapshotSwitcher(f := NPAFile(files[-1]))
    out["first_switch"] = timed(lambda: switcher.switch(5))
    out["switch"], out["switch_exact"] = [], True
    for k in range(BATCHES + 1):
        others = [(k + 1 + i % BATCHES) % (BATCHES + 1) for i in range(20)]
        out["switch"].append([(switcher.switch(o), timed(lambda: switcher.switch(k)))[1] for o in others])
        want = f.load_snapshot(k)
        out["switch_exact"] &= all(torch.equal(t, want[n]) for n, t in switcher.weights.items())
    f.close()

    f = NPAFile(shutil.copy(files[-1], name("auto.npa")), auto_compact_threshold=(BATCHES, 9))
    out["append_with_compaction"] = timed(lambda: f.append_delta(updates[0], "lora_factor"))
    assert f.base_id == f.head == BATCHES + 1 and not f.frames
    f.close()
    loads = [("npa", p) for p in [*files, name("auto.npa")]] + [("st", name("full.safetensors"))]
    out["cold"] = [[] for _ in loads]
    for r in range(5):  # rotate the order so that drift hits every file equally
        for i in [(r + j) % len(loads) for j in range(len(loads))]:
            ms, read = call(bench.__file__, "--load", loads[i][0], "cuda", loads[i][1])
            assert read * 1e6 > 0.95 * Path(loads[i][1]).stat().st_size, "not a cold load"
            out["cold"][i].append(ms)
    return out


def call(*args):
    run = subprocess.run([sys.executable, *map(str, args)], stdout=subprocess.PIPE, check=True, text=True)
    return json.loads(run.stdout)


def report(runs, s):
    mid = lambda ms: f"{sorted(ms)[len(ms) // 2]:,.1f} ({min(ms):,.1f}-{max(ms):,.1f})"
    speed_rows = [[f"v{k}", f"{(s['size'][k] - s['size'][k - 1]) / 1e6:.2f}" if k else "-",
             mid([r[k - 1] for r in s["append"]]) if k else "-", mid(s["switch"][k]), mid(s["cold"][k])]
            for k in range(BATCHES + 1)]
    bench.table("speed, median (min-max)", ["snapshot", "written (MB)", "append (ms)", "hot switch (ms)", "cold GPU load (ms)"],
                *speed_rows, ["auto-compacted", f"{s['size'][0] / 1e6:.1f}", f"{s['append_with_compaction']:,.0f}", "-", mid(s["cold"][-2])],
                ["safetensors rewrite", f"{s['size'][0] / 1e6:.1f}", mid(s["rewrite"]), "-", mid(s["cold"][-1])])
    mean = lambda values: sum(v := list(values)) / len(v)
    span = lambda v, form: f"{mean(v):{form}} ({min(v):{form}}-{max(v):{form}})"
    unseen = lambda rows, kind, k: [mean(r[kind][:k]) for r in rows]
    summary, base = [], runs["both"][0][0]["wiki"]
    for name, mine in runs.items():
        rows = []
        for i, label in enumerate([*(row[0] for row in speed_rows), "rolled back to v2, new process", "v5 compacted"]):
            k, at = [*range(BATCHES + 1), 2, 5][i], [r[i] for r in mine]
            rows.append([label, *(f"{mean(r['trained'][b] for r in at):.0%}" for b in range(BATCHES)),
                         *(span(unseen(at, kind, k), ".0%") if k else "-" for kind in ("unseen", "unseen3")),
                         span([r["wiki"] for r in at], ".1f"), span([r["steps"] for r in at], ".0f") if "steps" in at[0] else "-"])
        bench.table(f"{name}: exact recall, mean of {len(mine)} seeds (min-max)", ["snapshot", *(f"batch {b + 1}" for b in range(BATCHES)),
                    "learned so far, v0.2's unseen wording", "same, all 3 unseen wordings", "WikiText-2 perplexity", "steps"], *rows)
        at = [r[5] for r in mine]
        worst, wiki = min(mean(r["trained"][b] for r in at) for b in range(BATCHES)), [r["wiki"] for r in at]
        new = [unseen(at, kind, 5) for kind in ("unseen", "unseen3")]
        mark = lambda text, ok: f"{text} {'PASS' if ok else 'FAIL'}"
        summary.append([name, mark(f"{worst:.0%}", worst >= 0.9), *(mark(span(u, ".0%"), mean(u) >= 0.65) for u in new),
                        mark(span(wiki, ".1f"), mean(wiki) <= 35)])
    bench.table(f"targets at v5 (untouched GPT-2: WikiText-2 perplexity {base:.1f})", ["method", "worst batch, trained wording (>= 90%)",
                "v0.2's unseen wording (>= 65%)", "all 3 unseen wordings (>= 65%)", "WikiText-2 perplexity (<= 35)"], *summary)
    every = [r for mine in runs.values() for r in mine]
    same = lambda i, j: f"{sum(r[i]['sha'] == r[j]['sha'] for r in every)}/{len(every)} runs"
    before = json.loads((DATA / "remember.json").read_text())["runs"]
    again = sum([a["sha"] for a in r] == [b["sha"] for b in before[f"replay{i}"]] for i, r in enumerate(runs["v0.2 replay"]))
    bench.table("bit-for-bit checks", ["first switch (ms)", "switch == load", "v2 == rolled back to v2", "v5 == compacted", "v0.2 weights reproduced"],
                [f"{s['first_switch']:.1f}", s["switch_exact"], same(2, 6), same(5, 7), f"{again}/{len(SEEDS)} runs"])


def main():
    TMP.mkdir(exist_ok=True)
    anchor_text()
    jobs = [(name, seed, TMP / f"{name}{seed}.npa") for name in ARMS for seed in SEEDS]
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda job: call(__file__, "--learn", *job, 1) + call(__file__, "--learn", *job, 2), jobs))
    runs = {name: [r for job, r in zip(jobs, rows) if job[0] == name] for name in ARMS}
    results = {"runs": runs, "speed": call(__file__, "--speed", TMP / "both0.npa")}  # alone: nothing skews the timings
    (DATA / "remember_v03.json").write_text(json.dumps(results))
    bench.RESULTS = DATA / "remember_v03.md"
    bench.RESULTS.write_text("")
    report(runs, results["speed"])
    shutil.rmtree(TMP)


if __name__ == "__main__":
    args = [int(a) if a.isdigit() else a for a in sys.argv[2:]]
    print(json.dumps({"--learn": learn, "--speed": speed}[sys.argv[1]](*args))) if sys.argv[1:] else main()
