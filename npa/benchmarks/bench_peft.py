"""Systems benchmark: .npa vs Hugging Face PEFT vs raw safetensors LoRA sidecars.
Base model (FP16) + five stacked rank-8 updates; snapshot vN = base + updates 1..N. The updates are random,
0.3% of each weight matrix in size: this measures storage and speed, not learning. Every stage runs in a
new process, and every load must end in the same runnable Hugging Face model. Results: data/peft.md
--npa-only re-measures the .npa rows plus two raw rows as a drift check, against the saved baselines in
data/peft.json. Results: data/peft_npa_v03.md"""
import ctypes
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import bench
from bench import DATA, K32, disk_bytes_read, save_synced, win_open
from npa import NPAFile, SnapshotSwitcher

os.environ.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")
RUNS, N, RANK, STEP, KILLS, FP16 = 5, 5, 8, 0.003, 20, torch.float16
VRAM_CAP = 0.85  # share of the GPU one stage may use: fail loudly, never spill silently into system RAM
SOURCE = {"gpt2": "gpt2.safetensors", "qwen": "qwen/model.safetensors"}
TARGETS = {"gpt2": ["c_attn", "c_proj", "c_fc"],
           "qwen": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
COLD = [("npa", 1), ("raw, pread", 1), ("peft", 1), ("peft merged", 1), ("npa", 5), ("raw", 5), ("raw, pread", 5), ("peft", 5),
        ("peft merged", 5), ("npa compacted", 5), ("full safetensors", 5), ("full safetensors, pread", 5)]
NAMES = [f"v{i}" for i in range(1, N + 1)]


def at(model, *name):
    return os.path.join(DATA, "tmp_peft", model, *name)


def timed(fn, *args):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def sidecar(model, i, device="cpu", backend="pread"):
    return load_file(at(model, NAMES[i] + ".safetensors"), device=device, backend=backend)


def pairs(flat):  # {"x.a": A, "x.b": B} -> {"x": (A, B)}
    return {k[:-2]: (t, flat[k[:-1] + "b"]) for k, t in sorted(flat.items()) if k.endswith(".a")}


def save_careful(w, path):  # safetensors renames a temp file into place by itself, but without flushing it first
    save_synced(w, path + ".tmp")
    os.replace(path + ".tmp", path)


# ---- the contenders: load() returns a runnable Hugging Face model on the GPU ----
def skeleton(model):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    with init_empty_weights(include_buffers=False):
        return AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(at(model)), dtype=FP16)


def runnable(model, w):
    m = skeleton(model)
    m.load_state_dict(w, strict=False, assign=True)
    m.tie_weights()
    return m.to("cuda").eval()  # raises if any weight is still missing


def hf_base(model):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(at(model), dtype=FP16, device_map={"": 0})


def raw_merge(w, sets, k):  # same arithmetic as npa: merge in FP32, round once
    return w.float().addmm_(torch.cat([s[k + ".a"] for s in sets], 1).float(), torch.cat([s[k + ".b"] for s in sets]).float())


def raw_weights(model, n, backend="pread"):  # pread is about twice as fast here as the default, mmap
    w, sets = load_file(at(model, "model.safetensors"), device="cuda", backend=backend), [sidecar(model, i, "cuda", backend) for i in range(n)]
    for k in pairs(sets[0]):
        w[k] = raw_merge(w[k], sets, k).half()
    return w


def peft_model(base, model, n, device="cuda"):  # FP16 adapters and low_cpu_mem_usage: PEFT's fast path
    from peft import PeftModel
    fast = dict(autocast_adapter_dtype=False, low_cpu_mem_usage=True, torch_device=device)
    m = PeftModel.from_pretrained(base, at(model, "v1"), adapter_name="v1", **fast)
    for v in NAMES[1:n]:
        m.load_adapter(at(model, v), v, **fast)
    m.base_model.set_adapter(NAMES[:n], inference_mode=True)
    return m.eval()


def load(method, model, n):
    if method.startswith("peft"):
        m = peft_model(hf_base(model), model, n)
        return m.merge_and_unload(adapter_names=NAMES[:n]) if method == "peft merged" else m
    if method[:3] in ("raw", "ful"):
        how = "pread" if "pread" in method else "mmap"
        return runnable(model, raw_weights(model, n, how) if method[:3] == "raw" else load_file(files(method, model, n)[0], device="cuda", backend=how))
    return runnable(model, NPAFile(files(method, model, n)[0]).load_snapshot(n or None))  # 0: the file's current snapshot


def files(method, model, n):
    one = {"npa": "m.npa", "npa compacted": "compact.npa", "full safetensors": "merged.safetensors"}.get(method.split(",")[0])
    ext = ".safetensors" if method[:3] == "raw" else "/adapter_model.safetensors"
    return [at(model, f) for f in ([one] if one else ["model.safetensors", *(v + ext for v in NAMES[:n])])]


def live(m, model):  # the matrices that receive updates, whatever the wrapper calls them
    p = {k.replace("base_model.model.", "").replace(".base_layer", ""): v.data for k, v in m.named_parameters()}
    return {k: p[k] for k in sorted(p) if k.endswith(tuple(f".{t}.weight" for t in TARGETS[model]))}


def digest(w):
    h = hashlib.sha256()
    for v in w.values():
        h.update(v.cpu().contiguous().numpy())
    return h.hexdigest()


def forward(m, length=256):
    return m(input_ids=torch.arange(1000, 1000 + 37 * length, 37, device="cuda")[None], use_cache=False).logits


# ---- stages ----
def stage_save(model, npa_only=False):
    """Convert the base to FP16, then time saving updates 1..5 from the GPU, RUNS times, in rotating order."""
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config
    os.makedirs(at(model), exist_ok=True)
    src, prefix = load_file(os.path.join(DATA, SOURCE[model])), "transformer." if model == "gpt2" else ""
    base = {prefix + k: v.half() for k, v in src.items() if not k.endswith(".attn.bias")}
    lost = [(int((v.float() != v.half().float()).sum()), int(((v != 0) & (v.half() == 0)).sum())) for v in src.values()]
    out = {"params": sum(v.numel() for v in base.values()), "source": str(next(iter(src.values())).dtype),
           "changed": sum(c for c, _ in lost), "zeroed": sum(z for _, z in lost)}
    if model == "gpt2":
        GPT2Config(architectures=["GPT2LMHeadModel"]).save_pretrained(at(model))
    else:
        shutil.copy(os.path.join(DATA, "qwen", "config.json"), at(model))
    save_file(base, at(model, "model.safetensors"), metadata={"format": "pt"})
    NPAFile.save_base(path := at(model, "m.npa"), base).close()
    start, g, sets = os.path.getsize(path), torch.Generator("cuda").manual_seed(7), []
    for _ in range(N):
        sets.append({})
        for k in [k for k in base if k.endswith(tuple(f".{t}.weight" for t in TARGETS[model]))]:
            a, b = (torch.randn(s, generator=g, device="cuda") for s in ((base[k].shape[0], RANK), (RANK, base[k].shape[1])))
            s = (STEP * base[k].cuda().float().norm() / (a @ b).norm()).sqrt()
            sets[-1] |= {k + ".a": (a * s).half(), k + ".b": (b * s).half()}
    cfg = LoraConfig(r=RANK, lora_alpha=RANK, target_modules=TARGETS[model], fan_in_fan_out=model == "gpt2", task_type="CAUSAL_LM")
    m = get_peft_model(hf_base(model), cfg, "v1", autocast_adapter_dtype=False)
    for v, flat in zip(NAMES, sets):
        if v != "v1":
            m.add_adapter(v, cfg, autocast_adapter_dtype=False)
        params = dict(m.named_parameters())
        for k, (a, b) in pairs(flat).items():  # GPT-2 stores its matrices transposed (Conv1D)
            for side, t in zip("AB", (a.T, b.T) if model == "gpt2" else (b, a)):
                params[f"base_model.model.{k[:-7]}.lora_{side}.{v}.weight"].copy_(t)

    def peft(i, path, flush=True):
        m.save_pretrained(at(model), selected_adapters=[NAMES[i]])
        for name in os.listdir(path) if flush else ():
            with open(os.path.join(path, name), "r+b") as f:
                os.fsync(f.fileno())
    raw = lambda save: lambda i, p: save({k: t.cpu() for k, t in sets[i].items()}, p + ".safetensors")
    how = {"npa": None, "raw": raw(save_synced), "raw, flushed before rename": raw(save_careful),
           "peft, default (no flush)": lambda i, p: peft(i, p, False), "peft": peft}
    how = {k: v for k, v in how.items() if not npa_only or k in ("npa", "raw, flushed before rename")}
    ms = {k: [] for k in how}
    for run in range(RUNS):
        os.truncate(path, start)
        f = NPAFile(path)
        for method in list(how)[run:] + list(how)[:run]:
            for i, v in enumerate(NAMES):
                if method == "npa":
                    ms[method].append(timed(f.append_delta, pairs(sets[i]), "lora_factor"))
                    continue
                if method.startswith("peft"):
                    shutil.rmtree(at(model, v), ignore_errors=True)
                elif os.path.exists(at(model, v + ".safetensors")):
                    os.remove(at(model, v + ".safetensors"))
                ms[method].append(timed(how[method], i, at(model, v)))
        f.close()
    size = lambda *p: sum(os.path.getsize(at(model, *p, f)) for f in os.listdir(at(model, *p)))
    return out | {"ms": ms, "npa_base": start, "base": os.path.getsize(at(model, "model.safetensors")), "bytes": {
        "npa": os.path.getsize(path) - start, "raw": sum(os.path.getsize(at(model, v + ".safetensors")) for v in NAMES), "peft": 0 if npa_only else sum(map(size, NAMES))}}


def stage_compact(model, npa_only=False):
    """Fold v5 into a new base file, reading from RAM. compact() also hashes the old and the new base."""
    work, sets, ms = at(model, "work.npa"), [pairs(sidecar(model, i)) for i in range(N)], {"npa": [], "raw": []}
    shutil.copyfile(at(model, "m.npa"), work)
    raw = lambda: save_careful({k: v.cpu() for k, v in raw_weights(model, N).items()}, at(model, "merged.safetensors"))
    None if npa_only else raw()
    for run in range(RUNS):
        f = NPAFile(work)
        for s in sets if run else ():
            f.append_delta(s, "lora_factor")
        ms["npa"].append(timed(f.compact))
        f.close()
        if not run:
            shutil.copyfile(work, at(model, "compact.npa"))
        None if npa_only else ms["raw"].append(timed(raw))
    os.remove(work)
    return ms


def stage_imports():
    t0 = time.perf_counter()
    import accelerate, transformers, peft  # noqa: E401, F401
    return time.perf_counter() - t0


def stage_cold(model, method, n, check):
    imports, x = stage_imports(), torch.ones(64, 64, device="cuda").half()
    torch.cat([x, x]).float().addmm_(torch.cat([x, x]).float(), x.float()).half().sum().item()  # CUDA start-up is not load time
    for p in (paths := files(method, model, int(n))):  # opening a file unbuffered makes NTFS drop its cached pages
        K32.CloseHandle(win_open(p, 0x80000000, 0x20000000))
    before, t0 = disk_bytes_read(), time.perf_counter()
    m = load(method, model, int(n))
    torch.cuda.synchronize()
    out = {"ms": (time.perf_counter() - t0) * 1e3, "imports": imports, "read": (disk_bytes_read() - before) / sum(map(os.path.getsize, paths))}
    assert forward(m).isfinite().all()
    return out | ({"digest": digest(live(m, model))} if int(check) else {})


def stage_switch(model, method):
    if method == "npa":
        s = SnapshotSwitcher(NPAFile(at(model, "m.npa")))
        m, switch = runnable(model, s.weights), s.switch
    elif method == "raw":  # same plan as npa: clean base plus a second copy of the changed matrices on the GPU
        base, sets = load_file(at(model, "model.safetensors"), device="cuda"), [sidecar(model, i, "cuda") for i in range(N)]
        own = {k: base[k].clone() for k in pairs(sets[0])}
        m, switch = runnable(model, base | own), lambda n: [w.copy_(raw_merge(base[k], sets[:n], k)) for k, w in own.items()]
    elif method == "peft":
        m = peft_model(hf_base(model), model, N)
        switch = lambda n: m.base_model.set_adapter(NAMES[:n], inference_mode=True)
    else:
        m, now = peft_model(hf_base(model), model, N), [0]

        def switch(n):
            if n < now[0]:
                m.base_model.unmerge_adapter()
                now[0] = 0
            m.base_model.merge_adapter(NAMES[now[0]:n])
            now[0] = n
    switch(2)
    first, logits = {k: v.cpu().clone() for k, v in live(m, model).items()}, forward(m).clone()
    out = {}
    switch(1)
    for _ in range(RUNS + 1):  # the first round trip is warm-up
        for n in (N, 1):
            out.setdefault(f"to v{n}", []).append(timed(switch, n))
            for length in (256, 1):
                forward(m, length)
                out.setdefault(f"{length} at v{n}", []).append(timed(forward, m, length))
    free, total = torch.cuda.mem_get_info()
    out = {k: v[1:] for k, v in out.items()} | {"peak": torch.cuda.max_memory_allocated(), "device": total - free, "total": total}
    switch(N)
    save_file({"logits": forward(m)[0].float().cpu().contiguous()}, at(model, f"logits_{method}.safetensors"))
    switch(2)  # roll back after 6 round trips and compare with the first time v2 was active
    now2, back = live(m, model), forward(m)
    changed = sum(int((v.cpu() != first[k]).sum()) for k, v in now2.items()) / sum(v.numel() for v in now2.values())
    return out | {"digest": digest(now2), "changed": changed, "logit_diff": (back - logits).abs().max().item()}


def stage_writer(model, method):
    """Save updates in a loop, replacing the last one, until the parent process kills this one."""
    os.makedirs(folder := at(model, f"kill{len(method)}"), exist_ok=True)
    i, sets, file = 0, [sidecar(model, i) for i in range(N)], NPAFile(at(model, "m.npa")) if method == "npa" else None
    if method == "peft":  # the base stays empty; only the adapter holds data
        m, w = peft_model(skeleton(model), model, 1, "cpu"), load_file(at(model, "v1/adapter_model.safetensors"))
        m.load_state_dict({k.replace(".weight", ".v1.weight"): t for k, t in w.items()}, strict=False, assign=True)
    while True:
        if method == "npa":
            file.append_delta(pairs(sets[i % N]), "lora_factor")
        elif method == "peft":
            m.save_pretrained(folder)
        else:
            (save_synced if method == "raw" else save_careful)(sets[i % N], os.path.join(folder, "latest.safetensors"))
        i += 1
        if i == 1:
            print("ready", flush=True)  # from here on, one good version exists


def outcome(load_one, *valid):
    try:
        got = load_one()
        return "intact" if any(got.keys() == w.keys() and all(torch.equal(got[k], w[k]) for k in w) for w in valid) else "SILENTLY WRONG"
    except Exception as e:
        return f"error on load ({type(e).__name__})"


def stage_crash(model, npa_only=False):
    from peft import load_peft_weights
    path, truth = at(model, "m.npa"), [{k: v.clone() for k, v in sidecar(model, i).items()} for i in range(N)]
    f = NPAFile(path)
    fr, end, sha = f.frames, f._end, lambda f, x: hashlib.sha256(f._read(x).numpy()).digest()
    payload = [sha(f, fr[s]) for s in range(1, N + 1)]
    f.close()

    def state(append=False):  # (current snapshot, are all visible updates intact, ignored bytes at the end)
        f = NPAFile(path)
        if append:
            f.append_delta(pairs(truth[4]), "lora_factor")
        got = f.head, all(sha(f, x) == payload[(s - 1) % N] for s, x in f.frames.items()), os.path.getsize(path) - f._end
        f.close()
        return got

    def patch(p, offset, data, cut=False):
        with open(p, "r+b") as h:
            h.seek(offset)
            h.write(data)
            h.truncate() if cut else None

    def part(p, offset, n=-1):
        with open(p, "rb") as h:
            h.seek(offset)
            return h.read(n)
    flip = lambda p, offset: patch(p, offset, bytes([part(p, offset, 1)[0] ^ 64]))
    side = {"raw": (at(model, "v5.safetensors"), lambda: sidecar(model, 4)),
            "peft": (at(model, "v5/adapter_model.safetensors"), lambda: load_peft_weights(at(model, "v5"), device="cpu"))}
    side = {} if npa_only else side
    good = {k: (part(p, 0), {n: t.clone() for n, t in fn().items()}) for k, (p, fn) in side.items()}
    start, last, out = fr[1].offset - 32, fr[5].offset - 32, {"flip": {}}
    journal, torn, rng = part(path, start), {}, random.Random(0)
    for spot in [0, 0.00001, 0.001, *(rng.random() for _ in range(16)), 0.999999]:
        for kind in ("cut short", "full length, tail zeroed"):  # the second is what a power cut can leave on NTFS
            damage = lambda b: b[:int(spot * len(b))] + bytes(len(b) - int(spot * len(b)) if kind[0] == "f" else 0)
            patch(path, last, damage(journal[last - start:]), cut=True)
            ok = state()[:2] == (4, True) and state(append=True)[:2] == (5, True)
            torn.setdefault(f"npa|{kind}", []).append("recovered" if ok else "FAILED")
            for k, (p, fn) in side.items():
                patch(p, 0, damage(good[k][0]), cut=True)
                torn.setdefault(f"{k}|{kind}", []).append(outcome(fn, good[k][1]))
                patch(p, 0, good[k][0], cut=True)
    patch(path, start, journal, cut=True)
    for sid in (1, 2, 3, 4):  # one bit in an update that has intact ones behind it
        flip(path, fr[sid].offset + fr[sid].length // 2)
        bad, f, tries = part(path, start), NPAFile(path), []
        for act in (lambda: f.load_snapshot(device="cpu"), lambda: f.append_delta(pairs(truth[4]), "lora_factor"), lambda: f.rollback(0), f.compact):
            try:
                tries.append(act() and "ALLOWED")
            except ValueError:
                tries.append("refused")
        same = part(path, start) == bad
        out["flip"][f"npa update {sid}"] = (f"reported: {f.lost}, loadable: {f.usable}, default load/save/rollback/compact: {'/'.join(map(str, tries))}, file "
                                            f"{'unchanged' if same else 'CHANGED'}, repair() dropped {f.repair()}, "
                                            f"{'full copy kept' if part(path + '.damaged', 0) == bad else 'COPY DIFFERS'}, now {state()[:2]}")
        f.close()
        os.remove(path + ".damaged")
        patch(path, start, journal, cut=True)
    for k, (p, fn) in side.items():
        flip(p, len(good[k][0]) // 2)
        out["flip"][f"{k} update"] = outcome(fn, good[k][1])
        flip(p, len(good[k][0]) // 2)
    f, st = NPAFile(path), at(model, "model.safetensors")
    t = max(f.tensors, key=lambda t: t["nbytes"])
    spot, i = f._base_off + t["offset"] + 1001, f._index[t["name"]]
    f.close()
    clean = {"w": load_file(st)[t["name"]].clone()}
    flip(path, spot)
    f = NPAFile(path)
    out["flip"]["npa base, default load"] = outcome(lambda: {"w": f._base(i)}, clean)
    out["flip"]["npa base, verify=True"] = outcome(lambda: f.verify_base() or {"w": f._base(i)}, clean)
    f.close()
    flip(path, spot)
    header = int.from_bytes(part(st, 0, 8), "little")  # find the same weight in the safetensors file
    spot = 8 + header + json.loads(part(st, 8, header))[t["name"]]["data_offsets"][0] + 1001
    flip(st, spot)
    if not npa_only:
        out["flip"]["raw and peft base"] = outcome(lambda: {"w": load_file(st)[t["name"]]}, clean)
    flip(st, spot)

    def kills(method):
        seen, delay = [], random.Random(method)
        for _ in range(KILLS):
            p = subprocess.Popen([sys.executable, __file__, "--stage", "writer", model, method], stdout=subprocess.PIPE, text=True)
            assert p.stdout.readline().strip() == "ready"
            time.sleep(0.15 + delay.random() / 2)
            p.kill()
            p.wait()
            if method == "npa":
                head, ok, extra = state()
                seen.append(("intact" if ok and head >= N else "FAILED") + (", torn tail ignored" if extra else ""))
                os.truncate(path, end)
                continue
            if method == "peft":
                check = lambda: outcome(lambda: load_peft_weights(at(model, "kill4/v1"), device="cpu"), load_peft_weights(at(model, "v1"), device="cpu"))
            else:
                check = lambda: outcome(lambda: load_file(at(model, f"kill{len(method)}", "latest.safetensors")), *truth)
            seen.append(check())
            if seen[-1] != "intact":  # broken, or only locked for a moment?
                time.sleep(1)
                seen[-1] += f", 1 s later: {check()}"
        orphans = [os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(at(model, f"kill{len(method)}")) for f in fs if "tmp" in f and method != "npa"]
        return seen + [f"orphaned temp file left behind ({sum(orphans) / 1e6:.0f} MB in total)"] * len(orphans)
    methods = ("npa",) if npa_only else ("npa", "raw", "raw, flushed before rename", "peft")
    with ThreadPoolExecutor(4) as pool:
        out |= {"torn": torn, "kill": dict(zip(methods, pool.map(kills, methods)))}
    f = NPAFile(path)
    return out | {"rollback": [timed(f.rollback, sid) for sid in (1, 3, 1, 5, 2)]}  # leaves v2 current


# ---- runner and report ----
def full_speed():
    """Ask Windows not to slow this process down while another program's window is in front."""
    K32.GetCurrentProcess.restype = ctypes.c_void_p
    assert K32.SetProcessInformation(ctypes.c_void_p(K32.GetCurrentProcess()), 4, (ctypes.c_uint * 3)(1, 1, 0), 12)


def call(stage, *args):
    p = subprocess.run([sys.executable, __file__, "--stage", stage, *map(str, args)], capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"stage {stage} {args} failed:\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.splitlines()[-1])


def measure(model):
    r = {"save": call("save", model), "compact": call("compact", model), "cold": {}}
    for run in range(RUNS):
        for method, n in COLD[2 * run:] + COLD[:2 * run]:
            r["cold"].setdefault(f"{method}, v{n}", []).append(call("cold", model, method, n, 0))
    r["switch"] = {m: call("switch", model, m) for m in ("npa", "raw", "peft", "peft merged")}
    r["v2"] = {f"{m}, loaded directly": call("cold", model, m, 2, 1)["digest"] for m in ("npa", "raw")}
    r["crash"] = call("crash", model)
    r["v2"]["npa, rolled back from v5, new process"] = call("cold", model, "npa", 0, 1)["digest"]
    r["v2"] |= {f"{m}, switched back after 6 round trips": r["switch"][m]["digest"] for m in ("npa", "raw")}
    out = {m: load_file(at(model, f"logits_{m}.safetensors"))["logits"].double().log_softmax(-1) for m in r["switch"]}
    r["agree"] = {m: [(x - out["npa"]).abs().max().item(), F.kl_div(x, out["npa"], log_target=True, reduction="batchmean").item()] for m, x in out.items()}
    return r


def steady(limit, rejected, stage, *args):
    """Run a stage, and repeat it if the laptop was slow: importing the same packages must take no longer than `limit`,
    just before and after (a cold load times its own imports). The first import after a stage is not counted: the
    gigabytes just written make it slow even on an idle laptop. The result itself never decides."""
    for _ in range(20):
        before = 0 if stage == "cold" else call("imports")
        if before <= limit:
            out = call(stage, *args)
            if (out["imports"] if stage == "cold" else [call("imports"), call("imports")][1]) <= limit:
                return out
        rejected.append([stage, *args])
        time.sleep(3)
    sys.exit(f"the laptop stayed too slow to measure {stage} {args}")


def measure_npa(model, old):
    usual = sorted(x["imports"] for v in old["cold"].values() for x in v)
    run_steady = lambda *a: steady(1.25 * usual[len(usual) // 2], r["rejected"], *a)
    r, rows = {"cold": {}, "rejected": []}, [("npa", 1), ("npa", 5), ("npa compacted", 5), ("raw, pread", 5)]
    r |= {"save": run_steady("save", model, 1), "compact": run_steady("compact", model, 1)}
    for run in range(RUNS):
        for method, n in rows[run % 4:] + rows[:run % 4]:
            r["cold"].setdefault(f"{method}, v{n}", []).append(run_steady("cold", model, method, n, 0))
    r["v2"] = {"npa, loaded directly": call("cold", model, "npa", 2, 1)["digest"]}
    r["crash"] = call("crash", model, 1)
    r["v2"]["npa, rolled back from v5, new process"] = call("cold", model, "npa", 0, 1)["digest"]
    return r


def cell(v, d=0):
    return f"{sorted(v)[len(v) // 2]:,.{d}f} ({min(v):,.{d}f}-{max(v):,.{d}f})"


def versus(npa, other):  # lower is better; overlapping ranges are a tie, but show the ratio of the medians anyway
    word = "npa wins" if max(npa) < min(other) else "npa LOSES" if min(npa) > max(other) else "tie"
    return f"{word} ({sorted(npa)[len(npa) // 2] / sorted(other)[len(other) // 2]:.2f}x the time)"


def report(model, r):
    s, mb, gb = r["save"], lambda b: f"{b / 1e6:,.2f}", lambda b: f"{b / 1e9:.2f}"
    show = lambda title, head, *rows: bench.table(f"{model}: {title}", head, *rows)
    show("setup", ["weights", "original dtype", "weights changed by FP16", "of those, turned to zero"], [f"{s['params']:,}", s["source"], f"{s['changed']:,} ({s['changed'] / s['params']:.3%})", f"{s['zeroed']:,}"])
    show("disk (MB)", ["method", "per update", "base + 5 updates"], *([m, mb(b / N), mb(b + s["npa_base" if m == "npa" else "base"])] for m, b in s["bytes"].items()),
         ["full safetensors file per version", mb(s["base"]), mb(s["base"] * (N + 1))])
    runs = {m: per_run(v) for m, v in s["ms"].items()}
    show("save one update (ms)", ["method", f"median (min-max) of {RUNS} runs", "verdict", f"slowest of all {RUNS * N} saves"],
         *([m, cell(v, 1), "-" if m == "npa" else versus(runs["npa"], v), f"{max(s['ms'][m]):.1f}"] for m, v in runs.items()))
    w = r["switch"]
    show("hot switch (ms) and GPU memory (GB)", ["method", "v1 -> v5", "verdict", "v5 -> v1", "verdict", "peak VRAM (torch)", "GPU in use, all programs"],
         *([m, *(c for n in (N, 1) for c in (cell(x[f"to v{n}"], 1), "-" if m == "npa" else versus(w["npa"][f"to v{n}"], x[f"to v{n}"]))), gb(x["peak"]), f"{gb(x['device'])} of {gb(x['total'])}"] for m, x in w.items()))
    passes = [f"{length} at v{n}" for length in (256, 1) for n in (1, N)]
    show("one forward pass after the switch (ms)", ["method", *(x.replace(" at", " tokens at") for x in passes)], *([m, *(cell(x[c], 1) for c in passes)] for m, x in w.items()))
    c = {k: [x["ms"] for x in v] for k, v in r["cold"].items()}
    show("cold load to a runnable model on the GPU (ms)", ["method", f"median (min-max), {RUNS} runs", "verdict vs npa, same version", "least disk read / file size"],
         *([k, cell(v), "-" if k[:3] == "npa" else versus(c["npa" + (" compacted" if k[:4] == "full" else "") + k[-4:]], v), f"{min(x['read'] for x in r['cold'][k]):.0%}"] for k, v in c.items()))
    show("fold v5 into a new base (ms)", ["method", f"median (min-max), {RUNS} runs", "verdict"], *([m, cell(v), "-" if m == "npa" else versus(r["compact"]["npa"], v)] for m, v in r["compact"].items()))
    k = r["crash"]
    count = lambda v: ", ".join(f"{v.count(x)}x {x}" for x in sorted(set(v)))
    show("damage and crashes", ["test", "method", "result"], *(["last update damaged: " + t.split("|")[1], t.split("|")[0], count(v)] for t, v in k["torn"].items()),
         *(["one flipped bit", t, v] for t, v in k["flip"].items()), *([f"writer killed mid-save, {KILLS}x", m, count(v)] for m, v in k["kill"].items()))
    show("back to v2", ["route", "SHA-256 of the changed matrices", "same as npa loaded directly"], *([m, d[:16], d == r["v2"]["npa, loaded directly"]] for m, d in r["v2"].items()))
    show("accuracy", ["method", "weights changed by 6 round trips, then v2", "largest logit change", "v5: KL vs npa", "v5: largest log-prob gap"],
         *([m, f"{x['changed']:.2%}", f"{x['logit_diff']:.3g}", f"{r['agree'][m][1]:.1e}", f"{r['agree'][m][0]:.2g}"] for m, x in w.items()))
    show("npa rollback written to disk (ms)", [f"median (min-max), {len(k['rollback'])} runs"], [cell(k["rollback"], 1)])


def per_run(v):  # median save of each run
    return [sorted(v[i:i + N])[N // 2] for i in range(0, len(v), N)]


def report_npa(model, new, old):
    ms = lambda r, k: [x["ms"] for x in r["cold"][k]] if k in r["cold"] else None
    save, both = "raw, flushed before rename", lambda a, b: f"{a} / {b}"
    rows = [("save one update", per_run(old["save"]["ms"]["npa"]), per_run(new["save"]["ms"]["npa"]), per_run(old["save"]["ms"][save]), per_run(new["save"]["ms"][save]), per_run(old["save"]["ms"]["peft"])),
            *((f"cold load {k}", ms(old, f"npa{k}"), ms(new, f"npa{k}"), ms(old, raw), ms(new, raw), ms(old, peft)) for k, raw, peft in (
                (", v1", "raw, pread, v1", "peft, v1"), (", v5", "raw, pread, v5", "peft, v5"), (" compacted, v5", "full safetensors, pread, v5", ""))),
            ("fold v5 into a new base", old["compact"]["npa"], new["compact"]["npa"], old["compact"]["raw"], None, None)]
    show = lambda v: cell(v, 1 if max(v) < 1000 else 0) if v else "-"
    bench.table(f"{model}: .npa now, against the saved baselines (ms, median and range of {RUNS} runs)",
                ["metric", "npa before", "npa now", "raw (saved)", "raw today (drift check)", "peft (saved)", "npa now vs raw / peft"],
                *([m, show(was), show(now), show(raw), show(today), show(peft), both(versus(now, raw), versus(now, peft) if peft else "-")] for m, was, now, raw, today, peft in rows))
    k, count = new["crash"], lambda v: ", ".join(f"{v.count(x)}x {x}" for x in sorted(set(v)))
    bench.table(f"{model}: damage and crashes (.npa only)", ["test", "result"], *(["last update damaged: " + t.split("|")[1], count(v)] for t, v in k["torn"].items()),
                *([f"one flipped bit: {t}", v] for t, v in k["flip"].items()), [f"writer killed mid-save, {KILLS}x", count(k["kill"]["npa"])], ["rollback written to disk (ms)", cell(k["rollback"], 1)])
    want = old["v2"]["raw, loaded directly"]
    bench.table(f"{model}: v2 weights", ["route", "SHA-256", "same as the saved raw baseline"], *([m, d[:16], d == want] for m, d in new["v2"].items()))
    bench.table(f"{model}: runs rejected because the laptop was slow (importing packages took over 1.25x the usual time)", ["stage", "rejected"],
                *([x, sum(j[0] == x for j in new["rejected"])] for x in ("save", "compact", "cold")))


def main_npa():
    with open(os.path.join(DATA, "peft.json")) as f:
        old, results = json.load(f), {}
    for model in SOURCE:
        results[model] = measure_npa(model, old[model])
        with open(os.path.join(DATA, "peft_npa_v03.json"), "w") as f:
            json.dump(results, f)
        shutil.rmtree(at(model))
    bench.RESULTS = os.path.join(DATA, "peft_npa_v03.md")
    open(bench.RESULTS, "w").close()
    for model, r in results.items():
        report_npa(model, r, old[model])


def main():
    results = {}
    for model in SOURCE:
        results[model] = measure(model)
        with open(os.path.join(DATA, "peft.json"), "w") as f:
            json.dump(results, f)
        shutil.rmtree(at(model))
    bench.RESULTS = os.path.join(DATA, "peft.md")
    open(bench.RESULTS, "w").close()
    for model, r in results.items():
        report(model, r)


if __name__ == "__main__":
    if sys.argv[1:2] != ["--stage"]:
        main_npa() if "--npa-only" in sys.argv else main()
    else:
        full_speed()
        with torch.no_grad():
            if sys.argv[2] not in ("writer", "imports"):
                torch.cuda.set_per_process_memory_fraction(VRAM_CAP)
            print("\n" + json.dumps(globals()["stage_" + sys.argv[2]](*sys.argv[3:])))
