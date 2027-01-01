"""NPA v0.1 benchmark: 20 updates of real GPT-2 weights, safetensors rewrites vs .npa journals.
Cold loads: new process, files evicted from the Windows cache, every page touched, and the bytes
the physical disk really delivered are recorded. Windows only."""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from npa import NPAFile

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESULTS = os.path.join(DATA, "results.md")
K32 = ctypes.WinDLL("kernel32")
K32.CreateFileW.restype = ctypes.c_void_p
STEPS, REPEATS, STEP_SIZE, RANK = 20, 5, 0.003, 8  # each update: |dW| = 0.3% of |W| per tensor
MODES = {"npa bitdelta_1bit": ("bitdelta_1bit", 0.01), "npa sparse_topk 1%": ("sparse_topk", 0.01),
         "npa sparse_topk 5%": ("sparse_topk", 0.05)}


def win_open(path, access, flags):
    return ctypes.c_void_p(K32.CreateFileW(path, ctypes.c_uint(access), 7, None, 3, flags, None))


def disk_bytes_read():  # by the physical disk, from IOCTL_DISK_PERFORMANCE
    h = win_open("\\\\.\\" + os.path.splitdrive(DATA)[0], 0, 0)
    buf, n = ctypes.create_string_buffer(256), ctypes.c_uint()
    if not K32.DeviceIoControl(h, 0x70020, None, 0, buf, 256, ctypes.byref(n), None):
        raise OSError("disk counters unavailable, cannot prove that loads are cold")
    K32.CloseHandle(h)
    return int.from_bytes(buf.raw[:8], "little")


def load(kind, device, paths):
    if kind.startswith("npa"):
        return NPAFile(paths[0]).load_snapshot(device=device, verify=kind == "npa-verify")
    w, merged = load_file(paths[0], device=device), {}
    for p in paths[1:]:  # LoRA factors: W + sum(A @ B), merged in FP32, rounded once
        ab = load_file(p, device=device)
        for k in {n[:-2] for n in ab}:
            merged[k] = merged.get(k, w[k].float()).addmm_(ab[k + ".a"].float(), ab[k + ".b"].float())
    return w | {k: v.half() for k, v in merged.items()}


def child(kind, device, *paths):
    if device == "cuda":
        torch.ones(1, device=device).float().half().sum().item()  # CUDA start-up is not load time
    for p in paths:  # opening a file unbuffered makes NTFS drop its cached pages
        K32.CloseHandle(win_open(p, 0x80000000, 0x20000000))
    before, t0 = disk_bytes_read(), time.perf_counter()
    w = load(kind, device, paths)
    if device == "cuda":
        torch.cuda.synchronize()
    else:  # mmap loads are lazy: touch every 4 KiB page
        sum(int(t.reshape(-1).view(torch.int16)[::2048].sum()) for t in w.values())
    print(json.dumps([(time.perf_counter() - t0) * 1e3, (disk_bytes_read() - before) / 1e6]))


def cold(kind, *paths):
    """Median (min-max) cold load for CPU and GPU, and the least data any run read from disk."""
    cells, reads, size = [], [], sum(map(os.path.getsize, paths)) / 1e6
    for device in ("cpu", "cuda"):
        cmd = [sys.executable, os.path.abspath(__file__), "--load", kind, device, *paths]
        runs = [json.loads(subprocess.run(cmd, capture_output=True, check=True, text=True).stdout)
                for _ in range(REPEATS)]
        ms = [r[0] for r in runs]
        cells.append(f"{sorted(ms)[REPEATS // 2]:,.0f} ({min(ms):,.0f}-{max(ms):,.0f})")
        reads.append(min(r[1] for r in runs))
    return [*cells, f"{min(reads):,.0f}/{size:,.0f}" + ("" if min(reads) > 0.95 * size else " NOT COLD")]


def logits(w, ids):  # GPT-2 small forward pass
    (b, t), x = ids.shape, w["wte.weight"][ids] + w["wpe.weight"][:ids.shape[1]]
    lin = lambda x, n: x @ w[n + ".weight"] + w[n + ".bias"]
    norm = lambda x, n: F.layer_norm(x, (768,), w[n + ".weight"], w[n + ".bias"])
    for p in (f"h.{i}." for i in range(12)):
        q, k, v = lin(norm(x, p + "ln_1"), p + "attn.c_attn").view(b, t, 3, 12, 64).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + lin(a.transpose(1, 2).reshape(b, t, 768), p + "attn.c_proj")
        x = x + lin(F.gelu(lin(norm(x, p + "ln_2"), p + "mlp.c_fc"), approximate="tanh"), p + "mlp.c_proj")
    return norm(x, "ln_f") @ w["wte.weight"].T


def quality(got, ref, base, ids):
    got, ref, base = ({k: v.cuda().float() for k, v in w.items()} for w in (got, ref, base))
    dist = lambda a, b: sum(((a[k] - b[k]).double() ** 2).sum() for k in ref).sqrt().item()
    cos = sum(F.cosine_similarity(got[k].double().view(-1), ref[k].double().view(-1), 0).item() for k in ref)
    outs = ((logits(got, s).double()[0], logits(ref, s).double()[0]) for s in ids.split(1))
    div = lambda a, b: F.kl_div(a.log_softmax(-1), b.log_softmax(-1), log_target=True, reduction="batchmean")
    mse, kl = torch.tensor([(F.mse_loss(a, b).item(), div(a, b).item()) for a, b in outs]).mean(0).tolist()
    err = dist(got, ref)
    return [f"{cos / len(ref):.7f}", f"{err / dist(ref, dict.fromkeys(ref, 0)):.2e}", f"{100 * err / max(dist(ref, base), 1e-30):.1f}%",
            f"{mse:.2e}", f"{kl:.2e}"]


def updates(base, kind):
    """Yield (changed FP32 weights, LoRA factors) per step: half shared drift, half fresh noise."""
    g = torch.Generator("cuda").manual_seed(7)
    rnd = lambda *shape: torch.randn(shape, generator=g, device="cuda")
    w = {k: v.cuda().float() for k, v in base.items() if kind == "dense" or (v.dim() == 2 and k[0] == "h")}
    shapes = {k: [v.shape] if kind == "dense" else [(v.shape[0], RANK), (RANK, v.shape[1])] for k, v in w.items()}
    size, drift = {k: STEP_SIZE * v.norm() for k, v in w.items()}, {k: [rnd(*s) for s in shapes[k]] for k in w}
    for _ in range(STEPS):
        factors = {}
        for k in w:
            parts = [d + rnd(*d.shape) for d in drift[k]]
            delta = parts[0] if kind == "dense" else parts[0] @ parts[1]
            scale = size[k] / delta.norm()
            w[k] += delta * scale
            if kind == "lora":
                factors |= {k + n: (p * scale.sqrt()).half().cpu() for n, p in zip((".a", ".b"), parts)}
        yield {k: v.cpu() for k, v in w.items()}, factors


def save_synced(w, path):
    save_file(w, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())
    return os.path.getsize(path)


def table(title, head, *rows):
    lines = ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)]
    with open(RESULTS, "a", encoding="utf-8") as f:
        for out in (sys.stdout, f):
            print(f"\n### {title}\n", *lines, sep="\n", file=out, flush=True)


def run(kind, base, ids, tmp):
    mb, speed, loss, ref = lambda n: f"{n / 1e6:,.1f}", [], [], dict(base)
    st, st0 = os.path.join(tmp, "full.safetensors"), os.path.join(tmp, "base.safetensors")
    fac = [os.path.join(tmp, f"lora{i}.safetensors") for i in range(STEPS)]
    save_synced(base, st0)
    secs = fac_secs = written = fac_written = 0
    for i, (new, factors) in enumerate(updates(base, kind)):
        t0 = time.perf_counter()
        ref |= {k: v.half() for k, v in new.items()}
        written, t1 = written + save_synced(ref, st), time.perf_counter()
        fac_written += save_synced(factors, fac[i]) if factors else 0
        secs, fac_secs = secs + t1 - t0, fac_secs + time.perf_counter() - t1
    speed.append(["safetensors full rewrite", mb(written), mb(os.path.getsize(st)), f"{secs / STEPS * 1e3:,.0f}", *cold("st", st), "-"])
    loss += [["safetensors full rewrite", *quality(load_file(st), ref, base, ids)], ["(no update at all)", *quality(base, ref, base, ids)]]
    if kind == "lora":
        paths = [st0, *fac]
        speed.append(["safetensors LoRA factors only", mb(fac_written), mb(sum(map(os.path.getsize, paths))), f"{fac_secs / STEPS * 1e3:,.0f}", *cold("st", *paths), "-"])
        loss.append(["safetensors LoRA factors only", *quality(load("st", "cuda", paths), ref, base, ids)])
    for name, (mode, topk) in MODES.items():
        path, secs = os.path.join(tmp, "m.npa"), 0
        f = NPAFile.save_base(path, base)
        start = os.path.getsize(path)
        for new, _ in updates(base, kind):
            t0 = time.perf_counter()
            f.append_delta(new, mode, topk)
            secs += time.perf_counter() - t0
        assert all(torch.equal(v.half(), ref[k]) for k, v in new.items()), "methods saw different updates"
        f.close()
        size = os.path.getsize(path)
        row, f = [name, mb(size - start), mb(size), f"{secs / STEPS * 1e3:,.0f}", *cold("npa", path)], NPAFile(path)
        loss.append([name, *quality(f.load_snapshot(), ref, base, ids)])
        t0 = time.perf_counter()
        f.compact()
        speed.append([*row, f"{(time.perf_counter() - t0) * 1e3:,.0f} -> {mb(os.path.getsize(path))} MB"])
        f.close()
    for label, k in (("npa after compaction", "npa"), ("npa after compaction + SHA-256", "npa-verify")):
        speed.append([label, "-", mb(os.path.getsize(path)), "-", *cold(k, path), "-"])
    table(f"{kind}: size and speed", ["method", "written, 20 updates (MB)", "final size (MB)", "ms per update", "cold load CPU (ms)", "cold load GPU (ms)", "disk read / size (MB)", "compaction (ms)"], *speed)
    table(f"{kind}: quality vs exact FP16 weights", ["method", "mean cosine", "rel. L2", "share of update lost", "logit MSE", "KL (nats/token)"], *loss)


@torch.no_grad()
def main():
    base = {k: v.half() for k, v in load_file(os.path.join(DATA, "gpt2.safetensors")).items() if not k.endswith(".attn.bias")}
    params = sum(v.numel() for v in base.values())
    open(RESULTS, "w").close()
    table("setup", ["params", "GPU", "torch", "cold loads per cell"], [params, torch.cuda.get_device_name(), torch.__version__, REPEATS])
    gpu, ids = {k: v.cuda().float() for k, v in base.items()}, torch.full((8, 256), 50256, device="cuda")
    torch.manual_seed(0)
    for t in range(1, 256):  # evaluate on text sampled from GPT-2 itself
        ids[:, t] = torch.multinomial(logits(gpu, ids)[:, t - 1].softmax(-1), 1)[:, 0]
    os.makedirs(tmp := os.path.join(DATA, "tmp"), exist_ok=True)
    for kind in ("dense", "lora"):
        run(kind, base, ids, tmp)
    rows, path = [], os.path.join(tmp, "prune.npa")
    for eps in (1e-3, 1e-2, 3e-2):
        f = NPAFile.save_base(path, base)
        zeroed = f.compact(eps)
        rows.append([eps, f"{zeroed / params:.1%}", f"{os.path.getsize(path) / 1e6:.1f}", quality(f.load_snapshot(), base, base, ids)[-1]])
        f.close()
    table("compact(prune_eps) on the original weights", ["prune_eps", "weights zeroed", "file (MB)", "KL (nats/token)"], *rows)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    child(*sys.argv[2:]) if sys.argv[1:2] == ["--load"] else main()
