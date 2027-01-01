import json
import os
import re
import struct
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from npa import NPAFile, SnapshotSwitcher, StaleFileError, format
from npa.lock import writer_lock

MODES = pytest.mark.parametrize("mode,topk", [("bitdelta_1bit", 0.01), ("sparse_topk", 0.05), ("lora_factor", 1)])
DEVICES = ["cpu", "cuda"][:1 + torch.cuda.is_available()]


def same(a, b):  # bit-for-bit, so NaN and -0.0 count too
    raw = lambda t: t.cpu().contiguous().view(torch.int16)
    return a.keys() == b.keys() and all(torch.equal(raw(a[k]), raw(b[k])) for k in a)


def reopen(path):
    """Open a file; also tell whether that raised a warning."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        return NPAFile(path), bool(seen)


def build(path, mode, topk):
    """Base + 5 deltas; expected snapshots come from an independent numpy implementation. LoRA
    factors are small multiples of 1/32, so their products are exact on every device."""
    g = torch.Generator().manual_seed(0)
    base = {str(s): torch.randn(s, generator=g).half() for s in [(97, 33), (7,), (3, 5, 11), (1,)]}
    f, full, snaps = NPAFile.save_base(path, base), {k: v.float() for k, v in base.items()}, [base]
    state = {k: v.numpy().copy() for k, v in full.items()}
    for step in range(1, 6):
        new = full = {k: v + 0.01 * torch.randn(v.shape, generator=g) for k, v in full.items()}
        if mode == "lora_factor":
            new = {"(97, 33)": [torch.randint(-4, 5, s, generator=g) / 32 for s in ((97, 3), (3, 33))]}
            state["(97, 33)"] += (new["(97, 33)"][0] @ new["(97, 33)"][1]).numpy()
        assert f.append_delta(new, mode, topk) == step
        for k, cur in state.items() if mode != "lora_factor" else ():
            if mode == "bitdelta_1bit":
                res = new[k].numpy() - cur
                alpha = np.float32(np.float16(np.abs(res).mean()))
                cur += np.where(res >= 0, alpha, -alpha)
            else:  # exact ties are common in FP16, so check the top-k property, not one tie-break
                val = new[k].numpy().astype(np.float16).astype(np.float32)
                got, gap = f.load_snapshot(step, "cpu")[k].numpy().astype(np.float32), np.abs(val - cur)
                hit = got != cur
                assert hit.sum() == min(np.ceil(cur.size * topk), (gap > 0).sum())
                assert (got[hit] == val[hit]).all() and gap[hit].min() >= gap[~hit].max(initial=0)
                cur[:] = got
        snaps.append({k: torch.from_numpy(v.astype(np.float16)) for k, v in state.items()})
    f.last = new  # the last update, for tests that append it again
    return f, snaps


def test_base_round_trip_equals_safetensors(tmp_path):
    special = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 6e-8, 65504.0])
    w = {"w": torch.randn(97, 33).half(), "special": special.half()}
    f = NPAFile.save_base(tmp_path / "a.npa", w)
    save_file(w, tmp_path / "a.safetensors")
    raw, loaded = (tmp_path / "a.npa").read_bytes(), f.load_snapshot(0, "cpu", verify=True)
    assert same(loaded, w) and same(loaded, load_file(tmp_path / "a.safetensors"))
    assert all(t.data_ptr() % format.ALIGN == 0 for t in loaded.values())
    assert loaded["w"].data_ptr() == f.load_snapshot(0, "cpu")["w"].data_ptr()  # zero-copy
    loaded["w"].zero_()  # a stray write must never reach the file
    assert (tmp_path / "a.npa").read_bytes() == raw


@MODES
def test_snapshot_isolation_and_rollback(tmp_path, mode, topk):
    f, snaps = build(tmp_path / "a.npa", mode, topk)
    n, before = len(f._map), (tmp_path / "a.npa").read_bytes()
    f.rollback(2)
    f = NPAFile(tmp_path / "a.npa")  # the rollback itself is durable
    assert f.head == 2 and same(f.load_snapshot(device="cpu"), snaps[2])
    new = {k: v.float() + 0.5 for k, v in snaps[2].items()}
    assert f.append_delta(new, "sparse_topk", 1.0) == 6 and f.frames[6].parent == 2
    for sid, want in enumerate([*snaps, {k: v.half() for k, v in new.items()}]):
        for device in DEVICES:
            assert same(f.load_snapshot(sid, device), want), (sid, device)
    assert (tmp_path / "a.npa").read_bytes()[:n] == before[:n]


@MODES
@pytest.mark.parametrize("damage", ["truncate", "bitflip"])
def test_damaged_last_frame_recovers_to_previous_snapshot(tmp_path, mode, topk, damage):
    path = tmp_path / "a.npa"
    f, snaps = build(path, mode, topk)
    good, start, n, last = path.read_bytes(), f.frames[5].offset - format.FRAME.size, len(f._map), f.last
    f.close()
    for pos in {*range(start, len(good), 37), *range(start, start + 40), *range(len(good) - 6, len(good))}:
        rest = b"" if damage == "truncate" else bytes([good[pos] ^ 0x10]) + good[pos + 1:]
        path.write_bytes(good[:pos] + rest)
        f, warned = reopen(path)
        assert f.head == 4 and f._end == start and warned == (pos > start or damage == "bitflip"), pos
        assert same(f.load_snapshot(device="cpu", verify=True), snaps[4]), pos
        with pytest.raises(KeyError):
            f.load_snapshot(5, "cpu")
        f.close()
    f, new = reopen(path)[0], {k: v.float() + 0.5 for k, v in snaps[4].items()}
    assert f.append_delta(new, "sparse_topk", 1.0) == 5  # still writable, and the bad tail is gone
    f = NPAFile(path)
    assert f.head == 5 and path.read_bytes()[:n] == good[:n]
    assert same(f.load_snapshot(device="cpu"), {k: v.half() for k, v in new.items()})


def flipped(good, *positions):
    return b"".join(bytes([c ^ 0x10]) if i in positions else bytes([c]) for i, c in enumerate(good))


def assert_locked(f, path, want, lost, last, mode, topk):
    """Every write is refused, unusable snapshots raise, intact ones are exact, and no byte changes."""
    before = path.read_bytes()
    for write in (lambda: f.append_delta(last, mode, topk), lambda: f.rollback(0), f.compact):
        with pytest.raises(ValueError, match="read-only"):
            write()
    for sid in range(len(want)):
        if sid in f.usable:
            assert same(f.load_snapshot(sid, "cpu"), want[sid]), sid
        else:
            with pytest.raises(ValueError, match=re.escape(f"Damaged updates: {lost}")):
                f.load_snapshot(sid, "cpu")
    assert path.read_bytes() == before and os.listdir(path.parent) == [path.name]


@MODES
def test_damaged_update_locks_the_file_until_repair(tmp_path, mode, topk):
    f, snaps = build(tmp_path / "a.npa", mode, topk)
    good, frames, n, last = (tmp_path / "a.npa").read_bytes(), f.frames, len(f._map), f.last
    for sid in (1, 2, 3, 4):
        start, length = frames[sid].offset - format.FRAME.size, frames[sid].length
        # magic, mode, padding, snapshot id, parent, payload length (low and high byte), payload, checksum
        for i, at in enumerate((0, 4, 6, 8, 16, 24, 30, 32, 32 + length // 2, 31 + length, 32 + length, 35 + length)):
            path = tmp_path / f"{sid}-{i}" / "a.npa"
            path.parent.mkdir()
            path.write_bytes(flipped(good, start + at))
            f, warned = reopen(path)
            assert warned and f.lost == [sid] and f.usable == [*range(sid)], (sid, at)
            assert f.damage == [(start, frames[sid + 1].offset - format.FRAME.size)]
            with pytest.raises(ValueError, match="read-only"):
                f.load_snapshot(device="cpu")  # the default load must not fall back
            if i in (0, 8):
                assert_locked(f, path, snaps, [sid], last, mode, topk)
            bad = path.read_bytes()
            assert f.repair() == [*range(sid, 6)] and f.repair() == []
            assert (path.parent / "a.npa.damaged").read_bytes() == bad[n:] and path.read_bytes()[:n] == good[:n]
            f, warned = reopen(path)
            assert not warned and f.head == sid - 1 and same(f.load_snapshot(device="cpu"), snaps[sid - 1])
            assert f.append_delta({k: v.float() for k, v in snaps[5].items()}, "sparse_topk", 1.0) == sid
            assert same(reopen(path)[0].load_snapshot(device="cpu"), snaps[5])


def test_several_damaged_updates_and_branches(tmp_path):
    def damaged(name, good, *at):
        path = tmp_path / name / "a.npa"
        path.parent.mkdir()
        path.write_bytes(flipped(good, *at))
        f, warned = reopen(path)
        assert warned and f.damage
        return f, path
    f, snaps = build(tmp_path / "a.npa", "lora_factor", 1)
    good, fr, last = (tmp_path / "a.npa").read_bytes(), f.frames, f.last
    for lost, usable in (([2, 4], [0, 1]), ([2, 5], [0, 1]), ([3, 4], [0, 1, 2]), ([4, 5], [0, 1, 2, 3]), ([1, 2, 3, 4, 5], [0])):
        g, path = damaged(f"{lost}", good, *(fr[s].offset + 9 for s in lost))  # [4, 5]: nothing intact follows
        assert g.lost == lost and g.usable == usable and g.head == 5
        assert_locked(g, path, snaps, lost, last, "lora_factor", 1)
        assert g.repair() == [*range(usable[-1] + 1, 6)] and reopen(path)[0].head == usable[-1]
    f.rollback(1)
    assert f.append_delta(last, "lora_factor") == 6  # a branch: update 6 is built on update 1
    good, want = (tmp_path / "a.npa").read_bytes(), [*snaps, f.load_snapshot(6, "cpu")]
    g, path = damaged("branch", good, fr[3].offset + 9)
    assert g.lost == [3] and g.usable == [0, 1, 2, 6] and same(g.load_snapshot(device="cpu"), want[6])
    assert_locked(g, path, want, [3], last, "lora_factor", 1)
    assert g.repair() == [3, 4, 5]
    g, warned = reopen(path)
    assert not warned and g.head == 6 and all(same(g.load_snapshot(s, "cpu"), want[s]) for s in (0, 1, 2, 6))
    assert g.append_delta(last, "lora_factor") == 7
    g.close()
    path.write_bytes(flipped(path.read_bytes(), g.frames[2].offset))
    with pytest.raises(FileExistsError):
        reopen(path)[0].repair()  # an older .damaged copy is never replaced
    f.rollback(2)
    g, _ = damaged("rolled back", (tmp_path / "a.npa").read_bytes(), fr[4].offset + 9)
    assert g.lost == [4] and g.head == 2 and g.repair() == [4, 5] and g.head == 2
    assert reopen(g.path)[0].head == 2 and same(g.load_snapshot(device="cpu"), want[2])


def test_corrupt_base_or_metadata_is_detected(tmp_path):
    f, _ = build(tmp_path / "a.npa", "sparse_topk", 0.05)
    good = (tmp_path / "a.npa").read_bytes()
    for pos in (f._base_off + 5, 10, 80):
        (tmp_path / "bad.npa").write_bytes(good[:pos] + bytes([good[pos] ^ 1]) + good[pos + 1:])
        with pytest.raises(ValueError):
            NPAFile(tmp_path / "bad.npa").load_snapshot(device="cpu", verify=True)


@pytest.mark.skipif(DEVICES == ["cpu"], reason="needs a GPU")
@pytest.mark.parametrize("direct,chunk", [(False, 1), (True, 64), (True, 8 << 20)])
def test_gpu_read_paths_agree(tmp_path, monkeypatch, direct, chunk):
    monkeypatch.setattr(format, "DIRECT", direct)
    monkeypatch.setattr(format, "CHUNK", chunk)
    w = {"a": torch.randn(129, 65).half(), "one": torch.tensor(1.5).half(), "none": torch.empty(0, 3).half(), "b": torch.randn(77).half()}
    f = NPAFile.save_base(tmp_path / "a.npa", w)
    assert all(same(f.load_snapshot(device="cuda", verify=v), w) for v in (False, True))
    raw = (tmp_path / "a.npa").read_bytes()
    f.close()
    (tmp_path / "a.npa").write_bytes(flipped(raw, f._base_off + f.tensors[3]["offset"] + 20))
    with pytest.raises(ValueError, match="base tensor b"):
        NPAFile(tmp_path / "a.npa").load_snapshot(device="cuda", verify=True)


@pytest.mark.parametrize("device", DEVICES)
def test_lora_frames_are_packed_exactly_and_stay_finite(tmp_path, device):
    g, shapes = torch.Generator().manual_seed(1), {"a": (5, 7, 1), "b": (3, 3, 2), "c": (64, 9, 3), "d": (1, 2, 1)}
    f = NPAFile.save_base(tmp_path / "a.npa", {k: torch.zeros(r, c) for k, (r, c, _) in shapes.items()})
    pairs = {k: (torch.randn(n, r, generator=g).to(device).T, torch.randn(n, c, generator=g).to(device)) for k, (r, c, n) in shapes.items()}
    f.append_delta(pairs, "lora_factor")
    want = struct.pack("<II", 4, 0)
    for i, (a, b) in enumerate(pairs.values()):  # reference encoder: one tensor at a time
        data = a.half().cpu().numpy().tobytes() + b.half().cpu().numpy().tobytes()
        want += format.RECORD.pack(i, 0, len(b), len(data) // 2) + data + bytes(-len(data) % 8)
    assert f._read(f.frames[1]).numpy().tobytes() == want
    before = (tmp_path / "a.npa").read_bytes()
    for value in (float("nan"), float("inf"), float("-inf"), 65520.0):  # 65520 overflows FP16
        bad = {k: (a.clone(), b.clone()) for k, (a, b) in pairs.items()}
        bad["c"][1][2, 8] = value
        with pytest.raises(ValueError, match=r"not finite in FP16: \['c'\]"):
            f.append_delta(bad, "lora_factor")
    assert (tmp_path / "a.npa").read_bytes() == before and f.head == 1
    pairs["c"][1][2, 8] = 65504.0  # the largest FP16 value is fine
    assert f.append_delta(pairs, "lora_factor") == 2 and f.append_delta({}, "lora_factor") == 3


def test_compaction(tmp_path, monkeypatch):
    path = tmp_path / "a.npa"
    f, snaps = build(path, "bitdelta_1bit", 0.01)
    f.rollback(0)
    before, held = path.read_bytes(), f.load_snapshot(device="cpu")
    with pytest.raises(RuntimeError):
        f.compact()  # zero-copy tensors are still alive
    del held
    with monkeypatch.context() as m, pytest.raises(RuntimeError):
        m.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("crash")))
        f.compact()
    assert path.read_bytes() == before and sorted(os.listdir(tmp_path)) == ["a.npa", "a.npa.lock"]
    f.rollback(5)
    f.compact()
    assert f.head == f.base_id == 5 and not f.frames and path.stat().st_size < len(before)
    assert same(f.load_snapshot(5, "cpu", verify=True), snaps[5])
    assert f.compact(prune_eps=0.1) > 0
    assert same(f.load_snapshot(5, "cpu"), {k: torch.where(v.abs() < 0.1, 0, v) for k, v in snaps[5].items()})


def lora(seed, scale=0.02):
    g = torch.Generator().manual_seed(seed)
    return {"w": (scale * torch.randn(300, 8, generator=g), scale * torch.randn(8, 200, generator=g))}


def lora_file(path, updates, **options):
    f = NPAFile.save_base(path, {"w": lora(9)["w"][0] @ lora(9)["w"][1] * 900, "b": torch.ones(9)}, **options)
    return f, [f.append_delta(lora(i), "lora_factor") for i in range(updates)]


@pytest.mark.parametrize("device", DEVICES)
def test_lora_merge_is_accurate_and_checked(tmp_path, device):
    f, _ = lora_file(tmp_path / "a.npa", 6)
    pairs = [[t.half().double() for t in lora(i)["w"]] for i in range(6)]
    want = f.load_snapshot(0, "cpu")["w"].double() + sum(a @ b for a, b in pairs)
    got = f.load_snapshot(device=device)["w"].cpu()
    ulp = torch.nextafter(want.half().abs(), torch.tensor(float("inf"), dtype=torch.float16)) - want.half().abs()
    assert ((got.double() - want).abs() <= 0.51 * ulp.double()).all()  # rounded once, not per frame
    a, b = lora(0)["w"]
    for bad in ({"w": (a[1:], b)}, {"w": (a, b * float("inf"))}, {"b": (a, b)}):
        with pytest.raises(ValueError):
            f.append_delta(bad, "lora_factor")
    assert f.head == 6 and NPAFile(f.path).head == 6


@pytest.mark.parametrize("device", DEVICES)
@MODES
def test_switcher_matches_load_by_any_route(tmp_path, device, mode, topk):
    f, _ = build(tmp_path / "a.npa", mode, topk)
    want, s = [f.load_snapshot(i, device) for i in range(6)], SnapshotSwitcher(f, device)
    for sid in (5, 0, 3, 3, 1, 5, 2, 4, 0, 5):
        assert same(s.switch(sid), want[sid]), sid
    assert same(s.base, want[0])
    f.rollback(2)
    sid = f.append_delta(f.last, mode, topk)  # a new branch is picked up without a reload
    assert same(s.switch(sid), f.load_snapshot(sid, device)) and same(s.switch(5), want[5])
    if device == "cuda":  # on CPU the switcher itself keeps the file mapped
        f.compact()
        assert same(s.switch(sid), f.load_snapshot(sid, device))
        with pytest.raises(KeyError):
            s.switch(5)


def test_auto_compaction(tmp_path):
    plain, _ = lora_file(tmp_path / "a.npa", 5)
    for name, limit in (("b.npa", (2, 99)), ("c.npa", (99, 0.15))):  # one frame is ~7% of the base
        f, ids = lora_file(tmp_path / name, 3, auto_compact_threshold=limit)
        assert ids == [1, 2, 3] and f.head == f.base_id == 3 and not f.frames
        assert same(f.load_snapshot(device="cpu"), plain.load_snapshot(3, DEVICES[-1]))
        assert [f.append_delta(lora(i), "lora_factor") for i in (3, 4)] == [4, 5] and len(f.frames) == 2
        held = f.load_snapshot(3, "cpu")  # blocks compaction; the update must survive anyway
        with pytest.warns(UserWarning, match="skipped"):
            assert f.append_delta(lora(5), "lora_factor") == 6
        assert NPAFile(f.path).head == 6 and len(held) == 2


def test_version_1_files_and_unknown_modes(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(format, "VERSION", 1)
        f, snaps = build(tmp_path / "a.npa", "sparse_topk", 0.05)
    f, update = NPAFile(f.path), {"(97, 33)": (torch.ones(97, 1), torch.ones(1, 33))}
    assert f.version == 1 and same(f.load_snapshot(device="cpu"), snaps[5])
    with pytest.raises(ValueError):
        f.append_delta(update, "lora_factor")
    f.compact()
    assert f.version == 3 and same(f.load_snapshot(5, "cpu"), snaps[5])
    assert f.append_delta(update, "lora_factor") == 6
    with f._writing() as h:
        f._append_frame(h, 9, 7, 6, bytes(8))  # an intact frame from the future must not be treated as damage
    with pytest.raises(ValueError, match="newer"):
        NPAFile(f.path)


def one(value):
    """A rank-1 update that adds `value` to every weight of "w" (8 x 8)."""
    return {"w": (torch.full((8, 1), float(value)), torch.ones(1, 8))}


def weight(f, sid=None):
    return f.load_snapshot(sid, "cpu")["w"][0, 0].item()


def assert_refused(f, path, match="changed by another writer"):
    """Every kind of write is refused and changes nothing."""
    before = path.read_bytes()
    for write in (lambda: f.append_delta(one(99), "lora_factor"), lambda: f.append_delta({"w": torch.ones(8, 8)}, "sparse_topk"),
                  lambda: f.rollback(f.base_id), f.compact):
        with pytest.raises(StaleFileError, match=match):
            write()
    assert path.read_bytes() == before and not path.with_name("a.npa.tmp").exists()


@pytest.mark.parametrize("torn", [0, 20, 4000])  # bytes of an interrupted save behind the journal: the file may not grow
def test_second_writer_cannot_overwrite_finished_saves(tmp_path, torn):
    path = tmp_path / "a.npa"
    NPAFile.save_base(path, {"w": torch.zeros(8, 8)}).close()
    with open(path, "ab") as h:
        h.write((b"FRM1" + bytes(range(1, 200)) * 30)[:torn])
    a, b = reopen(path)[0], reopen(path)[0]
    for write in (lambda: a.append_delta(one(1), "lora_factor"), lambda: a.append_delta(one(2), "lora_factor"), lambda: a.rollback(1)):
        write()
        assert_refused(b, path)
        assert weight(b) == 0  # what it already knew is still readable
    c, warned = reopen(path)
    assert not warned and c.head == 1 and [weight(c, s) for s in (0, 1, 2)] == [0, 1, 3]
    assert c.append_delta(one(4), "lora_factor") == 3 and weight(c) == 5  # reopening is all it takes
    assert_refused(a, path)


def test_writer_is_refused_after_repair_compaction_or_replacement(tmp_path):
    path = tmp_path / "a.npa"
    a = NPAFile.save_base(path, {"w": torch.zeros(8, 8)})
    for i in (1, 2, 4):
        a.append_delta(one(i), "lora_factor")
    good, second = path.read_bytes(), a.frames[2].offset
    a.close()
    path.write_bytes(flipped(good, second))
    a, b = reopen(path)[0], reopen(path)[0]
    assert a.repair() == [2, 3] and a.append_delta(one(8), "lora_factor") == 2
    with pytest.raises(StaleFileError):
        b.repair()
    assert weight(reopen(path)[0]) == 9
    for f in (a, b):
        f.close()
    path.write_bytes(good)
    b = NPAFile(path)
    with open(path, "r+b") as h:  # the last update this handle knows is no longer there
        h.seek(b._end - 5)
        h.write(bytes(5))
    with pytest.raises(StaleFileError):
        weight(b)
    assert weight(b, 2) == 3
    b.close()
    path.write_bytes(good)
    b = NPAFile(path)
    b.close()  # on Windows nobody can replace a file that is still mapped
    c = NPAFile(path)
    c.compact()
    assert_refused(b, path)
    c.close()
    NPAFile.save_base(path, {"w": torch.ones(8, 8)}).close()
    assert_refused(b, path)


def test_lock_blocks_every_writer_and_is_freed_when_its_owner_is_killed(tmp_path, monkeypatch):
    path = tmp_path / "a.npa"
    a = NPAFile.save_base(path, {"w": torch.zeros(8, 8)})
    code = "import sys, time; from npa.lock import writer_lock\nwith writer_lock(sys.argv[1]): print('locked', flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True, cwd=Path(__file__).parents[2])
    assert p.stdout.readline().strip() == "locked"
    assert_refused(a, path, "locked")
    with pytest.raises(StaleFileError, match="locked"):
        NPAFile.save_base(path, {"w": torch.ones(8, 8)})
    assert weight(reopen(path)[0]) == 0  # readers never wait
    p.kill()
    p.communicate()
    for _ in range(100):  # the OS may need a moment to free it
        try:
            assert a.append_delta(one(1), "lora_factor") == 1
            break
        except StaleFileError:
            time.sleep(0.05)
    assert weight(a) == 1
    real, b = format._write_container, NPAFile(path)
    with monkeypatch.context() as m:  # the lock is held during the whole compaction
        m.setattr(format, "_write_container", lambda *x: assert_refused(b, path, "locked") or b.close() or real(*x))
        a.compact()
    assert a.head == a.base_id == 1 and weight(a) == 1
    with writer_lock(path), pytest.raises(StaleFileError), writer_lock(path):
        pass


WRITER = """
import random, sys, time, warnings
import torch
from npa import NPAFile, StaleFileError
warnings.simplefilter("ignore")  # opening while the other one is saving may look like an interrupted save
path, me, refused = sys.argv[1], int(sys.argv[2]), 0
print("ready", flush=True)
sys.stdin.readline()
for i in range(30):
    while True:
        f = NPAFile(path)
        time.sleep(random.random() / 200)
        try:
            f.append_delta({"w": (torch.full((8, 1), 1.0), torch.ones(1, 8))}, "lora_factor", meta={"writer": me, "save": i})
            break
        except StaleFileError:
            refused += 1
        finally:
            f.close()
print(refused, flush=True)
"""


def test_two_racing_processes_lose_no_confirmed_save(tmp_path):
    path = tmp_path / "a.npa"
    NPAFile.save_base(path, {"w": torch.zeros(8, 8)}).close()
    ps = [subprocess.Popen([sys.executable, "-c", WRITER, str(path), str(i)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True, cwd=Path(__file__).parents[2]) for i in (0, 1)]
    for p in ps:
        assert p.stdout.readline().strip() == "ready"
    for p in ps:
        p.stdin.write("go\n")
        p.stdin.flush()
    refused = [int(p.communicate(timeout=60)[0]) for p in ps]
    f, warned = reopen(path)
    assert not warned and [*f.frames] == [*range(1, 61)] and weight(f) == 60
    for me in (0, 1):  # every confirmed save is there once, in order
        assert [f.info(s)["save"] for s in f.frames if f.info(s)["writer"] == me] == [*range(30)]
    assert sum(refused) > 0  # they really did collide


NOTE = {"source": "chat", "timestamp": "2027-01-01T12:00:00Z", "label": "caf\u00e9 \U0001f9e0", "authority": 0.9, "tags": ["a", None, {"b": True}]}


@MODES
def test_metadata_round_trip_rollback_and_compaction(tmp_path, mode, topk):
    plain, snaps = build(tmp_path / "a.npa", mode, topk)
    f = NPAFile.save_base(tmp_path / "b.npa", snaps[0])
    notes = [NOTE, {}, {"n": 3}, {"label": "x" * 1000}]
    for note in notes:  # 1 and 3 lead to the current snapshot, 2 and 4 are dropped by compact()
        f.append_delta(plain.last, mode, topk, meta=note)
        f.rollback(f.frames[f.head].parent if f.head in (2, 4) else f.head)
    for f in (f, NPAFile(f.path)):
        assert [f.info(i) for i in (1, 2, 3, 4)] == notes and f.head == 3 and f.merged == []
        for missing in (0, 5):
            with pytest.raises(KeyError):
                f.info(missing)
    want = {d: f.load_snapshot(device=d) for d in DEVICES}
    bare = NPAFile.save_base(tmp_path / "c.npa", snaps[0])
    for _ in range(2):  # metadata never changes the weights
        bare.append_delta(plain.last, mode, topk)
    assert all(same(bare.load_snapshot(device=d), want[d]) for d in DEVICES)
    gold, want = {k: t.clone() for k, t in want[DEVICES[-1]].items()}, None  # CPU views of the file would block compact()
    f.compact()
    assert f.append_delta(plain.last, mode, topk, meta={"n": 5}) == 4
    for f in (f, NPAFile(f.path)):
        assert f.merged == [1, 3] and [f.info(i) for i in (1, 3, 4)] == [NOTE, {"n": 3}, {"n": 5}] and same(f.load_snapshot(3, DEVICES[-1]), gold)
        with pytest.raises(KeyError):
            f.info(2)
        f.close()
    f = NPAFile(f.path)
    f.compact()  # a second compaction keeps adding to the list
    assert f.merged == [1, 3, 4] and f.info(1) == NOTE and f.info(4) == {"n": 5}


def test_bad_metadata_is_refused_and_damage_is_caught(tmp_path):
    path = tmp_path / "a.npa"
    f = NPAFile.save_base(path, {"w": torch.zeros(8, 8)})
    before, limit = path.read_bytes(), format.META_LIMIT - len('{"x":""}')
    for bad in ({"x": float("nan")}, {"x": object()}, {"x": b"1"}, {1: "x"}, {"x": (1, 2)}, ["x"], [], "x", 7, {"x": "y" * (limit + 1)}):
        with pytest.raises((ValueError, TypeError)):
            f.append_delta(one(1), "lora_factor", meta=bad)
    assert path.read_bytes() == before and f.head == 0
    for i, note in enumerate(({"x": "y" * limit}, NOTE, {"n": 3}), 1):
        assert f.append_delta(one(i), "lora_factor", meta=note) == i
    f.info(2)["label"] = "changed"  # a copy: the stored metadata cannot be edited by accident
    assert f.info(2) == NOTE
    good, at = path.read_bytes(), f.frames[2].offset
    f.close()
    for spot in (at + 4, at + 8, at + 30):  # its length, its first byte, its middle
        sub = tmp_path / str(spot)
        sub.mkdir()
        (sub / "a.npa").write_bytes(flipped(good, spot))
        f, warned = reopen(sub / "a.npa")
        assert warned and f.lost == [2] and f.info(3) == {"n": 3}  # intact, though its weights need update 2
        with pytest.raises(KeyError):
            f.info(2)
        assert f.repair() == [2, 3] and len(f.info(1)["x"]) == limit
        f, warned = reopen(sub / "a.npa")
        assert not warned and len(f.info(1)["x"]) == limit and f.append_delta(one(5), "lora_factor", meta=NOTE) == 2
        assert f.info(2) == NOTE and weight(f) == 6
        with pytest.raises(KeyError):
            f.info(3)


def sample(path, notes):
    """The updates in tests/data/*.npa. Small exact numbers only, so every machine writes the same bytes."""
    base = {"w": torch.arange(48.).reshape(6, 8) / 16, "b": torch.tensor([1.0, -2.0, 0.5])}
    f = NPAFile.save_base(path, base)
    f.append_delta({"w": (torch.arange(6.).reshape(6, 1) / 8, torch.ones(1, 8) / 4)}, "lora_factor", meta=notes[0])
    f.append_delta({"w": base["w"] * 2, "b": base["b"] + 1}, "sparse_topk", 1.0, meta=notes[1])
    f.append_delta({"b": torch.tensor([2.5, -0.5, 2.0])}, "bitdelta_1bit", meta=notes[2])
    f.rollback(1)
    f.append_delta({"w": (torch.ones(6, 1), torch.arange(8.).reshape(1, 8) / 2)}, "lora_factor", meta=notes[3])
    f.rollback(3)
    return f


def test_format_is_frozen(tmp_path):
    """If this fails, files already written by users would no longer work the same: do not just update the samples.
    v2.npa was written by NPA v0.3, v3.npa by v1.0."""
    data, notes = Path(__file__).parent / "data", [NOTE, None, {"n": 3}, {}]
    f = sample(tmp_path / "new.npa", notes)
    assert Path(f.path).read_bytes() == (data / "v3.npa").read_bytes()
    (tmp_path / "v2.npa").write_bytes((data / "v2.npa").read_bytes())
    old, base = NPAFile(tmp_path / "v2.npa"), torch.arange(48.).reshape(6, 8) / 16
    first = base + torch.arange(6.).reshape(6, 1) / 32
    want = [(base, [1, -2, 0.5]), (first, [1, -2, 0.5]), (base * 2, [2, -1, 1.5]), (base * 2, [2.5, -0.5, 2]), (first + torch.arange(8.) / 2, [1, -2, 0.5])]
    for g, infos in ((f, [NOTE, {}, {"n": 3}, {}]), (old, [{}] * 4)):
        assert g.head == 3 and [x.parent for x in g.frames.values()] == [0, 1, 2, 1] and [g.info(i) for i in (1, 2, 3, 4)] == infos
        for sid, (w, b) in enumerate(want):
            assert same(g.load_snapshot(sid, "cpu", verify=True), {"w": w.half(), "b": torch.tensor(b).half()}), sid
    assert old.version == 2 and old.append_delta({"b": torch.zeros(3)}, "sparse_topk", 1.0) == 5
    with pytest.raises(ValueError, match="compact"):
        old.append_delta({"b": torch.ones(3)}, "sparse_topk", 1.0, meta=NOTE)
    assert old.head == 5 and NPAFile(old.path).version == 2
    old.compact()
    assert old.version == 3 and old.merged == [1, 2, 3, 5] and old.append_delta({"b": torch.ones(3)}, "sparse_topk", 1.0, meta=NOTE) == 6
    assert old.info(6) == NOTE and old.info(1) == {}
    raw = bytearray((data / "v3.npa").read_bytes())
    raw[4] = 4  # a file from the future
    (tmp_path / "v4.npa").write_bytes(raw)
    with pytest.raises(ValueError, match="unsupported version"):
        NPAFile(tmp_path / "v4.npa")


def test_no_wording_leakage():
    """Training, final and tuning wordings may not share 4 words in a row, ignoring the name."""
    runs = {"train": set(), "unseen": set(), "tuning": set()}
    for r in json.loads((Path(__file__).parents[1] / "benchmarks" / "facts.json").read_text("utf-8"))["relations"]:
        assert len({*r["wordings"][:2], *r["extra"]}) == 12 and len({r["wordings"][2], *r["unseen"]}) == 3
        for kind, group in (("train", r["wordings"][:2] + r["extra"]), ("unseen", r["wordings"][2:] + r["unseen"]), ("tuning", r["tuning"])):
            for words in (re.findall(r"[\w'-]+", part.lower()) for text in group for part in text.split("{0}")):
                runs[kind] |= {tuple(words[i:i + 4]) for i in range(len(words) - 3)}
    assert all(runs.values()) and not runs["train"] & runs["unseen"]
    assert not runs["tuning"] & (runs["train"] | runs["unseen"])
