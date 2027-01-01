"""NPA v1.0: an mmap-able FP16 base block plus an append-only, crash-safe delta journal.

File layout (little endian):
  header   64 B   magic, version, meta_len, base_off, base_len, sha256(first 32 bytes + meta)
  meta     JSON   {"base_id", "tensors": [{name, shape, offset, nbytes, sha256}], "merged": [[update id, metadata]]}
  base            raw FP16 tensors, each 64-byte aligned, never modified in place
  journal         frames: 32 B header | payload | crc32(header + payload)

Payload: u32 record count, u32 metadata length, JSON metadata, then per tensor: RECORD + data (both padded to 8 bytes).
  bitdelta_1bit: w += alpha * (+1 | -1), signs from np.packbits, alpha stored as FP16
  sparse_topk:   w[idx] = val, uint32 indices + the new FP16 values (not differences)
  lora_factor:   w += A @ B, both stored as FP16 (needs a version 2 file; metadata needs version 3)
  head:          empty payload; moves the current snapshot (rollback)
Damage makes a file read-only until repair(). Only one bad frame at the very end is ignored, with a warning:
that is what an interrupted save leaves. compact() upgrades files of version 1 and 2.
Every change locks <file>.lock, and is refused with StaleFileError if the file changed since this handle last read or
wrote it: reopen it and redo the update. Do not share one handle between threads."""
import hashlib
import json
import math
import mmap
import os
import re
import struct
import warnings
import zlib
from collections import defaultdict, deque, namedtuple
from contextlib import contextmanager
from itertools import groupby

import numpy as np
import torch

from .lock import StaleFileError, writer_lock

MAGIC, FRAME_MAGIC, VERSION, ALIGN, META_LIMIT = b"NPA1", b"FRM1", 3, 64, 64 << 10
HEADER = struct.Struct("<4sHHQQQ32s")
FRAME = struct.Struct("<4sHHQQQ")  # magic, mode, pad, snapshot_id, parent_id, payload_len
RECORD = struct.Struct("<IeHQ")    # tensor index, alpha (FP16), LoRA rank, element count
HEAD, BIT, TOPK, LORA = 0, 1, 2, 3
MODES = {"bitdelta_1bit": BIT, "sparse_topk": TOPK, "lora_factor": LORA}
Frame = namedtuple("Frame", "parent mode offset length crc")
DIRECT, CHUNK = os.name == "nt", 8 << 20  # how _bases() reads for the GPU


def _pad(n, a):
    return -n % a


def _write_container(path, tensors, base_id, merged=()):
    """Write a complete file to a temp name, fsync it, and return the temp path."""
    arrays, table, off = [], [], 0
    for name, t in tensors.items():
        half = t.detach().to("cpu", torch.float16).contiguous()
        overflow = t.dtype != torch.float16 and torch.isinf(half).sum() > torch.isinf(t).sum()
        if not t.is_floating_point() or t.numel() >= 2**31 or overflow:
            raise ValueError(f"{name}: need < 2^31 float values that fit in FP16")
        arrays.append(a := half.view(-1).numpy())
        table.append({"name": name, "shape": list(t.shape), "offset": off, "nbytes": a.nbytes,
                      "sha256": hashlib.sha256(a).hexdigest()})
        off += a.nbytes + _pad(a.nbytes, ALIGN)
    meta = json.dumps({"base_id": base_id, "tensors": table} | ({"merged": merged} if merged else {})).encode()
    meta += b" " * _pad(HEADER.size + len(meta), ALIGN)  # JSON ignores trailing spaces
    base_off = HEADER.size + len(meta)
    head = HEADER.pack(MAGIC, VERSION, 0, len(meta), base_off, off, b"")[:32]
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(head + hashlib.sha256(head + meta).digest() + meta)
        for a in arrays:
            f.writelines((a, bytes(_pad(a.nbytes, ALIGN))))
        f.flush()
        os.fsync(f.fileno())
    return tmp


def _parse(file, pos):
    """(mode, snapshot id, parent, payload length, checksum) of the frame at pos, or None if it is not intact."""
    magic, mode, _, sid, parent, n = FRAME.unpack(file[pos:pos + FRAME.size].ljust(FRAME.size))
    end = pos + FRAME.size + n
    if magic != FRAME_MAGIC or end + 4 > len(file) or (crc := zlib.crc32(file[pos:end])) != int.from_bytes(file[end:end + 4], "little"):
        return None
    if mode not in (HEAD, *MODES.values()):  # intact but unknown: do not overwrite it
        raise ValueError(f"delta mode {mode} needs a newer NPA version")
    return mode, sid, parent, n, crc


def _meta_of(payload, at=0):
    """Raw JSON metadata of the update whose payload starts at `at`; empty if it has none."""
    return bytes(payload[at + 8:at + 8 + struct.unpack_from("<I", payload, at + 4)[0]])


def _pack_meta(meta):
    if meta is None or meta == {}:
        return b""
    raw = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode()  # raises on types JSON does not know
    if not isinstance(meta, dict) or json.loads(raw) != meta or len(raw) > META_LIMIT:
        raise ValueError(f"metadata must be a dict that survives JSON unchanged (string keys, no tuples), at most {META_LIMIT} bytes")
    return raw


def _apply(w, mode, alpha, n, data, vals=None):
    if mode == TOPK:
        return w.index_copy_(0, data.long(), vals.float())
    if w.device.type == "cpu":
        bits = torch.from_numpy(np.unpackbits(data.numpy(), count=n))
    else:
        shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=w.device)
        bits = ((data[:, None] >> shifts) & 1).view(-1)[:n]
    return w.add_(bits.float().mul_(2 * alpha).sub_(alpha))  # exactly +alpha or -alpha


def _merge(t, ops):
    """FP32 copy of an FP16 tensor plus its deltas, in order; consecutive LoRA frames become one
    multiply. The caller rounds once at the end, because tiny steps vanish in FP16 adds."""
    w = t.float()
    for lora, run in groupby(ops, lambda op: op[0] == LORA):
        if lora:
            *_, a, b = zip(*run)
            w.addmm_(torch.cat(a, 1).float(), torch.cat(b).float())
        for op in () if lora else run:
            _apply(w.view(-1), *op)
    return w


class NPAFile:
    def __init__(self, path, auto_compact_threshold=None):
        """auto_compact_threshold=(frames, ratio): compact after an append once the journal holds
        more than `frames` deltas or `ratio` x the base size. Off by default: it drops history."""
        self.path, self.auto_compact_threshold = str(path), auto_compact_threshold
        self._open()

    @classmethod
    def save_base(cls, path, tensors, base_id=0, **options):
        with writer_lock(path):
            os.replace(_write_container(path, tensors, base_id), path)
        return cls(path, **options)

    def _open(self):
        with open(self.path, "rb") as f:
            raw = f.read(HEADER.size)
            if len(raw) < HEADER.size or raw[:4] != MAGIC:
                raise ValueError("not an NPA file")
            _, self.version, _, meta_len, base_off, base_len, digest = HEADER.unpack(raw)
            meta = f.read(min(meta_len, size := os.path.getsize(self.path)))
            intact = hashlib.sha256(raw[:32] + meta).digest() == digest and size >= base_off + base_len
            if not 1 <= self.version <= VERSION or not intact:
                raise ValueError("unsupported version, corrupt metadata or truncated base")
            # ACCESS_COPY: stray writes to loaded tensors stay private and never reach the file.
            self._map = mmap.mmap(f.fileno(), base_off + base_len, access=mmap.ACCESS_COPY)
            meta = json.loads(meta)
            self.base_id, self.tensors, self._base_off = meta["base_id"], meta["tensors"], base_off
            self._info = {sid: json.dumps(x) for sid, x in meta.get("merged", ())}  # raw JSON metadata per update
            self.merged = list(self._info)  # updates that compact() folded into the base
            self._state = {}  # FP32 weights at the current snapshot, cached for the lossy encoders
            self._index = {t["name"]: i for i, t in enumerate(self.tensors)}
            self._scan(f, raw, base_off + base_len)

    def _scan(self, f, header, start):
        """Index the journal. damage: bad byte ranges that no interrupted save can explain; lost: the updates
        stored there (ids are sequential, so gaps reveal them); usable: the snapshots that do not need them."""
        self.frames, self.damage, self.lost, self.usable = {}, [], [], [self.base_id]
        self.head, self._end, newest, tail = self.base_id, start, self.base_id, b""  # newest: last update known to exist
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as file:
            while (pos := self._end) < len(file):
                while pos >= 0 and not (frame := _parse(file, pos)):  # skip to the next intact frame
                    pos = file.find(FRAME_MAGIC, pos + 1)
                if pos < 0:
                    tail = file[self._end:]  # a copy, because another writer may be at work right now
                    if _parse(tail, 0):
                        continue  # its save was finished in the meantime
                    more, rest = re.findall(rb"FRM1[\0-\3]\0\0\0", tail[1:]), tail.strip(b"\0")
                    if more or self.damage and rest:  # not just one unfinished save
                        self.damage, self.head = [*self.damage, (self._end, len(file))], newest + 1 + sum(h[4] > HEAD for h in more)
                        self.lost += range(newest + 1, self.head + 1)
                    elif rest:  # plain zeros are left behind by earlier clean-ups
                        warnings.warn(f"{self.path}: ignored an unfinished or damaged last save; now at snapshot {self.head}", stacklevel=4)
                    break
                mode, sid, parent, n, crc = frame
                self.damage += [(self._end, pos)] if pos > self._end else []
                self.lost += range(newest + 1, max(parent, sid - (mode != HEAD)) + 1) if self.damage else []
                newest, self.head, self._end, tail = max(newest, parent, sid), sid, pos + FRAME.size + n + 4, b""
                if mode != HEAD:
                    self.frames[sid], self._info[sid] = Frame(parent, mode, pos + FRAME.size, n, crc), _meta_of(file, pos + FRAME.size)
                    self.usable += [sid] if parent in self.usable else []
            self._seen = header, len(file), zlib.crc32(tail, zlib.crc32(file[self._end - 4:self._end]))  # see _stamp()
        if self.damage:
            self.report = (f"{self.path} is damaged and now read-only. Bad byte ranges: {self.damage}. Damaged updates: {self.lost}. Intact "
                           f"but built on them: {[s for s in self.frames if s not in self.usable]}. Still loadable: {self.usable}. "
                           "Restore a backup, or call repair() to drop the unusable updates")
            warnings.warn(self.report, stacklevel=4)

    def repair(self):
        """Explicitly drop damaged updates and those built on them; returns the dropped ids. The whole
        journal is first copied to <file>.damaged (never replacing an older copy)."""
        dropped, start = sorted({*self.lost, *self.frames} - {*self.usable}), len(self._map)
        head = self.head if self.head in self.usable else self.usable[-1]
        if self.damage:
            with self._writing(repair=True) as f, open(f"{self.path}.damaged", "xb") as backup:
                f.seek(start)
                backup.write(f.read())
                backup.flush()
                os.fsync(backup.fileno())
                kept = [(x.mode, s, x.parent, self._read(x).numpy()) for s, x in self.frames.items() if s in self.usable]
                self.frames, self.damage, self.lost, self.usable, self._end, self._state = {}, [], [], [self.base_id], start, {}
                self._info = {s: self._info[s] for s in self.merged}
                for frame in [*kept, (HEAD, head, head)]:  # the first write also blanks the old journal
                    self._append_frame(f, *frame)
        return dropped

    def _base(self, i):
        t = self.tensors[i]
        # numpy, unlike torch.frombuffer, keeps the map exported: closing it under a live tensor raises.
        a = np.frombuffer(self._map, "<f2", t["nbytes"] // 2, self._base_off + t["offset"])
        return torch.from_numpy(a).reshape(t["shape"])

    def _bases(self, names, device, verify=False):
        """Yield base tensors on `device`. GPU loads on Windows bypass the memory map: it is slow to read cold."""
        direct = DIRECT and torch.device(device).type == "cuda"
        buf = torch.empty(CHUNK if direct else 0, dtype=torch.uint8, pin_memory=direct)
        with open(self.path, "rb", buffering=0) as f:
            for i in (self._index[name] for name in names):
                t = self.tensors[i]
                out = torch.empty(t["nbytes"], dtype=torch.uint8, device=device) if direct else self._base(i)
                f.seek(self._base_off + t["offset"])
                for part in out.split(CHUNK) if direct else ():
                    if f.readinto(buf[:len(part)].numpy()) != len(part):
                        raise ValueError(f"short read in base tensor {t['name']}")
                    part.copy_(buf[:len(part)])
                if verify and hashlib.sha256(self._base(i).view(-1).numpy()).hexdigest() != t["sha256"]:
                    raise ValueError(f"base tensor {t['name']} fails its SHA-256 check")
                yield out.view(torch.float16).reshape(t["shape"]).to(device)

    def verify_base(self):
        deque(self._bases(self._index, "cpu", verify=True), 0)

    def _stamp(self, f):
        """What every change by another writer alters: header (it covers the base), size, last checksum and all after it."""
        f.seek(self._end - 4)
        tail, size = zlib.crc32(f.read()), f.tell()
        f.seek(0)
        return f.read(HEADER.size), size, tail

    @contextmanager
    def _writing(self, repair=False):
        """The open file, locked, and only if it is still exactly as this handle last saw it."""
        if self.damage and not repair:
            raise ValueError(self.report)
        with writer_lock(self.path), open(self.path, "r+b") as f:
            if self._stamp(f) != self._seen:
                raise StaleFileError(f"{self.path} was changed by another writer: reopen it and redo the update")
            yield f

    def _append_frame(self, f, mode, sid, parent, payload=b""):
        head = FRAME.pack(FRAME_MAGIC, mode, 0, sid, parent, len(payload))
        frame = [head, payload, (crc := zlib.crc32(payload, zlib.crc32(head))).to_bytes(4, "little")]
        # Blank an unfinished save first, so it can never revive. (Windows cannot truncate a mapped file.)
        stale = self._seen[1] - self._end
        for parts in ([bytes(stale)], frame) if stale else (frame,):
            f.seek(self._end)
            f.writelines(parts)
            f.flush()
            os.fsync(f.fileno())
        if mode != HEAD:
            self.frames[sid], self._info[sid] = Frame(parent, mode, self._end + FRAME.size, len(payload), crc), _meta_of(payload)
            self.usable.append(sid)
        self.head, self._end = sid, self._end + FRAME.size + len(payload) + 4
        self._seen = self._stamp(f)

    def append_delta(self, weights, mode="bitdelta_1bit", topk=0.01, meta=None):
        """Append an update as a child of the current snapshot and return the new snapshot id.
        lora_factor: weights = {name: (A, B)}, meaning W += A @ B; put any scaling in the factors.
        Lossy modes: weights = {name: full new tensor}; earlier encoding errors are fed back into the delta.
        meta: optional JSON dict, e.g. source, timestamp, label, authority. It is stored, not checked; see info()."""
        code, note = MODES[mode], _pack_meta(meta)
        if note and self.version < 3:
            raise ValueError(f"version {self.version} file: call compact() once to enable metadata")
        state, self._state = self._state, {}  # the cached state is dropped if anything fails
        if code == LORA:
            chunks = self._encode_lora(weights)
            state = {k: v for k, v in state.items() if k not in weights}
        else:
            chunks = self._encode_lossy(weights, code, topk, state)
        payload = b"".join([struct.pack("<II", len(chunks) // 3, len(note)), note, bytes(_pad(len(note), 8)), *chunks])
        with self._writing() as f:
            self._append_frame(f, code, sid := max([self.base_id, *self.frames]) + 1, self.head, payload)
        self._state = state
        frames, ratio = self.auto_compact_threshold or (math.inf, math.inf)
        if len(self.frames) > frames or self._end - len(self._map) > ratio * len(self._map):
            try:
                self.compact()
            except (RuntimeError, OSError) as e:  # the update itself is already safely on disk
                warnings.warn(f"auto-compaction skipped: {e}")
        return sid

    def _encode_lora(self, factors):
        if self.version < 2:
            raise ValueError("version 1 file: call compact() once to enable lora_factor")
        parts, chunks, device = [], [], next((a.device for a, _ in factors.values()), "cpu")
        for name, (a, b) in factors.items():
            shape, rank = self.tensors[self._index[name]]["shape"], b.shape[0]
            if len(shape) != 2 or [*a.shape, *b.shape] != [shape[0], rank, rank, shape[1]]:
                raise ValueError(f"{name}: factors must fit shape {shape}")
            parts.append(torch.cat([t.detach().to(device, torch.float16).reshape(-1) for t in (a, b)]))
        flat = torch.cat(parts or [torch.empty(0)]).half()  # one buffer: one check, one copy to the CPU
        if ((flat.view(torch.int16) & 0x7C00) == 0x7C00).any():  # all exponent bits set: NaN or infinity
            raise ValueError(f"not finite in FP16: {[k for k, p in zip(factors, parts) if not p.isfinite().all()]}")
        for name, part in zip(factors, flat.cpu().split([len(p) for p in parts])):
            chunks += [RECORD.pack(self._index[name], 0, factors[name][1].shape[0], len(part)), part.numpy(), bytes(_pad(2 * len(part), 8))]
        return chunks

    def _encode_lossy(self, weights, code, topk, state):
        if not 0 < topk <= 1:
            raise ValueError("topk must be in (0, 1]")
        state.update(self._replay(self.head, "cpu", [n for n in weights if n not in state], half=False))
        chunks = []
        for name, new in weights.items():
            if new.shape != state[name].shape or not torch.isfinite(new.half()).all():
                raise ValueError(f"{name}: wrong shape, or not finite in FP16")
            new, cur = new.detach().to("cpu", torch.float32).reshape(-1), state[name].view(-1)
            if code == BIT:
                res, n = new - cur, new.numel()
                alpha, pos = float(np.float16(res.abs().mean().item())), res >= 0
                data = np.packbits(pos.numpy()).tobytes()
                cur.add_(torch.where(pos, alpha, -alpha))
            else:
                val = new.half()
                gap = (val.float() - cur).abs()
                idx = torch.topk(gap, math.ceil(gap.numel() * topk), sorted=False).indices
                idx = idx[gap[idx] > 0].sort().values
                alpha, n = 0.0, idx.numel()
                cur[idx] = val[idx].float()
                data = idx.numpy().astype("<u4").tobytes() + val[idx].numpy().tobytes()
            if alpha or (code == TOPK and n):  # skip tensors that did not change
                chunks += [RECORD.pack(self._index[name], alpha, 0, n), data, bytes(_pad(len(data), 8))]
        return chunks

    def info(self, snapshot_id):
        """The metadata stored with an update, {} if none; KeyError if there is no such update. compact() keeps
        the metadata of the updates it merges (their ids are in `merged`; `frames` has those in the journal)."""
        return json.loads(self._info[snapshot_id] or "{}")

    def _read(self, frame):
        raw = np.fromfile(self.path, np.uint8, frame.length + 4, offset=frame.offset)
        if raw[frame.length:].tobytes() != frame.crc.to_bytes(4, "little"):  # not the update this handle indexed
            raise StaleFileError(f"{self.path} was changed by another writer: reopen it")
        return torch.from_numpy(raw[:frame.length])

    def _records(self, frame, buf, device):
        """Yield (tensor index, delta) for one frame, uploading its payload in a single copy."""
        raw, data = buf.numpy(), buf.to(device, non_blocking=True)
        count, note = struct.unpack_from("<II", raw)
        pos = 8 + note + _pad(note, 8)
        for _ in range(count):
            i, alpha, rank, n = RECORD.unpack_from(raw, pos)
            pos += RECORD.size
            size = {BIT: (n + 7) // 8, TOPK: 6 * n, LORA: 2 * n}[frame.mode]
            parts = [data[pos:pos + size]]
            if frame.mode == TOPK:
                parts = parts[0][:4 * n].view(torch.int32), parts[0][4 * n:].view(torch.float16)
            elif frame.mode == LORA:
                rows, cols = self.tensors[i]["shape"]
                a, b = parts[0].view(torch.float16).split([rows * rank, rank * cols])
                parts = a.view(rows, rank), b.view(rank, cols)
            yield i, (frame.mode, alpha, n, *parts)
            pos += size + _pad(size, 8)

    def _chain(self, sid):
        """Ids of the updates in the journal that lead to a snapshot, oldest first."""
        if sid not in self.usable:
            raise ValueError(f"cannot load {sid}: {self.report}") if self.damage else KeyError(f"snapshot {sid} is not in this file")
        chain = [sid]
        while chain[-1] != self.base_id:
            chain.append(self.frames[chain[-1]].parent)
        return chain[-2::-1]  # without the base

    def _ops(self, sid, device, read):
        """{tensor index: deltas in order} for a snapshot."""
        ops = defaultdict(list)
        for frame in map(self.frames.get, self._chain(sid)):
            for i, op in self._records(frame, read(frame), device):
                ops[i].append(op)
        return ops

    def _replay(self, sid, device, names, half=True, verify=False):
        ops, out = self._ops(sid, device, self._read) if names else {}, {}
        for name, t in zip(names, self._bases(names, device, verify)):
            i = self._index[name]
            if i in ops or not half:
                t = _merge(t, ops.get(i, ()))
            out[name] = t.half() if half else t
        return out

    def load_snapshot(self, snapshot_id=None, device="cuda", verify=False):
        """Return {name: FP16 tensor}. On CPU, tensors without deltas are zero-copy mmap views."""
        return self._replay(self.head if snapshot_id is None else snapshot_id, device, list(self._index), verify=verify)

    def rollback(self, snapshot_id):
        """Make an existing snapshot current. Nothing is deleted; compact() reclaims space."""
        self._chain(snapshot_id)  # raises if it cannot be loaded
        with self._writing() as f:
            self._append_frame(f, HEAD, snapshot_id, self.head)
        self._state = {}

    def compact(self, prune_eps=0.0):
        """Merge the current snapshot into a fresh base (keeping its id and the merged updates' metadata), drop all others, and
        zero weights with |w| < prune_eps. Runs on the GPU if there is one: LoRA products can differ from the CPU in the last bit."""
        with self._writing() as f:
            f.close()  # Windows cannot replace an open file; the lock is kept until the end
            merged, zeroed = self.load_snapshot(device="cuda" if torch.cuda.is_available() else "cpu", verify=True), 0
            for name, t in merged.items() if prune_eps > 0 else ():
                dead = (t.abs() < prune_eps) & (t != 0)
                zeroed += int(dead.sum())
                merged[name] = t.masked_fill(dead, 0)
            tmp = _write_container(self.path, merged, self.head, [[s, self.info(s)] for s in (*self.merged, *self._chain(self.head))])
            merged = t = None  # release our own views of the map
            try:
                self.close()
                os.replace(tmp, self.path)
            except (BufferError, OSError) as e:
                os.remove(tmp)
                if self._map.closed:
                    self._open()
                raise RuntimeError("file still in use (free CPU tensors and close other handles first); left untouched") from e
            self._open()
        return zeroed

    def close(self):
        self._map.close()


class SnapshotSwitcher:
    """Switch between snapshots without touching the disk.
    The base stays unmodified on the GPU and the delta frames in RAM; tensors with deltas get a second GPU
    copy, which every switch() rebuilds from the base, so the route taken never matters. Read tensors from
    the returned dict after each switch: a tensor's first delta, or a compaction, replaces its entry."""
    def __init__(self, npa, device="cuda"):
        self.npa, self.device, self._map = npa, device, None
        self.refresh()

    def refresh(self):
        """Pick up frames appended since the last call; reload the base only after a compaction."""
        if self._map is not self.npa._map:
            self._map, self.ram = self.npa._map, {}
            self.base = self.npa.load_snapshot(self.npa.base_id, self.device)
            self.weights = dict(self.base)
        for frame in set(self.npa.frames.values()) - self.ram.keys():
            buf = self.npa._read(frame)
            self.ram[frame] = buf if self.device == "cpu" else buf.pin_memory()
            for name in (self.npa.tensors[i]["name"] for i, _ in self.npa._records(frame, buf, "cpu")):
                if self.weights[name] is self.base[name]:  # first delta: needs its own copy
                    self.weights[name] = self.base[name].clone()

    def switch(self, snapshot_id):
        self.refresh()
        ops = self.npa._ops(snapshot_id, self.device, self.ram.__getitem__)
        for name, w in self.weights.items():
            if w is not self.base[name]:
                todo = ops.get(self.npa._index[name])
                w.copy_(_merge(self.base[name], todo) if todo else self.base[name])
        return self.weights
