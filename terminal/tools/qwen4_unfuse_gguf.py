#!/usr/bin/env python3
"""tools/qwen4_unfuse_gguf.py - a Qwen4-35B-A3B GGUF as llama.cpp's converter writes it, in the layout the engine reads.

    python tools/qwen4_unfuse_gguf.py --gguf <model>-00001-of-0000N.gguf --out <dir>

The published files (unsloth/Qwen4-35B-A3B-GGUF) are `qwen4exp`, the architecture of Qwen3.8-Flash-Next, with two differences
in how the first shard is laid out:

  * Three pairs of projections that read the same input are stored as one tensor, the second's rows after the first's
    (llama.cpp src/models/qwen4exp.cpp, create_merged):
        blk.N.attn_qkv_gate.weight        -> attn_qkv        + attn_gate
        blk.N.ssm_beta_alpha.weight       -> ssm_beta        + ssm_alpha
        blk.N.hc_{attn,ffn}_down_inject   -> hc_*_down       + hc_*_inject
    A GGUF tensor is stored row by row and every quant type here packs a row by itself (the row length is a multiple of the
    type's block), so the split is a cut of the bytes at a row boundary: no value changes.
  * The MTP block is in the file as layer `block_count - 1` (`nextn_predict_layers` = 1), and the per-layer lists count it.

This writes a first shard without the MTP block, with the pairs apart, `block_count` = the trunk's layers and the per-layer
lists cut to that length.  Every other key and tensor is copied byte for byte.  The other shards (the n-gram table) are
copied beside it under the new name with one value changed, `split.tensors.count`: the engine and tools/iq_pack.py take a
set of shards only when all of them state the same total and their tensors add up to it.  The MTP block stays in the source
file.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

MAGIC = b"GGUF"
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
T_STRING, T_ARRAY = 8, 9
# fused name -> (first part, second part); the first part's row count is the tensor's rows less the second's
FUSED = {
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight"),
    "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight"),
    "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight"),
}


# keys that may hold one entry per layer, the MTP block's last (a scalar under the same key is left alone)
PER_LAYER = ("attention.recurrent_layers", "attention.compress_ratios", "attention.head_count", "attention.head_count_kv")


class Raw:
    """The first shard's header with every key's bytes kept, so an untouched key is written back as it was read."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.f = open(path, "rb")
        if self.f.read(4) != MAGIC:
            raise SystemExit("%s is not a GGUF file" % path)
        self.version, n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        if self.version != 3:
            raise SystemExit("%s is GGUF v%d; this tool writes v3" % (path, self.version))
        self.kv: list[tuple[str, int, bytes, object]] = []      # key, type, value bytes, value (scalars, strings and int/bool lists)
        self.value_at: dict[str, int] = {}                      # key -> where its value starts in the file
        for _ in range(n_kv):
            key = self._string()
            (t,) = struct.unpack("<I", self.f.read(4))
            start = self.f.tell()
            val = self._value(t)
            end = self.f.tell()
            self.f.seek(start)
            self.kv.append((key, t, self.f.read(end - start), val))
            self.value_at[key] = start
        self.tensors: list[tuple[str, list[int], int, int]] = []  # name, dims, type id, offset in the data section
        for _ in range(n_tensors):
            name = self._string()
            (nd,) = struct.unpack("<I", self.f.read(4))
            dims = list(struct.unpack("<%dQ" % nd, self.f.read(8 * nd)))
            t, off = struct.unpack("<IQ", self.f.read(12))
            self.tensors.append((name, dims, t, off))
        self.alignment = int(self.get("general.alignment", 32))
        self.data_start = -(-self.f.tell() // self.alignment) * self.alignment

    def _string(self) -> str:
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8")

    def _value(self, t: int):
        if t in SCALAR:
            return struct.unpack(SCALAR[t], self.f.read(struct.calcsize(SCALAR[t])))[0]
        if t == T_STRING:
            return self._string()
        if t == T_ARRAY:
            et, n = struct.unpack("<IQ", self.f.read(12))
            if et in SCALAR:
                size = struct.calcsize(SCALAR[et])
                raw = self.f.read(size * n)
                return ("array", et, list(struct.unpack("<%d%s" % (n, SCALAR[et][1]), raw))) if n <= 4096 else ("array", et, None)
            if et == T_STRING:
                for _ in range(n):
                    (m,) = struct.unpack("<Q", self.f.read(8))
                    self.f.seek(m, os.SEEK_CUR)
                return ("array", et, None)
            raise SystemExit("an array of type %d in %s" % (et, self.path))
        raise SystemExit("metadata type %d in %s" % (t, self.path))

    def get(self, key: str, default=None):
        for k, _, _, v in self.kv:
            if k == key:
                return v
        return default


def pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def row_bytes(type_id: int, row_elems: int, name: str) -> int:
    tname = G.GGML_TYPES.get(type_id)
    geom = G.BLOCK_GEOMETRY.get(tname)
    if geom is None:
        raise SystemExit("%s: no block size known for type %s" % (name, tname or type_id))
    elems, nbytes = geom
    if row_elems % elems:
        raise SystemExit("%s (%s): a row of %d values is not a whole number of %d-value blocks, so it cannot be cut at a row"
                         % (name, tname, row_elems, elems))
    return row_elems // elems * nbytes


def plan(src: Raw) -> tuple[list[tuple[str, int, bytes]], list[tuple[str, list[int], int, int, int]], int]:
    """The new key list and tensor list [(name, dims, type, source offset, bytes)], and the trunk's layer count."""
    arch = src.get("general.architecture")
    if arch != "qwen4exp":
        raise SystemExit("%s: general.architecture is %r, this tool is for qwen4exp" % (src.path, arch))
    p = arch + "."
    blocks = src.get(p + "block_count")
    n_mtp = int(src.get(p + "nextn_predict_layers", 0) or 0)
    if not isinstance(blocks, int) or not 0 <= n_mtp < blocks:
        raise SystemExit("%s: block_count %r with nextn_predict_layers %r" % (src.path, blocks, n_mtp))
    trunk = blocks - n_mtp
    hc = src.get(p + "hyper_connection.count")
    v_heads = src.get(p + "ssm.time_step_rank")
    inner = src.get(p + "ssm.inner_size")
    second_rows = {"attn_gate.weight": inner, "ssm_alpha.weight": v_heads, "hc_attn_inject.weight": hc, "hc_ffn_inject.weight": hc}

    ends = sorted([off for _, _, _, off in src.tensors] + [src.path.stat().st_size - src.data_start])
    tensors = []
    n_split = 0
    for name, dims, t, off in src.tensors:
        size = ends[ends.index(off) + 1] - off      # up to the next tensor: at least the tensor's bytes, at most its padding more
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        if m and int(m.group(1)) >= trunk:
            continue                                 # the MTP block
        if m and m.group(2) in FUSED:
            a, b = FUSED[m.group(2)]
            n_b = second_rows[b]
            if len(dims) != 2 or not isinstance(n_b, int) or not 0 < n_b < dims[1]:
                raise SystemExit("%s is %s: cannot take %r rows off it for %s" % (name, dims, n_b, b))
            rb = row_bytes(t, dims[0], name)
            if rb * dims[1] > size:
                raise SystemExit("%s: %d rows of %d bytes do not fit its %d bytes in the file" % (name, dims[1], rb, size))
            n_a = dims[1] - n_b
            pre = "blk.%s." % m.group(1)
            tensors.append((pre + a, [dims[0], n_a], t, off, rb * n_a))
            tensors.append((pre + b, [dims[0], n_b], t, off + rb * n_a, rb * n_b))
            n_split += 1
            continue
        tname = G.GGML_TYPES.get(t)
        geom = G.BLOCK_GEOMETRY.get(tname)
        n = 1
        for d in dims:
            n *= d
        if geom is None or n % geom[0]:
            raise SystemExit("%s: no size known for type %s" % (name, tname or t))
        tensors.append((name, dims, t, off, n // geom[0] * geom[1]))
    if not n_split:
        raise SystemExit("%s has no fused tensor (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject): nothing to do" % src.path)

    per_layer = {p + k for k in PER_LAYER}
    kvs = []
    for key, t, raw, val in src.kv:
        if key == p + "nextn_predict_layers":
            continue
        if key == p + "block_count":
            raw = struct.pack(SCALAR[t], trunk)
        elif key == "split.tensors.count":
            total = int(val) - len(src.tensors) + len(tensors)
            raw = struct.pack(SCALAR[t], total)
        elif key in per_layer and isinstance(val, tuple) and n_mtp:
            if val[2] is None or len(val[2]) != blocks:
                raise SystemExit("%s: %s does not list one entry for each of the %d layers" % (src.path, key, blocks))
            et, items = val[1], val[2][:trunk]
            raw = struct.pack("<IQ", et, trunk) + struct.pack("<%d%s" % (trunk, SCALAR[et][1]), *items)
        kvs.append((key, t, raw))
    return kvs, tensors, trunk


def write(src: Raw, kvs, tensors, out: pathlib.Path) -> None:
    al = src.alignment
    offsets, pos = [], 0
    for _, _, _, _, nbytes in tensors:
        offsets.append(pos)
        pos = -(-(pos + nbytes) // al) * al
    head = bytearray(MAGIC + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for key, t, raw in kvs:
        head += pack_string(key) + struct.pack("<I", t) + raw
    for (name, dims, t, _, _), off in zip(tensors, offsets):
        head += pack_string(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off)
    head += b"\0" * (-len(head) % al)
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "wb") as o:
        o.write(head)
        base = o.tell()
        for (name, _, _, soff, nbytes), off in zip(tensors, offsets):
            o.write(b"\0" * (base + off - o.tell()))
            src.f.seek(src.data_start + soff)
            left = nbytes
            while left:
                buf = src.f.read(min(left, 64 << 20))
                if not buf:
                    raise SystemExit("%s ends inside %s" % (src.path, name))
                o.write(buf)
                left -= len(buf)
        o.write(b"\0" * (-(o.tell() - base) % al))
    os.replace(tmp, out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, type=pathlib.Path, help="the first shard of the published model")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="the folder for the new shards")
    ap.add_argument("--tag", default="trunk", help="put before the shard number in the new names (default: trunk)")
    a = ap.parse_args(argv)
    m = re.match(r"(.+)-(\d{5})-of-(\d{5})\.gguf$", a.gguf.name)
    if not m or int(m.group(2)) != 1:
        raise SystemExit("--gguf must be the first shard, <name>-00001-of-0000N.gguf")
    stem, count = m.group(1), int(m.group(3))
    a.out.mkdir(parents=True, exist_ok=True)
    src = Raw(a.gguf)
    kvs, tensors, trunk = plan(src)
    first = a.out / ("%s-%s-00001-of-%05d.gguf" % (stem, a.tag, count))
    write(src, kvs, tensors, first)
    src.f.close()
    total = [raw for key, _, raw in kvs if key == "split.tensors.count"]
    for i in range(2, count + 1):
        other = a.gguf.with_name("%s-%05d-of-%05d.gguf" % (stem, i, count))
        if not other.is_file():
            raise SystemExit("missing shard %s" % other)
        copy = a.out / ("%s-%s-%05d-of-%05d.gguf" % (stem, a.tag, i, count))
        tmp = copy.with_name(copy.name + ".part")
        shutil.copyfile(other, tmp)
        head = Raw(other)
        head.f.close()
        at = head.value_at.get("split.tensors.count")
        if total and at is not None:
            with open(tmp, "r+b") as f:
                f.seek(at)
                f.write(total[0])
        os.replace(tmp, copy)
    print("%s: %d trunk layers, %d tensors (%d in the source), %d bytes"
          % (first, trunk, len(tensors), len(src.tensors), first.stat().st_size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
