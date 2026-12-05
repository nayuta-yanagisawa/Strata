"""tools/qwen4_unfuse_gguf.py over a small GGUF written here (no download, no model, no GPU): the fused tensors come apart at
the right row, byte for byte; the MTP block and its entries in the per-layer lists are gone; everything else is unchanged.

    python -m unittest tools.test_qwen4_unfuse_gguf
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_unfuse_gguf as U  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

F32, Q8_0, U32, BOOL, STRING, ARRAY = 0, 8, 4, 7, 8, 9
EMBD, HC, LR, VH, KEYS, INNER = 32, 4, 8, 2, 64, 64      # a row of EMBD or EMBD * HC values is whole Q8_0 blocks


def gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv(key: str, t: int, raw: bytes) -> bytes:
    return gstr(key) + struct.pack("<I", t) + raw


def u32(v: int) -> bytes:
    return struct.pack("<I", v)


def array(et: int, fmt: str, items) -> bytes:
    return struct.pack("<IQ", et, len(items)) + struct.pack("<%d%s" % (len(items), fmt), *items)


def q8_rows(rows: int, cols: int, seed: int) -> bytes:
    n = rows * (cols // 32) * 34
    return bytes((seed * 31 + i * 7) % 251 for i in range(n))


def write_source(path: Path, fused: bool = True) -> dict[str, bytes]:
    """Two trunk layers (a GDN layer and an attention layer) and an MTP block; returns every tensor's bytes by name."""
    p = "qwen4exp."
    kvs = [kv("general.architecture", STRING, gstr("qwen4exp")), kv(p + "block_count", U32, u32(3)),
           kv(p + "nextn_predict_layers", U32, u32(1)), kv(p + "hyper_connection.count", U32, u32(HC)),
           kv(p + "ssm.time_step_rank", U32, u32(VH)), kv(p + "ssm.inner_size", U32, u32(INNER)),
           kv(p + "attention.recurrent_layers", ARRAY, array(BOOL, "?", [True, False, False])),
           kv(p + "attention.compress_ratios", ARRAY, array(U32, "I", [0, 4, 4])),
           kv(p + "rope.dimension_sections", ARRAY, array(U32, "I", [1, 2, 3])),     # three items, but not a per-layer list
           kv("tokenizer.ggml.tokens", ARRAY, struct.pack("<IQ", STRING, 2) + gstr("a") + gstr("b")),
           kv("split.tensors.count", U32, u32(0))]
    names = {"qkv": "blk.0.attn_qkv_gate.weight", "ba": "blk.0.ssm_beta_alpha.weight"} if fused else {}
    tensors = [("token_embd.weight", [EMBD, 2], F32, bytes(i % 256 for i in range(EMBD * 2 * 4)))]
    if fused:
        tensors += [(names["qkv"], [EMBD, 2 * KEYS + INNER + INNER], Q8_0, q8_rows(2 * KEYS + 2 * INNER, EMBD, 1)),
                    (names["ba"], [EMBD, 2 * VH], Q8_0, q8_rows(2 * VH, EMBD, 2))]
    for layer in (0, 1, 2):
        for kind, seed in (("attn", 3), ("ffn", 4)):
            tensors.append(("blk.%d.hc_%s_down_inject.weight" % (layer, kind), [EMBD * HC, LR + HC], Q8_0,
                            q8_rows(LR + HC, EMBD * HC, seed + layer)))
        tensors.append(("blk.%d.ffn_gate_inp.weight" % layer, [EMBD, 2], F32, bytes((layer + i) % 256 for i in range(EMBD * 2 * 4))))
    tensors.append(("blk.2.nextn.enorm.weight", [EMBD], F32, bytes(EMBD * 4)))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    off, data = 0, b""
    for name, dims, t, raw in tensors:
        head += gstr(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off)
        data += raw + b"\0" * (-len(raw) % 32)
        off = len(data)
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + data)
    return {name: raw for name, _, _, raw in tensors}


def tensor_bytes(g: GGUFFile, name: str) -> bytes:
    t = [t for t in g.tensors if t.name == name][0]
    with open(g.path, "rb") as f:
        f.seek(g.data_start + t.offset)
        return f.read(t.expected_bytes())


class Unfuse(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "m-00001-of-00002.gguf"
        table = bytes(range(64))
        head = b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + kv("split.no", U32, u32(1)) + kv("split.tensors.count", U32, u32(0)) \
            + gstr("per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, 8, 2, F32, 0)
        self.second = head + b"\0" * (-len(head) % 32) + table
        (self.dir / "m-00002-of-00002.gguf").write_bytes(self.second)

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_and_trunk(self):
        raw = write_source(self.src)
        self.assertEqual(U.main(["--gguf", str(self.src), "--out", str(self.dir / "out")]), 0)
        g = GGUFFile(self.dir / "out" / "m-trunk-00001-of-00002.gguf")
        md = g.metadata
        self.assertEqual(md["qwen4exp.block_count"], 2)
        self.assertNotIn("qwen4exp.nextn_predict_layers", md)
        self.assertEqual(list(md["qwen4exp.attention.compress_ratios"]), [0, 4])
        self.assertEqual(list(md["qwen4exp.attention.recurrent_layers"]), [True, False])
        self.assertEqual(list(md["qwen4exp.rope.dimension_sections"]), [1, 2, 3])
        self.assertEqual(list(md["tokenizer.ggml.tokens"]), ["a", "b"])
        shapes = {t.name: (t.shape, t.type_name) for t in g.tensors}
        self.assertFalse([n for n in shapes if n.startswith("blk.2.") or "_inject." in n and "down" in n or "qkv_gate" in n or "beta_alpha" in n])
        self.assertEqual(md["split.tensors.count"], len(g.tensors) - 13)        # the source said 0 for its 13 tensors
        row = EMBD // 32 * 34
        qkv = raw["blk.0.attn_qkv_gate.weight"]
        self.assertEqual(shapes["blk.0.attn_qkv.weight"], ([EMBD, 2 * KEYS + INNER], "Q8_0"))
        self.assertEqual(shapes["blk.0.attn_gate.weight"], ([EMBD, INNER], "Q8_0"))
        self.assertEqual(tensor_bytes(g, "blk.0.attn_qkv.weight"), qkv[:(2 * KEYS + INNER) * row])
        self.assertEqual(tensor_bytes(g, "blk.0.attn_gate.weight"), qkv[(2 * KEYS + INNER) * row:])
        ba = raw["blk.0.ssm_beta_alpha.weight"]
        self.assertEqual(tensor_bytes(g, "blk.0.ssm_beta.weight"), ba[:VH * row])
        self.assertEqual(tensor_bytes(g, "blk.0.ssm_alpha.weight"), ba[VH * row:])
        hrow = EMBD * HC // 32 * 34
        for layer in (0, 1):
            for kind in ("attn", "ffn"):
                di = raw["blk.%d.hc_%s_down_inject.weight" % (layer, kind)]
                self.assertEqual(shapes["blk.%d.hc_%s_down.weight" % (layer, kind)][0], [EMBD * HC, LR])
                self.assertEqual(shapes["blk.%d.hc_%s_inject.weight" % (layer, kind)][0], [EMBD * HC, HC])
                self.assertEqual(tensor_bytes(g, "blk.%d.hc_%s_down.weight" % (layer, kind)), di[:LR * hrow])
                self.assertEqual(tensor_bytes(g, "blk.%d.hc_%s_inject.weight" % (layer, kind)), di[LR * hrow:])
            self.assertEqual(tensor_bytes(g, "blk.%d.ffn_gate_inp.weight" % layer), raw["blk.%d.ffn_gate_inp.weight" % layer])
        self.assertEqual(tensor_bytes(g, "token_embd.weight"), raw["token_embd.weight"])
        second = self.dir / "out" / "m-trunk-00002-of-00002.gguf"
        g2 = GGUFFile(second)
        self.assertEqual(g2.metadata["split.tensors.count"], md["split.tensors.count"])
        self.assertEqual(g2.metadata["split.no"], 1)
        at = self.second.index(b"split.tensors.count") + len(b"split.tensors.count") + 4
        self.assertEqual(second.read_bytes(), self.second[:at] + u32(md["split.tensors.count"]) + self.second[at + 4:])
        self.assertFalse([f for f in os.listdir(self.dir / "out") if f.endswith(".part")])

    def test_refusals(self):
        write_source(self.src)
        with self.assertRaises(SystemExit):                       # not the first shard
            U.main(["--gguf", str(self.dir / "m-00002-of-00002.gguf"), "--out", str(self.dir / "out")])
        (self.dir / "m-00002-of-00002.gguf").unlink()
        with self.assertRaises(SystemExit):                       # a shard is missing
            U.main(["--gguf", str(self.src), "--out", str(self.dir / "out")])


if __name__ == "__main__":
    unittest.main()
