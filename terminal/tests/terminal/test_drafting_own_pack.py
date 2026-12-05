"""A run config for a model the drafter table does not know may name a DFlash2 pack made for that model's own shape (Qwen4-35B-A3B's drafter:
hidden 2048): its drafter options are kept. Flash-Next's pack (hidden 2560) named for such a model is still taken out, as before.

    python -m unittest tests.terminal.test_drafting_own_pack
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from strata_control import drafting  # noqa: E402


def pack(folder: Path, hidden: int) -> str:
    p = folder / f"drafter-{hidden}.pack"
    p.write_bytes(b"DF2P" + bytes(8) + f"cfg hidden {hidden}\ncfg layers 5\nend\n".encode())
    return str(p)


class OwnPack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, hidden: int, **more) -> dict:
        return {"model_name": "qwen4-35b-a3b-ud-q4_k_xl", "drafting": "mtp", **more,
                "args": ["--pack", str(self.dir), "--spec", "8", "--mtp", str(self.dir), "--draft", "dflash2", "--draft-model", pack(self.dir, hidden)]}

    def test_a_pack_of_another_shape_keeps_its_options(self):
        cfg = self.config(2048)
        before = list(cfg["args"])
        self.assertEqual(drafting.apply(cfg, data_dir=self.dir, backend="cuda", archs=["sm_86"]).drafter, "dflash2")
        self.assertEqual(cfg["args"], before)

    def test_flash_nexts_pack_is_taken_out(self):
        cfg = self.config(2560)
        self.assertEqual(drafting.apply(cfg, data_dir=self.dir, backend="cuda", archs=["sm_86"]).drafter, "mtp")

    def test_off_and_a_missing_pack(self):
        cfg = self.config(2048, drafting="off")
        self.assertEqual(drafting.apply(cfg, data_dir=self.dir, backend="cuda", archs=["sm_86"]).drafter, "off")
        self.assertNotIn("--draft", cfg["args"])
        self.assertIsNone(drafting._pack_hidden(str(self.dir / "none.pack")))
        self.assertIsNone(drafting._pack_hidden(None))


if __name__ == "__main__":
    unittest.main()
