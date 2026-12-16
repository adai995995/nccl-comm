# SPDX-License-Identifier: Apache-2.0
"""Check both Ring SIMPLE dispatch layouts without a CUDA toolkit."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

GENERATOR = Path(__file__).resolve().parents[2] / "src/device/generate.py"


def generate(credits, exact):
    env = dict(os.environ, NCCL_EXACT_KERNEL_NAMES=exact)
    if credits is None:
        env.pop("NCCL_P2P_CREDITS", None)
    else:
        env["NCCL_P2P_CREDITS"] = credits
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(GENERATOR), tmp], env=env, check=True)
        return {p.name: p.read_text() for p in Path(tmp).glob("*.c*")}


class CreditCodegen(unittest.TestCase):
    def test_dispatch(self):
        for exact in ("0", "1"):
            with self.subTest(exact=exact):
                default = generate(None, exact)
                self.assertEqual(default, generate("0", exact))
                enabled = generate("1", exact)
                self.assertNotIn("_Credits", "".join(default.values()))
                self.assertEqual(default["host_table.cc"], enabled["host_table.cc"])

                # Every row retains its ID, including architecture guard fallbacks.
                rows = r"^/\*\s*(\d+)\*/\s+(\w+),$"
                pairs = r"^/\*\s*(\d+)\*/\s+(\w+),\s+(\w+),$"
                single = re.findall(rows, default["device_table.cu"], re.M)
                double = re.findall(pairs, enabled["device_table.cu"], re.M)
                self.assertTrue(single)
                self.assertEqual(single, [(i, fn) for i, fn, _ in double])
                variants = set()
                for _, fn, other in double:
                    eligible = fn.endswith("_RING_SIMPLE") and not fn.startswith("ncclDevFunc_AllGatherV_")
                    self.assertEqual(other, fn + "_Credits" if eligible else fn)
                    if eligible:
                        variants.add(other)
                self.assertIn("ncclDevFunc_AllReduce_Sum_f32_RING_SIMPLE_Credits", variants)
                definitions = re.findall(r"DEFINE_ncclDevFunc\((\w+_Credits),", "".join(enabled.values()))
                self.assertCountEqual(variants, ["ncclDevFunc_" + fn for fn in definitions])


if __name__ == "__main__":
    unittest.main()
