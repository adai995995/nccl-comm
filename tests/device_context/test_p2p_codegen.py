# SPDX-License-Identifier: Apache-2.0
"""Check the native, single-column device dispatch table without a CUDA toolkit."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

GENERATOR = Path(__file__).resolve().parents[2] / "src/device/generate.py"


def generate(exact):
    env = dict(os.environ, NCCL_EXACT_KERNEL_NAMES=exact)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(GENERATOR), tmp], env=env, check=True)
        return {p.name: p.read_text() for p in Path(tmp).glob("*.c*")}


class DeviceCodegen(unittest.TestCase):
    def test_dispatch(self):
        for exact in ("0", "1"):
            with self.subTest(exact=exact):
                files = generate(exact)
                table = files["device_table.cu"]
                self.assertNotIn("_Credits", "".join(files.values()))
                # A guarded entry can have multiple rows with the same ID.
                rows = re.findall(r"^/\*\s*(\d+)\*/\s+(.+),$", table, re.M)
                self.assertTrue(rows)
                indices = sorted({int(index) for index, _ in rows})
                self.assertEqual(indices, list(range(len(indices))))
                for _, fn in rows:
                    self.assertRegex(fn, r"^(nullptr|ncclDevFunc_\w+)$")
                self.assertIn("ncclDevFunc_AllReduce_Sum_f32_RING_SIMPLE", table)


if __name__ == "__main__":
    unittest.main()
