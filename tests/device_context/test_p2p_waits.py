# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from summarize_p2p_waits import samples, summarize


class WaitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "rank0.log").write_text(
            'METRIC {"kind":"member","size":2}\nMETRIC {"kind":"member","size":2}\nMETRIC {"kind":"probe","first_plan":2,"samples":1}\n')
        for i in range(3):
            d = self.root / ("trace%d" % i)
            d.mkdir()
            for c in ([1, 2] if i == 0 else [i]):
                rank = int(i != 0)
                # Skip one warmup. The first check hit, one later refresh repolled.
                (d / ("plan-%d" % c)).write_text(
                    f"M,{i},{c},2,0,2,0,4096,{rank},2,0\n"
                    f"G,1,0,{1-rank},{rank},0,1,1,2,1,8,8\n"
                    f"G,2,0,{1-rank},{rank},0,1,3,4,9,16,16\n")
                (d / ("wait-%d" % c)).write_text(
                    f"M,{c},{rank},2,0\nW,0,4,1,2,9000,0,0,0\nW,1,4,0,0,0,1,3,200\n")

    def test_join(self):
        rows = list(summarize(self.root))
        self.assertEqual({r["role"] for r in rows}, {"send", "recv"})
        for row in rows:
            self.assertEqual(row["samples"], 2)
            self.assertEqual(row["first_miss_pct"], 0)
            self.assertEqual(row["later_p50_ns"], 200)
            self.assertEqual(row["wait_p50_ns"], 200)

    def test_bad_record(self):
        d = self.root / "trace1"
        f = d / "wait-1"
        original = f.read_text()
        for bad in (original.replace("W,1", "W,0"), original.replace("M,1,1,2,0", "M,1,1,2,1"),
                    original.replace("1,3,200", "0,0,200"), original.split("W,1")[0]):
            f.write_text(bad)
            with self.assertRaises(ValueError):
                list(samples(d, 2, 1))


if __name__ == "__main__":
    unittest.main()
