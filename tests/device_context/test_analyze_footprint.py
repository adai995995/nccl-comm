# SPDX-License-Identifier: Apache-2.0
"""Synthetic owner and GPU traces. Run python3 -B test_analyze_footprint.py."""
import json
import tempfile
import unittest
from pathlib import Path

from analyze_footprint import analyze, peak, timebase


class FootprintTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_half_open_and_aliases(self):
        self.assertEqual(peak([]), 0)
        self.assertEqual(peak([("a", 8, 2, 6), ("b", 4, 6, 9), ("c", 16, 5, 5)]), 8)
        # Overlapping views of a single slice. The first release leaves it live.
        self.assertEqual(peak([("a", 8, 1, 5), ("a", 8, 2, 8), ("b", 4, 6, 7)]), 12)

    def test_timebase(self):
        clock = self.root / "clock.csv"
        tick = 1 << 60
        clock.write_text(f"0,98,{tick},102\n1,297,{tick+100},303\n")
        convert, uncertainty = timebase(clock)
        self.assertEqual((convert(tick), convert(tick+1), convert(tick+100), uncertainty), (100, 102, 300, 3))
        for bad in ("0,12,30,11\n1,20,50,21\n", "0,10,30,11\n1,20,30,21\n"):
            clock.write_text(bad)
            with self.assertRaises(ValueError):
                timebase(clock)

    def fixture(self, second=150):
        # Two domains share one page per GPU. Each receiver owns an 8-byte
        # LL slice, also observed by the sender on the opposite GPU.
        cfg = dict(node=0, nodes=1, local=2, worlds=2, half=False, iters=1,
                   nccl={}, mode="group" if second < 130 else "alt", op="allreduce", kib=1)
        (self.root / "node0.json").write_text(json.dumps(cfg))
        for rank in range(2):
            peer = 1 - rank
            (self.root / f"out{rank}.log").write_text(f"PASS rank {rank}\n")
            (self.root / f"clock{rank}.csv").write_text("0,0,0,2\n1,300,300,302\n")
            (self.root / f"rank{rank}.csv").write_text(
                "stage,comm_hash,nranks,pid,bytes_delta,host_begin_ns,host_end_ns\n"
                "init,11,2,99,20,0,0\ninit,12,2,99,40,0,0\nbatch,0,2,99,50,100,200\n")
            folder = self.root / f"trace{rank}"
            folder.mkdir(exist_ok=True)
            owner = "device,comm,rank,channel,peer,send,index,protocol,page,offset,bytes,requested,allocated,read\n"
            for i, begin in enumerate((110, second)):
                h = 11 + i
                owner += f"{rank},{h},{rank},0,{peer},0,0,0,1,{8*i},8,16,32,0\n"
                (folder / f"plan-{h}").write_text(
                    f"M,{rank},{h},1,0,3,0,4,{rank},2,0\nV,99,4,0,0,0,0,0,0,0\n"
                    f"P,1,normal,1,0,0,0\nG,1,0,-1,0,0,64,{begin},{begin+20}\n"
                    f"G,1,0,{peer},0,0,16,{begin},{begin+20}\nG,1,0,{peer},1,0,16,{begin},{begin+20}\n")
            (folder / "owner-99.csv").write_text(owner)

    def test_reuse_and_concurrency(self):
        # A handoff at exactly 130 overlaps after applying the clock uncertainty.
        for second, domains, reuse in [(150, 1, 8), (130, 1, 0), (120, 2, 0)]:
            with self.subTest(second=second):
                self.fixture(second)
                rows = analyze(self.root)
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual((row["owned"], row["P2P.slack.allocated"], row["residual"]), (32, 16, 10))
                    self.assertEqual((row["peak_domains"], row["ALL.touched"], row["ALL.peak"],
                                      row["ALL.reuse_model"]), (domains, 16, 8*domains, reuse))

    def test_reject_incomplete_or_overlapping(self):
        for filename, old, new in [("plan-11", ",3,0,4,", ",4,0,4,"),
                                   ("owner-99.csv", ",8,8,16,", ",4,8,16,")]:
            self.fixture()
            path = self.root / "trace0" / filename
            path.write_text(path.read_text().replace(old, new))
            with self.assertRaises(ValueError):
                analyze(self.root)


if __name__ == "__main__":
    unittest.main()
