# SPDX-License-Identifier: Apache-2.0
"""Synthetic single-device plan and Proxy traces."""
import tempfile
import unittest
from pathlib import Path

import analyze_net_recv
from analyze_buffer_plan import SHADOW, analyze, replay_local


class BufferPlanTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def put(self, name, *rows):
        (self.root / name).write_text("\n".join(rows) + "\n")

    def test_plans(self):
        self.put("plan-a", "M,0,1,1,4,5,0,4096", "P,1,normal,3,0,4,2",
                 "E,1,0,0,1,0,0,p2pw,2,0,4096,0", "E,1,1,0,1,0,0,p2pw,2,0,4096,0",
                 "E,1,1,1,2,0,0,p2pw,2,1,4096,1", "E,1,1,1,1,1,0,p2pw,2,0,0,-1",
                 "G,1,0,1,0,0,1,1,6", "G,1,0,1,0,0,3,4,8", "G,1,1,2,0,0,2,3,5",
                 "G,1,1,1,1,0,1,3,7", "G,1,0,9,0,0,1,2,6")
        self.put("plan-b", "M,0,2,1,1,2,0,4096", "P,1,normal,1,1,1,1",
                 "E,1,0,0,1,0,0,p2pw,2,0,4096,0", "G,1,0,1,0,0,1,5,7", "G,1,0,1,0,0,1,8,9")
        self.put("plan-c", "M,0,3,1,1,0,0,8192", "P,1,normal,1,0,1,1", "E,1,0,0,1,0,0,p2pw,2,0,8192,0")
        result = analyze(self.root)
        self.assertEqual((result["comms"], result["edges"], result["events"]), (3, 6, 7))
        p = result["p2p"]
        self.assertEqual((p["candidate_blocks"], p["max_plan_blocks"]), (4, 2))
        self.assertEqual((p["fifo_blocks"], p["bypass_only_blocks"], p["unknown_blocks"]), (2, 1, 1))
        self.assertEqual((p["send_events"], p["unmatched_recv_events"]), (1, 1))
        self.assertEqual([c["local_peak_blocks"] for c in p["classes"]], [2, None])
        self.assertEqual(p["classes"][0]["local_intervals"], 3)
        self.assertEqual(p["classes"][0]["local_reuses"], 1)

    def test_local_replay(self):
        self.assertEqual(replay_local([(6, 8), (1, 6)]), (1, 1))
        self.assertEqual(replay_local([(1, 6), (3, 5), (4, 6), (5, 7)]), (3, 1))
        self.assertEqual(replay_local([]), (0, 0))

    def test_reject_invalid_plan(self):
        meta = "M,0,1,1,1,0,0,4"
        plan = "P,1,normal,1,0,1,1"
        edge = "E,1,0,0,1,0,0,p2pw,2,0,4,0"
        for rows in [(meta, plan), (meta, plan, plan, edge), (meta, plan, edge[:-1] + "1"),
                     (meta, plan, edge.replace("p2pw", "net")), (meta, plan, edge.replace("E,1", "E,2")),
                     (meta.replace("0,0,4", "0,1,4"), plan, edge),
                     ("M,0,1,1,2,0,0,4", "P,1,normal,1,0,2,2", edge, "E,1,0,0,2,0,0,p2pw,2,0,4,0"),
                     ("M,0,1,1,1,1,0,4", plan, edge, "G,1,0,1,0,0,1,3,2")]:
            self.put("plan-a", *rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze(self.root)

    def test_net(self):
        self.put("recv-b", "# events=0 dropped=0", ",".join(analyze_net_recv.HEADER))
        self.put("shadow-b", ",".join(SHADOW), "-1,-1,0,0,0,0,0,0,0,1")
        self.put("recv-a", "# events=4 dropped=0", ",".join(analyze_net_recv.HEADER),
                 "1,1,1,1,0,1,0,0,4,B", "2,2,1,1,1,2,0,0,4,B",
                 "2,1,1,1,0,1,0,0,4,E", "3,2,1,1,1,2,0,0,4,E")
        with self.assertRaises(ValueError):
            analyze(self.root)
        self.put("shadow-a", ",".join(SHADOW), "0,0,4,2,2,2,0,0,0,1")
        self.put("plan-a", "M,0,1,1,0,0,0,4", "P,1,ce,0,0,0,0")
        n = analyze(self.root)["net"]
        self.assertEqual((n["peak_buffers"], n["shadow_peak_blocks"]), (1, 2))
        for bad in ("0,0,4,2,2,1,0,0,0,1", "0,0,4,2,2,2,0,1,0,0"):
            self.put("shadow-a", ",".join(SHADOW), bad)
            with self.assertRaises(ValueError):
                analyze(self.root)


if __name__ == "__main__":
    unittest.main()
