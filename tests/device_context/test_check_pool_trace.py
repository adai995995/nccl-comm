# SPDX-License-Identifier: Apache-2.0
"""Exercise the offline range and registration audit without a CUDA device."""
import tempfile
import unittest
from pathlib import Path

from check_pool_trace import audit


class PoolTraceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "rank.log"
        self.events = [
            "grow id=1 offset=0 bytes=262144 private=0 create_ns=7 map_ns=13",
            "view id=1 bytes=262144 domain=9 send=0 dev=0 mode=1 reg_ns=8",
            "take id=1 offset=0 gen=1 bytes=131072",
            "use id=1 offset=0 gen=1 bytes=131072 path=nvls proto=2 comm=5 work=0 domain=0 wait_ns=0",
            "return id=1 offset=0 gen=1 bytes=131072",
            "POOL_STEADY begin",
            "take id=1 offset=65536 gen=1 bytes=61441",
            "use id=1 offset=65536 gen=1 bytes=61441 path=rx proto=1 comm=6 work=15 domain=9 wait_ns=0",
            "return id=1 offset=65536 gen=1 bytes=61441",
            "POOL_STEADY end",
            "unview id=1 domain=9 status=0",
            "free id=1 bytes=262144",
            "destroy abandoned=0 resident=262144 private=0",
        ]

    def check(self):
        self.path.write_text("\n".join(e if e.startswith("POOL_STEADY") else "DEVICE_POOL event=" + e
                                        for e in self.events))
        return audit(self.path)

    def test_partial_reuse(self):
        result = self.check()
        self.assertEqual(result["peak_lease_mib"], 0.125)
        self.assertEqual(result["resident_mib"], 0.25)
        self.assertEqual(result["reuse"], {"transport": 1, "protocol": 1, "comm": 1})
        self.assertEqual(result["transitions"], {"nvls->net": 1})
        self.assertEqual(result["steady"], {"take": 1, "use": 1, "return": 1})

    def test_live_reuse_requires_round_trip(self):
        self.events[3] = self.events[3].replace("nvls", "copy")
        self.assertNotIn("live_comm", self.check()["reuse"])
        self.events[10:10] = [e.replace("gen=1", "gen=3") for e in self.events[2:5]]
        result = self.check()
        self.assertEqual(result["reuse"]["live_comm"], 1)
        self.assertEqual(result["reuse"]["live_transport"], 1)
        self.events[11] = self.events[11].replace("comm=5", "comm=7")
        self.assertNotIn("live_comm", self.check()["reuse"])

    def test_overlap(self):
        self.events.pop(4)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.check()

    def test_stale(self):
        self.events[8] = self.events[8].replace("gen=1", "gen=3")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.check()

    def test_wrong_domain(self):
        self.events[1] = self.events[1].replace("send=0", "send=1")
        with self.assertRaisesRegex(ValueError, "wrong MR"):
            self.check()

    def test_missing_unregistration(self):
        self.events.pop(10)
        with self.assertRaisesRegex(ValueError, "registrations"):
            self.check()

    def test_incomplete(self):
        self.events.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.check()


if __name__ == "__main__":
    unittest.main()
