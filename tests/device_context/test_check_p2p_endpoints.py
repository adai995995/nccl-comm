# SPDX-License-Identifier: Apache-2.0
"""Offline checks for cross-rank FIFO tracing."""
import tempfile
import unittest
from pathlib import Path

from analyze_buffer_plan import analyze
from check_p2p_endpoints import verify


class EndpointsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dirs = [Path(temp.name) / str(i) for i in range(2)]
        for directory in self.dirs:
            directory.mkdir()
        # A gap, different local plan IDs, repeated Graph plan IDs, different
        # primitive boundaries, and unsynchronized device clocks.
        self.sender = [
            "M,0,77,1,0,2,0,4096,0,2,3", "P,1,normal,1,1,0,0",
            "G,1,0,1,1,0,1,900,999", "G,1,0,1,1,0,3,1100,1200",
            "S,1,16,20", "S,0,4,6", "S,0,6,8"]
        self.receiver = [
            "M,0,77,2,0,2,0,4096,1,2,2", "P,1,normal,1,0,0,0", "P,2,normal,1,1,0,0",
            "G,2,0,0,0,0,1,1,4", "G,2,0,0,0,0,1,6,7",
            "S,0,4,8", "S,1,16,20"]
        self.write(0, self.sender)
        self.write(1, self.receiver)

    def write(self, rank, rows):
        (self.dirs[rank] / "plan-0").write_text("\n".join(rows) + "\n")

    def test_split_runs(self):
        out = verify(self.dirs, True)
        self.assertEqual((out["directed_edges"], out["matched_ranges"], out["matched_steps"]), (1, 2, 8))
        with self.assertRaises(ValueError):
            verify(self.dirs[:1])
        with self.assertRaises(ValueError):
            verify(self.dirs + self.dirs)

    def test_invalid(self):
        for index, replacement in [
                (0, "M,0,77,2,0,2,1,4096,1,2,2"),  # dropped events
                (0, "M,0,78,2,0,2,0,4096,1,2,2"),  # different communicator
                (3, "G,2,0,0,0,1,1,1,4"),          # different index
                (3, "G,2,0,0,0,0,2,1,4"),          # bypass cannot name FIFO steps
                (5, "S,1,4,8"),                     # event 0 has no steps
                (6, "S,1,8,12"),                    # same ring offset, different step
                (6, "S,1,7,20"),                    # overlap
                (6, "S,1,16,16"),                   # empty
                (6, "S,2,16,20")]:                  # missing event
            rows = self.receiver.copy()
            rows[index] = replacement
            self.write(1, rows)
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                verify(self.dirs)

    def test_unobserved_and_legacy(self):
        self.write(0, ["M,0,91,0,0,0,0,4096,0,1,0"])
        self.assertEqual(verify(self.dirs[:1])["matched_steps"], 0)
        with self.assertRaises(ValueError):
            verify(self.dirs[:1], True)
        self.write(0, ["M,0,91,0,0,0,0,4096"])
        self.assertEqual(analyze(self.dirs[0])["comms"], 1)
        with self.assertRaises(ValueError):
            verify(self.dirs[:1])


if __name__ == "__main__":
    unittest.main()
