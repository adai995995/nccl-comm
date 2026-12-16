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

    def tickets(self, rank, first, second):
        rows = (self.receiver if rank else self.sender).copy()
        for i, suffix in enumerate((first, second), start=2 + rank):
            rows[i] += "," + suffix
        self.write(rank, rows)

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

    def test_grants(self):
        # Old traces remain valid, but cannot establish a handshake.
        with self.assertRaises(ValueError):
            verify(self.dirs, require_grant=True)
        for rank in (0, 1):
            self.tickets(rank, "1,8", "0,0")
        result = verify(self.dirs, require_grant=True)
        self.assertEqual((result["matched_grants"], result["granted_steps"], result["matched_steps"]), (1, 4, 8))
        for rank in (0, 1):
            self.tickets(rank, "1,8", "9,22")
        result = verify(self.dirs, require_grant=True)
        self.assertEqual((result["matched_grants"], result["granted_steps"]), (2, 8))

    def test_bounded_credit(self):
        for rank in (0, 1):
            self.tickets(rank, "1,8,8", "9,22,22")
        result = verify(self.dirs, require_grant=True)
        self.assertEqual((result["matched_grants"], result["granted_steps"]), (2, 8))
        for rank in (0, 1):
            self.tickets(rank, "0,0,0", "9,22,22")
        self.assertEqual(verify(self.dirs)["matched_grants"], 1)

    def test_credit_limit_must_match_exit(self):
        # Even with identical records at both endpoints, a bad limit is unsafe.
        # The second FIFO run ends at 20 but the primitive advances through 22.
        for ticket, reason in [("9,22,23", "overgrant"), ("9,22,20", "undergrant"),
                               ("0,0,1", "overgrant"), ("9,22,0", "undergrant")]:
            for rank in (0, 1):
                self.tickets(rank, "1,8,8", ticket)
            with self.subTest(ticket=ticket), self.assertRaisesRegex(ValueError, reason):
                verify(self.dirs)

    def test_bad_grants(self):
        self.tickets(0, "1,8", "9,22")
        for first, second in [
                ("0,0", "9,22"),       # missing first grant
                ("2,8", "9,22"),       # same FIFO steps but different start
                ("1,8", "9,21"),       # trailing empty steps do not match
                ("9,22", "1,8"),       # swapped tickets
                ("1,7", "9,22"),       # outside the grant
                ("0,8", "9,22"),       # missing start
                ("1,8", "9,0"),        # missing end
                ("1", "9,22"),         # truncated record
                ("1,8", f"9,{2**64}")]:
            self.tickets(1, first, second)
            with self.subTest(first=first, second=second), self.assertRaises(ValueError):
                verify(self.dirs)
        # Even symmetric corruption must be rejected.
        for first, second in [("1,22", "1,22"), ("1,9", "9,22"), ("6,8", "9,22")]:
            for rank in (0, 1):
                self.tickets(rank, first, second)
            with self.subTest(first=first, second=second), self.assertRaises(ValueError):
                verify(self.dirs)

    def test_bypass_grants(self):
        for rank in (0, 1):
            self.write(rank, [f"M,0,77,1,0,1,0,4096,{rank},2,0", "P,1,normal,1,0,0,0",
                              f"G,1,0,{1-rank},{1-rank},0,2,1,4,1,8"])
        result = verify(self.dirs)
        self.assertEqual((result["matched_grants"], result["granted_steps"]), (1, 0))
        with self.assertRaises(ValueError):
            verify(self.dirs, require_grant=True)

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
