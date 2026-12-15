"""Synthetic receive traces. Run python3 -B test_analyze_net_recv.py."""
import tempfile
import unittest
from pathlib import Path

from analyze_net_recv import analyze


def event(ns, kind, buf=1, comm=1, op=1, channel=0, gpu=0, nic=0, size=4):
    return f"{ns},{buf},{comm},{op},{channel},42,{gpu},{nic},{size << 20},{kind}\n"


class TestNetRecv(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)

    def trace(self, *events, name="a", dropped=0, count=None):
        if count is None:
            count = len(events)
        path = self.path / name
        path.write_text(f"# events={count} dropped={dropped}\n"
                        "ns,buf,comm,op,channel,peer,device,netdev,bytes,event\n" + "".join(events))
        return path

    def test_sequential_reuse_and_idle(self):
        trace = self.trace(event(1, "B"), event(8, "E"),
                           event(20, "B", comm=2), event(30, "E", comm=2),
                           event(30, "B", 2, 2), event(40, "E", 2, 2))
        r = analyze([trace])
        self.assertEqual((r["intervals"], r["buffers"], r["comm_buffers"]), (3, 2, [2, 1]))
        self.assertEqual((r["observed_mib"], r["group_peak_mib"], r["peak_mib"]), (8, 4, 4))
        self.assertEqual((r["active_ns"], r["overlap_ns"], r["channel_conflict_ns"]), (27, 0, 0))

    def test_concurrent_channels(self):
        trace = self.trace(event(0, "B"), event(2, "B", 2, channel=1),
                           event(4, "B", 3, 2), event(6, "E"),
                           event(8, "E", 2, channel=1), event(10, "E", 3, 2))
        r = analyze([trace])
        self.assertEqual((r["peak_buffers"], r["peak_comms"], r["peak_mib"]), (3, 2, 12))
        self.assertEqual((r["channel_peak"], r["group_peak_buffers"]), (2, 3))
        self.assertEqual((r["overlap_pct"], r["channel_conflict_pct"]), (40, 20))

    def test_simultaneous_handoff_across_slots(self):
        a = self.trace(event(4, "B"), event(7, "E"))
        b = self.trace(event(1, "B", comm=2), event(4, "E", comm=2), name="b")
        r = analyze([a, b])
        self.assertEqual(r, analyze([b, a]))
        self.assertEqual((r["buffers"], r["peak_buffers"], r["group_peak_buffers"]), (2, 1, 2))
        self.assertEqual((r["channel_peak"], r["overlap_ns"]), (1, 0))

    def test_distinct_classes(self):
        trace = self.trace(event(1, "B"), event(2, "E"),
                           event(3, "B", 2, nic=1), event(4, "E", 2, nic=1),
                           event(5, "B", 3, size=8), event(6, "E", 3, size=8))
        r = analyze([trace])
        self.assertEqual((r["group_peak_mib"], r["peak_mib"]), (16, 8))

    def test_begin_window_includes_late_ends(self):
        trace = self.trace(event(0, "B"), event(3, "B", 2, 2), event(4, "E"),
                           event(6, "B", 3, 3), event(8, "E", 2, 2), event(9, "E", 3, 3))
        r = analyze([trace], start_ns=3, end_ns=6)
        self.assertEqual((r["events"], r["active_ns"], r["overlap_ns"]), (2, 5, 0))
        self.assertEqual((r["peak_buffers"], r["observed_mib"], r["group_peak_buffers"]), (1, 4, 1))
        self.assertEqual(analyze([trace], start_ns=6)["active_ns"], 3)
        self.assertEqual(analyze([trace], end_ns=3)["active_ns"], 4)
        self.assertEqual(analyze([trace], start_ns=10)["events"], 0)

    def test_window_still_validates_excluded_data(self):
        with self.assertRaises(ValueError):
            analyze([self.trace(event(1, "B"))], start_ns=2)
        with self.assertRaises(ValueError):
            analyze([self.trace(event(7, "E"))], end_ns=2)
        with self.assertRaises(ValueError):
            analyze([self.trace()], start_ns=2, end_ns=1)

    def test_reject_invalid(self):
        begin, end = event(1, "B"), event(3, "E")
        for rows in [(begin,), (end,), (begin, begin), (begin, event(0, "E")),
                     (begin, event(5, "E", op=2)), (begin, event(4, "E", channel=1)),
                     (begin, event(2, "E", gpu=1)), (begin, event(4, "E", comm=2)),
                     ("nonsense\n",), (event(1, "X"),), (event(1, "B", size=0), end)]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze([self.trace(*rows)])
        with self.assertRaises(ValueError):
            analyze([self.trace(begin, end, dropped=2)])
        with self.assertRaises(ValueError):
            analyze([self.trace(begin, end, count=4)])
        path = self.trace(begin, end)
        with self.assertRaises(ValueError):
            analyze([path, path])


if __name__ == "__main__":
    unittest.main()
