#!/usr/bin/env python3
"""Summarize dedicated SIMPLE receive intervals on one process/GPU.

Pass one trace per proxy. All traces must use the same monotonic clock. Occupancy
means a whole buffer reserved from accepted receive through GPU acknowledgement.
It does not imply GPU kernel overlap, payload bytes written, or safe pool sizing.
"""
import argparse
import csv
import heapq
import itertools
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from operator import itemgetter
from pathlib import Path

HEADER = "ns,buf,comm,op,channel,peer,device,netdev,bytes,event".split(",")
MIB = 1 << 20


def records(stream, slot):
    match = re.fullmatch(r"# events=(\d+) dropped=(\d+)", stream.readline().strip())
    if not match or int(match[2]):
        raise ValueError(f"{stream.name}: invalid metadata or dropped events")
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != HEADER:
        raise ValueError(f"{stream.name}: unexpected header")
    last = count = 0
    for count, row in enumerate(rows, 1):
        if len(row) != len(HEADER) or row[-1] not in ("B", "E"):
            raise ValueError(f"{stream.name}:{count + 2}: invalid event")
        values = tuple(map(int, row[:-1]))
        if min(values) < 0 or not values[-1] or values[0] < last:
            raise ValueError(f"{stream.name}:{count + 2}: invalid fields or clock regression")
        last = values[0]
        yield last, slot, *values[1:], row[-1]
    if count != int(match[1]):
        raise ValueError(f"{stream.name}: event count mismatch")


def analyze(paths, start_ns=None, end_ns=None):
    """Select by receive start in [start_ns, end_ns), retaining the full duration."""
    if start_ns is None:
        start_ns = 0
    if start_ns < 0 or (end_ns is not None and end_ns < start_ns):
        raise ValueError("invalid receive start window")
    paths = [Path(p).resolve() for p in paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("provide one distinct file per proxy")
    seen, live, observed = {}, {}, set()
    comm_buffers = defaultdict(set)
    comms, channels, groups, group_peak = Counter(), Counter(), Counter(), Counter()
    device = None
    last = events = live_bytes = active_ns = overlap_ns = conflict_ns = 0
    peak_buffers = peak_bytes = peak_comms = channel_peak = 0

    with ExitStack() as files:
        inputs = [records(files.enter_context(p.open(newline="")), i) for i, p in enumerate(paths)]
        timeline = heapq.merge(*inputs, key=itemgetter(0))
        # Measure half-open intervals. Update peaks only after all events at a
        # timestamp, so coincident release/acquire cannot invent a conflict.
        for ns, batch in itertools.groupby(timeline, key=itemgetter(0)):
            if comms:
                elapsed = ns - last
                active_ns += elapsed
                if len(comms) > 1:
                    overlap_ns += elapsed
                if max(channels.values()) > 1:
                    conflict_ns += elapsed
            last = ns
            touched = set()
            for _, slot, buf, comm, op, channel, peer, gpu, netdev, size, event in batch:
                if device is None:
                    device = gpu
                if device != gpu:
                    raise ValueError("input spans multiple GPUs")
                key = slot, buf
                group = slot, netdev, channel, size
                if seen.setdefault(key, (group, peer)) != (group, peer):
                    raise ValueError("inconsistent buffer identity")
                if event == "B":
                    if key in live:
                        raise ValueError("duplicate begin for live dedicated buffer")
                    selected = ns >= start_ns and (end_ns is None or ns < end_ns)
                    live[key] = comm, op, selected
                    change = 1
                else:
                    entry = live.pop(key, None)
                    if entry is None or entry[:2] != (comm, op):
                        raise ValueError("end without matching begin")
                    selected = entry[2]
                    change = -1
                # Validate even excluded intervals, including late completions.
                if not selected:
                    continue
                events += 1
                observed.add(key)
                comm_buffers[comm].add(key)
                comms[comm] += change
                if not comms[comm]:
                    del comms[comm]
                live_bytes += change * size
                channels[channel] += change
                groups[group] += change
                touched.add(group)

            peak_buffers = max(peak_buffers, sum(comms.values()))
            peak_bytes = max(peak_bytes, live_bytes)
            peak_comms = max(peak_comms, len(comms))
            channel_peak = max(channel_peak, max(channels.values(), default=0))
            for group in touched:
                group_peak[group] = max(group_peak[group], groups[group])
    if live:
        raise ValueError("incomplete receive intervals")

    # Only observed buffers enter this denominator. Sum independent maxima
    # for non-interchangeable slots, NICs, channels and buffer sizes.
    return dict(
        files=len(paths), device=device, events=events, intervals=events // 2,
        buffers=len(observed), observed_mib=sum(seen[key][0][-1] for key in observed) / MIB,
        peak_buffers=peak_buffers, peak_mib=peak_bytes / MIB, peak_comms=peak_comms,
        comm_buffers=sorted(map(len, comm_buffers.values()), reverse=True),
        active_ns=active_ns, overlap_ns=overlap_ns,
        overlap_pct=100 * overlap_ns / active_ns if active_ns else 0.0,
        channel_peak=channel_peak, channel_conflict_ns=conflict_ns,
        channel_conflict_pct=100 * conflict_ns / active_ns if active_ns else 0.0,
        group_peak_buffers=sum(group_peak.values()),
        group_peak_mib=sum(group[-1] * peak for group, peak in group_peak.items()) / MIB,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--start-ns", type=int, help="include receives beginning at or after this time")
    parser.add_argument("--end-ns", type=int, help="include receives beginning before this time, even if ending later")
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.files, args.start_ns, args.end_ns), sort_keys=True))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
