#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check P2P Write SIMPLE FIFO steps across all rank directories from one run.

Steps are absolute connection counters. Compare their unions per directed edge
because local primitive boundaries and local plan IDs can differ across ranks.
For granted work, additionally compare each ticket and its FIFO intervals.
No timestamps are compared. A match covers observed accesses only. It cannot
prove remote quiescence, authorize reuse, or establish that unseen paths are idle.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from analyze_buffer_plan import analyze, check


def intervals(runs, edge):
    merged = []
    for start, end in sorted(runs):
        if merged:
            check(start >= merged[-1][1], edge, "duplicate or overlapping FIFO steps")
            if start == merged[-1][1]:
                merged[-1] = merged[-1][0], end
                continue
        merged.append((start, end))
    return merged


def verify(directories, require_fifo=False, require_grant=False):
    layouts = {}
    members = defaultdict(set)
    edges = defaultdict(dict)
    grants = defaultdict(dict)

    def observe(path, comm, rank, nranks, size, runs):
        check(layouts.setdefault(comm, (nranks, size)) == (nranks, size), path, "inconsistent communicator")
        check(rank not in members[comm], path, "duplicate rank for communicator")
        members[comm].add(rank)
        for (channel, peer, send, index), spans in runs.items():
            src, dst = (rank, peer) if send else (peer, rank)
            edge = comm, src, dst, channel, index
            edges[edge][send] = intervals(spans, edge)

    def observe_grants(comm, rank, windows):
        for (channel, peer, send, index), tickets in windows.items():
            src, dst = (rank, peer) if send else (peer, rank)
            edge = comm, src, dst, channel, index
            # Keep adjacent grants distinct even when their FIFO runs touch.
            grants[edge][send] = [(start, end, intervals(spans, edge)) for start, end, spans in tickets]

    unknown = 0
    for directory in directories:
        result = analyze(directory, on_steps=observe, on_grants=observe_grants)
        check(result["comms"], directory, "missing communicator traces")
        unknown += result["p2p"]["unknown_blocks"]
    check(layouts, "trace", "no communicator traces")
    for comm, (nranks, _) in layouts.items():
        check(len(members[comm]) == nranks, comm, "missing communicator ranks")
    check(edges or not require_fifo, "trace", "no observed P2P Write SIMPLE FIFO steps")
    ranges = steps = 0
    for edge, sides in edges.items():
        check(len(sides) == 2, edge, "missing FIFO endpoint")
        check(sides[0] == sides[1], edge, "sender and receiver selected different FIFO steps")
        ranges += len(sides[0])
        steps += sum(stop - start for start, stop in sides[0])
    matched_grants = granted_steps = 0
    for edge, sides in grants.items():
        check(len(sides) == 2, edge, "missing grant endpoint")
        check(sides[0] == sides[1], edge, "sender and receiver reported different grants or granted FIFO steps")
        matched_grants += len(sides[0])
        granted_steps += sum(stop - start for _, _, spans in sides[0] for start, stop in spans)
    check(granted_steps or not require_grant, "trace", "no matched grant with P2P Write SIMPLE FIFO steps")
    return dict(comms=len(layouts), directed_edges=len(edges), matched_ranges=ranges, matched_steps=steps,
                matched_grants=matched_grants, granted_steps=granted_steps, unknown_plan_blocks=unknown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--require-fifo", action="store_true", help="Fail if no FIFO path was observed")
    parser.add_argument("--require-grant", action="store_true", help="Require a matched grant with FIFO accesses")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.directories, args.require_fifo, args.require_grant), sort_keys=True))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
