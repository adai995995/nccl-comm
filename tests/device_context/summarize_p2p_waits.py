#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize a p2p_alias --probe run built with BUFFER_PLAN_TRACE=1 P2P_CREDITS=1.

Pass a run directory with rank0.log and trace0/, trace1/, ... . Each sample
covers one local FIFO wait role with a nonempty access. The first check
includes empty slices. A poll is one refresh attempt, not a memory transaction.
Times include GPU scheduling and warp divergence. Never add overlapping lanes
or subtract timestamps from separate devices to estimate collective latency.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from analyze_buffer_plan import check


def parse_waits(path):
    with path.open(newline="") as f:
        rows = csv.reader(f, strict=True)
        m = next(rows, [])
        check(len(m) == 5 and m[0] == "M", path, "missing wait metadata")
        comm, rank, count, dropped = map(int, m[1:])
        check(count > 0 and dropped == 0, path, "empty or incomplete trace")
        records = []
        for row in rows:
            check(len(row) == 9 and row[0] == "W", path, "malformed wait record")
            event, calls, miss, polls, ns, later, retries, total = map(int, row[1:])
            check(event == len(records) and calls > 0, path, "bad event index or check count")
            check(miss in (0, 1) and 0 <= later < calls, path, "invalid miss count")
            for misses, attempts, duration in [(miss, polls, ns), (later, retries, total)]:
                check(attempts >= misses and duration >= 0 and (misses or attempts == duration == 0),
                      path, "inconsistent poll statistics")
            records.append((calls, miss, polls, ns, later, retries, total))
        check(len(records) == count, path, "truncated wait records")
        return (comm, rank), records


def samples(directory, first, count):
    waits = {}
    for path in directory.glob("wait-*"):
        key, records = parse_waits(path)
        check(key not in waits, path, "duplicate wait file")
        waits[key] = records
    check(waits, directory, "no wait traces")
    for path in directory.glob("plan-*"):
        with path.open(newline="") as f:
            rows = csv.reader(f, strict=True)
            meta = next(rows, [])
            check(len(meta) == 11 and meta[0] == "M", path, "missing plan metadata")
            comm, plans, events, dropped, rank = map(int, (meta[2], meta[3], meta[5], meta[6], meta[8]))
            records = waits.pop((comm, rank), [])
            check(len(records) == events and not dropped and plans >= first + count - 1, path, "plan/wait mismatch")
            seen = set()
            n = 0
            for row in rows:
                if row[0] != "G":
                    continue
                check(len(row) == 12 and n < events, path, "malformed access event")
                record = records[n]
                n += 1
                plan, channel, peer, send, index, paths = map(int, row[1:7])
                if not first <= plan < first + count or not (paths & 1):
                    continue
                # p2p_alias makes the common process local rank zero in both groups.
                src, dst = (rank, peer) if send else (peer, rank)
                edge = "to_common" if dst == 0 else "from_common" if src == 0 else "other"
                seen.add(plan)
                yield ("send" if send else "recv", edge, bool(int(row[9]))), record
            check(n == events and len(seen) == count, path, "incomplete FIFO probe interval")
    check(not waits, directory, "orphan wait trace")


def summarize(root):
    with (root / "rank0.log").open() as f:
        metrics = [json.loads(line[7:]) for line in f if line.startswith("METRIC ")]
    probe, = [m for m in metrics if m["kind"] == "probe"]
    sizes = [m["size"] for m in metrics if m["kind"] == "member"]
    dirs = sorted(d for d in root.glob("trace*") if d.is_dir())
    check(len(sizes) == 2 and len(dirs) == sum(sizes) - 1, root, "incomplete probe groups")
    grouped = defaultdict(list)
    for d in dirs:
        for key, record in samples(d, probe["first_plan"], probe["samples"]):
            grouped[key].append(record)
    for (role, edge, bounded), records in sorted(grouped.items()):
        n = len(records)
        calls, miss, polls, ns, later, retries, total = zip(*records)
        def p99(values):
            return sorted(values)[99 * (n - 1) // 100]
        yield dict(role=role, edge=edge, bounded=bounded, samples=n, checks_p50=median(calls),
                   first_miss_pct=round(100 * sum(miss) / n, 3),
                   first_repoll_pct=round(100 * sum(x > 1 for x in polls) / n, 3),
                   first_p50_ns=median(ns), first_p99_ns=p99(ns),
                   later_misses_p50=median(later), later_polls_p50=median(retries),
                   later_p50_ns=median(total), later_p99_ns=p99(total),
                   wait_p50_ns=median(a + b for a, b in zip(ns, total)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(list(summarize(args.run)), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
