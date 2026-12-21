#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check per-rank results, host plan classifications and idle NET page reuse."""
import argparse
from collections import Counter
from pathlib import Path
import re


COUNTS = ("edges", "ranges", "candidates", "user", "unknown", "native", "tx", "rx")


def audit_plans(run, rank, lines):
    aggregates = {}
    for no, line in enumerate(lines, 1):
        if "DEVICE_PLAN local=" not in line:
            continue
        fields = dict(re.findall(r"(\w+)=([\w-]+)", line.split("DEVICE_PLAN ", 1)[1]))
        nums = {k: int(fields[k]) for k in ("local", "resource", "seq", "graph", *COUNTS)}
        if not (nums["local"] and nums["resource"] and nums["seq"] and nums["graph"] in (0, 1)):
            raise ValueError(f"{run} rank {rank} line {no}: invalid plan identity")
        if nums["edges"] != sum(nums[k] for k in COUNTS[1:6]):
            raise ValueError(f"{run} rank {rank} line {no}: inconsistent edge classification")
        if nums["tx"]+nums["rx"] > nums["ranges"]:
            raise ValueError(f"{run} rank {rank} line {no}: unaccounted pool binding")
        key = ("capture" if nums["graph"] else "eager", fields["route"])
        aggregate = aggregates.setdefault(key, Counter())
        aggregate.update({k: nums[k] for k in COUNTS})
        aggregate["plans"] += 1
    if not aggregates:
        raise ValueError(f"{run} rank {rank}: no plans logged")
    return aggregates


def audit_pages(rank, lines):
    """One GPU per process. Page IDs are local to a context lifetime."""
    pages = {}
    totals = Counter(alloc=0, reuse=0, returned=0)
    for no, line in enumerate(lines, 1):
        if "BUFFER_PREPARE_END " in line:
            if any(active for _, active in pages.values()):
                raise ValueError(f"rank {rank} line {no}: NET page still in use at teardown")
            pages.clear()
            continue
        if "NET_PAGE event=" not in line:
            continue
        fields = dict(re.findall(r"(\w+)=(\w+)", line.split("NET_PAGE ", 1)[1]))
        event, page = fields["event"], int(fields["id"])
        layout = (int(fields["send"]), int(fields["bytes"]))
        valid = page > 0 and layout[0] in (0, 1) and layout[1] > 0
        if event == "alloc":
            valid = valid and page not in pages
        elif event in ("return", "reuse"):
            valid = valid and pages.get(page) == (layout, event == "return")
        else:
            valid = False
        if not valid:
            raise ValueError(f"rank {rank} line {no}: invalid NET page transition or layout")
        pages[page] = (layout, event != "return")
        totals["returned" if event == "return" else event] += 1
    if pages:
        raise ValueError(f"rank {rank}: missing NET context teardown")
    return totals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path, help='directory containing rankN.log and ncclN.log')
    ap.add_argument('--ranks', type=int, required=True)
    args = ap.parse_args()
    if args.ranks <= 0:
        ap.error('--ranks must be positive')
    plans = {}
    pages = Counter()
    for rank in range(args.ranks):
        with (args.run / f'rank{rank}.log').open(errors='replace') as log:
            if not any(line.strip() == f'PASS rank {rank}' for line in log):
                raise ValueError(f'incomplete rank {rank}')
        path = args.run / f'nccl{rank}.log'
        with path.open(errors='replace') as log:
            for key, values in audit_plans('pool', rank, log).items():
                plans.setdefault(key, Counter()).update(values)
        with path.open(errors='replace') as log:
            pages.update(audit_pages(rank, log))

    print("NET_PAGE", dict(pages))
    for key, values in sorted(plans.items()):
        print(*key, dict(values))


if __name__ == '__main__':
    main()
