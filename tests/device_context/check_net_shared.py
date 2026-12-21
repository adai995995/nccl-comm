#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check one process per rank. Use NCCL_DEBUG=INFO and NCCL_DEBUG_SUBSYS=INIT,NET,ALLOC."""
import argparse
import collections
from pathlib import Path
import re


def check(path, rank, expected):
    lines = path.read_text(errors="replace").splitlines()
    if f"PASS rank {rank}" not in lines:
        raise ValueError(f"{path}: rank did not pass")
    if not any(" Allocated shareable buffer " in s or " Cuda Calloc Size " in s or "NET_OWNER " in s for s in lines):
        raise ValueError(f"{path}: no allocation diagnostics")
    # All domains in this test are created before the first transfer.
    last_init = max((i for i, s in enumerate(lines) if "Init COMPLETE" in s), default=-1)
    if last_init < 0:
        raise ValueError(f"{path}: missing initialization record")
    live = {}
    counts = collections.Counter()
    for i, line in enumerate(lines):
        if "NET_OWNER " not in line or "scope=shared " not in line:
            continue
        row = dict(re.findall(r"(\w+)=(\S+)", line))
        key = row["proxy"], row["producer"], row["dir"]
        value = row["ptr"], int(row["requested"])
        if row["event"] == "alloc":
            if i < last_init:
                raise ValueError(f"{path}: shared NET storage allocated before first transfer")
            if expected != "gdr" or key in live or value[1] <= 0:
                raise ValueError(f"{path}: unexpected or duplicate shared NET storage")
            live[key] = value
            counts[row["dir"]] += 1
        elif row["event"] != "free" or live.pop(key, None) != value:
            raise ValueError(f"{path}: unmatched shared NET release")
    if live:
        raise ValueError(f"{path}: shared NET storage leaked")
    if expected in ("gdr", "host") and not any("via NET/" in s and "/Shared" in s for s in lines):
        raise ValueError(f"{path}: no shared NET connection")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("ranks", type=int)
    parser.add_argument("expected", choices=("unused", "gdr", "host"))
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("expected at least two ranks")
    counts = collections.Counter()
    for rank in range(args.ranks):
        counts.update(check(args.directory / f"out{rank}.log", rank, args.expected))
    if args.expected == "gdr" and not (counts["send"] and counts["recv"]):
        raise ValueError("expected both directions of GPU Direct RDMA")
    print(f"PASS {args.ranks} ranks, shared device allocations {dict(counts)}")


if __name__ == "__main__":
    main()
