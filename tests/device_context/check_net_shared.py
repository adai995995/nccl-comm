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
    if not any(" Allocated shareable buffer " in s or " Cuda Calloc Size " in s or
               "NET_OWNER " in s or "DEVICE_POOL event=grow" in s for s in lines):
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


def check_pools(path, reuse):
    text = path.read_text(errors="replace")
    if "DEVICE_POOL event=grow" in text:
        from check_pool_trace import audit
        result = audit(path)
        counts = collections.Counter(slabs=result["slabs"], views=result["view_keys"])
        for key, n in result["uses"].items():
            if key.startswith("tx/"):
                counts["send_leases"] += n
            if key.startswith("rx/"):
                counts["recv_leases"] += n
        if not (counts["send_leases"] and counts["recv_leases"]):
            raise ValueError(f"{path}: expected both NET directions")
        if reuse and not result["reuse"].get("comm"):
            raise ValueError(f"{path}: no cross-communicator range reuse")
        return counts
    # Legacy direction-specific logs. The same slab can have one MR on each of several compatible NICs.
    # Count physical capacity from grow/destroy events, never from MR counts.
    counts = collections.Counter()
    for line in text.splitlines():
        if "NET_POOL event=" not in line:
            continue
        row = dict(re.findall(r"(\w+)=(\S+)", line))
        if row["event"] == "register":
            continue
        direction = row["dir"]
        if direction not in ("send", "recv"):
            raise ValueError(f"{path}: invalid pool direction")
        if row["event"] == "close":
            if int(row["active"]):
                raise ValueError(f"{path}: lease still active at close")
            if int(row["acquisitions"]):
                counts[direction + "_users"] += 1
                counts[direction + "_leases"] += int(row["acquisitions"])
        elif row["event"] == "grow":
            counts[direction + "_allocated"] += int(row["batch"]) * int(row["stride"])
        elif row["event"] == "destroy":
            if int(row["abandoned"]):
                raise ValueError(f"{path}: abandoned slot")
            counts[direction + "_slots"] += int(row["count"])
            counts[direction + "_released"] += int(row["count"]) * int(row["stride"])
    for direction in ("send", "recv"):
        slots = counts[direction + "_slots"]
        users = counts[direction + "_users"]
        if not slots or not users or counts[direction + "_allocated"] != counts[direction + "_released"]:
            raise ValueError(f"{path}: missing {direction} activity or unbalanced pool capacity")
        if reuse and users <= slots:
            raise ValueError(f"{path}: {users} {direction} users for {slots} slots cannot prove reuse")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("ranks", type=int)
    parser.add_argument("expected", choices=("unused", "gdr", "host", "pools"))
    parser.add_argument("--reuse", action="store_true", help="require cross-connector reuse on every rank")
    args = parser.parse_args()
    if args.reuse and args.expected != "pools":
        parser.error("--reuse requires pools")
    if args.ranks < 2:
        parser.error("expected at least two ranks")
    counts = collections.Counter()
    for rank in range(args.ranks):
        path = args.directory / f"out{rank}.log"
        counts.update(check(path, rank, args.expected))
        if args.expected == "pools":
            counts.update(check_pools(path, args.reuse))
    if args.expected == "gdr" and not (counts["send"] and counts["recv"]):
        raise ValueError("expected both directions of GPU Direct RDMA")
    print(f"PASS {args.ranks} ranks, shared device allocations {dict(counts)}")


if __name__ == "__main__":
    main()
