#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate one p2p_alias run with all its per-process trace directories.

Run: python3 tests/device_context/check_p2p_alias.py "$RUN_DIR"/trace*
     python3 tests/device_context/check_p2p_alias.py --disjoint "$RUN_DIR"/trace*
     python3 tests/device_context/check_p2p_alias.py --self-test

Require actual granted FIFO data from distinct senders to the same receiver. Compare times only on
the receiving GPU. The observed intervals test this run and cannot establish
memory ordering for unobserved accesses.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from analyze_buffer_plan import check
from check_p2p_endpoints import verify as verify_endpoints


def read_receives(directory, members):
    layouts, receives = {}, {}
    for path in directory.glob("plan-*"):
        with path.open(newline="") as stream:
            rows = csv.reader(stream, strict=True)
            meta = next(rows, [])
            check(len(meta) == 11 and meta[0] == "M", path, "missing plan metadata")
            comm, size, rank = map(int, (meta[2], meta[7], meta[8]))
            members[comm, rank] = directory
            layouts[comm] = rank, size
            for row in rows:
                if row[0] != "G" or int(row[4]) or not (int(row[6]) & 1):
                    continue
                check(len(row) == 12, path, "missing C3 credit fields")
                plan, channel, peer, _, index, _, begin, end, ticket, stop, _ = map(int, row[1:])
                if not ticket:
                    continue  # Ordinary, unguarded fallback.
                # Plan IDs can repeat. The ticket encodes the start step + 1.
                key = comm, plan, channel, ticket - 1, stop
                check(index == 0 and peer != rank and key not in receives, path, "ambiguous Ring receive")
                receives[key] = peer, begin, end
    return layouts, receives


def read_spans(directory, layouts, receives, members, slices):
    seen, bindings, source_ids, senders = set(), {}, {}, {}
    for path in directory.glob("alias-*"):
        with path.open(newline="") as stream:
            rows = csv.reader(stream, strict=True)
            meta = next(rows, [])
            check(len(meta) == 5 and meta[0] == "M", path, "missing alias metadata")
            comm, rank, count, size = map(int, meta[1:])
            check(layouts.get(comm) == (rank, size) and comm not in seen and count > 0,
                  path, "unknown or duplicate communicator, wrong rank or size")
            seen.add(comm)
            actual = 0
            for row in rows:
                check(len(row) == 10 and row[0] == "A", path, "malformed alias span")
                plan, channel, source, page, offset, begin, end, first, stop = map(int, row[1:])
                check(source >= 0 and page > 0 and offset >= 0 and offset % size == 0 and
                      0 < begin < end < 2**64, path, "invalid source, slice or time")
                event = receives.pop((comm, plan, channel, first, stop), None)
                check(event is not None, path, "missing or duplicate matching FIFO receive")
                peer, gpu_begin, gpu_end = event
                check(begin <= gpu_begin < end, path, "FIFO access outside receiver grant interval")
                sender = members[comm, peer]
                # Source IDs belong to a local peer registry. Logical rank
                # numbers need not be the same across communicators.
                check(senders.setdefault((page, source), sender) == sender and
                      source_ids.setdefault((page, sender), source) == source,
                      path, "inconsistent physical source")
                binding = page, offset, source
                check(bindings.setdefault((comm, channel), binding) == binding, path, "changed Ring binding")
                # Post and wait roles sample after the same final barrier.
                # Either role can reach its timestamp first.
                slices[directory, page, offset].append((begin, max(end, gpu_end), sender, comm, channel))
                actual += 1
            check(actual == count, path, "truncated alias records")
    check(not receives, directory, "granted FIFO receive missing alias span")


def verify(directories, disjoint=False):
    # Validates S ranges, grants and both FIFO endpoints before joining A
    # spans to receive G events. Empty slices can leave gaps in the S ranges.
    result = verify_endpoints(directories, require_fifo=True, require_grant=True)
    members, slices, sizes = {}, defaultdict(list), {}
    plans = {d: read_receives(d, members) for d in directories}
    for d, (layouts, receives) in plans.items():
        read_spans(d, layouts, receives, members, slices)
    shared = shared_bytes = handoffs = 0
    origins = defaultdict(set)
    for (directory, page, offset), spans in slices.items():
        last, previous = 0, None
        sources, comms = set(), set()
        for begin, end, source, comm, channel in sorted(spans):
            origins[directory, channel].add((source, comm))
            size = plans[directory][0][comm][1]
            check(sizes.setdefault((directory, page), size) == size, directory, "inconsistent page slice size")
            check(begin >= last, directory, f"overlap on page {page} offset {offset} at {begin} < {last}")
            handoffs += int(previous is not None and previous != source)
            last, previous = end, source
            sources.add(source)
            comms.add(comm)
        if disjoint:
            check(len(sources) == 1, directory, f"shared slice on page {page} offset {offset}")
        if len(sources) > 1 and len(comms) > 1:
            shared += 1
            shared_bytes += size
    # Use sender processes across pages as local source IDs may be scoped
    # to a registry. Two unrelated one-source receivers are insufficient.
    dual = sum(len({s for s, _ in entries}) > 1 and len({c for _, c in entries}) > 1
               for entries in origins.values())
    if disjoint:
        check(dual, "trace", "no receiver channel with two physical sources across communicators")
    else:
        check(shared, "trace", "no slice used by two physical sources across communicators")
    result.update(dual_source_channels=dual)
    result.update(alias_spans=sum(map(len, slices.values())), observed_slices=len(slices),
                  shared_slices=shared, shared_bytes=shared_bytes, source_handoffs=handoffs)
    return result


def self_test():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        dirs = [Path(tmp) / f"trace{i}" for i in range(3)]
        for d in dirs:
            d.mkdir()
        # Both senders are logical rank 1. Neither sender clock shares the
        # receiver's timeline. Each event touches just part of its grant.
        for i in (1, 2):
            for rank, directory in enumerate((dirs[0], dirs[i])):
                start = 100 * i + 10 if not rank else 3
                (directory / f"plan-{i}").write_text(
                    f"M,0,{i},1,0,1,0,4096,{rank},2,1\nP,1,normal,1,0,0,0\n"
                    f"G,1,0,{1-rank},{rank},0,1,{start},{start+40},1,8,8\nS,0,0,4\n")
            (dirs[0] / f"alias-{i}").write_text(
                f"M,{i},0,1,4096\nA,1,0,{i},1,0,{100*i},{100*i+49},0,8\n")
        result = verify(dirs)
        check(result["shared_slices"] == result["source_handoffs"] == 1 and
              result["matched_steps"] == 8, "test", "missing successful handoff")
        path = dirs[0] / "alias-2"
        valid = path.read_text()

        def reject_disjoint(message, subset=dirs):
            try:
                verify(subset, disjoint=True)
            except ValueError as e:
                check(message in str(e), "test", str(e))
            else:
                raise ValueError(f"disjoint test accepted {message}")

        reject_disjoint("shared slice")
        for distinct in ["2,1,4096", "2,2,0"]:
            path.write_text(valid.replace("2,1,0,200", distinct + ",200"))
            control = verify(dirs, disjoint=True)
            check(control["dual_source_channels"] == 1 and not control["shared_slices"] and
                  control["matched_steps"] == 8, "test", "missing disjoint FIFO coverage")
        path.write_text(valid.replace("2,1,0,200", "2,2,0,200").replace("249,0,8", "249,0,7"))
        reject_disjoint("matching FIFO")
        path.unlink()
        (dirs[0] / "plan-2").rename(dirs[0] / "saved")
        reject_disjoint("no receiver channel", dirs[:2])
        (dirs[0] / "saved").rename(dirs[0] / "plan-2")
        for bad, message in [
            ("2,1,4096,200,249,0,8", "no slice"),
            ("1,1,0,200,249,0,8", "physical source"),
            ("2,1,0,149,249,0,8", "overlap"),
            ("2,1,0,220,249,0,8", "outside"),
            ("2,1,0,200,249,0,7", "matching FIFO"),
        ]:
            path.write_text(valid.replace("2,1,0,200,249,0,8", bad))
            try:
                verify(dirs)
            except ValueError as e:
                check(message in str(e), "test", str(e))
            else:
                raise ValueError(f"test accepted {bad}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--disjoint", action="store_true",
                        help="require distinct physical slices across sources, retaining FIFO and grant checks")
    args = parser.parse_args()
    if bool(args.directories) == args.self_test:
        parser.error("supply all trace directories or use --self-test")
    try:
        print(json.dumps(self_test() if args.self_test else verify(args.directories, args.disjoint), sort_keys=True))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
