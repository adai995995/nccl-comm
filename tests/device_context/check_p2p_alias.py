#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate one p2p_alias run with all its per-process trace directories.

Run: python3 tests/device_context/check_p2p_alias.py "$RUN_DIR"/trace*
     python3 tests/device_context/check_p2p_alias.py --dynamic "$RUN_DIR"/trace*
     python3 tests/device_context/check_p2p_alias.py --disjoint "$RUN_DIR"/trace*
     python3 tests/device_context/check_p2p_alias.py --self-test

Supply one directory per rank, even for ranks with no alias spans. A run
can span nodes. Only granted P2P Write FIFO accesses count as evidence.
Dynamic mode requires both cross-source sharing and reuse of one Ring
connection at a different page or offset. Compare times only on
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
    layouts, receives, persistent = {}, {}, set()
    for path in directory.glob("plan-*"):
        with path.open(newline="") as stream:
            rows = csv.reader(stream, strict=True)
            meta = next(rows, [])
            check(len(meta) == 11 and meta[0] == "M", path, "missing plan metadata")
            comm, size, rank = map(int, (meta[2], meta[7], meta[8]))
            members[comm, rank] = directory
            layouts[comm] = rank, size
            for row in rows:
                if row[0] == "P" and int(row[4]):
                    persistent.add((comm, int(row[1])))
                if row[0] != "G" or int(row[4]) or not (int(row[6]) & 1):
                    continue
                check(len(row) == 12, path, "missing C3 credit fields")
                plan, channel, peer, _, index, _, begin, end, ticket, stop, _ = map(int, row[1:])
                if not ticket:
                    continue  # Ordinary, unguarded fallback.
                # Plan IDs can repeat. The ticket encodes the start step + 1.
                key = comm, plan, channel, ticket - 1, stop
                check(index == 0 and peer != rank and key not in receives, path, "ambiguous Ring receive")
                receives[key] = peer, begin, end, (comm, plan) in persistent
    return layouts, receives


def read_spans(directory, layouts, receives, members, slices, moves):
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
                peer, gpu_begin, gpu_end, persistent = event
                check(begin <= gpu_begin < end, path, "FIFO access outside receiver grant interval")
                sender = members[comm, peer]
                # Source IDs belong to a local peer registry. Logical rank
                # numbers need not be the same across communicators.
                check(senders.setdefault((page, source), sender) == sender and
                      source_ids.setdefault((page, sender), source) == source,
                      path, "inconsistent physical source")
                # A live Ring has a fixed recv[0] peer for a given channel.
                # Never infer a move from a different communicator: it may
                # use a different physical slot, even with identical peers.
                binding = source, sender
                if moves is None:
                    binding += (page, offset)
                check(bindings.setdefault((comm, channel), binding) == binding, path, "changed Ring binding")
                # Post and wait roles sample after the same final barrier.
                # Either role can reach its timestamp first.
                done = max(end, gpu_end)
                slices[directory, page, offset].append((begin, done, sender, comm, channel))
                if moves is not None:
                    moves[directory, comm, source, channel].append(
                        (first, begin, done, page, offset, persistent))
                actual += 1
            check(actual == count, path, "truncated alias records")
    check(not receives, directory, "granted FIFO receive missing alias span")


def check_moves(moves):
    moved = changes = graph_spans = graph_changes = 0
    for (directory, comm, source, channel), records in moves.items():
        # Trace insertion order and local plan IDs are unsuitable for
        # replay. Sort by absolute step on this connection. The endpoint
        # checker already verified the step ranges and matching grants.
        previous = None
        last = 0
        was_graph = changed = False
        for _, begin, done, page, offset, graph in sorted(records):
            check(begin >= last, directory, f"overlapping uses of Ring connection {comm}/{source}/{channel}")
            graph_spans += graph
            if previous is not None and previous != (page, offset):
                changes += 1
                graph_changes += graph and was_graph
                changed = True
            previous, last, was_graph = (page, offset), done, graph
        moved += changed
    check(moved, "trace", "no Ring connection changed slice")
    return dict(moved_connections=moved, slice_changes=changes,
                graph_alias_spans=graph_spans, graph_slice_changes=graph_changes)


def verify(directories, disjoint=False, dynamic=False):
    check(not (disjoint and dynamic), "trace", "choose one layout check")
    # Validates S ranges, grants and both FIFO endpoints before joining A
    # spans to receive G events. Empty slices can leave gaps in the S ranges.
    result = verify_endpoints(directories, require_fifo=True, require_grant=True)
    members, slices, sizes = {}, defaultdict(list), {}
    moves = defaultdict(list) if dynamic else None
    plans = {d: read_receives(d, members) for d in directories}
    for d, (layouts, receives) in plans.items():
        read_spans(d, layouts, receives, members, slices, moves)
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
    if dynamic:
        result.update(check_moves(moves))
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

        def reject(message, subset=dirs, **mode):
            try:
                verify(subset, **mode)
            except ValueError as e:
                check(message in str(e), "test", str(e))
            else:
                raise ValueError(f"test accepted {message}")

        reject("shared slice", disjoint=True)
        reject("no Ring connection changed slice", dynamic=True)
        for distinct in ["2,1,4096", "2,2,0"]:
            path.write_text(valid.replace("2,1,0,200", distinct + ",200"))
            control = verify(dirs, disjoint=True)
            check(control["dual_source_channels"] == 1 and not control["shared_slices"] and
                  control["matched_steps"] == 8, "test", "missing disjoint FIFO coverage")
        path.write_text(valid.replace("2,1,0,200", "2,2,0,200").replace("249,0,8", "249,0,7"))
        reject("matching FIFO", disjoint=True)
        path.unlink()
        (dirs[0] / "plan-2").rename(dirs[0] / "saved")
        reject("no receiver channel", dirs[:2], disjoint=True)
        (dirs[0] / "saved").rename(dirs[0] / "plan-2")
        for bad, message in [
            ("2,1,4096,200,249,0,8", "no slice"),
            ("1,1,0,200,249,0,8", "physical source"),
            ("2,1,0,149,249,0,8", "overlap"),
            ("2,1,0,220,249,0,8", "outside"),
            ("2,1,0,200,249,0,7", "matching FIFO"),
        ]:
            path.write_text(valid.replace("2,1,0,200,249,0,8", bad))
            reject(message)

        # Two replays of the same plan. The receiver's second grant moves
        # to a new slice. A third rank has no local P2P Write FIFO traffic.
        path.write_text(valid)
        for rank, directory in enumerate(dirs[:2]):
            start = 3 if rank else 110
            (directory / "plan-1").write_text(
                f"M,0,1,1,0,2,0,4096,{rank},3,2\nP,1,normal,1,1,0,0\n"
                f"G,1,0,{1-rank},{rank},0,1,{start},{start+40},1,8,8\n"
                f"G,1,0,{1-rank},{rank},0,1,{start+200},{start+240},9,16,16\n"
                "S,0,0,4\nS,1,8,12\n")
        (dirs[2] / "plan-1").write_text("M,0,1,1,0,0,0,4096,2,3,0\nP,1,normal,1,1,0,0\n")
        alias = dirs[0] / "alias-1"
        # Reverse trace order. Movement may change either page or offset.
        for target in ("1,4096", "2,0"):
            alias.write_text(f"M,1,0,2,4096\nA,1,0,1,{target},300,349,8,16\nA,1,0,1,1,0,100,149,0,8\n")
            dynamic = verify(dirs, dynamic=True)
            check(dynamic["shared_slices"] == dynamic["source_handoffs"] == 1 and
                  dynamic["moved_connections"] == dynamic["slice_changes"] == 1 and
                  dynamic["graph_alias_spans"] == 2 and dynamic["graph_slice_changes"] == 1,
                  "test", "missing dynamic handoff")
            reject("changed Ring binding")
        good = alias.read_text()
        for old, new, message in [
                ("1,2,0,300", "9,2,0,300", "changed Ring binding"),
                ("1,2,0,300", "1,2,0,140", "overlapping uses"),
                ("1,2,0,300", "1,1,0,220", "overlap on page"),
                ("1,2,0,300", "1,1,0,300", "no Ring connection changed slice")]:
            alias.write_text(good.replace(old, new))
            reject(message, dynamic=True)
        alias.write_text(good)
        path.write_text(valid.replace("2,1,0,200", "2,3,0,200"))
        reject("no slice used", dynamic=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="*", type=Path)
    parser.add_argument("--self-test", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--disjoint", action="store_true",
                      help="require distinct physical slices across sources, retaining FIFO and grant checks")
    mode.add_argument("--dynamic", action="store_true",
                      help="also require one connection to use different physical slices across works")
    args = parser.parse_args()
    if bool(args.directories) == args.self_test:
        parser.error("supply all trace directories or use --self-test")
    try:
        result = self_test() if args.self_test else verify(args.directories, args.disjoint, args.dynamic)
        print(json.dumps(result, sort_keys=True))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
