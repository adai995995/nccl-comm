#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate shadow traces from one process and one GPU.

The local FIFO window runs from address selection to primitive exit on the
receiving GPU. It excludes possible earlier remote writes. Its peak is an
observation, not a safe pool size. Never merge GPU and Proxy clocks.
"""
import argparse
import csv
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

import analyze_net_recv

SHADOW = "device,netdev,bytes,buffers,intervals,peak_blocks,active,errors,dropped,valid".split(",")
SIMPLE = 2


def check(ok, path, reason):
    if not ok:
        raise ValueError(f"{path}: {reason}")


def net_summary(directory):
    files = sorted(directory.glob("recv-*"))
    pairs = {p: directory / ("shadow-" + p.name[5:]) for p in files}
    check(set(directory.glob("shadow-*")) == set(pairs.values()), directory, "unpaired NET trace")
    if not files:
        return None
    result = analyze_net_recv.analyze(files)
    classes = []
    for slot, (raw, shadow) in enumerate(pairs.items()):
        # Replay in Proxy order even for tied timestamps. The original
        # analyzer batches ties when measuring durations across Proxies.
        buffers, active, intervals, peak = defaultdict(set), Counter(), Counter(), Counter()
        with raw.open(newline="") as stream:
            for _, _, buf, _, _, _, _, gpu, nic, size, kind in analyze_net_recv.records(stream, slot):
                key = gpu, nic, size
                buffers[key].add(buf)
                active[key] += 1 if kind == "B" else -1
                intervals[key] += kind == "B"
                peak[key] = max(peak[key], active[key])
        expected = {k: (len(v), intervals[k], peak[k], 0, 0, 0, 1) for k, v in buffers.items()}
        if not expected:
            expected[(-1, -1, 0)] = (0, 0, 0, 0, 0, 0, 1)
        with shadow.open(newline="") as stream:
            rows = csv.reader(stream, strict=True)
            check(next(rows, None) == SHADOW, shadow, "unexpected shadow header")
            for row in rows:
                values = tuple(map(int, row))
                check(expected.pop(values[:3], None) == values[3:], shadow, "invalid shadow summary")
                if values[2]:
                    classes.append(dict(zip(SHADOW[:6], values), proxy=slot))
            check(not expected, shadow, "missing shadow class")
    result.update(shadow_classes=classes, shadow_peak_blocks=sum(c["peak_blocks"] for c in classes))
    return result


def read_plan(path, out, groups, windows, on_steps=None, on_grants=None):
    plans, blocks, ops = {}, defaultdict(dict), set()
    gpu = defaultdict(list)
    channels = Counter()
    events, runs, grants = [], defaultdict(list), defaultdict(list)
    with path.open(newline="") as stream:
        rows = csv.reader(stream, strict=True)
        meta = next(rows, [])
        check(len(meta) in (8, 11) and meta[0] == "M", path, "missing metadata")
        device, comm, np, ne, ng, dropped, size = map(int, meta[1:8])
        extended = len(meta) == 11
        if extended:
            rank, nranks, ns = map(int, meta[8:])
            check(0 <= rank < nranks and ns >= 0, path, "invalid rank or step count")
        else:
            check(on_steps is None and on_grants is None, path, "legacy trace lacks FIFO steps")
        check(min(device, comm, np, ne, ng) >= 0 and not dropped and size > 0,
              path, "invalid metadata or dropped records")
        check(out["device"] in (None, device), path, "mixed GPUs")
        out["device"] = device
        for row in rows:
            check(row and row[0] in ("P", "E", "G", "S"), path, "unknown record")
            if row[0] == "S":
                event, begin, end = map(int, row[1:])
                check(extended and 0 <= event < len(events) and 0 <= begin < end < 2**64,
                      path, "invalid FIFO step range")
                endpoint, paths, grant, stop, spans = events[event]
                check(paths & 1, path, "FIFO steps on bypass-only event")
                check(not grant or grant - 1 <= begin < end <= stop, path, "FIFO steps outside grant")
                spans.append((begin, end))
                continue
            if row[0] == "P":
                _, pid, kind, mask, persistent, edges, count = row
                pid, mask, persistent, edges, count = map(int, (pid, mask, persistent, edges, count))
                check(1 <= pid <= np and pid not in plans and min(mask, edges, count) >= 0 and mask.bit_length() <= 64
                      and persistent in (0, 1) and kind in ("normal", "sym", "ce", "rma"), path, "invalid plan")
                plans[pid] = mask, edges, count
                out["kinds"][kind] += 1
                out["persistent"] += persistent
                continue
            if row[0] == "E":
                pid, op, ch, peer, send, index = map(int, row[1:7])
                check(len(row) == 12, path, "invalid edge record")
                transport = row[7]
                proto, reg, length, block = map(int, row[8:])
                key = pid, ch, peer, send, index
                check(min(op, reg) >= 0 and proto in (0, 1, SIMPLE) and (key, op) not in ops
                      and transport in ("p2pw", "p2pr", "net", "other"), path, "invalid or duplicate edge")
                ops.add((key, op))
                out["transports"][transport] += 1
                if transport == "p2pw" and not send and proto == SIMPLE:
                    check(block >= 0 and length == size and blocks[pid].setdefault(key, block) == block,
                          path, "invalid candidate mapping")
                else:
                    check(block == -1 and length == 0, path, "unexpected candidate")
            else:
                check(len(row) == 9 or (extended and len(row) in (11, 12)), path, "invalid GPU record")
                pid, ch, peer, send, index, paths, first, last = map(int, row[1:9])
                check(paths in (1, 2, 3) and 0 < first < last, path, "invalid GPU interval")
                gpu[pid, ch, peer, send, index].append((paths, first, last))
                if extended:
                    check(peer < nranks, path, "invalid GPU peer")
                    # A nonzero ticket encodes the absolute start plus one.
                    # Empty slices and direct accesses can leave gaps in S.
                    grant, stop = map(int, row[9:11]) if len(row) >= 11 else (0, 0)
                    check((grant == stop == 0) or 0 < grant <= stop < 2**64, path, "invalid grant range")
                    if len(row) == 12:
                        # Compare the published limit with the actual exit step, including empty slices.
                        limit = int(row[11])
                        check(0 <= limit < 2**64, path, "invalid credit limit")
                        check(limit <= stop, path, "overgrant: credit extends past the final step")
                        check(limit >= stop, path, "undergrant: credit ends before the final step")
                    events.append(((ch, peer, send, index), paths, grant, stop, []))
            check(min(pid, ch, peer, index) >= 0 and ch < 64 and send in (0, 1), path, "invalid endpoint")
            channels[pid] |= 1 << ch

    check((np, ne, ng) == (len(plans), len(ops), sum(map(len, gpu.values()))), path, "record count mismatch")
    if extended:
        for endpoint, paths, grant, stop, spans in events:
            if paths & 1:
                check(spans, path, "missing FIFO step records")
                runs[endpoint].extend(spans)
            if grant:
                grants[endpoint].append((grant - 1, stop, spans))
        check(sum(map(len, runs.values())) == ns, path, "FIFO step count mismatch")
        for windows_for_edge in grants.values():
            windows_for_edge.sort()
            prev = 0
            for start, end, _ in windows_for_edge:
                check(start >= prev, path, "duplicate or overlapping grant")
                prev = end
        if on_steps is not None:
            on_steps(path, comm, rank, nranks, size, runs)
        if on_grants is not None:
            on_grants(comm, rank, grants)
    check(channels.keys() <= plans.keys(), path, "missing plan")
    edge_counts = Counter(key[0] for key, op in ops)
    group = groups[device, size]
    for pid, (mask, edges, count) in plans.items():
        check(not channels[pid] & ~mask and edge_counts[pid] == edges, path, "plan mask or edge count mismatch")
        ids = blocks[pid]
        check(len(ids) == count and all(ids[k] == i for i, k in enumerate(sorted(ids))), path, "invalid block layout")
        group["candidate_blocks"] += count
        group["max_plan_blocks"] = max(group["max_plan_blocks"], count)
        for key in ids:
            events = gpu.pop(key, [])
            if not events:
                group["unknown_blocks"] += 1
                continue
            fifo = sorted((start, end) for flags, start, end in events if flags & 1)
            group["fifo_blocks" if fifo else "bypass_only_blocks"] += 1
            # One plan can access a given connector in multiple primitives.
            # Overlapping observations of this one block count only once.
            merged = []
            for start, end in fifo:
                if merged and start < merged[-1][1]:
                    merged[-1] = merged[-1][0], max(end, merged[-1][1])
                else:
                    merged.append((start, end))
            windows[device, size].extend(merged)
    for key, events in gpu.items():
        out["p2p"]["send_events" if key[3] else "unmatched_recv_events"] += len(events)
    out["plans"] += np
    out["edges"] += ne
    out["events"] += ng
    return comm


def replay_local(intervals):
    """Assign hypothetical slots across comms on one local GPU clock."""
    active, free = [], []
    allocated = 0
    for start, end in sorted(intervals):
        while active and active[0][0] <= start:
            free.append(heapq.heappop(active)[1])
        if free:
            block = free.pop()
        else:
            block = allocated
            allocated += 1
        heapq.heappush(active, (end, block))
    return allocated, len(intervals) - allocated


def analyze(directory, on_steps=None, on_grants=None):
    directory = Path(directory)
    net = net_summary(directory)
    p2p = dict(classes=[], send_events=0, unmatched_recv_events=0)
    out = dict(device=net and net["device"], comms=0, plans=0, edges=0, events=0, persistent=0,
               kinds=Counter(), transports=Counter(), net=net, p2p=p2p)
    groups, windows, comms = defaultdict(Counter), defaultdict(list), set()
    for path in sorted(directory.glob("plan-*")):
        comm = read_plan(path, out, groups, windows, on_steps, on_grants)
        check(comm not in comms, path, "duplicate communicator")
        comms.add(comm)
    check(comms or net, directory, "no traces")
    out["comms"] = len(comms)
    counts = ("candidate_blocks", "fifo_blocks", "bypass_only_blocks", "unknown_blocks")
    for key in counts:
        p2p[key] = sum(g[key] for g in groups.values())
    p2p["max_plan_blocks"] = max((g["max_plan_blocks"] for g in groups.values()), default=0)
    for key, group in sorted(groups.items()):
        peak, reuses = replay_local(windows[key])
        if not peak and (not group["candidate_blocks"] or group["unknown_blocks"]):
            peak = None
        p2p["classes"].append(dict({k: group[k] for k in counts}, device=key[0], bytes=key[1],
                                   max_plan_blocks=group["max_plan_blocks"], local_peak_blocks=peak,
                                   local_intervals=len(windows[key]), local_reuses=reuses))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.directory), sort_keys=True))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
