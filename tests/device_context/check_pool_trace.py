#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check one complete NCCL_DEVICE_POOL_TRACE log per process / CUDA context.
Use NCCL_DEBUG=INFO and include ALLOC. Never concatenate rank logs.
"""
import argparse
import collections
import json
from pathlib import Path

MIB = 1 << 20
QUANTUM = 1 << 16


def audit(path):
    live, ranges, previous, totals = {}, {}, {}, collections.Counter()
    held = peak = capacity = 0
    views, freed, tickets = set(), set(), set()
    uses, transitions = collections.Counter(), collections.Counter()
    penultimate = {}
    destroyed = steady = steady_done = False
    stats, during, active = collections.Counter(), collections.Counter(), {}
    times = collections.Counter()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip() in ("POOL_STEADY begin", "POOL_STEADY end"):
            begin = line.strip().endswith("begin")
            if steady_done or steady == begin:
                raise ValueError(f"{path}:{line_no} invalid measurement window")
            steady, steady_done = begin, not begin
            continue
        if "DEVICE_POOL event=" not in line:
            continue
        fields = dict(s.split("=", 1) for s in line.split("DEVICE_POOL ", 1)[1].split() if "=" in s)
        op = fields.pop("event")
        loc = f"{path}:{line_no} {op}"

        def require(condition, message):
            if not condition:
                raise ValueError(f"{loc} {message}")

        stats[op] += 1
        if steady:
            during[op] += 1
        for field in ("create_ns", "map_ns", "reg_ns"):
            if field in fields:
                times[field] += int(fields[field])
        if op == "destroy":
            require(int(fields["abandoned"]) == 0, "quarantined lease on clean teardown")
            if not int(fields["private"]):
                require(not live and not held, "live range at context teardown")
                require(int(fields["resident"]) == capacity, "unaccounted physical allocation")
                destroyed = True
            continue
        i = int(fields["id"])
        if op == "view":
            require(i in ranges and i not in freed, "view of unknown memory")
            key = (i, int(fields["domain"]))
            require(key not in views, "duplicate registration in one live domain")
            active[key] = "tx" if int(fields["send"]) else "rx"
            views.add(key)
            continue
        if op == "unview":
            key = (i, int(fields["domain"]))
            require(key in active and int(fields["status"]) == 0, "invalid deregistration")
            del active[key]
            continue
        size = int(fields["bytes"])
        if op == "free":
            require(not any(k[0] == i for k in active), "free with registrations")
            require(not any(k[0] == i for k in live), "free with active leases")
            require(i in ranges and i not in freed and ranges[i][1] == size, "invalid physical release")
            freed.add(i)
            continue
        offset = int(fields["offset"])
        if op == "grow":
            require(i not in ranges, "duplicate slab")
            ranges[i] = (offset, size)
            if not int(fields["private"]):
                require(offset == capacity, "noncontiguous or duplicate VA range")
                capacity += size
            continue

        key = (i, offset, int(fields["gen"]))
        require(size > 0 and offset % QUANTUM == 0 and i not in freed, "invalid lease")
        end = offset + ((size + QUANTUM - 1) // QUANTUM) * QUANTUM
        if op == "take":
            require(i in ranges and (key[2] & 1), "unknown slab or invalid generation")
            base, length = ranges[i]
            require(base <= offset and end <= base + length, "outside physical allocation")
            require(key not in tickets, "generation reused")
            tickets.add(key)
            for (slab, pos, _), (last, _, _) in live.items():
                require(slab != i or end <= pos or offset >= last, "overlap with live writer")
            live[key] = (end, size, None)
            held += size
            peak = max(peak, held)
        elif op == "use":
            require(key in live and live[key] == (end, size, None), "invalid or duplicate publication")
            if fields["path"] in ("tx", "rx"):
                require(active.get((i, int(fields["domain"]))) == fields["path"], "missing or wrong MR")
            else:
                require(int(fields["domain"]) == 0, "non-NET reference to an MR")
            if int(fields["wait_ns"]):
                stats["miss"] += 1
                times["max_wait_ns"] = max(times["max_wait_ns"], int(fields["wait_ns"]))
                if steady:
                    during["miss"] += 1
            transport = {"tx": "net", "rx": "net"}.get(fields["path"], fields["path"])
            owner = (transport, fields["proto"], fields["comm"])
            live[key] = (end, size, owner)
            uses[fields["path"] + "/" + fields["proto"]] += 1
            # Count grants that reuse any portion of a previously returned
            # physical range. The new grant may have different boundaries.
            old = {previous.get((i, x)) for x in range(offset, end, QUANTUM)} - {None}
            for index, label in enumerate(("transport", "protocol", "comm")):
                if any(before[index] != owner[index] for before in old):
                    totals[label] += 1
            # Distinct comm hashes plus A -> B -> A on the same physical
            # quantum prove reuse without destroying A in between. Keep
            # consecutive uses by B as a single visit.
            live_handoff = set()
            for pos in range(offset, end, QUANTUM):
                before = previous.get((i, pos))
                older = penultimate.get((i, pos))
                if older and older[2] == owner[2] and before[2] != owner[2]:
                    live_handoff.add("live_comm")
                    if before[0] != transport:
                        live_handoff.add("live_transport")
            totals.update(live_handoff)
            for prev in {before[0] for before in old} - {transport}:
                transitions[prev + "->" + transport] += 1
        elif op == "return":
            require(key in live and live[key][:2] == (end, size), "stale or invalid return")
            _, _, owner = live.pop(key)
            if owner:
                for x in range(offset, end, QUANTUM):
                    before = previous.get((i, x))
                    if before and before[2] != owner[2]:
                        penultimate[i, x] = before
                    previous[i, x] = owner
            held -= size
        else:
            raise ValueError(f"{loc} unknown pool event")
    if not destroyed or live or active or steady or not uses or set(ranges) != freed:
        raise ValueError(f"{path}: incomplete pool lifecycle or no dynamic / pinned usage")
    return dict(log=str(path), resident_mib=capacity / MIB, peak_lease_mib=peak / MIB,
                slabs=len(ranges), view_keys=len(views), uses=dict(uses),
                reuse=dict(totals), transitions=dict(transitions),
                steady=dict(during) if steady_done else None,
                queued=stats["miss"], timing_ns=dict(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--require", choices=("transport", "protocol", "comm", "live_comm", "live_transport"), action="append", default=[])
    parser.add_argument("--steady", action="store_true",
                        help="require steady leases without new physical allocations or registrations")
    args = parser.parse_args()
    for filename in args.logs:
        result = audit(filename)
        for dimension in args.require:
            if not result["reuse"].get(dimension):
                raise SystemExit(f"{filename}: missing {dimension} reuse")
        if args.steady:
            window = result["steady"] or {}
            if not window.get("use") or window.get("grow") or window.get("view"):
                raise SystemExit(f"{filename}: missing steady usage or new backing/registration in {window}")
        print(json.dumps(result, sort_keys=True))
