#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-check successful GPU runs with NET transfer events. Exports counts only."""
import argparse
from collections import Counter
from pathlib import Path
import re


def audit(case, rank, lines):
    active = {"send": {}, "recv": {}}
    records = {k: dict(run=case, rank=rank, direction=k, pages=0, resident_bytes=0,
                       peak_bytes=0, bindings=0, acquisitions=0, releases=0,
                       multi_connection_pages=0, conn_handoffs=0, peer_handoffs=0,
                       comm_handoffs=0, cross_handoffs=0)
               for k in active}
    for number, line in enumerate(lines, 1):
        match = re.search(r"\b(NET_SEND_POOL|NET_POOL) event=(\w+)\s", line)
        if not match:
            continue
        direction = "recv" if match[1] == "NET_POOL" else "send"
        rec, pages = records[direction], active[direction]
        fields = dict(re.findall(r"(\w+)=([^\s,]+)", line[match.start():]))
        event = fields["event"]
        epoch = int(fields["epoch"])
        layout = (int(fields["bytes"]), int(fields["channel"]), fields.get("lane"))
        conn = (fields["conn"], int(fields["peer"]))
        owner = conn + (fields["comm"],)
        generation, refs = int(fields["generation"]), int(fields["refs"])

        def require(ok, reason):
            if not ok:
                raise ValueError(f"{case} rank {rank} line {number} {direction} epoch={epoch} {reason}")

        if event == 'alloc':
            require(epoch>0 and epoch not in pages and layout[0]>0 and refs==0, "bad allocation")
            rec["pages"] += 1
            rec["resident_bytes"] += layout[0]
            rec["peak_bytes"] = max(rec["peak_bytes"],rec["resident_bytes"])
            pages[epoch] = dict(layout=layout, active=None, prev=None, generation=0,
                                bound=set(), used=set(), freed=False)
            continue
        page = pages.get(epoch)
        require(page and not page['freed'] and page['layout']==layout, "missing allocation or changed layout")
        if event == 'bind':
            require(refs > 0, "binding lacks a reference")
            page['bound'].add(conn)
            rec["bindings"] += 1
            continue
        require(conn in page["bound"], "missing binding")
        if event == 'free':
            require(page["active"] is None and refs==0, "page still active")
            page["freed"] = True
            rec["resident_bytes"] -= layout[0]
            rec["multi_connection_pages"] += int(len(page['used'])>1)
        elif event == 'acquire':
            require(not page['active'] and generation>page['generation'], "overlap or stale lease")
            prev=page['prev']
            if prev:
                different = [a!=b for a,b in zip(owner,prev)]
                rec["conn_handoffs"] += int(different[0])
                rec["peer_handoffs"] += int(different[1])
                rec["comm_handoffs"] += int(different[2])
                rec["cross_handoffs"] += int(all(different))
            page['used'].add(conn)
            page.update(active=owner, generation=generation)
            rec["acquisitions"] += 1
        elif event == 'release':
            require(page['active']==owner and generation==page['generation'], "release without matching lease")
            page.update(active=None, prev=owner)
            rec["releases"] += 1
        else:
            require(False,"unknown event")
    for side,rec in records.items():
        if rec['resident_bytes'] or rec['releases']!=rec['acquisitions']:
            raise ValueError(f"{case} rank {rank} {side} has unretired pages or leases")
    return list(records.values())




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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path, help='directory containing rankN.log and ncclN.log')
    ap.add_argument('--ranks', type=int, required=True)
    ap.add_argument('--require', choices=('send', 'recv', 'both'))
    args = ap.parse_args()
    if args.ranks <= 0:
        ap.error('--ranks must be positive')
    records = []
    plans = {}
    for rank in range(args.ranks):
        with (args.run / f'rank{rank}.log').open(errors='replace') as log:
            if not any(line.strip() == f'PASS rank {rank}' for line in log):
                raise ValueError(f'incomplete rank {rank}')
        path = args.run / f'nccl{rank}.log'
        with path.open(errors='replace') as log:
            records.extend(audit('pool', rank, log))
        with path.open(errors='replace') as log:
            for key, values in audit_plans('pool', rank, log).items():
                plans.setdefault(key, Counter()).update(values)

    for key, values in sorted(plans.items()):
        print(*key, dict(values))
    for direction in ('send', 'recv'):
        group = [r for r in records if r['direction'] == direction]
        totals = {k: sum(r[k] for r in group)
                  for k in ('pages', 'acquisitions', 'releases', 'multi_connection_pages', 'cross_handoffs')}
        print(direction, totals)
        if args.require in (direction, 'both') and not totals['cross_handoffs']:
            raise ValueError(f'no cross-domain/connection/peer handoff for {direction}')


if __name__ == '__main__':
    main()
