#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reconcile physical allocations with measured local and peer access windows.

One fresh run, independent communicators, one collective per comm per batch.
All connections stay live throughout the observed batches. Windows are primitive
envelopes, not memory-controller traffic or proof that a writer has lost credit.
"""
import argparse
import collections
import csv
import json
import pathlib
import sys

PROTO = ("LL", "LL128", "SIMPLE", "control")
MiB = 1 << 20


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def timebase(path):
    with path.open() as f:
        (_, a, t, b), (_, c, u, d) = [list(map(int, row)) for row in csv.reader(f)]
    require(a <= b < c <= d and t < u, "invalid timer bracket")
    # Interpolate differences in integer ns, not the absolute GPU timestamp as a float.
    def convert(x):
        return (a+b)//2 + (x-t)*((c+d-a-b)//2)//(u-t)
    return convert, (max(b-a, d-c)+1)//2


def peak(windows):
    # Half-open windows. A physical slice can be seen by two endpoints.
    # A set of references protects against double counting aliases.
    events = []
    for key, size, begin, end in windows:
        if end <= begin:
            continue
        events.append((begin, 1, key, size))
        events.append((end, -1, key, size))
    active = collections.Counter()
    total = high = 0
    for _, sign, key, size in sorted(events):
        if sign == 1 and not active[key]:
            total += size
        active[key] += sign
        if sign == -1 and not active[key]:
            total -= size
        high = max(high, total)
    require(total == 0, "unbalanced intervals")
    return high


def load_run(root):
    cfg = json.loads((root / "node0.json").read_text())
    local = cfg["local"]
    n = local * cfg["nodes"]
    for node in range(cfg["nodes"]):
        part = json.loads((root / f"node{node}.json").read_text())
        require(part == dict(cfg, node=node), "inconsistent rank configurations")
    gids, sizes, hosts, snapshots, clocks, dt = {}, {}, {}, {}, {}, {}
    windows = {}
    for i in range(n):
        log = (root / f"out{i}.log").read_text(errors="replace")
        require(f"PASS rank {i}" in log.splitlines(), f"incomplete rank {i}")
        require(not any(x in log for x in ("footprint trace", "Incomplete buffer", "could not read buffer")),
                "diagnostic warning")
        data = list(rows(root / f"rank{i}.csv"))
        snapshots[i] = data
        clocks[i], dt[i] = timebase(root / f"clock{i}.csv")
        windows[i] = [(int(r["host_begin_ns"]), int(r["host_end_ns"])) for r in data if r["stage"] == "batch"]
        require(len(windows[i]) == cfg["iters"], "missing batch snapshot")
        for row in data:
            if row["stage"] != "init":
                continue
            h, nr = int(row["comm_hash"]), int(row["nranks"])
            require(nr == sizes.setdefault(h, nr), "comm size changed")
            require((h, i % nr) not in gids, "duplicate domain rank")
            gids[h, i % nr] = i
            hosts[i] = int(row["pid"])
    require(len(gids) == n*(cfg["worlds"]+int(cfg["half"])), "missing domains")
    require(len(sizes) == cfg["worlds"]+2*int(cfg["half"]), "wrong number of domains")
    return cfg, range(n), gids, sizes, hosts, snapshots, clocks, dt, windows


def analyze(root):
    cfg, ranks, gids, sizes, hosts, snapshots, clocks, dt, windows = load_run(root)
    local = cfg["local"]
    totals = collections.defaultdict(collections.Counter)
    pages = {}
    # (hash, local rank, peer, channel, direction, index, protocol) -> slice
    endpoints, net_edges, slices, nvls = {}, set(), {}, {}
    gpu, proxy = [], []
    plan_seen = set()
    blocks = collections.defaultdict(list)
    bypass = collections.Counter()
    for rank in ranks:
        folder = root / f"trace{rank}"
        for file in folder.glob("plan-*"):
            with file.open() as f:
                reader = csv.reader(f)
                m = next(reader)
                v = next(reader)
                require(m[0] == "M" and v[0] == "V", "expected footprint build")
                dev, h, plans, edges, events, dropped, _, r, nr, runs = map(int, m[1:])
                pid, overhead, credit, data, ch, heads, fifo, refs, node = map(int, v[1:])
                require(hosts[rank] == pid and gids[h, r] == rank and sizes[h] == nr and dev == rank % local,
                        "trace owner mismatch")
                require(not dropped and refs <= 1 and (h, r) not in plan_seen, "incomplete or shared trace")
                plan_seen.add((h, r))
                totals[rank]["trace"] += overhead
                totals[rank]["NVLS.control"] += credit
                if data:
                    require(0 < 2*ch*heads*fifo <= data, "invalid NVLS segment")
                    totals[rank]["NVLS.SIMPLE"] += 2*ch*heads*fifo
                    totals[rank]["NVLS.slack"] += data - 2*ch*heads*fifo
                    nvls[h, r] = (node, ch, heads, fifo)
                counts = collections.Counter()
                for row in reader:
                    counts[row[0]] += 1
                    if row[0] != "G":
                        continue
                    plan, channel, peer, send, index, path, t0, t1 = map(int, row[1:])
                    require(0 < plan <= plans and t0 <= t1, "bad event")
                    start, end = clocks[rank](t0), clocks[rank](t1)
                    # A host batch contains exactly one collective per local communicator.
                    batch = next((j for j, (a,b) in enumerate(windows[rank]) if a <= (start+end)//2 <= b), None)
                    if batch is None:
                        require(end <= windows[rank][0][0]+dt[rank], "event outside batch")
                        continue  # serial first activation
                    if path == 64:
                        blocks[rank, batch].append((h, 1, start, end))
                        continue
                    if path == 2:
                        bypass[rank] += 1
                        continue
                    require(path in (1, 3, 16, 32), "unsupported primitive record")
                    proto = {16: 0, 32: 1}.get(path, 2)
                    gpu.append((rank, batch, (h, r, peer, channel, send, index, proto), start, end))
                require([counts[k] for k in "PEGS"] == [plans, edges, events, runs], "trace truncated")

        for pattern, kind in [("owner-*.csv", "P2P"), ("netowner-*.csv", "NET")]:
            for file in folder.glob(pattern):
                for row in rows(file):
                    dev, h, r, c, peer, send, index, p, page, off, length, req, cap, read = map(int, row.values())
                    require(gids[h, r] == rank and dev == rank % local and length > 0, "owner mismatch")
                    require(0 <= off and off+length <= req <= cap, "invalid allocation")
                    k = (rank, kind, page)
                    capacity, requested, ranges = pages.setdefault(k, (cap, req, []))
                    require((capacity, requested) == (cap, req), "page changed")
                    ranges.append((off, off+length))
                    name = kind+"."+PROTO[p]
                    totals[rank][name] += length
                    if p == 3:
                        continue
                    key = (h, r, peer, c, send, index, p)
                    require(key not in endpoints, f"duplicate endpoint {key}")
                    sid = (rank, kind, page, off)
                    # Keep protocols, direction, FIFO layout and transport separate.
                    slices[sid] = (name, length, send, read)
                    endpoints[key] = sid
                    if kind == "NET":
                        net_edges.add(key[:-1])
                    else:
                        other = (h, peer, r, c, 1-send, index, p)
                        require(other not in endpoints, "duplicate import")
                        endpoints[other] = sid
        for file in folder.glob("netuse-*.csv"):
            for row in rows(file):
                dev, h, r, c, peer, send, index, p, page, op, start, end = map(int, row.values())
                require(start > 0 and end > start and dev == rank % local, "incomplete proxy trace")
                sid = endpoints[h, r, peer, c, send, index, p]
                require(sid[:3] == (rank, "NET", page), "proxy owner mismatch")
                batch = next((j for j, (a,b) in enumerate(windows[rank]) if a <= start <= b), None)
                if batch is not None:
                    proxy.append((sid, batch, start, end))
                else:
                    require(start < windows[rank][0][0], "proxy post outside batch")

    require(set(gids) == plan_seen, "missing communicator trace")
    for (rank, kind, page), (cap, req, intervals) in pages.items():
        prev = 0
        for left, right in sorted(intervals):
            require(left >= prev, "overlapping physical slices")
            prev = right
        totals[rank][kind+".slack"] += cap - sum(b-a for a,b in intervals)

    # Coalesce both endpoints of each actual FIFO. A single batch executes
    # one collective per domain. Retain any gaps within that collective.
    active = {}
    def touch(sid, batch, begin, end, uncertainty):
        key = sid, batch
        b, e, bw, ew = active.get(key, (begin, end, begin, end))
        active[key] = (min(b, begin), max(e, end), min(bw, begin-uncertainty), max(ew, end+uncertainty))

    for rank, batch, key, start, end in gpu:
        h, r, peer, channel, send, idx, proto = key
        if peer > sizes[h] and proto == 2:
            # NVLS send[1]/recv[0] alias the same up slots. Index 0
            # is multicast and touches the UC segments of all local members.
            node, channels, heads, length = nvls[h, r]
            head = peer-sizes[h]-1
            require(0 <= head < heads and channel < channels and idx in (0, 1), "bad NVLS slot")
            for rr in ([r] if idx == 1 else range(sizes[h])):
                if nvls[h, rr][0] != node:
                    continue
                dst = gids[h, rr]
                require(dst//local == rank//local, "cross-node GPU clocks")
                sid = (dst, "NVLS", h, head, channel, int(send != idx))
                slices[sid] = ("NVLS.SIMPLE", length, int(send != idx), heads)
                touch(sid, batch, start, end, dt[rank])
        elif key in endpoints:
            sid = endpoints[key]
            require(sid[0]//local == rank//local, "cross-node GPU clocks")
            touch(sid, batch, start, end, dt[rank])
        elif proto == 0 and send and key[:-1] in net_edges:
            # LL network sends can stage through host memory.
            continue
        else:
            raise ValueError(f"unattributed device access {key}")
    gpu_net = {(sid, batch) for sid, batch in active if sid[1] == "NET"}
    proxy_net = {(sid, batch) for sid, batch, _, _ in proxy}
    require(gpu_net == proxy_net, "unmatched NET GPU and proxy windows")
    for sid, batch, start, end in proxy:
        touch(sid, batch, start, end, 0)

    by_rank = collections.defaultdict(list)
    for (sid, batch), times in active.items():
        by_rank[sid[0]].append((sid, batch, times))
    names = set(k for t in totals.values() for k in t if k != "trace")
    output = []
    for rank in ranks:
        folder = root / f"trace{rank}"
        published = 0
        for file in folder.glob("netshared-*.csv"):
            for row in rows(file):
                dev, send, req, allocated, exposed = map(int, row.values())
                require(dev == rank % local and 0 <= req <= allocated, "invalid shared bank")
                published += exposed
                totals[rank]["NET.reserve"] += allocated
        require(not published, "shared network connector needs its own progress instrumentation")
        if any(folder.glob("netowner-*.csv")) or cfg["nccl"].get("NCCL_CUMEM_ENABLE") == "0":
            require(any(folder.glob("netshared-*.csv")), "missing shared preallocation trace")
        s = snapshots[rank]
        nr = cfg["worlds"]+int(cfg["half"])
        require(all(len({q[0] for q in blocks[rank,j]}) == nr for j in range(cfg["iters"])),
                "incomplete kernel coverage or unsupported kernel path")
        t = totals[rank]
        width = cfg.get("width") or (1 if cfg["mode"].endswith("alt") else nr)
        row = dict(run=root.name, rank=rank, domains=nr, mode=cfg["mode"], width=width, op=cfg["op"], kib=cfg["kib"],
                   peak_domains=max(peak(blocks[rank,j]) for j in range(cfg["iters"])),
                   init=[int(r["bytes_delta"]) for r in s if r["stage"]=="init"][-1],
                   steady=max(int(r["bytes_delta"]) for r in s if r["stage"]=="batch"),
                   trace_bytes=t["trace"], clock_half_ns=dt[rank], bypass=bypass[rank])
        row["owned"] = sum(t.values()) - t["trace"]
        row["residual"] = row["steady"] - row["owned"] - row["trace_bytes"]
        for name in sorted(names | {"NET.reserve"}):
            row[name+".allocated"] = t[name]
        for name in sorted(names | {"ALL"}):
            if name.endswith((".control", ".slack")):
                continue
            items = [(sid, slices[sid][1], *times) for sid, j, times in by_rank[rank]
                     if name in ("ALL", slices[sid][0])]
            touched = sum(slices[sid][1] for sid in {x[0] for x in items})
            # Sensitivity to the calibration bracket. This is not a bound
            # on the perturbation from compiling and running diagnostics.
            maximum = peak([(k, size, b, e) for k,size,b,e,_,_ in items])
            groups = collections.defaultdict(list)
            for sid,size,_,_,b,e in items:
                groups[slices[sid]].append((sid,size,b,e))
            budget = sum(peak(q) for q in groups.values())
            if name == "ALL":
                row[name+".allocated"] = sum(t[k] for k in names if k.endswith((".SIMPLE",".LL",".LL128")))
            require(maximum <= budget <= touched <= row[name+".allocated"], "bad byte reconciliation")
            row[name+".touched"] = touched
            row[name+".peak"] = maximum
            row[name+".class_peak"] = budget
            row[name+".unused"] = row[name+".allocated"] - touched
            row[name+".reuse_model"] = touched - budget
        output.append(row)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    p.add_argument("-o", "--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    records = []
    for root in a.runs:
        try:
            values = analyze(root)
        except (ValueError, KeyError, IndexError, OSError, StopIteration) as error:
            sys.exit(f"Failed {root}: {type(error).__name__}: {error}")
        records.extend(values)
        metrics = ("steady","owned","ALL.allocated","ALL.touched","ALL.peak","ALL.reuse_model")
        print(root.name, "peak comms", sorted(set(v["peak_domains"] for v in values)),
              "MiB/rank", *(round(sum(v[k] for v in values)/len(values)/MiB, 3) for k in metrics))
    with a.output.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for r in records for k in r))
        w = csv.DictWriter(f, fields, restval=0)
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
