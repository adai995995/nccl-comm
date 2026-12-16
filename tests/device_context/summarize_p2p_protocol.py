#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize complete p2p_protocol jobs as CSV.

Use python3 summarize_p2p_protocol.py JOBDIR [JOBDIR ...] > results.csv.
Each directory contains rank0.log through rankN.log from the same invocation.
By default, take the slowest rank for each call index before computing latency
quantiles. Use --per-group to summarize independent local groups separately.
The instrumented round wall time includes all communicators and the final drain.
AllReduce bandwidth uses a separate event-free batch, bytes per operation and
the participating group size. It is per group, never summed across hosts.
Cold wall times include stream synchronization. Arrival lateness is relative to
the shared release deadline, so check host clock synchronization externally.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

MIB = 1 << 20
FIELDS = (
    "job group_first layout group_size version ncomms warmup iters stage comm bytes "
    "mem_min_mib mem_median_mib mem_max_mib wall_us submit_us late_us "
    "samples round_us gpu_p50_us gpu_p99_us submit_p50_us submit_p99_us "
    "bw_iters bw_round_us bw_late_us algbw_GBs busbw_GBs"
).split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rank(path, rank):
    config, snapshots, batches, samples = None, [], {}, {}
    passed = False
    with path.open(errors="replace") as log:
        for line in log:
            if line.strip() == f"PASS rank {rank}":
                passed = True
            if not line.startswith("METRIC "):
                continue
            row = json.loads(line[7:])
            require(row.pop("rank") == rank, f"{path}: wrong rank")
            kind = row.pop("kind")
            if kind == "config":
                require(config is None, f"{path}: repeated config")
                config = row
            elif kind == "snapshot":
                snapshots.append(row)
            elif kind == "batch":
                size = row["bytes"]
                require(size not in batches, f"{path}: repeated batch")
                batches[size] = row
            elif kind == "sample":
                entries = samples.setdefault(row["bytes"], [])
                require(row["i"] == len(entries), f"{path}: sample sequence mismatch")
                entries.append((row["gpu_us"], row["submit_us"]))
            else:
                raise ValueError(f"{path}: unknown record {kind}")
    require(passed and config, f"{path}: incomplete run")
    n, big = config["ncomms"], config["big_bytes"]
    expected = [("app_ready", -1, 0)]
    for name, size in (("init", 0), ("first_small", 4096), ("first_big", big)):
        expected.extend((name, j, size) for j in range(n))
    sizes = [4096, MIB, big] if config["iters"] else []
    expected.extend(("steady", -1, size) for size in sizes)
    expected.append(("destroy", n - 1, 0))
    if n > 1:
        expected.append(("survivor", 0, big))
    expected.extend([("reinit", n - 1, 0), ("recreated_small", n - 1, 4096), ("recreated_big", n - 1, big)])
    expected.extend(("destroy", j, 0) for j in reversed(range(n)))
    expected.append(("after_destroy", -1, 0))
    require([(s["stage"], s["comm"], s["bytes"]) for s in snapshots] == expected,
            f"{path}: incomplete or unordered snapshots")
    require(set(samples) == set(batches) == set(sizes), f"{path}: missing or unexpected message sizes")
    for size in sizes:
        require(len(samples[size]) == n * config["iters"], f"{path}: incomplete samples")
        require(batches[size]["bw_iters"] == min(config["iters"], 256) and batches[size]["bw_us"] > 0,
                f"{path}: invalid throughput run")
    return config, snapshots, batches, samples


def percentile(sorted_values, p):
    return sorted_values[math.ceil(p * len(sorted_values)) - 1]


def summarize_group(job, first, ranks):
    config = ranks[0][0]
    common = {k: v for k, v in config.items() if k in FIELDS}
    common.update(job=job, group_first=first)
    for i, step in enumerate(ranks[0][1]):
        snapshots = [r[1][i] for r in ranks]
        memory = [s["gpu_since_app_bytes"] / MIB for s in snapshots]
        row = dict(common, stage=step["stage"], comm=step["comm"], bytes=step["bytes"],
                   mem_min_mib=min(memory), mem_median_mib=median(memory), mem_max_mib=max(memory))
        if step["stage"] == "steady":
            size = step["bytes"]
            batches = [r[2][size] for r in ranks]
            data = [r[3][size] for r in ranks]
            row["samples"] = len(data[0])
            for column, label in enumerate(("gpu", "submit")):
                slowest = sorted(max(x[column] for x in calls) for calls in zip(*data))
                row[label + "_p50_us"] = percentile(slowest, .5)
                row[label + "_p99_us"] = percentile(slowest, .99)
            row["round_us"] = max(b["wall_us"] for b in batches) / config["iters"]
            row["late_us"] = max(b["late_us"] for b in batches)
            row["bw_late_us"] = max(b["bw_late_us"] for b in batches)
            row["bw_iters"] = batches[0]["bw_iters"]
            row["bw_round_us"] = max(b["bw_us"] for b in batches) / row["bw_iters"]
            row["algbw_GBs"] = size * config["ncomms"] / row["bw_round_us"] / 1000
            row["busbw_GBs"] = row["algbw_GBs"] * 2 * (config["group_size"] - 1) / config["group_size"]
        elif step["stage"] not in ("app_ready", "destroy", "after_destroy"):
            for field in ("wall_us", "submit_us", "late_us"):
                row[field] = max(s[field] for s in snapshots)
        yield {key: round(value, 6) if isinstance(value, float) else value for key, value in row.items()}


def summarize(directory, per_group=False):
    directory = Path(directory)
    ranks = [read_rank(directory / "rank0.log", 0)]
    config = ranks[0][0]
    count, group_size = config["nranks"], config["group_size"]
    require(count >= group_size >= 2 and count % group_size == 0, f"{directory}: invalid group shape")
    for rank in range(1, count):
        info = read_rank(directory / f"rank{rank}.log", rank)
        require(info[0] == config, f"{directory}: rank {rank} config mismatch")
        ranks.append(info)
    step = group_size if per_group else count
    for first in range(0, count, step):
        yield from summarize_group(directory.name, first if per_group else "all", ranks[first:first + step])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, nargs="+")
    parser.add_argument("--per-group", action="store_true")
    args = parser.parse_args()
    try:
        rows = [row for d in args.job for row in summarize(d, args.per_group)]
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    output = csv.DictWriter(sys.stdout, fieldnames=FIELDS)
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
