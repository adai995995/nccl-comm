#!/usr/bin/env python3
"""Launch one rank per visible GPU on one host. Keep the logs and raw timings."""

import csv
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time


def summarize(directory, ranks):
    by_size = {}
    for rank in range(ranks):
        with (directory / f"rank{rank}.csv").open() as fp:
            for row in csv.DictReader(fp):
                kind, size = row["kind"], int(row["bytes"])
                if kind == "base":
                    base = int(row["used_bytes"])
                if not size:
                    continue
                data = by_size.setdefault(size, {"lat": {}, "bw": {}, "memory": []})
                if kind == "steady":
                    data["memory"].append((int(row["used_bytes"]) - base) / 2**20)
                elif kind in ("lat", "bw"):
                    data[kind].setdefault(int(row["iter"]), []).append(float(row["us"]))

    print("bytes,steady_MiB,p50_us,p99_us,alg_GBs,bus_GBs")
    for size, data in by_size.items():
        for kind in ("lat", "bw"):
            if any(len(values) != ranks for values in data[kind].values()):
                raise ValueError("incomplete rank samples")
        lat = sorted(map(max, data["lat"].values()))
        p50, p99 = [lat[math.ceil(p * len(lat)) - 1] for p in (0.5, 0.99)]
        alg = median(size / (1000 * max(values)) for values in data["bw"].values())
        bus = alg * 2 * (ranks - 1) / ranks
        print(f"{size},{median(data['memory']):.1f},{p50:.3f},{p99:.3f},{alg:.3f},{bus:.3f}")


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: run_buffer_test.py BINARY NRANKS [benchmark arguments ...]")
    binary, ranks = Path(sys.argv[1]).resolve(), int(sys.argv[2])
    if ranks < 2:
        sys.exit("At least two ranks are required")
    directory = Path(tempfile.mkdtemp(prefix="nccl-buffer-"))
    print(f"Logs and results in {directory}", flush=True)
    procs = []
    try:
        for rank in range(ranks):
            cmd = [str(binary), str(rank), str(ranks), str(directory), *sys.argv[3:]]
            with (directory / f"{rank}.log").open("w") as out:
                procs.append(subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT))
        deadline = time.monotonic() + 300
        while any(p.poll() is None for p in procs):
            if any(p.poll() for p in procs) or time.monotonic() > deadline:
                sys.exit(f"Rank failure or timeout, check {directory}")
            time.sleep(0.1)
        for rank, proc in enumerate(procs):
            log = directory / f"{rank}.log"
            if proc.returncode or f"PASS rank {rank} " not in log.read_text(errors="replace"):
                sys.exit(f"Rank {rank} failed, check {log}")
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    print(f"PASS {ranks} ranks")
    if (directory / "rank0.csv").exists():
        summarize(directory, ranks)


if __name__ == "__main__":
    main()
