#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the growth and final drain of ordered NET pools, one log per process."""
import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import re
import sys


def check(path, rank):
    pages = defaultdict(list)
    closed, work = {}, []
    failed = 0
    with path.open(errors="replace") as f:
        for line in f:
            if " ELASTIC " not in line:
                continue
            event, payload = line.split(" ELASTIC ", 1)[1].split(" ", 1)
            d = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", payload)}
            key = d["page"]
            if key in closed:
                raise ValueError(f"event after drain of {key}")
            if event == "grow":
                if d["slots"] != 2 + len(pages[key]):
                    raise ValueError("duplicate or skipped physical slot")
                pages[key].append(d)
            elif event == "destroy":
                if (d["active"] or d["slots"] != 1 + len(pages[key]) or
                        d["peak"] > d["slots"] or (d["slots"] == 1 and d["diverted"])):
                    raise ValueError(f"invalid final occupancy on {key}")
                for item in pages[key]:
                    if any(d[k] != item[k] for k in ("bytes", "send", "channel")):
                        raise ValueError("pool role or size changed")
                closed[key] = d
            elif event == "ready":
                if d["registered"] < d["target"] or d["registered"] > 1 + len(pages[key]):
                    raise ValueError("invalid registration count")
                work.append(d["worker_us"])
            elif event == "fallback":
                failed += 1
    if pages.keys() != closed.keys():
        raise ValueError("incomplete pool teardown")
    work.sort()
    return dict(rank=rank, lanes=len(closed),
                base_bytes=sum(d["bytes"] for d in closed.values()),
                growth_bytes=sum(d["bytes"] * (d["slots"] - 1) for d in closed.values()),
                extra_selections=sum(d["diverted"] for d in closed.values()),
                max_leases=max((d["peak"] for d in closed.values()), default=0),
                used_lanes=sum(d["peak"] > 1 for d in closed.values()),
                workers=len(work), fallback=failed,
                worker_p50_us=work[math.ceil(.50 * len(work))-1] if work else 0,
                worker_p99_us=work[math.ceil(.99 * len(work))-1] if work else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", type=Path, nargs="+")
    ap.add_argument("--require-growth", action="store_true")
    ap.add_argument("--no-growth", action="store_true")
    opts = ap.parse_args()
    rows = [check(path, i) for i, path in enumerate(opts.logs)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if any(r["fallback"] or not r["lanes"] for r in rows):
        sys.exit("missing elastic lanes or worker fallback")
    if opts.require_growth and not any(r["used_lanes"] for r in rows):
        sys.exit("no concurrent ownership")
    if opts.no_growth and any(r["growth_bytes"] for r in rows):
        sys.exit("unexpected capacity growth")
