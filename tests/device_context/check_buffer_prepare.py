#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit per-process NCCL INFO allocation logs without printing identifiers."""
import argparse
from collections import Counter
from pathlib import Path
import re


def require(ok, line):
    if not ok:
        raise ValueError(f"invalid preparation history at line {line}")


def check(path, mixed):
    live = {}
    totals = Counter()
    with path.open(errors="replace") as source:
        for line, text in enumerate(source, 1):
            if mixed and "DEVICE_POOL event=use " in text and re.search(r" path=(tx|rx) ", text):
                # Only a real NET operation makes this a mixed context.
                require(len(live) == 1, line)
                next(iter(live.values()))[1]["network_uses"] += 1
            match = re.search(r"\bBUFFER_PREPARE(_END)? (.*)", text)
            if not match:
                continue
            f = dict(re.findall(r"(\w+)=(\S+)", match[2]))
            key = f["context"]
            pages, counts = live.setdefault(key, ({}, Counter()))
            if match[1]:
                for name in ("requests", "commits", "cancels", "frees", "bound", "ordered", "uncovered"):
                    require(int(f[name]) == counts[name], line)
                require(pages and not int(f["pending"]) and not int(f["resident"]), line)
                require(all(event in ("hit", "cancel", "free") for _, _, event in pages.values()), line)
                if mixed:
                    require(counts["p2p"] and (counts["net"] or counts["net_send"] or counts["network_uses"]), line)
                counts["contexts"] += 1
                counts["peak_sum"] += int(f["peak"])
                totals.update(counts)
                del live[key]
                continue
            kind, event, size, ticket = f["kind"], f["event"], int(f["bytes"]), int(f["id"])
            require(kind in ("p2p", "net", "net_send", "physical"), line)
            if event == "prepare":
                require(ticket not in pages, line)
                need, bound, ordered, grow = (int(f[k]) for k in ("need", "bound", "ordered", "grow"))
                require(bound + ordered + grow <= need and grow <= int(f["growthLimit"]), line)
                require(size == grow * int(f["slice"]), line)
                require(not (ordered if kind == "p2p" else bound), line)
                counts.update(requests=1, bound=bound, ordered=ordered, uncovered=need-bound-ordered-grow)
                if not size:
                    event = "hit"
            else:
                previous = {"commit": "prepare", "cancel": "prepare", "free": "commit"}
                require(size and event in previous and pages.get(ticket) == (kind, size, previous[event]), line)
                counts[event + "s"] += 1
                if event == "commit":
                    counts[kind] += size
            pages[ticket] = kind, size, event
    if live or not totals["contexts"]:
        raise ValueError("missing context summary or incomplete allocation log")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="require both P2P and NET commits in each context")
    parser.add_argument("logs", nargs="+", type=Path, help="one complete INFO log per process")
    args = parser.parse_args()
    summary = Counter()
    for path in args.logs:
        summary.update(check(path, args.mixed))
    print("PASS", *(f"{k}={v}" for k, v in sorted(summary.items())))
