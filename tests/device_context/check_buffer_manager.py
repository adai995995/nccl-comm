#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check one GPU process with sequential context lifetimes against its independent raw NET trace."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import analyze_net_recv


def check_lifetime(text, require):
    def rows(name):
        return [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
                for line in text.splitlines() if f" {name} " in line]

    totals = rows("BUFFER_MANAGER")
    require(len(totals) == 1, "expected a single context summary")
    end = totals[0]
    require(end["registered"] == end["unregistered"] and not end["remaining"], "extent imbalance")
    require(not any(end[k] for k in ("errors", "abandoned", "active")), "outstanding or invalid ownership")
    require(end["issued"] == end["canceled"] + end["released"], "lease imbalance")
    require(end["peakLeaseBytes"] <= end["peakBytes"], "lease peak exceeds owned bytes")
    snapshots = rows("BUFFER_USAGE")
    require(snapshots, "missing usage snapshots")
    for s in snapshots:
        owned = sum(s[k] for k in ("netRecv", "netSend", "sharedRecv", "sharedSend", "p2pRecv", "p2pSend", "headers"))
        owned += s.get("physical", 0)
        slices = sum(s[k] for k in ("simple", "ll", "ll128", "control"))
        require(s["device"] == end["device"] and slices <= owned == s["owned"] <= end["peakBytes"],
                "invalid protocol or owner totals")
    users = defaultdict(set)
    for row in rows("BUFFER_USER"):
        require(0 < row["allocation"] <= end["registered"], "invalid physical ID")
        users[row["allocation"]].add(row["comm"])
    end["multiCommAllocations"] = sum(len(group) > 1 for group in users.values())
    return end


def check(log, trace=None):
    log = Path(log)
    text = log.read_text(errors="replace")

    def require(condition, reason):
        if not condition:
            raise ValueError(f"{log}: {reason}")

    require("PASS rank" in text, "benchmark did not complete")
    lifetimes, begin = [], 0
    for match in re.finditer(r" BUFFER_MANAGER [^\n]+", text):
        lifetimes.append(check_lifetime(text[begin:match.end()], require))
        begin = match.end()
    require(lifetimes and " BUFFER_USAGE " not in text[begin:], "missing context teardown")
    device = lifetimes[0]["device"]
    require(all(s["device"] == device for s in lifetimes), "expected one GPU per rank")
    end = {"device": device, "lifetimes": len(lifetimes)}
    for field in ("registered", "unregistered", "remaining", "issued", "canceled", "released",
                  "abandoned", "active", "errors", "multiCommAllocations"):
        end[field] = sum(s[field] for s in lifetimes)
    for field in ("peakBytes", "peakLeaseBytes"):
        end[field] = max(s[field] for s in lifetimes)
    if trace is not None:
        files = sorted(Path(trace).glob("recv-*"))
        require(files, "missing NET trace")
        net = analyze_net_recv.analyze(files)
        require(net["device"] in (None, end["device"]), "trace GPU mismatch")
        require(end["released"] == net["intervals"], "receive count differs from raw trace")
        # A reservation precedes the post and can be canceled. Release follows
        # the final event. Its peak may exceed the accepted receive peak.
        require(end["peakLeaseBytes"] >= int(net["peak_mib"] * (1 << 20)), "missing simultaneous leases")
        end["traceIntervals"] = net["intervals"]
    return end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.log, args.trace), sort_keys=True))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
