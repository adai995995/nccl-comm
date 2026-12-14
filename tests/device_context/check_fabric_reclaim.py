#!/usr/bin/env python3
"""Audit fabric_reclaim logs for the interprocess cuMem and dedicated GDR test."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EVENT = re.compile(r"\b(FABRIC_USE|FABRIC_DROP|FABRIC_RELEASE|P2P_LINK|P2P_OWNER|NET_OWNER) ")


def audit(path, rank, hosts):
    users = defaultdict(set)
    live = {"p2p": {}, "net": {}}
    snapshots = {}
    released = set()
    passed = False

    def require(condition, message):
        if not condition:
            raise ValueError(f"{path} line {number}: {message}")

    number = 0
    for number, line in enumerate(path.open(errors="replace"), 1):
        if line.startswith("METRIC "):
            sample = json.loads(line[7:])
            key = sample["cycle"], sample["stage"]
            require(sample["rank"] == rank and key not in snapshots, "invalid sample")
            # Count each locally owned page once, regardless of how many
            # connectors or communicators name it. Do not sum imported maps.
            snapshots[key] = (sum(live["p2p"].values()), sum(live["net"].values()), sample["tracked_bytes"])
        if f"PASS rank {rank} cycles=3 checks=19" in line:
            passed = True
        match = EVENT.search(line)
        if not match:
            continue
        event = match[1]
        fields = dict(re.findall(r"(\w+)=(\S+)", line[match.end():]))
        conn = fields.get("connector")
        if event in ("FABRIC_USE", "FABRIC_DROP"):
            owners = users[conn]
            comm = fields["comm"]
            if event == "FABRIC_USE":
                require(comm not in owners, "duplicate claim")
                owners.add(comm)
            else:
                require(comm in owners, "drop without claim")
                owners.remove(comm)
            require(len(owners) == int(fields["users"]), "incorrect user count")
        elif event == "FABRIC_RELEASE":
            require(conn in users and not users.pop(conn), "release with live users or unknown connector")
            require(fields["rc"] == "0" and fields["proxyConn"] not in released, "failed or duplicate release")
            released.add(fields["proxyConn"])
        elif event == "P2P_LINK":
            ptr, size = fields["ownerBase"], int(fields["bytes"])
            if ptr in live["p2p"]:
                require(int(fields["slice"]) > 0 and live["p2p"][ptr] == size, "aliased payload")
            live["p2p"][ptr] = size
        elif event == "P2P_OWNER":
            require(live["p2p"].pop(fields["ownerBase"], None) == int(fields["bytes"]), "unknown P2P free")
        elif event == "NET_OWNER":
            ptr, size = fields["ptr"], int(fields["bytes"])
            require(fields["scope"] == "dedicated" and size > 0, "expected a measured dedicated NET buffer")
            if fields["event"] == "alloc":
                require(ptr not in live["net"], "duplicate NET allocation")
                live["net"][ptr] = size
            else:
                require(live["net"].pop(ptr, None) == size, "unknown NET free")

    require(passed and len(snapshots) == 15, "incomplete run")
    require(not users and not any(live.values()) and released, "unreleased connectors or buffers")
    base = snapshots[0, "tp_ready"]
    for cycle in (1, 2, 3):
        first = snapshots[cycle, "a_live"]
        require(first[0] > base[0] and (hosts == 1 or first[1] > base[1]), "missing transport coverage")
        require(snapshots[cycle, "both_live"][:2] == first[:2], "second user allocated duplicate pages")
        require(snapshots[cycle, "after_first"] == first, "survivor lost resources")
        require(snapshots[cycle, "after_last"] == base, "allocation or manager drift after last user")
    return len(released)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("Usage: check_fabric_reclaim.py LOG_DIR NRANKS NUM_HOSTS")
    directory, ranks, hosts = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    total = 0
    for i in range(ranks):
        path = directory / f"{i}.log"
        total += audit(path if path.exists() else directory / f"rank{i}.log", i, hosts)
    print(f"PASS ranks={ranks} cycles=3 released_connectors={total}")
