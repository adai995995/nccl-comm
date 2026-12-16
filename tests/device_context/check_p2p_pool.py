#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit a local multi-communicator Ring/Write p2p_protocol run.

Collect NCCL_DEBUG=INFO with the ALLOC subsystem, NCCL_FABRIC_TRACK=1 and
NCCL_BUFFER_MANAGER=1 in rankN.log for every rank. Use a single Fabric slot.
Checks preparation, connector reuse and teardown, not FIFO traffic.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from summarize_p2p_protocol import read_rank, require


EVENT = re.compile(r"\b(P2P_POOL \w+|P2P_SIMPLE (?:prepare|ready)|BUFFER_USER|BUFFER_USAGE)\b")


def audit(path, rank, config):
    width = config["group_size"]
    local = rank % width
    pages, bindings, ids, users = {}, {}, {}, defaultdict(set)
    totals = []
    prepared = 0

    def check(condition, message):
        require(condition, f"{path}:{line_no}: {message}")

    with path.open(errors="replace") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.startswith("METRIC ") and not prepared:
                check(json.loads(line[7:]).get("stage") != "init", "pool not ready at first init")
            match = EVENT.search(line)
            if not match:
                continue
            event = match[1]
            fields = dict(re.findall(r"(\w+)=(\S+)", line[match.end():]))
            if event.startswith("P2P_SIMPLE "):
                check(False, "unexpected on-demand SIMPLE allocation or mapping")
            elif event == "P2P_POOL prepared":
                check(int(fields["rank"]) == local, "wrong local rank")
                prepared += 1
            elif event in ("P2P_POOL prepare", "P2P_POOL import"):
                key = event.endswith("import"), int(fields["peer"])
                count, size = int(fields["channels"]), int(fields["bytes"])
                check(not prepared and key not in pages, "late or repeated pool preparation")
                check(0 <= key[1] < width and key[1] != local, "invalid local peer")
                check(count > 0 and size > 0 and size % count == 0, "invalid page size")
                pages[key] = count, size // count
            elif event == "P2P_POOL bind":
                send, peer, channel, offset = (int(fields[k]) for k in ("send", "peer", "channel", "offset"))
                key = send, peer, channel
                check((send, peer) in pages and key not in bindings and channel >= 0, "invalid binding")
                bindings[key] = offset
            elif event == "BUFFER_USER" and fields.get("protocol") == "SIMPLE":
                key = int(fields["send"]), int(fields["peer"]), int(fields["channel"])
                allocation = int(fields["allocation"])
                check(key in bindings and key[0] == 0, "unknown receive connector")
                check(allocation > 0 and ids.setdefault(key[1], allocation) == allocation, "SIMPLE allocation changed")
                users[key].add(fields["comm"])
            elif event == "BUFFER_USAGE":
                totals.append(int(fields["simple"]))

    check(prepared == config["ncomms"] + 1, "missing initial or recreated communicator")
    check({send for send, _ in pages} == {False, True}, "missing preparation or import")
    owned = 0
    for (send, peer), (count, size) in pages.items():
        offsets = sorted(v for k, v in bindings.items() if k[:2] == (send, peer))
        check(offsets == list(range(0, count * size, size)), "missing or aliased slices")
        if not send:
            owned += count * size
    check(totals == [owned] * prepared, "private copy or missing SIMPLE storage")
    for key in bindings:
        if not key[0]:
            check(len(users[key]) == prepared, "missing cross-communicator reuse")
    return owned, {(s, rank - local + p, c): (off, pages[s, p][1]) for (s, p, c), off in bindings.items()}


def verify(directory):
    directory = Path(directory)
    config = read_rank(directory / "rank0.log", 0)[0]
    require(config["layout"] == "local" and config["ncomms"] >= 2, "expected multiple local communicators")
    ranks, width = config["nranks"], config["group_size"]
    require(ranks >= width >= 2 and ranks % width == 0, "invalid local group size")
    edges = [{}, {}]
    sizes = []
    for rank in range(ranks):
        path = directory / f"rank{rank}.log"
        if rank:
            require(read_rank(path, rank)[0] == config, f"{path}: inconsistent configuration")
        owned, bindings = audit(path, rank, config)
        sizes.append(owned)
        for (send, peer, channel), value in bindings.items():
            src, dst = (rank, peer) if send else (peer, rank)
            edges[send][src, dst, channel] = value
    require(edges[0] == edges[1], "inconsistent SIMPLE slices at the two endpoints")
    return dict(ranks=ranks, reused_slices=len(edges[0]), min_bytes=min(sizes), max_bytes=max(sizes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        print(json.dumps(verify(parser.parse_args().directory), sort_keys=True))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
