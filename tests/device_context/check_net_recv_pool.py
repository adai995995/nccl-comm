#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate one NET_POOL debug log per process. Never group by virtual address."""

import argparse
from pathlib import Path
import re


def check(path, require_reuse):
    pages = {}
    leases = handoffs = resident = peak = 0
    with path.open(errors="replace") as f:
        for line_number, line in enumerate(f, 1):
            _, marker, payload = line.partition("NET_POOL ")
            if not marker:
                continue

            def require(ok, why):
                if not ok:
                    raise ValueError(f"{path}:{line_number} {why}")

            fields = dict(re.findall(r"(\w+)=([^\s,]+)", payload))
            event = fields["event"]
            epoch, channel, size, gen, refs = (
                int(fields[k]) for k in ("epoch", "channel", "bytes", "generation", "refs")
            )
            conn, peer, comm = (fields[k] for k in ("conn", "peer", "comm"))
            if event == "alloc":
                require(epoch > 0 and epoch not in pages and refs == 0 and size > 0, "invalid allocation")
                pages[epoch] = dict(channel=channel, size=size, bound={}, active=None,
                                    generation=0, last=None, closed=False)
                resident += size
                peak = max(peak, resident)
                continue

            p = pages.get(epoch)
            require(p and not p["closed"], "unknown or freed page")
            require((p["channel"], p["size"]) == (channel, size), "page layout changed")
            if event == "bind":
                # Earlier connections can be released before the last reference.
                require(conn not in p["bound"] and 0 < refs <= len(p["bound"]) + 1, "invalid binding")
                p["bound"][conn] = peer
                continue

            require(p["bound"].get(conn) == peer, "unknown connection or changed peer")
            identity = (conn, peer, comm)
            if event == "free":
                require(p["active"] is None and refs == 0, "premature free")
                p["closed"] = True
                resident -= size
            elif event == "acquire":
                require(p["active"] is None and gen > p["generation"], "overlap or stale ticket")
                if p["last"] and all(a != b for a, b in zip(p["last"], identity)):
                    handoffs += 1
                p.update(active=identity, generation=gen)
                leases += 1
            elif event == "release":
                require(p["active"] == identity and gen == p["generation"], "mismatched release")
                p.update(active=None, last=identity)
            else:
                raise ValueError(f"{path}:{line_number} unknown event {event}")

    if resident or not leases or (require_reuse and not handoffs):
        raise ValueError(f"{path} outstanding page, missing leases, or no required handoff")
    print(f"{path.name} pages={len(pages)} peak_bytes={peak} leases={leases} handoffs={handoffs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-reuse", action="store_true", help="require a change of connection, peer and comm")
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    for log in args.logs:
        check(log, args.require_reuse)
