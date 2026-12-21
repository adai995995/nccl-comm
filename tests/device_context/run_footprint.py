#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Launch one process per idle GPU. Run once per node with a shared, fresh path."""
import argparse
import json
import os
import pathlib
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=pathlib.Path)
    p.add_argument("--binary", type=pathlib.Path, required=True)
    p.add_argument("--local", type=int, default=8)
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--node", type=int, default=0)
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--width", type=int, default=0, help="maximum concurrent domains in group or graph mode")
    p.add_argument("--half", action="store_true")
    p.add_argument("--op", choices=["allreduce", "allgather", "broadcast"], default="allreduce")
    p.add_argument("--mode", choices=["group", "alt", "graph", "graph-alt"], default="alt")
    p.add_argument("--kib", type=int, default=8192)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--timeout", type=int, default=240)
    a = p.parse_args()
    if not 0 <= a.node < a.nodes or a.local < 1:
        p.error("invalid node or device count")
    if not 0 <= a.width <= a.worlds + int(a.half) or (a.mode.endswith("alt") and a.width > 1):
        p.error("invalid width for this mode")
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    if busy.strip():
        raise SystemExit("GPUs occupied, refusing to launch")
    d = a.directory.resolve()
    d.mkdir(parents=True, exist_ok=True)
    cfg = vars(a).copy()
    for key in ("directory", "binary"):
        del cfg[key]
    cfg["nccl"] = {k: os.environ[k] for k in (
        "NCCL_ALGO", "NCCL_PROTO", "NCCL_CUMEM_ENABLE", "NCCL_NVLS_ENABLE",
        "NCCL_DEVICE_POOL", "NCCL_P2P_SIMPLE_DEFER", "NCCL_PXN_DISABLE",
        "NCCL_RUNTIME_CONNECT", "NCCL_P2P_READ_ENABLE", "NCCL_BUFFER_MANAGER") if k in os.environ}
    with (d / f"node{a.node}.json").open("x") as out:
        json.dump(cfg, out, sort_keys=True)
    procs = {}
    try:
        for r in range(a.node * a.local, (a.node + 1) * a.local):
            trace = d / f"trace{r}"
            trace.mkdir(mode=0o700)
            args = [a.binary.resolve(), d, r, a.nodes*a.local, a.worlds, int(a.half),
                    a.mode, a.op, a.kib, a.iters, a.local, a.width]
            with (d / f"out{r}.log").open("x") as f:
                procs[r] = subprocess.Popen(list(map(str, args)), env=dict(
                    os.environ, NCCL_BUFFER_PLAN_TRACE_DIR=str(trace)),
                    stdout=f, stderr=subprocess.STDOUT)
        start = time.monotonic()
        while any(child.poll() is None for child in procs.values()):
            if time.monotonic() - start > a.timeout:
                raise RuntimeError("timed out")
            if any(c.returncode for c in procs.values()):
                break
            time.sleep(0.1)
        for r, child in procs.items():
            log = (d / f"out{r}.log").read_text(errors="replace")
            if child.poll() != 0 or f"PASS rank {r}" not in log.splitlines():
                raise RuntimeError(f"see out{r}.log and other rank logs")
        print(f"PASS {d.name} node {a.node} ranks {len(procs)}", flush=True)
    finally:
        for child in procs.values():
            if child.poll() is None:
                child.terminate()
        for child in procs.values():
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
