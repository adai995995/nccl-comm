#!/usr/bin/env python3
"""Run fabric_correctness across independent rank processes on a single host.

usage: run_correctness.py <binary> [nranks=8] [mode=all]
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time

binary = str(pathlib.Path(sys.argv[1]).resolve())
nranks = int(sys.argv[2]) if len(sys.argv) > 2 else 8
mode = sys.argv[3] if len(sys.argv) > 3 else "all"
directory = pathlib.Path(tempfile.mkdtemp(prefix=f"nccl-context-correctness-{mode}-"))
env = {**os.environ}
env.setdefault("NCCL_DEBUG", "WARN")
env["NCCL_LOCAL_REGISTER"] = "1"
if mode == "independent":
    env.update(NCCL_CUMEM_ENABLE="1", NCCL_P2P_READ_ENABLE="0", NCCL_NVLS_ENABLE="0",
               NCCL_ALGO="Ring", NCCL_PROTO="Simple", NCCL_DEVICE_POOL="1")
processes, logs, codes = [], [], []
try:
    for rank in range(nranks):
        if mode == "ring-socket":
            env.update(NCCL_HOSTID=f"ring-test-{rank}", NCCL_NET="Socket", NCCL_ALGO="Ring",
                       NCCL_PROTO="Simple", NCCL_NVLS_ENABLE="0", NCCL_MNNVL_ENABLE="0")
        log = (directory / f"rank-{rank}.log").open("w")
        logs.append(log)
        processes.append(subprocess.Popen([binary, str(rank), str(nranks), str(directory), mode],
                                          stdout=log, stderr=subprocess.STDOUT, env=env))
    deadline = time.monotonic() + 240
    for p in processes:
        try:
            codes.append(p.wait(timeout=max(0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            codes.append("timeout")
finally:
    for p in processes:
        if p.poll() is None:
            p.kill()
            p.wait()
    for log in logs:
        log.close()

failed = False
for rank in range(nranks):
    text = (directory / f"rank-{rank}.log").read_text(errors="replace")
    if codes[rank] != 0 or f"PASS rank {rank}" not in text:
        failed = True
        print(f"--- rank {rank} FAILED (code={codes[rank]}) ---")
        print(text)

print(f"mode={mode} nranks={nranks} exit_codes={codes} logs={directory}")
sys.exit(1 if failed else 0)
