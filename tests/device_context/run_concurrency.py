#!/usr/bin/env python3
"""Run fabric_concurrency with one process per GPU and summarize.

usage: run_concurrency.py <binary> [nranks=8] [MiB=64]
Environment (e.g. NCCL_FABRIC_SHARE, LD_LIBRARY_PATH) is passed through.
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

binary = str(pathlib.Path(sys.argv[1]).resolve())
nranks = int(sys.argv[2]) if len(sys.argv) > 2 else 8
mib = sys.argv[3] if len(sys.argv) > 3 else "64"
directory = pathlib.Path(tempfile.mkdtemp(prefix="nccl-fabric-concurrency-"))
env = {**os.environ}
env.setdefault("NCCL_DEBUG", "INFO")
env.setdefault("NCCL_DEBUG_SUBSYS", "INIT")
processes, logs = [], []
codes = []
try:
    for rank in range(nranks):
        log = (directory / f"rank-{rank}.log").open("w")
        logs.append(log)
        processes.append(subprocess.Popen([binary, str(rank), str(nranks), str(directory), mib],
                                          stdout=log, stderr=subprocess.STDOUT, env=env))
    for p in processes:
        try:
            codes.append(p.wait(timeout=300))
        except subprocess.TimeoutExpired:
            codes.append("timeout")
finally:
    for p in processes:
        if p.poll() is None:
            p.kill()
            p.wait()
    for log in logs:
        log.close()

bound = 0
results = []
for rank in range(nranks):
    text = (directory / f"rank-{rank}.log").read_text(errors="replace")
    bound += text.count("DeviceFabric: bound comm")
    for line in text.splitlines():
        if line.startswith(("HANG", "BADDATA", "RESULT")):
            results.append(line)
print("exit codes:", codes)
print("comms bound to a shared fabric (all ranks):", bound)
for line in results:
    print(line)
vals = [dict(re.findall(r"(\w+) ([-+\d.]+)", l)) for l in results if l.startswith("RESULT")]
if vals:
    avg = lambda k: sum(float(v[k]) for v in vals) / len(vals)
    print("AVG soloA %.3f soloB %.3f same %.3f opposite %.3f ms overlap %.2f"
          % (avg("soloA_ms"), avg("soloB_ms"), avg("same_ms"), avg("opposite_ms"), avg("overlap")))
print("Logs:", directory)
sys.exit(0 if all(c == 0 for c in codes) else 1)
