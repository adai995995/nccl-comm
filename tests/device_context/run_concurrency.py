#!/usr/bin/env python3
"""Run fabric_concurrency with one process per GPU and summarize.

usage: run_concurrency.py <binary> [nranks=8] [MiB=64]
Select the NCCL build via LD_LIBRARY_PATH. Use one GPU per process.
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

binary = str(pathlib.Path(sys.argv[1]).resolve())
nranks = int(sys.argv[2]) if len(sys.argv) > 2 else 8
mib = sys.argv[3] if len(sys.argv) > 3 else "64"
directory = pathlib.Path(tempfile.mkdtemp(prefix="nccl-context-concurrency-"))
env = {**os.environ}
env.setdefault("NCCL_DEBUG", "WARN")
processes, logs = [], []
codes = []
try:
    for rank in range(nranks):
        log = (directory / f"rank-{rank}.log").open("w")
        logs.append(log)
        processes.append(subprocess.Popen([binary, str(rank), str(nranks), str(directory), mib],
                                          stdout=log, stderr=subprocess.STDOUT, env=env))
    deadline = time.monotonic() + 300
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

passed = 0
results = []
for rank in range(nranks):
    text = (directory / f"rank-{rank}.log").read_text(errors="replace")
    passed += f"PASS rank {rank}" in text.splitlines()
    for line in text.splitlines():
        if line.startswith(("HANG", "BADDATA", "RESULT")):
            results.append(line)
print("exit codes:", codes)
print(f"completed ranks: {passed}/{nranks}")
for line in results:
    print(line)
vals = [dict(re.findall(r"(\w+) ([-+\d.]+)", l)) for l in results if l.startswith("RESULT")]
ok = nranks >= 2 and passed == len(vals) == nranks and all(c == 0 for c in codes)
if ok:
    avg = lambda k: sum(float(v[k]) for v in vals) / len(vals)
    print("AVG soloA %.3f soloB %.3f same %.3f ms estimated overlap %.2f"
          % (avg("soloA_ms"), avg("soloB_ms"), avg("same_ms"), avg("overlap")))
    if avg("opposite_ms") >= 0:
        print("Optional reverse-order probe %.3f ms" % avg("opposite_ms"))
print("Logs:", directory)
sys.exit(0 if ok else 1)
