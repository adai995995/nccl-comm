# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the local Ring pool log audit."""
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from check_p2p_pool import verify


def log(rank):
    local = rank % 2
    peer = 1 - local

    def metric(**fields):
        return "METRIC " + json.dumps(dict(rank=rank, **fields))

    def snap(stage, comm, size=0):
        return metric(kind="snapshot", stage=stage, comm=comm, bytes=size)

    big = 32 << 20
    lines = [metric(kind="config", layout="local", nranks=4, group_size=2, ncomms=2,
                    iters=0, big_bytes=big), snap("app_ready", -1)]
    prepared = f"NCCL INFO P2P_POOL prepared rank={local} result=ok"
    for op in ("prepare", "import"):
        lines.append(f"NCCL INFO P2P_POOL {op} peer={peer} channels=2 bytes=16384")
    for comm in (0, 1):
        lines += [prepared, snap("init", comm)]
    for send in (0, 1):
        for channel in (0, 1):
            lines.append(f"NCCL INFO P2P_POOL bind peer={peer} channel={channel} send={send} offset={channel * 8192}")
    for label, size in (("first_small", 4096), ("first_big", big)):
        lines += [snap(label, i, size) for i in (0, 1)]
    for comm_hash, index in [(10, 1), (11, 1), (12, 0)]:
        lines.append("NCCL INFO BUFFER_USAGE simple=16384")
        for channel in (0, 1):
            lines.append(f"NCCL INFO BUFFER_USER comm={comm_hash} allocation=4 channel={channel} "
                         f"peer={peer} send=0 protocol=SIMPLE")
        lines.append(snap("destroy", index))
        if comm_hash == 10:
            lines += [snap("survivor", 0, big), prepared, snap("reinit", 1),
                      snap("recreated_small", 1, 4096), snap("recreated_big", 1, big)]
    return "\n".join(lines + [snap("after_destroy", -1), f"PASS rank {rank}"])


class PoolTest(unittest.TestCase):
    def run_audit(self, first):
        logs = {f"rank{r}.log": first if r == 0 else log(r) for r in range(4)}
        with patch.object(Path, "open", lambda path, **kw: io.StringIO(logs[path.name])):
            return verify("job")

    def test_rank_groups(self):
        self.assertEqual(self.run_audit(log(0)), dict(ranks=4, reused_slices=8, min_bytes=16384, max_bytes=16384))

    def test_invalid(self):
        text = log(0)
        for old, new in [
                ("prepared rank=0", "prepared rank=0\nP2P_POOL import peer=1 channels=2 bytes=16384"),
                ("offset=8192", "offset=0"),
                ("comm=10", "comm=11"),
                ("allocation=4", "allocation=7"),
                ("simple=16384", "simple=32768"),
                ("P2P_POOL bind", "P2P_SIMPLE prepare\nP2P_POOL bind"),
                ("PASS rank 0", "")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.run_audit(text.replace(old, new, 1))

    def test_peer_disagreement(self):
        text = log(0).replace("send=1 offset=0", "send=1 offset=8192", 1)
        text = text.replace("channel=1 send=1 offset=8192", "channel=1 send=1 offset=0", 1)
        with self.assertRaisesRegex(ValueError, "two endpoints"):
            self.run_audit(text)


if __name__ == "__main__":
    unittest.main()
