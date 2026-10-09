"""Four gloo processes on CPU against a one-process reference with the same global batches.

Ranks rendezvous through a FileStore instead of torch.distributed.run's TCPStore so the
fixture also runs on Windows. One rank runs as ``python -m tests.test_geom_ddp CONFIG STORE``
with the torchelastic environment variables set.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from geom_core import protocol as p
from tests.test_integration import configure, fixture, train

BOUNDARY = {"val_every":10, "train_batches":1, "interrupt_after_epoch":0}


def worker(config, store):
    import torch.distributed as dist
    from geom_core import train as runner
    rank = int(os.environ["RANK"])
    dist.init_process_group("gloo", init_method=Path(store).resolve().as_uri(),
                            rank=rank, world_size=int(os.environ["WORLD_SIZE"]))
    native = runner.replica_state_check
    hashes = []
    def recorded(model):
        hashes.append(native(model))
        p.write(Path(config).with_name(f"{Path(config).stem}_replicas_rank{rank}.json"), hashes)
        return hashes[-1]
    try:
        with patch.dict(os.environ, HIFM_GEOM_CONFIG=config), patch.object(runner, "replica_state_check", recorded):
            _, task = p.task_config()
            task["boundary_check"] = BOUNDARY
            runner.run(task, smoke=True, device="cpu", fixture=True)
    finally:
        dist.destroy_process_group()


def launch(config):
    root = Path(config).parent
    environment = {**os.environ, "WORLD_SIZE":"4", "LOCAL_WORLD_SIZE":"4", "GROUP_RANK":"0",
                   "TORCHELASTIC_RUN_ID":"geom-fixture", "MASTER_ADDR":"127.0.0.1", "MASTER_PORT":"29583",
                   "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                   "PYTHONPATH":os.pathsep.join(filter(None, (str(p.ROOT), os.environ.get("PYTHONPATH"))))}
    name = Path(config).stem
    children, logs, codes = [], [], None
    try:
        for rank in range(4):
            logs.append((root / f"{name}_rank{rank}.log").open("w", encoding="utf-8"))
            children.append(subprocess.Popen(
                [sys.executable, "-m", "tests.test_geom_ddp", str(config), str(root / (name + ".store"))],
                cwd=p.ROOT, env={**environment, "RANK":str(rank), "LOCAL_RANK":str(rank)},
                stdout=logs[-1], stderr=subprocess.STDOUT))
        codes = [child.wait(timeout=600) for child in children]
    finally:
        for child in children:
            if child.poll() is None: child.kill()
        for child in children: child.wait()
        for log in logs: log.close()
    if codes is None or any(codes):
        raise AssertionError("Distributed fixture failed:\n" + "\n".join(
            (root / f"{name}_rank{r}.log").read_text(encoding="utf-8")[-4000:] for r in range(4)))


def traces(folder, rank):
    return [p.read(x) for x in sorted((Path(folder) / "boundary_trace").glob(f"rank{rank}_*.json"))]


class FourProcessTests(unittest.TestCase):
    def test_four_gloo_ranks_split_the_single_process_global_batches_across_a_continuation(self):
        arm = "hifm-epoch"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            manifest, data = fixture(root / "fixture")
            stage1 = configure(manifest, data, root / "stage1", arm, 2)
            stage2 = configure(manifest, data, root / "stage2", arm, 4, continue_from=str(root / "stage1"),
                               homotopy_budget_updates=None)
            launch(stage1)
            launch(stage2)
            train(configure(manifest, data, root / "reference", arm, 4), BOUNDARY)

            single = traces(root / "reference", 0)
            ranks = [traces(root / "stage1", r) + traces(root / "stage2", r) for r in range(4)]
            self.assertEqual(len(single), 4)
            self.assertEqual([len(x) for x in ranks], [4] * 4)
            for index, whole in enumerate(single):
                items = [ranks[r][index] for r in range(4)]
                self.assertEqual([pair for item in items for pair in item["rows"]], whole["rows"])
                self.assertEqual({len(item["rows"]) for item in items}, {len(whole["rows"]) // 4})
                for key in ("step", "epoch", "ema_updates", "lr"):
                    self.assertEqual({json.dumps(item[key]) for item in items}, {json.dumps(whole[key])})
            # The continuation keeps stage 1's two-update ramp; the fresh reference ramps over four.
            self.assertEqual([ranks[r][i]["homotopy"] for r in range(4) for i in range(4)], [0., .5, 1., 1.] * 4)

            for stage, updates in (("stage1", 2), ("stage2", 4)):
                replicas = [p.read(root / f"{stage}_replicas_rank{r}.json") for r in range(4)]
                self.assertEqual(len(replicas[0]), 3)
                self.assertTrue(all(x == replicas[0] for x in replicas))
                completed = p.read(root / stage / "completed.json")
                self.assertEqual(completed["replica_state_sha256"], replicas[0][-1])
                self.assertEqual(completed["protocol"]["world_size"], 4)
                saved = torch.load(root / stage / "checkpoints/final.ckpt", map_location="cpu", weights_only=False)
                p.checkpoint_gate(saved, completed["protocol"]["manifest_sha256"], updates, smoke=True, arm=arm)
            protocol = p.read(root / "stage2/run_manifest.json")
            self.assertEqual((protocol["continuation"]["start_step"], protocol["homotopy_budget_updates"]), (2, 2))
            self.assertEqual(p.read(root / "stage2/restored_state_verified.json")["global_step"], 2)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(*sys.argv[1:])
    else:
        unittest.main()
