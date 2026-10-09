"""The launcher forwards scientific settings unchanged and selects devices explicitly."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("local_run", ROOT / "run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


class LocalRunTests(unittest.TestCase):
    def test_train_selects_one_gpu_and_preserves_arguments(self):
        args = ["--manifest", "data/manifest.json", "--coordinate-path", "hifm-time", "--max-steps", "100"]
        argv, env = run.command("semla-qm9", "train", args, [2], {})
        self.assertEqual(argv[2:4], ["-m", "semlaflow.train_qm9"])
        self.assertEqual(argv[-len(args):], args)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["PYTHONPATH"], str(ROOT / "semlaflow"))
        self.assertEqual(env["OMP_NUM_THREADS"], "1")

    def test_cpu_steps_do_not_allocate_a_gpu(self):
        for action in ("prepare", "score", "aggregate"):
            argv, env = run.command("semla-eval", action, ["--eval-dir", "e"], [0], {})
            self.assertEqual(argv[2:5], ["-m", "hifm_eval", action])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        _, env = run.command("semla-eval", "generate", [], [1], {})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")

    def test_data_preparation_is_cpu_only(self):
        for dataset in ("qm9", "geom"):
            args = ["--output", "data/prepared"]
            argv, env = run.command("semla-data", dataset, args, [0], {})
            self.assertEqual(argv[2:5], ["-m", "hifm_data", dataset])
            self.assertEqual(argv[-len(args):], args)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")

    def test_four_gpu_geom_training_uses_torchrun(self):
        argv, env = run.command("semla-geom", "train", ["--config", "c.json"], [0, 1, 2, 3], {})
        self.assertEqual(argv[2:8], run.TORCHRUN)
        self.assertEqual(argv[8:], ["-m", "geom_core.train", "--config", "c.json"])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
        for pipeline, action, gpus in (("semla-qm9", "train", [0, 1, 2, 3]), ("semla-geom", "train", [0, 1]),
                                       ("semla-eval", "generate", [0, 1, 2, 3]), ("semla-geom", "train", [0, 0, 1, 2])):
            with self.assertRaises(ValueError):
                run.command(pipeline, action, [], gpus, {})

    def test_jax_training_requires_cuda_but_help_does_not(self):
        _, env = run.command("equivariant-qm9", "train", [], [0], {})
        self.assertEqual(env["JAX_PLATFORMS"], "cuda")
        _, help_env = run.command("equivariant-qm9", "train", ["--help"], [0], {})
        self.assertNotIn("JAX_PLATFORMS", help_env)

    def test_refuses_nested_launch_and_misplaced_options(self):
        with self.assertRaises(ValueError):
            run.command("semla-geom", "train", [], [0], {"WORLD_SIZE": "4"})
        with self.assertRaises(ValueError):
            run.command("semla-qm9", "train", ["--dry-run"], [0], {})
        with self.assertRaises(ValueError):
            run.command("semla-eval", "train", [], [0], {})


if __name__ == "__main__":
    unittest.main()
