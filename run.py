"""Run one training or evaluation step with the repository's own packages.

Training and generation use the selected GPU; prepare, score and aggregate run
on CPU. GEOM training accepts --gpus with four indices for the reported
four-GPU data-parallel setting (one global batch, split across the GPUs).
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "semla-data": ("semlaflow", {name: ["-m", "hifm_data", name] for name in ("qm9", "geom")}),
    "semla-qm9": ("semlaflow", {"train": ["-m", "semlaflow.train_qm9"]}),
    "semla-geom": ("semlaflow", {"train": ["-m", "geom_core.train"]}),
    "semla-eval": ("semlaflow", {action: ["-m", "hifm_eval", action]
                                 for action in ("prepare", "generate", "score", "aggregate")}),
    "equivariant-qm9": ("equivariant", {
        "train": [str(ROOT / "equivariant/scripts/train_qm9.py")],
        "evaluate": [str(ROOT / "equivariant/scripts/evaluate_qm9.py")],
    }),
    "equivariant-geom": ("equivariant", {
        "train": ["-m", "GeomDrugs_FM.train"],
        "evaluate": ["-m", "GeomDrugs_FM.evaluate"],
    }),
}
GPU_ACTIONS = {"train", "generate", "evaluate"}
TORCHRUN = ["-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=4", "--max_restarts=0"]
THREADS = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_THREADING_LAYER="SEQUENTIAL")


def command(pipeline, action, arguments, gpus, environment=None):
    package, actions = COMMANDS[pipeline]
    if action not in actions:
        raise ValueError(f"{pipeline} supports: {', '.join(actions)}")
    if not gpus or any(g < 0 for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("GPU indices must be distinct and nonnegative")
    if len(gpus) != 1 and (pipeline, action, len(gpus)) != ("semla-geom", "train", 4):
        raise ValueError("Only GEOM training runs on several GPUs, and then on exactly four")
    misplaced = [a for a in arguments if a.split("=")[0] in ("--gpu", "--gpus", "--dry-run")]
    if misplaced:
        raise ValueError(f"Put launcher options before the pipeline name: {misplaced}")
    env = dict(os.environ if environment is None else environment)
    if int(env.get("WORLD_SIZE", "1")) > 1 or int(env.get("SLURM_NTASKS", "1")) > 1:
        raise ValueError("Start run.py once; it launches the worker processes itself")
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env["PYTHONPATH"] = str(ROOT / package)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, value in THREADS.items():
        env.setdefault(key, value)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus)) if action in GPU_ACTIONS else ""
    if pipeline == "equivariant-qm9":
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if "--help" not in arguments and "-h" not in arguments:
            # Require CUDA instead of silently running a long JAX job on CPU.
            env["JAX_PLATFORMS"] = "cuda"
    launcher = TORCHRUN if len(gpus) == 4 else []
    # Keep the caller's working directory: relative input/output paths retain their meaning.
    return [sys.executable, "-B", *launcher, *actions[action], *arguments], env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--gpu", type=int, default=0, help="physical GPU index (default: 0)")
    devices.add_argument("--gpus", help="four comma-separated GPU indices, GEOM training only")
    parser.add_argument("--dry-run", action="store_true", help="print the command without executing it")
    parser.add_argument("pipeline", choices=COMMANDS)
    parser.add_argument("action", choices=sorted({a for _, actions in COMMANDS.values() for a in actions}))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    forwarded = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    try:
        gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else [args.gpu]
        argv, env = command(args.pipeline, args.action, forwarded, gpus)
    except ValueError as error:
        parser.error(str(error))
    print("Command:", shlex.join(argv), flush=True)
    print("CUDA_VISIBLE_DEVICES:", env["CUDA_VISIBLE_DEVICES"] or "none (CPU)", flush=True)
    if not args.dry_run:
        raise SystemExit(subprocess.run(argv, env=env, check=False).returncode)


if __name__ == "__main__":
    main()
