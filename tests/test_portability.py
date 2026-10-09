"""The repository is self-contained: no machine paths, job scripts or imports from outside it."""
import ast
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".md", ".toml", ".yaml", ".yml", ".json", ".txt", ".cfg", ".ini", ".sh"}
# Absolute machine paths and cluster job scripts; the release must run from any checkout location.
MACHINE_PATH = re.compile(r"\b[A-Za-z]:[\/]|(?<![\w.])/(proj|home|scratch|mimer|mnt|Users)/")
JOB_SCRIPT = re.compile(r"\bsbatch\b|#SBATCH")
SLURM_EXAMPLE = ROOT / "example_slurm.sh"  # the one generic job script: no account, partition or paths


def files():
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and ".git" not in path.parts:
            yield path


class Portability(unittest.TestCase):
    def test_no_machine_paths_or_job_scripts(self):
        hits = []
        for path in files():
            if path.suffix in TEXT and path != Path(__file__).resolve():
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    if MACHINE_PATH.search(line) or (path != SLURM_EXAMPLE and JOB_SCRIPT.search(line)):
                        hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
        self.assertEqual(hits, [])

    def test_imports_stay_inside_the_repository(self):
        for path in files():
            if path.suffix != ".py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("insert", "append") \
                        and ast.unparse(node.func.value) == "sys.path":
                    target = ast.unparse(node.args[-1])
                    self.assertNotIn("..", target.replace("parents[", ""), f"{path}: {target}")
                    self.assertFalse(re.search(r"['\"](/|[A-Za-z]:)", target), f"{path}: {target}")

    def test_text_files_use_lf_line_endings(self):
        crlf = [str(p.relative_to(ROOT)) for p in files() if p.suffix in TEXT and b"\r\n" in p.read_bytes()]
        self.assertEqual(crlf, [])

    def test_no_large_or_generated_artifacts(self):
        # Small immutable graph-label/split metadata, not coordinates or Hessian tensors.
        from hashlib import sha256
        labels = ROOT / 'semlaflow/hifm_data/assets/qm9_labels.json.gz'
        self.assertEqual(sha256(labels.read_bytes()).hexdigest(),
                         '81831bb25f43822a001ea829f8db1b8057aa569dd0b63caf8422c88b2a78fc23')
        large = [str(p.relative_to(ROOT)) for p in files() if (p.stat().st_size > 2_000_000
                 and p != labels) or p.suffix in {".ckpt", ".pt", ".h5", ".hdf5", ".tgz", ".zip", ".log", ".out"}]
        self.assertEqual(large, [])


if __name__ == "__main__":
    unittest.main()
