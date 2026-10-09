"""Source fingerprints of the runtime packages.

Only Python files inside the named packages are hashed, with line endings
normalised and paths stored relative to the source root. Documentation,
tests, caches, logs and run outputs never change the fingerprint, and neither
does the checkout location or a CRLF checkout.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING_PACKAGES = ("semlaflow", "geom_core")
EVALUATION_PACKAGES = ("semlaflow", "hifm_eval")


def source_files(packages=TRAINING_PACKAGES, root=ROOT):
    root = Path(root)
    for package in packages:
        folder = root / package
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing source package: {folder}")
        for path in sorted(folder.rglob("*.py")):
            if "__pycache__" not in path.parts:
                yield path.relative_to(root).as_posix(), path


def file_digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_digest(packages=TRAINING_PACKAGES, root=ROOT) -> str:
    tree = hashlib.sha256()
    for relative, path in source_files(packages, root):
        tree.update(relative.encode("utf-8") + b"\0" + file_digest(path).encode("ascii") + b"\n")
    return tree.hexdigest()


def upstream_commit(root=ROOT):
    path = Path(root) / "UPSTREAM_COMMIT"
    match = re.search(r"\b[0-9a-f]{40}\b", path.read_text()) if path.is_file() else None
    return match.group(0) if match else None


def build_code_provenance(packages=TRAINING_PACKAGES, root=ROOT, include_files=False) -> dict:
    files = list(source_files(packages, root))
    payload = {"schema_version": 2, "packages": list(packages), "tree_sha256": source_digest(packages, root),
               "file_count": len(files), "upstream_commit": upstream_commit(root)}
    if include_files:
        payload["files"] = [{"path": relative, "sha256": file_digest(path)} for relative, path in files]
    return payload
