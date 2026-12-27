"""Restore and verify the original 66 GEOM shards and the two paper split inputs."""
import argparse
import gzip
import hashlib
from pathlib import Path
import tempfile


# SHA-256 of PAPER_SHA256SUMS, generated from all four original GEOM manifests.
PAPER_LIST = "1511c8883964c4bb113b06cb6f4104fd8d636cc8400da8c878786f5bab0f6137"
BLOCK = 4 * 1024**2


def digest(source, destination=None):
    h = hashlib.sha256()
    while chunk := source.read(BLOCK):
        h.update(chunk)
        if destination is not None:
            destination.write(chunk)
    return h.hexdigest()


def extract(root):
    raw = (root / "PAPER_SHA256SUMS").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAPER_LIST:
        raise ValueError("Checksum list differs from the HI-FM paper release")
    expected = {line[66:]: line[:64] for line in raw.decode().splitlines()}
    packed = {p: h for p, h in expected.items() if p.endswith(".h5")}
    folder = root / "hdf5"
    extra = {p.name for p in folder.glob("*.h5")} - {Path(p).name for p in packed}
    if extra:
        raise ValueError(f"Unexpected HDF5 files. Use a clean data directory. Found {sorted(extra)}")
    for name in expected.keys() - packed.keys():
        with (root / name).open("rb") as f:
            if digest(f) != expected[name]:
                raise ValueError(f"Paper split file differs: {name}")
    for i, (name, sha) in enumerate(sorted(packed.items()), 1):
        dest = root / name
        if dest.exists():
            with dest.open("rb") as f:
                if digest(f) != sha:
                    raise ValueError(f"Refusing to overwrite different data at {dest}")
        else:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp) / dest.name
                with gzip.open(str(dest) + ".gz", "rb") as src, stage.open("xb") as out:
                    if digest(src, out) != sha:
                        raise ValueError(f"Paper hash mismatch for {name}")
                stage.rename(dest)
        print(f"Verified {i}/{len(packed)}  {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory downloaded from Hugging Face")
    extract(parser.parse_args().root)
