"""Final evaluation protocol: constants, reporting conventions and file helpers."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

DATASETS = ("qm9", "geom")
SPLITS = ("test", "val")
WEIGHTS = ("ema", "raw")
FRACTIONS = ("10pct", "25pct", "50pct", "100pct")
ARMS = ("linear", "hifm", "hifm-time", "hifm-epoch")
LABELS = dict(zip(ARMS, ("SemlaFlow", "SemlaFlow-HI-FM-D", "SemlaFlow-HI-FM-T", "SemlaFlow-HI-FM-E")))
DATASET_NAMES = {"qm9": "Hessian-QM9", "geom": "Hessian-GEOM-Drugs"}

GENERATION_SEEDS = (42, 43, 44)
COUNT = 10000
SMOKE_SEEDS, SMOKE_COUNT = (42,), 32
METRICS = ("validity", "atom-stability", "molecule-stability", "uniqueness",
           "energy-per-atom", "converged-strain-per-atom", "BondLengthsW1", "BondAnglesW1")
UNITS = {key: ("angstrom" if key == "BondLengthsW1" else "degree" if key == "BondAnglesW1"
               else "kcal mol^-1 atom^-1" if "per-atom" in key else "fraction") for key in METRICS}
SAMPLING = dict(sampling_steps=100, time_grid="log", categorical_noise=1, self_condition=True,
                generation_batch_cost=8192, num_workers=4)

# Reported models. Aggregation labels whether a table matches this grid.
PAPER_TRAINING_SEEDS = {"qm9": (12345, 12346, 12347), "geom": (12345,)}
PAPER_UPDATES = {"qm9": 33000, "geom": 1045600}
PAPER_EPOCH_HOMOTOPY_UPDATES = {"qm9": 33000, "geom": 522800}
PAPER_RDKIT = "2024.03.6"
QM9_TEST_RECORDS = 4151
PAPER_MANIFEST_SHA256 = {
    "qm9": {"10pct": "77287a05a18e212b20e53e4cfe1ae0801680d5c721f296a09ffd978b7449689b",
            "25pct": "cc1e04cc6bd03da3db66c13da07246ae56e304ae00b2c16494b549f6927889a6",
            "50pct": "3693d658cb8548dfb46d9aa33d38aa0fb615cd282b0104e98b9033e3a9038e9b",
            "100pct": "43993208eff15509134a060433c908fa2785b0c0caa51ab8d79ea6e55af21696"},
    "geom": {"10pct": "a520d7cbe833cdc2bcee54d139b6d78cbd176159cb09c706ae309fde32f838d5",
             "25pct": "3066299383ad4c324234a271d23bc3cd743a4e538f0d67998d93fa43d0920bc1",
             "50pct": "88c7ecbd85aff4ef6d76105c90caa7dc65fd53c6c2a6a11706bf3ee531bbb437",
             "100pct": "4eb9d6ab3548c43e9180a4860f1a3907b6df2d0eacea8a57f52bc83043208571"},
}
# membership_digest of the reported manifests. Locally prepared manifests differ in file paths and,
# for QM9, the rebuilt pack hash, so released checkpoints are matched to them by split membership.
PAPER_MEMBERSHIP_SHA256 = {
    "qm9": {"10pct": "d82185b8f291e0aaf4137a8d6b7fd7efb4b54703bed35d12d91c27b3d2d28ccc",
            "25pct": "d19d6f17c75f4411f82480fd9e5357f025bf1bcad2efbd2e5e423a4d04fd57c0",
            "50pct": "ffdee629b6f36c5cd532c2938858960fb6564585f83cc177b4c6990f054b0c19",
            "100pct": "4fdec3c66294798dcbfd1eb78bed6a79865061dd98c7fa5323cb7bb258955597"},
    "geom": {"10pct": "adb547b968a7a5c72f2eb0caa514eafb4dee125f6beaea586d68f65b1f217846",
             "25pct": "818cc1f7ea125857d5d1c4d1ac5021f6a3152e0757cb830b3615f58549e83314",
             "50pct": "e57b72d2f801cee7a45f651e686102938bc2878ba5f600ac53e57d562b32379d",
             "100pct": "7cddce04bc35b7fa76edbc75ff4fc083b2b211f30422c461ac202373c255198f"},
}


def protocol(dataset, split, weights, smoke=False):
    if dataset not in DATASETS or split not in SPLITS or weights not in WEIGHTS:
        raise ValueError("Unknown dataset/split/weights")
    return dict(dataset=dataset, split=split, weights=weights,
                n_molecules=SMOKE_COUNT if smoke else COUNT,
                generation_seeds=list(SMOKE_SEEDS if smoke else GENERATION_SEEDS),
                **SAMPLING, metrics=list(METRICS), smoke=smoke, rmsd=False, edm_metrics=False)


def aggregate_values(values, ddof):
    """Mean and SD, or (None, None) if any value is missing; never a partial average."""
    if any(v is None or not math.isfinite(v) for v in values):
        return None, None
    if ddof == 1 and len(values) < 2:
        return statistics.mean(values), None
    return statistics.mean(values), (statistics.stdev(values) if ddof else statistics.pstdev(values))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def membership_digest(dataset, manifest):
    """Which molecules form each split, independent of paths and provenance. QM9 rows are named by QM9 ID,
    so the locally rebuilt pack may differ; GEOM rows only have meaning within the exact released shards."""
    if dataset == "qm9":
        return digest(dict(qm9_ids=manifest["qm9_ids"], splits=manifest["splits"]))
    keys = ("name", "sha256", "n_atoms", "n_rows", "split_counts", "split_sha256", "molecule_id_sha256")
    return digest(sorted(({k: shard[k] for k in keys} for shard in manifest["shards"]), key=lambda s: s["name"]))


def cohort_match(dataset, fraction, trained_manifest_sha256, entry):
    """'manifest' if a checkpoint was trained on this prepared manifest; 'paper-membership' if it is a
    reported checkpoint and the prepared manifest has the reported split membership; otherwise None."""
    if trained_manifest_sha256 == entry["manifest_sha256"]:
        return "manifest"
    pin = PAPER_MEMBERSHIP_SHA256[dataset].get(fraction)
    if (pin is not None and trained_manifest_sha256 == PAPER_MANIFEST_SHA256[dataset].get(fraction)
            and entry.get("membership_sha256") == pin):
        return "paper-membership"
    return None


def json_finite(value):
    if isinstance(value, dict):
        return {k: json_finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    with temp.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def write(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def freeze(path, value):
    """Write once; an existing file must hold exactly the same content."""
    value = json.loads(json.dumps(value, allow_nan=False))
    if Path(path).exists():
        if read(path) != value:
            raise ValueError("Existing artifact differs; not overwritten: " + str(path))
    else:
        write(path, value)


def evaluation_source():
    from semlaflow.provenance import EVALUATION_PACKAGES, source_digest
    return source_digest(EVALUATION_PACKAGES)


def environment():
    import numpy
    import torch
    from rdkit import rdBase
    return dict(rdkit=rdBase.rdkitVersion, numpy=numpy.__version__, torch=str(torch.__version__))
