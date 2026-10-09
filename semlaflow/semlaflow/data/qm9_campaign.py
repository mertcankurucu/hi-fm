"""Frozen molecule-identity split extension; never silently changes old 10% QC."""
import gzip
import json
from pathlib import Path

import numpy as np

from semlaflow.data.hessian_qm9 import existing_splits, json_digest, sha256_file

SCHEMA = "hessian-qm9-semla-campaign-v1"
BUNDLE_SCHEMA = "hessian-qm9-semla-campaign-labels-v1"
FRACTIONS = {"10pct": .1, "25pct": .25, "50pct": .5, "100pct": 1.0}
EXPECTED_COUNTS = {"10pct": 3100, "25pct": 7743, "50pct": 15491, "100pct": 30974}


def assert_no_overlap(splits, smiles):
    seen_ids, seen_chemistry = {}, {}
    for split, rows in splits.items():
        if len(set(rows)) != len(rows):
            raise ValueError("Repeated row in split " + split)
        for row in rows:
            if row in seen_ids:
                raise ValueError("Row leakage between " + seen_ids[row] + " and " + split)
            seen_ids[row] = split
            identity = smiles[row]
            if not identity:
                raise ValueError("Missing chemical identity")
            owner = seen_chemistry.setdefault(identity, split)
            if owner != split:
                raise ValueError("Chemical-identity leakage between " + owner + " and " + split)


def construct_plan(audit, old):
    """Preserve original seeded memberships; only apply source QC + train decontamination."""
    original = {key: value.tolist() for key, value in existing_splits().items()}
    if old["original_splits"] != original:
        raise ValueError("Existing parent/10% split does not match hifm-release seed42/subset0")
    accepted = {entry["row"]: entry for entry in audit["accepted"]}
    rejected = {entry["row"]: entry for entry in audit["rejected"]}
    if (len(accepted) != len(audit["accepted"]) or len(rejected) != len(audit["rejected"])
            or set(accepted) & set(rejected) or set(accepted) | set(rejected) != set(range(41645))):
        raise ValueError("Incomplete or repeated source-audit identities")
    ids = old["qm9_ids"]
    for row, entry in {**accepted, **rejected}.items():
        if ids[row] != entry["qm9_id"]:
            raise ValueError("Source audit row/QM9-ID mismatch")
    excluded = {row: {"row": row, "qm9_id": ids[row], "reason": "source_qc: " + entry["error"]}
                for row, entry in rejected.items()}
    for row, entry in accepted.items():
        if not entry["source_connected"]:
            excluded[row] = {"row": row, "qm9_id": ids[row], "reason": "disconnected_source_graph"}
    fixed = {split: list(old["splits"][split]) for split in ("val", "test")}
    for split, rows in fixed.items():
        if rows != [row for row in original[split] if row not in excluded]:
            raise ValueError("Held-out membership would change; stopping")
    smiles = [accepted[row]["smiles"] if row in accepted else None for row in range(41645)]
    assert_no_overlap(fixed, smiles)
    owners = {smiles[row]: (split, row) for split, rows in fixed.items() for row in rows}
    decontaminated = []
    for row in original["train_full"]:
        if row not in excluded and smiles[row] in owners:
            split, heldout_row = owners[smiles[row]]
            item = {"row": row, "qm9_id": ids[row], "reason": "training_identity_overlaps_heldout",
                    "heldout_split": split, "heldout_row": heldout_row,
                    "heldout_qm9_id": ids[heldout_row], "canonical_isomeric_smiles": smiles[row]}
            excluded[row] = item
            decontaminated.append(item)
    splits = {}
    for label, fraction in FRACTIONS.items():
        selected = existing_splits(fraction=fraction)["train"].tolist()
        splits[label] = {"train": [row for row in selected if row not in excluded], **fixed}
        assert_no_overlap(splits[label], smiles)
        if len(splits[label]["train"]) != EXPECTED_COUNTS[label]:
            raise ValueError("Unanticipated fraction count; no extra filtering permitted: " + label)
    if splits["10pct"] != old["splits"]:
        raise ValueError("The running 10% cohort would change; do not reuse those runs")
    previous = set()
    for label in FRACTIONS:
        current = set(splits[label]["train"])
        if not previous <= current:
            raise ValueError("Training fractions are not nested")
        previous = current
    return {"original_splits": original, "fraction_splits": splits, "qm9_ids": ids,
            "smiles": smiles, "exclusions": [excluded[row] for row in sorted(excluded)],
            "training_decontamination": decontaminated,
            "identity_policy": "canonical isomeric SMILES from the unchanged audited source-label pipeline",
            "counts": {key: {split: len(rows) for split, rows in value.items()} for key, value in splits.items()},
            "old_10pct_label_bundle_sha256": old["manifest_sha256"],
            "membership_policy": "original memberships, QC exclusions only; no redraw, replacement, or held-out moves"}


def validate_plan(plan):
    if len(plan["smiles"]) != 41645:
        raise ValueError("Incomplete chemical identities")
    if len(plan["qm9_ids"]) != 41645 or len(set(plan["qm9_ids"])) != 41645:
        raise ValueError("Wrong/repeated named QM9 IDs")
    original = {key: value.tolist() for key, value in existing_splits().items()}
    if plan["original_splits"] != original:
        raise ValueError("Changed original split")
    exclusions = plan["exclusions"]
    removed = {entry["row"] for entry in exclusions}
    if len(removed) != len(exclusions):
        raise ValueError("Repeated QC exclusion")
    for entry in exclusions:
        if (type(entry["row"]) is not int or not 0 <= entry["row"] < 41645 or
                entry["qm9_id"] != plan["qm9_ids"][entry["row"]] or not entry["reason"]):
            raise ValueError("Bad QC exclusion identity")
    previous = set()
    for label, fraction in FRACTIONS.items():
        baseline = existing_splits(fraction=fraction)
        expected = {key: [int(row) for row in baseline[key] if int(row) not in removed]
                    for key in ("train", "val", "test")}
        if plan["fraction_splits"][label] != expected:
            raise ValueError("Split redraw/movement detected")
        if len(expected["train"]) != EXPECTED_COUNTS[label] or len(expected["val"]) != 6356 or len(expected["test"]) != 4151:
            raise ValueError("Unexpected frozen counts")
        if plan["counts"][label] != {key: len(rows) for key, rows in expected.items()}:
            raise ValueError("Inconsistent recorded counts")
        assert_no_overlap(expected, plan["smiles"])
        if not previous <= set(expected["train"]):
            raise ValueError("Fractions not nested")
        previous = set(expected["train"])


def load_bundle(path):
    path = Path(path)
    info = json.loads((path/"campaign_labels.json").read_text())
    if (info.get("schema") != BUNDLE_SCHEMA or info.get("bundle_sha256") !=
            json_digest({k: v for k, v in info.items() if k != "bundle_sha256"})):
        raise ValueError("Altered campaign label bundle")
    validate_plan(info["plan"])
    for name, checksum in info["files_sha256"].items():
        if Path(name).name != name or sha256_file(path/name) != checksum:
            raise ValueError("Altered label bundle member")
    with gzip.open(path/"source_labels.json.gz", "rt", encoding="utf-8") as handle:
        entries = json.load(handle)
    rows = set().union(*(set(x) for x in info["plan"]["fraction_splits"]["100pct"].values()))
    if set(entries) != {str(row) for row in rows}:
        raise ValueError("Missing or extra labels")
    for row in rows:
        if entries[str(row)]["qm9_id"] != info["plan"]["qm9_ids"][row] or entries[str(row)]["row"] != row:
            raise ValueError("Label row identity mismatch")
    return info, entries


def read_campaign_manifest(path, verify_pack=True):
    path = Path(path)
    info = json.loads(path.read_text())
    if (info.get("schema") != SCHEMA or not info.get("complete") or info.get("manifest_sha256") !=
            json_digest({k: v for k, v in info.items() if k != "manifest_sha256"})):
        raise ValueError("Incomplete/altered campaign manifest")
    validate_plan(info["plan"])
    label = info["fraction_label"]
    if info["splits"] != info["plan"]["fraction_splits"][label]:
        raise ValueError("Fraction/manifest mismatch")
    if info["counts"] != {key:len(rows) for key,rows in info["splits"].items()}:
        raise ValueError("Wrong split counts")
    if info["qm9_ids"] != info["plan"]["qm9_ids"] or info["smiles"] != info["plan"]["smiles"]:
        raise ValueError("Altered row metadata")
    required = set().union(*(set(v) for v in info["plan"]["fraction_splits"]["100pct"].values()))
    if (info["prepared_rows"] != sorted(required) or info["hessians_checked"] != len(required)
            or len(info["lengths"]) != 41645):
        raise ValueError("Incomplete prepared cohort/Hessian checks")
    if Path(info["pack"]).name != info["pack"]:
        raise ValueError("Non-local prepared pack")
    if verify_pack and sha256_file(path.parent/info["pack"]) != info["pack_sha256"]:
        raise ValueError("Pack hash mismatch")
    return info
