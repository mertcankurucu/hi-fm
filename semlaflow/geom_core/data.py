"""Read-only canonical-manifest verification; no data rewriting."""
from pathlib import Path
from geom_core.protocol import read, sha, digest

def checked_manifest(path):
    path = Path(path)
    value = read(path)
    if value.get("manifest_kind") != "canonical-molecule-split":
        raise ValueError("Not a canonical molecule-level manifest")
    if value.get("manifest_sha256") != digest({k:v for k,v in value.items() if k!="manifest_sha256"}):
        raise ValueError("Manifest checksum mismatch")
    for shard in value["shards"]:
        for field, hash_field in (("splits", "split_sha256"), ("molecule_ids", "molecule_id_sha256")):
            for split, relative in shard[field].items():
                if sha(path.parent / relative) != shard[hash_field][split]:
                    raise ValueError("Changed manifest indices/identities")
    return value

