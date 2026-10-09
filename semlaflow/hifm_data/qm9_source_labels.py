"""Original-QM9 label reconciliation. Does not select data or issue a manifest.

Bond orders/charges come from the published input SMILES. The named XYZ and
SDF establish atom correspondence; neither coordinates nor Hessians are edited.
Ambiguous or chemically changed records fail closed.
"""
from pathlib import Path
import tarfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from semlaflow.data.hessian_qm9 import qm9_id, sdf_qm9_id


def original_records(archive, wanted=None):
    """Stream original Figshare XYZ records without extracting archive paths."""
    seen = set()
    with tarfile.open(archive, "r|bz2") as handle:
        for member in handle:
            if not member.isfile() or not member.name.endswith(".xyz"):
                continue
            identifier = qm9_id(Path(member.name).name)
            if wanted is not None and identifier not in wanted:
                continue
            if identifier in seen:
                raise ValueError(f"Repeated original XYZ ID {identifier}")
            seen.add(identifier)
            lines = handle.extractfile(member).read().decode("utf-8").splitlines()
            n = int(lines[0])
            header = lines[1].split()
            if header[:1] != ["gdb"] or int(header[1]) != identifier or len(lines) != n + 5:
                raise ValueError(f"Unexpected original XYZ record format: {member.name}")
            fields = [line.split() for line in lines[2:2 + n]]
            z = [Chem.GetPeriodicTable().GetAtomicNumber(parts[0]) for parts in fields]
            xyz = np.array([[float(v.replace("*^", "e")) for v in parts[1:4]] for parts in fields])
            smiles, inchis = lines[-2].split(), lines[-1].split()
            if len(smiles) != 2 or len(inchis) != 2 or xyz.shape != (n, 3) or not np.isfinite(xyz).all():
                raise ValueError(f"Incomplete original XYZ chemistry: {member.name}")
            yield identifier, {"atomic_numbers": z, "positions": xyz.tolist(),
                               "input_smiles": smiles[0], "relaxed_smiles": smiles[1],
                               "input_inchi": inchis[0], "relaxed_inchi": inchis[1]}


def adjacency_from_geometry(z, xyz):
    rw = Chem.RWMol()
    for atomic in z:
        rw.AddAtom(Chem.Atom(int(atomic)))
    mol = rw.GetMol()
    conf = Chem.Conformer(len(z))
    for i, pos in enumerate(xyz):
        conf.SetAtomPosition(i, np.asarray(pos).tolist())
    mol.AddConformer(conf)
    rdDetermineBonds.DetermineConnectivity(mol, useVdw=True, covFactor=1.3)
    return Chem.GetAdjacencyMatrix(mol).astype(bool)


def original_template_labels(identifier, source, sdf_mol, smiles_field="input_smiles", heavy_map=None):
    """Direct input-SMILES heavy-atom order, verified by source geometry and H counts.

    No maximum-common-substructure or first-match permutation fallback. The
    SDF supplies explicit-H attachments only, checked against the SMILES and
    XYZ. Its problematic heavy-atom bond orders and charges are never copied.
    """
    z = np.asarray(source["atomic_numbers"], dtype=int)
    xyz = np.asarray(source["positions"], dtype=float)
    if sdf_mol is None or sdf_qm9_id(sdf_mol.GetProp("_Name")) != identifier:
        raise ValueError("source_id_missing_or_mismatched")
    if not np.array_equal(z, [a.GetAtomicNum() for a in sdf_mol.GetAtoms()]):
        raise ValueError("source_sdf_element_order")
    # V2000 coordinates have four decimals. Account for a float32 intermediate
    # before decimal serialization, not physical movement of the coordinates.
    tolerance = 5e-5 + 0.5 * np.spacing(np.abs(xyz).astype(np.float32)).astype(float) + 1e-12
    if np.any(np.abs(xyz - sdf_mol.GetConformer().GetPositions()) > tolerance):
        raise ValueError("source_sdf_coordinate_order")
    template = Chem.MolFromSmiles(source[smiles_field])
    if template is None:
        raise ValueError("input_smiles_parse")
    template = Chem.RemoveHs(template)
    heavy = np.flatnonzero(z != 1)
    if heavy_map is not None:
        if sorted(heavy_map) != heavy.tolist():
            raise ValueError("heavy_map_not_bijective")
        heavy = np.asarray(heavy_map, dtype=int)
    if not np.array_equal(z[heavy], [a.GetAtomicNum() for a in template.GetAtoms()]):
        raise ValueError("input_smiles_heavy_order")
    if Chem.GetFormalCharge(template) != 0 or any(a.GetNumRadicalElectrons() for a in template.GetAtoms()):
        raise ValueError("input_smiles_non_neutral_or_radical")
    expected_h = np.array([a.GetTotalNumHs() for a in template.GetAtoms()])
    actual_h = np.zeros(len(z), dtype=int)
    h_edges = []
    for i in np.flatnonzero(z == 1):
        atom = sdf_mol.GetAtomWithIdx(int(i))
        neighbors = list(atom.GetNeighbors())
        if len(neighbors) != 1 or neighbors[0].GetAtomicNum() == 1:
            raise ValueError("source_hydrogen_attachment")
        parent = neighbors[0].GetIdx()
        actual_h[parent] += 1
        h_edges.append((int(i), parent))
    if not np.array_equal(expected_h, actual_h[heavy]):
        raise ValueError("input_smiles_hydrogen_counts")
    rw = Chem.RWMol()
    for atomic in z:
        atom = Chem.Atom(int(atomic))
        atom.SetNoImplicit(True)
        rw.AddAtom(atom)
    for i, atom in enumerate(template.GetAtoms()):
        rw.GetAtomWithIdx(int(heavy[i])).SetFormalCharge(atom.GetFormalCharge())
    for bond in template.GetBonds():
        rw.AddBond(int(heavy[bond.GetBeginAtomIdx()]), int(heavy[bond.GetEndAtomIdx()]), bond.GetBondType())
    for a, b in h_edges:
        rw.AddBond(a, b, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    if Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False) != Chem.MolToSmiles(template, isomericSmiles=False):
        raise ValueError("template_graph_roundtrip")
    conf = Chem.Conformer(len(z))
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, point.tolist())
    mol.AddConformer(conf)
    expected = Chem.GetAdjacencyMatrix(mol).astype(bool)
    inferred = adjacency_from_geometry(z, xyz)
    if np.any(expected & ~inferred):
        raise ValueError("template_bonds_not_supported_by_original_geometry")
    # An H attachment must also be geometrically unambiguous in the source.
    for h, parent in h_edges:
        if np.flatnonzero(inferred[h]).tolist() != [parent]:
            raise ValueError("source_hydrogen_geometry_ambiguous")
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    return mol


def constrained_heavy_maps(source, sdf_mol, field):
    """All topology/element/H-count-consistent maps, never the first match only.

    Single bonds and isotope tags here are query-only encodings. They do not
    change any labels or source molecules. Atom colors include attached-H count.
    """
    template = Chem.MolFromSmiles(source[field])
    if template is None:
        return []
    template = Chem.RemoveHs(template)
    heavy = [a.GetIdx() for a in sdf_mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(heavy) != template.GetNumAtoms():
        return []
    inverse = {raw: i for i, raw in enumerate(heavy)}
    target, query = Chem.RWMol(), Chem.RWMol()
    for raw in heavy:
        original = sdf_mol.GetAtomWithIdx(raw)
        atom = Chem.Atom(original.GetAtomicNum())
        atom.SetNoImplicit(True)
        atom.SetIsotope(1 + sum(a.GetAtomicNum() == 1 for a in original.GetNeighbors()))
        target.AddAtom(atom)
    for original in template.GetAtoms():
        atom = Chem.Atom(original.GetAtomicNum())
        atom.SetNoImplicit(True)
        atom.SetIsotope(1 + original.GetTotalNumHs())
        query.AddAtom(atom)
    for bond in sdf_mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in inverse and b in inverse:
            target.AddBond(inverse[a], inverse[b], Chem.BondType.SINGLE)
    for bond in template.GetBonds():
        query.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
    if target.GetNumBonds() != query.GetNumBonds():
        return []
    target, query = target.GetMol(), query.GetMol()
    target.UpdatePropertyCache(strict=False)
    query.UpdatePropertyCache(strict=False)
    matches = target.GetSubstructMatches(query, uniquify=False, maxMatches=1025)
    if len(matches) > 1024:
        raise ValueError("atom_map_search_limit")
    return [tuple(heavy[i] for i in match) for match in matches]


def reconcile_original_labels(identifier, source, sdf_mol):
    """Accept only a unique coordinate-mapped graph from the published strings.

    Both strings are tested independently against the original XYZ. This is
    not 'whichever parses first': conflicting supported assignments fail.
    """
    candidates, errors, mapping_details = {}, {}, {}
    for field in ("input_smiles", "relaxed_smiles"):
        if field not in source:
            continue
        supported = []
        try:
            supported.append((original_template_labels(identifier, source, sdf_mol, field), None))
        except Exception as exc:
            errors[field] = str(exc)
            # Only correspondence failures permit a constrained mapping search.
            # Charge/radical/geometry/source-ID failures never trigger retries.
            if str(exc) in ("input_smiles_heavy_order", "input_smiles_hydrogen_counts") and sdf_mol is not None:
                for mapping in constrained_heavy_maps(source, sdf_mol, field):
                    try:
                        supported.append((original_template_labels(identifier, source, sdf_mol, field, mapping), mapping))
                    except ValueError:
                        pass
        for mol, mapping in supported:
            graph = np.asarray(Chem.GetAdjacencyMatrix(mol, useBO=True), dtype=float)
            charges = tuple(a.GetFormalCharge() for a in mol.GetAtoms())
            signature = (graph.tobytes(), charges)
            if signature not in candidates:
                candidates[signature] = (mol, [])
            if field not in candidates[signature][1]:
                candidates[signature][1].append(field)
            mapping_details.setdefault(field, []).append(None if mapping is None else list(mapping))
    if not candidates:
        raise ValueError("no_supported_source_graph: " + str(errors))
    if len(candidates) != 1:
        raise ValueError("conflicting_supported_source_graphs")
    mol, fields = next(iter(candidates.values()))
    return mol, {"label_source_fields": fields, "alternative_failures": errors,
                 "supported_heavy_maps": mapping_details,
                 "source_connected": len(Chem.GetMolFrags(mol)) == 1}


def verify_raw_correspondence(record, source_mol, max_rmsd=0.35, max_displacement=0.75):
    """Source-calibrated connectivity check, retaining the previous tolerances.

    Require all declared bonds in both geometries. Extra inferred edges may be
    a repeatable cutoff artifact. A changed extra C-C edge is accepted ONLY
    when both separations exceed 1.25*(r_C+r_C), change <=0.05 A, the declared
    graph places the atoms two bonds apart, and every declared bond changes
    <=0.05 A. Other inferred-graph changes still fail. The released training workflow uses
    the frozen labels produced by this policy rather than reinterpreting them.
    """
    z = np.asarray(record["atomic_numbers"], dtype=int)
    xyz = np.asarray(record["positions"], dtype=float)
    if not np.array_equal(z, [a.GetAtomicNum() for a in source_mol.GetAtoms()]):
        raise ValueError("raw_element_order")
    if xyz.shape != (len(z), 3) or not np.isfinite(xyz).all():
        raise ValueError("raw_coordinates")
    reference = source_mol.GetConformer().GetPositions()
    x, y = xyz - xyz.mean(0), reference - reference.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    sign = np.eye(3)
    sign[-1, -1] = np.linalg.det(u @ vt)
    residual = np.linalg.norm(x @ (u @ sign @ vt) - y, axis=1)
    rmsd, maximum = float(np.sqrt(np.mean(residual ** 2))), float(residual.max())
    if rmsd > max_rmsd or maximum > max_displacement:
        raise ValueError("raw_coordinate_displacement")
    expected = Chem.GetAdjacencyMatrix(source_mol).astype(bool)
    ref_adj, raw_adj = adjacency_from_geometry(z, reference), adjacency_from_geometry(z, xyz)
    if np.any(expected & ~raw_adj):
        raise ValueError("declared_bonds_not_supported_by_raw_geometry")
    ref_dist = np.linalg.norm(reference[:, None] - reference[None, :], axis=-1)
    raw_dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    delta = np.abs(ref_dist - raw_dist)
    changed_edges = np.argwhere(np.triu(ref_adj != raw_adj, 1))
    radii = Chem.GetPeriodicTable()
    cutoff_artifacts = []
    for a, b in changed_edges:
        carbon_margin = 1.25 * (radii.GetRcovalent(6) + radii.GetRcovalent(6))
        common_neighbor = np.any(expected[a] & expected[b])
        if (z[a] != 6 or z[b] != 6 or expected[a, b] or not common_neighbor or
                min(ref_dist[a, b], raw_dist[a, b]) <= carbon_margin or delta[a, b] > 0.05 or
                delta[expected].max(initial=0) > 0.05):
            raise ValueError("geometry_inference_changed")
        cutoff_artifacts.append({"atoms": [int(a), int(b)], "reference_distance": float(ref_dist[a, b]),
                                 "raw_distance": float(raw_dist[a, b])})
    mol = Chem.Mol(source_mol)
    for i, point in enumerate(xyz):
        mol.GetConformer().SetAtomPosition(i, point.tolist())
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
    if smiles != Chem.MolToSmiles(Chem.RemoveHs(source_mol), isomericSmiles=True):
        raise ValueError("raw_stereochemistry_changed")
    return mol, {"alignment_rmsd": rmsd, "alignment_max_displacement": maximum,
                 "stable_extra_inferred_edges": int(np.triu(ref_adj & ~expected, 1).sum()),
                 "cutoff_crossing_artifacts": cutoff_artifacts,
                 "smiles": smiles}
