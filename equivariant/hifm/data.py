# Modified from the original HI-FM implementation (Apache-2.0); see equivariant/LICENSE.
import torch
import jax
import jax.numpy as jnp
import numpy as np
import os
import urllib.request
import zipfile
import datasets
from typing import Dict
from functools import partial
from numpy.typing import ArrayLike
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from hifm.edm_qm9_metrics import (
    build_molecule as build_edm_qm9_molecule,
    full_molecule_smiles as edm_qm9_full_molecule_smiles,
    protocol_metadata as edm_qm9_protocol_metadata,
    validity_and_smiles as edm_qm9_validity_and_smiles,
)


class DataLoader(torch.utils.data.DataLoader):

    # This let's us use Torch dataloaders with JAX.

    def __init__(self, dataset: torch.utils.data.Dataset, batch_size: int, seed: int):
        generator = torch.Generator()
        generator.manual_seed(seed)
        super().__init__(
            dataset, batch_size=batch_size, shuffle=True, collate_fn=self.collate_fn,
            generator=generator
        )

    def collate_fn(self, batch):
        def map(x):
            if x.dtype == torch.bool:
                x = jnp.asarray(x, dtype=jnp.bool)
            else:
                x = jnp.asarray(x, dtype=jnp.float32)
            return x
        return jax.tree_util.tree_map(
            map,
            torch.utils.data.default_collate(batch),
        )

class HessianQM9(torch.utils.data.TensorDataset):

    # Bump whenever `format` changes the Hessian layout.
    HESSIAN_CACHE_VERSION = 'hess-layout-v2-direct-reshape'

    def __init__(self, dir: str):

        '''
        Args:
            dir (str): dataset directory
        '''

        # Paths
        url = 'https://figshare.com/ndownloader/files/49271011'
        out_dir = os.path.join(dir, 'hessian_qm9')
        out_zip = os.path.join(out_dir, "dataset.zip")
        save_file = os.path.join(out_dir, 'hessian_qm9.tensors')
        os.makedirs(out_dir, exist_ok=True)

        # If dataset already processed.
        #
        # The cache carries a LAYOUT VERSION. A cache written with a different
        # Hessian layout is structurally identical, so without this stamp it
        # would load silently with wrong eigenvectors. Bump
        # HESSIAN_CACHE_VERSION whenever `format` changes how the Hessian is
        # laid out.
        ver_file = save_file + '.version'
        if os.path.exists(save_file):
            have = None
            if os.path.exists(ver_file):
                with open(ver_file) as _f:
                    have = _f.read().strip()
            if have != self.HESSIAN_CACHE_VERSION:
                raise RuntimeError(
                    "Hessian cache %s has layout version %r but this code "
                    "expects %r and would train on wrong eigenvectors. Move "
                    "it aside and let it rebuild:\n  mv %s %s.stale"
                    % (save_file, have, self.HESSIAN_CACHE_VERSION,
                       save_file, save_file))
            tensors = torch.load(save_file, map_location='cpu')
            super().__init__(*tensors)
            return
        
        # Download zip
        if not os.path.exists(out_zip):
            print('Downloading zip...')
            urllib.request.urlretrieve(url, out_zip)
        print('Zip downloaded....')

        # Extract zip file
        dirs = [
            os.path.join(out_dir, d) for d in os.listdir(out_dir) 
            if os.path.isdir(os.path.join(out_dir, d))
        ]
        if len(dirs) == 0:
            print('Extracting zip...')
            with zipfile.ZipFile(out_zip, 'r') as zf:
                zf.extractall(out_dir)
        print('Zip extracted...')
        
        # Get extracted directory name
        dirs = [
            os.path.join(out_dir, d) for d in os.listdir(out_dir) 
            if os.path.isdir(os.path.join(out_dir, d))
        ]
        assert len(dirs) == 1
        ext_dir = dirs[0]

        # Load dataset, compute max number of atoms per molecule
        dataset = datasets.load_from_disk(ext_dir)['vacuum']
        n_max = max([len(seq) for seq in dataset['atomic_numbers']])
        dataset = dataset.map(
            partial(self.format, n_max), 
            remove_columns=dataset.column_names, 
            desc='Formatting dataset...',
            load_from_cache_file=False,  # force re-run; never reuse a Hugging Face map cache
        )

        # Save as tensor dataset
        print('Saving as tensor dataset...')
        dataset = dataset.with_format('numpy')
        tensors = (
            torch.tensor(dataset['positions'][:]),
            torch.tensor(dataset['atoms'][:]),
            torch.tensor(dataset['eigvals'][:]),
            torch.tensor(dataset['eigvecs'][:]),
            torch.tensor(dataset['mask'][:])
        )
        torch.save(tensors, save_file)
        with open(ver_file, 'w') as _f:
            _f.write(self.HESSIAN_CACHE_VERSION)
        super().__init__(*tensors)

    def format(self, n_max: int, sample: Dict) -> Dict:

        # Atom types and padding
        atomic_numbers = sample['atomic_numbers'] # (n_atoms,)
        n_atoms = len(atomic_numbers)
        n_pad = n_max - n_atoms
        mask = np.pad(np.ones(n_atoms), (0, n_pad)).astype(bool)

        # One-hot encoding
        idx = {n: i for i, n in enumerate([1, 6, 7, 8, 9])} # H,C,N,O,F
        idx = [idx[n] for n in atomic_numbers]
        h = np.eye(5)[idx] # (n_atoms, 5)
        h = np.pad(h, ((0, n_pad), (0, 0))) # (n_max, 5)

        # Positions
        x = np.array(sample['positions']) # (n_atoms, 3)
        x -= x.mean(axis=0)
        x = np.pad(x, ((0, n_pad), (0, 0))) # (n_max, 3)

        # Hessian
        # Raw shape is (n_atoms, 3, n_atoms, 3). Pad the n_atoms axes (0 and 2),
        # then reshape directly (atom-major) without a transpose; a direct
        # flatten gives the molecular Hessian with ~6 SE(3) zero modes.
        H = np.array(sample['hessian']) # (n_atoms, 3, n_atoms, 3)
        H = np.pad(H, ((0, n_pad), (0, 0), (0, n_pad), (0, 0))) # (n_max, 3, n_max, 3)
        H = H.reshape(3 * n_max, 3 * n_max)
        H = 0.5 * (H + H.T)  # symmetrize

        # PSD and normalization
        eigvals, eigvecs = np.linalg.eigh(H)
        # max_eigval = eigvals.max()
        # eigvals = eigvals / max_eigval
        # eigvals = np.clip(eigvals, 0.0, None)
        # H = eigvecs @ np.diag(eigvals) @ eigvecs.T

        return dict(
            positions=x,
            atoms=h,
            eigvals=eigvals,
            eigvecs=eigvecs,
            mask=mask
        )
    
    def smiles(self, x, h, m):
        """
        x: (n_max, 3) positions
        h: (n_max, 5) one-hot atom types [H,C,N,O,F]
        m: (n_max,) bool mask of real atoms

        Returns:
            smi (str): SMILES string ('' if invalid)
        """

        # Unmask and basic guards
        x = np.asarray(x)[np.asarray(m, dtype=bool)]
        h = np.asarray(h)[np.asarray(m, dtype=bool)]
        if x.shape[0] == 0:
            return ""  # nothing to do

        # Atomic numbers (explicit Hs included)
        Z = np.array([1, 6, 7, 8, 9], dtype=int)[h.argmax(axis=1)]

        # Build molecule with NO implicit hydrogens (since we generate H explicitly)
        rw = Chem.RWMol()
        for z in Z:
            a = Chem.Atom(int(z))
            a.SetNoImplicit(True)           # <- critical with explicit Hs
            rw.AddAtom(a)
        mol = rw.GetMol()

        # Add 3D conformer
        conf = Chem.Conformer(len(Z))
        conf.Set3D(True)                    # <- required for DetermineBonds
        for i, (x0, x1, x2) in enumerate(x):
            conf.SetAtomPosition(i, (float(x0), float(x1), float(x2)))
        mol.AddConformer(conf, assignId=True)

        # Robust bond perception: avoid Hueckel for noisy coords, fall back to connectivity
        try:
            # one-shot (connectivity + bond orders); less brittle without Hueckel
            rdDetermineBonds.DetermineBonds(mol, useHueckel=False)
        except Exception:
            try:
                # fall back: just distance-based connectivity (single bonds)
                # tweak covFactor if you find under/over-connection (1.2–1.35 typical)
                rdDetermineBonds.DetermineConnectivity(mol, useHueckel=False, covFactor=1.25, useVdw=True)
                # (optionally) try to refine bond orders; wrap in try to avoid crashing
                try:
                    rdDetermineBonds.DetermineBondOrders(mol)
                except Exception:
                    pass
            except Exception:
                return ""  # bond perception totally failed → invalid

        # Sanitize safely
        err = Chem.SanitizeMol(mol, catchErrors=True)
        if err != Chem.SanitizeFlags.SANITIZE_NONE:
            # Retry without fragile steps like kekulization/aromaticity
            try:
                bad = (Chem.SanitizeFlags.SANITIZE_KEKULIZE |
                    Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
                Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ bad)
            except Exception:
                return ""  # invalid → no crash

        # Stereo/chirality from 3D
        Chem.AssignAtomChiralTagsFromStructure(mol, replaceExistingTags=True)
        Chem.AssignStereochemistry(mol, force=True, cleanIt=True)

        # Finally, to SMILES (gracefully degrade if isomeric form fails)
        try:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception:
            try:
                return Chem.MolToSmiles(mol, isomericSmiles=False)
            except Exception:
                return ""

    def edm_smiles(self, x, h, m):
        """Training-reference SMILES under the pinned original EDM protocol."""
        mask = np.asarray(m, dtype=bool)
        x = np.asarray(x)[mask]
        h = np.asarray(h)[mask]
        if x.shape[0] == 0:
            return ""
        z = np.array([1, 6, 7, 8, 9], dtype=int)[h.argmax(axis=1)]
        mol, _ = build_edm_qm9_molecule(x, z)
        smi = edm_qm9_full_molecule_smiles(mol)
        return smi if smi is not None else ""

    def compute_metrics(
        self,
        x_batch,
        h_batch,
        m_batch,
        schemes=("edm_table", "hueckel", "connectivity", "geom_table"),
        eval_energy: bool = True,
        largest_fragment_for_smiles: bool = True,
        return_per_mol: bool = False,
        train_smiles=None,
        diagnostics: bool = False,
    ):
        """
        Compute molecule metrics under one or more bond-perception schemes.

        schemes:
          - "edm_table": pinned port of the original EDM QM9 metric, including
                         its implicit-H and full-molecule sanitization semantics
          - "hueckel": RDKit DetermineBonds(useHueckel=True) (SemlaFlow-style, strict)
          - "connectivity": RDKit DetermineConnectivity(+optional DetermineBondOrders), more forgiving
          - "geom_table": local geometry table. It is close to EDM,
                          but retained under a different name because it disables
                          implicit H and used C-N triple=115 pm.
        """
        from rdkit.Chem import AllChem

        # --- arrays ---
        x_batch = np.asarray(x_batch)
        h_batch = np.asarray(h_batch)
        m_batch = np.asarray(m_batch).astype(bool)
        B = x_batch.shape[0]

        Z_LUT = np.array([1, 6, 7, 8, 9], dtype=int)  # H C N O F
        ALLOWED_VALENCE = {1: (1,), 6: (4,), 7: (3,), 8: (2,), 9: (1,)}
        VAL_TOL = 1e-3
        n_mols = int((m_batch.sum(axis=1) > 0).sum())

        # --- geom-table resources (pm) ---
        COV_RAD = {1: 31, 6: 76, 7: 71, 8: 66, 9: 57}  # Pauling-ish covalent radii, pm
        # Hand-crafted common thresholds (pm). Fallback uses covalent-radii sums (below).
        B1 = {  # single
            (1,1): 74, (1,6): 109, (1,7): 101, (1,8): 96, (1,9): 92,
            (6,6): 154, (6,7): 147, (6,8): 143, (6,9): 135,
            (7,7): 145, (7,8): 140, (7,9): 136,
            (8,8): 148, (8,9): 142,
            (9,9): 142,
        }
        B2 = {  # double (only for C/N/O pairs)
            (6,6): 134, (6,7): 129, (6,8): 120,
            (7,7): 125, (7,8): 121,
            (8,8): 121,
        }
        B3 = {  # triple (common ones)
            (6,6): 120, (6,7): 115, (6,8): 113,
            (7,7): 110,
        }
        M1, M2, M3 = 10.0, 5.0, 3.0  # margins (pm), as used in many geometry tables

        def _pair_key(a, b):
            return (a, b) if a <= b else (b, a)

        def _fallback_thresholds(a, b):
            """Fallback pm thresholds from covalent radii."""
            base = COV_RAD[a] + COV_RAD[b]
            # Only allow multi-bonds for heavy {C,N,O} pairs (avoid nonsense with F/H).
            if a in (6,7,8) and b in (6,7,8):
                b1 = base
                b2 = 0.93 * base
                b3 = 0.86 * base
            else:
                b1, b2, b3 = base, None, None
            return b1, b2, b3

        # --- diagnostics accumulators ---
        if diagnostics:
            flags = Chem.SanitizeFlags
            fail_counts = {k: 0 for k in [
                "KEKULIZE", "FINDRADICALS", "SETAROMATICITY", "SYMMRINGS",
                "ADJUSTHS", "CLEANUP", "PROPERTIES"
            ]}
            clash_pairs = 0
            total_pairs = 0
            H_far = 0
            H_total = 0
            heavy_nn_list = []

        # --- helpers shared by all schemes ---
        def _build_base_mol(X, onehot):
            Z = Z_LUT[onehot.argmax(axis=1)]
            rw = Chem.RWMol()
            for z in Z:
                a = Chem.Atom(int(z)); a.SetNoImplicit(True)
                rw.AddAtom(a)
            mol = rw.GetMol()
            conf = Chem.Conformer(len(Z))
            conf.Set3D(True)
            for i, (x0, x1, x2) in enumerate(X):
                conf.SetAtomPosition(i, (float(x0), float(x1), float(x2)))
            mol.AddConformer(conf, assignId=True)
            return mol, Z

        def _infer_bonds_rdkit(mol, scheme: str):
            try:
                if scheme == "hueckel":
                    rdDetermineBonds.DetermineBonds(mol, useHueckel=True, allowChargedFragments=True)
                elif scheme == "connectivity":
                    rdDetermineBonds.DetermineConnectivity(mol, useHueckel=False, covFactor=1.25, useVdw=True)
                    try: rdDetermineBonds.DetermineBondOrders(mol)
                    except Exception: pass
                else:
                    raise ValueError
                return True
            except Exception:
                return False

        def _sanitize(mol):
            err = Chem.SanitizeMol(mol, catchErrors=True)
            if err == Chem.SanitizeFlags.SANITIZE_NONE:
                return True, mol, err
            try:
                bad = (Chem.SanitizeFlags.SANITIZE_KEKULIZE |
                       Chem.SanitizeFlags.SANITIZE_SETAROMATICITY |
                       Chem.SanitizeFlags.SANITIZE_SYMMRINGS |
                       Chem.SanitizeFlags.SANITIZE_FINDRADICALS)
                Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ bad)
                try: Chem.SetAromaticity(mol)
                except Exception: pass
            except Exception:
                pass
            return False, mol, err

        def _largest_fragment(mol):
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
            if not frags: return mol
            mm = max(frags, key=lambda m: m.GetNumAtoms())
            try: Chem.SanitizeMol(mm)
            except Exception: pass
            return mm

        def _smiles(mol):
            m = _largest_fragment(mol) if largest_fragment_for_smiles else mol
            try:
                return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
            except Exception:
                try: return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                except Exception: return ""

        def _mmff(mol):
            try:
                props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
                if props is None: return None, None
                ff = AllChem.MMFFGetMoleculeForceField(mol, props)
                if ff is None: return None, None
                e0 = float(ff.CalcEnergy())
                mol_opt = Chem.Mol(mol)
                try:
                    AllChem.MMFFOptimizeMolecule(mol_opt, mmffVariant="MMFF94", maxIters=200)
                    ff_opt = AllChem.MMFFGetMoleculeForceField(mol_opt, props)
                    e_opt = float(ff_opt.CalcEnergy()) if ff_opt is not None else e0
                except Exception:
                    e_opt = e0
                n = max(1, mol.GetNumAtoms())
                return e0 / n, (e0 - e_opt) / n
            except Exception:
                return None, None

        # --- geom_table: assign bonds from distances (pm) and return RWMol, valence sums ---
        def _geom_table_build(mol_base, Z, X):
            rw = Chem.RWMol(mol_base)  # copy with atoms & conformer
            n = len(Z)
            order_sum = np.zeros(n, dtype=float)

            # pairwise distances in pm
            D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1) * 100.0

            for i in range(n):
                zi = int(Z[i])
                for j in range(i + 1, n):
                    zj = int(Z[j])
                    key = _pair_key(zi, zj)

                    # thresholds
                    b1 = B1.get(key)
                    b2 = B2.get(key)
                    b3 = B3.get(key)
                    if b1 is None:
                        fb1, fb2, fb3 = _fallback_thresholds(zi, zj)
                        b1 = fb1 if fb1 is not None else 1e9
                        b2 = fb2
                        b3 = fb3

                    dij = D[i, j]
                    order = 0
                    if dij < b1 + M1:
                        order = 1
                        if (b2 is not None) and (dij < b2 + M2):
                            order = 2
                            if (b3 is not None) and (dij < b3 + M3):
                                order = 3

                    if order > 0:
                        if order == 1:
                            rw.AddBond(i, j, Chem.BondType.SINGLE)
                        elif order == 2:
                            rw.AddBond(i, j, Chem.BondType.DOUBLE)
                        else:
                            rw.AddBond(i, j, Chem.BondType.TRIPLE)
                        order_sum[i] += order
                        order_sum[j] += order

            mol = rw.GetMol()
            return mol, order_sum  # bond orders (integers) for stability check

        # --- per-scheme storage ---
        scheme_data = {}
        for scheme in schemes:
            scheme_data[scheme] = dict(
                total_atoms=0, stable_atoms=0, mol_stable=0,
                valid=0, smiles=[]
            )
            if return_per_mol:
                scheme_data[scheme]["per_molecule"] = []
            if eval_energy:
                scheme_data[scheme]["energies_pa"] = []
                scheme_data[scheme]["strains_pa"] = []

        # --- main loop ---
        for b in range(B):
            mask = m_batch[b]
            X = x_batch[b][mask]
            Hhot = h_batch[b][mask]
            if X.shape[0] == 0:
                continue

            # diagnostics on geometry (scheme-independent)
            if diagnostics:
                Z_dbg = Z_LUT[Hhot.argmax(-1)]
                n = len(Z_dbg)
                if n > 1:
                    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
                    iu = np.triu_indices(n, 1)
                    Dij = D[iu]
                    clash_pairs += np.sum(Dij < 0.6)
                    total_pairs += Dij.size
                    heavy_idx = np.where(Z_dbg != 1)[0]
                    if len(heavy_idx) > 1:
                        Dh = D[np.ix_(heavy_idx, heavy_idx)]
                        Dh[Dh == 0] = 1e9
                        heavy_nn_list.append(np.min(Dh, axis=1))
                    H_idx = np.where(Z_dbg == 1)[0]
                    H_total += len(H_idx)
                    for i in H_idx:
                        if len(heavy_idx) and np.min(D[i, heavy_idx]) > 1.3:
                            H_far += 1

            base_mol, Z = _build_base_mol(X, Hhot)

            for scheme in schemes:
                sd = scheme_data[scheme]
                smi = None

                if scheme in ("hueckel", "connectivity"):
                    mol = Chem.Mol(base_mol)
                    # EDM assigns bonds from a geometric lookup table, which
                    # cannot fail, so it has no notion of "perception failed".
                    # RDKit's DetermineBonds CAN fail, and the failure leaves a
                    # bond-free graph that sanitises cleanly -- e.g. two carbons
                    # become [C-4].[C-4]. Reconstruction failed, so the
                    # molecule is not valid.
                    perceived = _infer_bonds_rdkit(mol, scheme)
                    is_valid, mol_san, err_flags = _sanitize(mol)
                    is_valid = is_valid and perceived

                    # stability from RDKit bond orders (post-perception)
                    n_atoms = mol_san.GetNumAtoms()
                    n_stable = 0
                    for i in range(n_atoms):
                        zi = int(Z[i])
                        s = 0.0
                        for bd in mol_san.GetAtomWithIdx(i).GetBonds():
                            s += float(bd.GetBondTypeAsDouble())
                        allowed = ALLOWED_VALENCE.get(zi, ())
                        if any(abs(s - v) <= VAL_TOL for v in allowed):
                            n_stable += 1
                    all_stable = (n_stable == n_atoms)

                elif scheme == "geom_table":
                    # build bonds purely from distances; compute stability from *integer* orders
                    mol_geom, order_sum = _geom_table_build(base_mol, Z, X)
                    # stability (EquiFM-style): compare integer order sums to allowed valences
                    n_atoms = len(order_sum)
                    n_stable = 0
                    for i in range(n_atoms):
                        zi = int(Z[i])
                        allowed = ALLOWED_VALENCE.get(zi, ())
                        if any(abs(order_sum[i] - v) <= VAL_TOL for v in allowed):
                            n_stable += 1
                    all_stable = (n_stable == n_atoms)
                    # validity under RDKit after adding these bonds (optional sanity)
                    is_valid, mol_san, err_flags = _sanitize(mol_geom)
                elif scheme == "edm_table":
                    # Exact original EDM-QM9 reconstruction. This must not reuse
                    # base_mol: that molecule has SetNoImplicit(True), whereas
                    # EDM leaves normal RDKit implicit-H behaviour enabled.
                    mol_san, order_sum = build_edm_qm9_molecule(X, Z)
                    n_atoms = len(order_sum)
                    n_stable = 0
                    for i in range(n_atoms):
                        allowed = ALLOWED_VALENCE.get(int(Z[i]), ())
                        if any(abs(order_sum[i] - v) <= VAL_TOL for v in allowed):
                            n_stable += 1
                    all_stable = (n_stable == n_atoms)
                    is_valid, smi = edm_qm9_validity_and_smiles(mol_san)
                    err_flags = Chem.SanitizeFlags.SANITIZE_NONE
                    if not is_valid:
                        # Diagnostics only: probe a copy without changing the
                        # EDM validity decision above.
                        try:
                            err_flags = Chem.SanitizeMol(
                                Chem.Mol(mol_san), catchErrors=True)
                        except Exception:
                            pass
                else:
                    raise ValueError(f"Unknown scheme: {scheme}")

                # accumulate
                sd["total_atoms"] += n_atoms
                sd["stable_atoms"] += n_stable
                sd["mol_stable"]   += int(all_stable)

                epa = spa = None
                if is_valid:
                    sd["valid"] += 1
                    if scheme != "edm_table":
                        smi = _smiles(mol_san)
                    if scheme == "edm_table" or smi:
                        sd["smiles"].append(smi)
                    if eval_energy:
                        epa, spa = _mmff(mol_san)
                        if epa is not None: sd["energies_pa"].append(epa)
                        if spa is not None: sd["strains_pa"].append(spa)

                if return_per_mol:
                    # energy/strain are kept per molecule as well as in the flat
                    # lists, so downstream analyses can stratify them by size --
                    # the flat lists carry no molecule index.
                    sd.setdefault("per_molecule", []).append({
                        "n_atoms": int(n_atoms),
                        "atom_stable_frac": float(n_stable) / max(1, n_atoms),
                        "molecule_stable": bool(all_stable),
                        "valid": bool(is_valid),
                        "smiles": smi if is_valid else "",
                        "energy_pa": None if epa is None else float(epa),
                        "strain_pa": None if spa is None else float(spa),
                    })

                if diagnostics and (not is_valid) and int(err_flags) != 0:
                    if (int(err_flags) & int(Chem.SanitizeFlags.SANITIZE_KEKULIZE)):       fail_counts["KEKULIZE"] += 1
                    if (int(err_flags) & int(Chem.SanitizeFlags.SANITIZE_FINDRADICALS)):   fail_counts["FINDRADICALS"] += 1
                    if (int(err_flags) & int(Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)): fail_counts["SETAROMATICITY"] += 1
                    if (int(err_flags) & int(Chem.SanitizeFlags.SANITIZE_SYMMRINGS)):      fail_counts["SYMMRINGS"] += 1
                    if (int(err_flags) & int(Chem.SanitizeFlags.SANITIZE_ADJUSTHS)):       fail_counts["ADJUSTHS"] += 1
                    if (int(err_flags) & int(Chem.SanitizeFlags.SANITIZE_CLEANUP)):        fail_counts["CLEANUP"] += 1
                    if (int(err_flags) & int(Chem.SanitizeFlags.SANITIZE_PROPERTIES)):     fail_counts["PROPERTIES"] += 1

        # --- aggregate ---
        def _finalise(sd, scheme_name):
            atom_stab = float(sd["stable_atoms"]) / max(1, sd["total_atoms"])
            mol_stab  = float(sd["mol_stable"])  / max(1, n_mols)
            validity  = float(sd["valid"])       / max(1, n_mols)
            n_unique_valid = len(set(sd["smiles"]))
            uniq_valid = float(n_unique_valid) / max(1, len(sd["smiles"]))
            out = {
                "n_molecules": n_mols,
                "atom_stability": atom_stab,
                "molecule_stability": mol_stab,
                "validity": validity,
                "uniqueness_valid": uniq_valid,
                # EDM Table 2 reports this unconditional product/ratio, not
                # uniqueness conditional on already-valid molecules.
                "valid_and_unique": float(n_unique_valid) / max(1, n_mols),
            }
            scheme_train_smiles = train_smiles
            if isinstance(train_smiles, dict):
                scheme_train_smiles = train_smiles.get(scheme_name)
            if scheme_train_smiles is not None:
                uniq_set = set(sd["smiles"])
                novelty = float(len([
                    s for s in uniq_set if s not in scheme_train_smiles
                ])) / max(1, len(uniq_set))
                out["novelty_valid_unique"] = novelty
            if eval_energy:
                e_list = sd.get("energies_pa", [])
                s_list = sd.get("strains_pa", [])
                # A single MMFF blow-up (clashing atoms -> ~1e22 kcal/mol) makes
                # the raw mean meaningless. Drop the divergent entries from the
                # MEAN and record how many there were, as the GEOM-Drugs
                # evaluator does. Medians are robust and stay unfiltered.
                OVF = 1e6

                def _mean_clean(v):
                    keep = [z for z in v if np.isfinite(z) and abs(z) < OVF]
                    return float(np.mean(keep)) if keep else np.nan

                out.update({
                    # MMFF is attempted only after the selected reconstruction
                    # protocol declares a molecule valid.  The median therefore
                    # describes that conditional subset, not all generated
                    # molecules.  Keep the denominator and success rate beside
                    # the value so a high-quality-looking median cannot hide
                    # low force-field coverage.
                    "energy_strain_conditioning": "valid_only",
                    "energy_strain_graph": scheme_name,
                    "n_energy_evaluated": int(len(e_list)),
                    "n_strain_evaluated": int(len(s_list)),
                    "energy_coverage_all": float(len(e_list)) / max(1, n_mols),
                    "strain_coverage_all": float(len(s_list)) / max(1, n_mols),
                    "energy_coverage_valid": (
                        float(len(e_list)) / max(1, sd["valid"])),
                    "strain_coverage_valid": (
                        float(len(s_list)) / max(1, sd["valid"])),
                    "energy_per_atom_mean": _mean_clean(e_list) if len(e_list) else np.nan,
                    "energy_per_atom_median": float(np.median(e_list)) if len(e_list) else np.nan,
                    "energy_per_atom_outliers": int(sum(
                        1 for z in e_list if not np.isfinite(z) or abs(z) >= OVF)),
                    "strain_per_atom_mean": _mean_clean(s_list) if len(s_list) else np.nan,
                    "strain_per_atom_median": float(np.median(s_list)) if len(s_list) else np.nan,
                    "strain_per_atom_outliers": int(sum(
                        1 for z in s_list if not np.isfinite(z) or abs(z) >= OVF)),
                })
            if return_per_mol:
                out["per_molecule"] = sd["per_molecule"]
            return out

        if len(schemes) == 1:
            single = _finalise(scheme_data[schemes[0]], schemes[0])
            if schemes[0] == "edm_table":
                single["metric_protocol"] = edm_qm9_protocol_metadata()
            return single

        result = {"n_molecules": n_mols, "schemes": {
            k: _finalise(v, k) for k, v in scheme_data.items()
        }}
        if "edm_table" in schemes:
            result["metric_protocols"] = {
                "edm_table": edm_qm9_protocol_metadata(),
            }
        if diagnostics:
            result["diagnostics"] = {
                "sanitize_fail_counts": fail_counts,
                "frac_pairs_lt_0p6": (clash_pairs / max(1, total_pairs)) if total_pairs else 0.0,
                "H_no_heavy_within_1p3A": (H_far / max(1, H_total)) if H_total else 0.0,
                "heavy_nn_median": float(np.median(np.concatenate(heavy_nn_list))) if len(heavy_nn_list) else 0.0,
            }
        return result
