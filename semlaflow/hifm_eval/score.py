"""The eight final metrics of saved populations (CPU; the model is not loaded).

Native SemlaFlow metrics use the predicted bonds and formal charges: validity
and atom/molecule stability count every generated molecule, uniqueness the
molecules that give a SMILES. MMFF94 energy/atom averages the molecules MMFF94
can score, converged strain/atom the converged optimisations. Bond-length and
bond-angle W1 (against the prepared reference) are NA unless every generated
molecule is included. The counts behind every denominator are saved as coverage.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import time

import torch

from hifm_eval import kernels
from hifm_eval.midi import compute_midi_w1
from hifm_eval.prepare import load_prepared
from hifm_eval.protocol import METRICS, digest, evaluation_source, freeze, json_finite, read, sha, write


def metric_families(chunks, prepared, seed, notify):
    from semlaflow import scriptutil as util
    from semlaflow.models.fm import MolecularCFM, MolBuilder
    from semlaflow.util.metrics import Validity, AtomStability, MoleculeStability, Uniqueness
    util.disable_lib_stdout()
    vocab = util.build_vocab()
    decoder = argparse.Namespace(builder=MolBuilder(vocab, n_workers=1))
    mols = [m for c in chunks for m in MolecularCFM._generate_mols(decoder, c)]
    stabilities = [s for c in chunks for s in MolecularCFM._generate_stabilities(decoder, c)]
    decoder.builder.shutdown()
    if len(mols) != len(stabilities):
        raise ValueError('Native stability denominator mismatch')
    native, counts = {}, {}
    for key, metric, values in (('validity', Validity(), mols), ('uniqueness', Uniqueness(), mols),
            ('atom-stability', AtomStability(), stabilities), ('molecule-stability', MoleculeStability(), stabilities)):
        metric.update(values)
        native[key] = float(metric.compute())
        if key == 'uniqueness':
            counts.update(smiles_accepted=len(metric.valid_smiles), unique_smiles=len(set(metric.valid_smiles)))
        elif key == 'validity':
            counts['valid_molecules'] = int(metric.valid)
        elif key == 'atom-stability':
            counts['stable_atoms'] = int(metric.atom_stable)
        else:
            counts['stable_molecules'] = int(metric.mol_stable)
    native['coverage'] = dict(generated=len(mols), native_constructed=sum(m is not None for m in mols),
        stability_molecules=len(stabilities), stability_atoms=sum(map(len, stabilities)), **counts)
    yield 'native', json_finite(native)
    yield 'geometry', kernels.geometry_no_rmsd(mols, progress=notify)
    stats, coverage = kernels.accumulate_predictions(chunks, prepared['atom_numbers'], lambda n: notify('W1 '+str(n)))
    ref = prepared['references'][str(seed)]
    result = compute_midi_w1(stats, kernels.restore_stats(ref['stats']))
    complete = coverage['included'] == coverage['attempted']
    values = {m: float(result[m]) if complete else None for m in ('BondLengthsW1', 'BondAnglesW1')}
    values['coverage'] = dict(coverage, reference_attempted=ref['count'], reference_included=ref['stats']['n_mols'])
    yield 'midi', json_finite(values)


def score_seed(work):
    folder, seed, eval_dir = work
    from rdkit import rdBase
    torch.set_num_threads(1)
    folder = Path(folder)
    prepared, prepared_sha = load_prepared(eval_dir)
    saved = read(folder/'protocol.json')
    spec = saved['protocol']
    path = folder/f'samples_seed{seed}.pt'
    marker = read(path.with_suffix('.json'))
    if (not marker['_complete'] or marker['identity'] != dict(saved, generation_seed=seed)
            or saved['prepared_sha256'] != prepared_sha or spec['split'] != prepared['split']
            or spec['dataset'] != prepared['dataset'] or sha(path) != marker['sha256']):
        raise ValueError('Saved sample provenance differs: ' + str(path))
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload['identity'] != marker['identity'] or payload['seed'] != seed:
        raise ValueError('Sample payload identity differs')
    if not spec['smoke'] and payload['selection'] != prepared['generation_references'][str(seed)]:
        raise ValueError('Samples were not drawn from the prepared size/identity draw')
    kernels.validate_chunks(payload['chunks'], payload['selection']['lengths'], len(prepared['vocabulary']),
                            spec['n_molecules'])
    destination = folder/f'scores_seed{seed}.json'
    identity = dict(sample_sha256=marker['sha256'], reference_sha256=prepared['references'][str(seed)]['content_sha256'],
                    prepared_sha256=prepared_sha, protocol_sha256=digest(saved),
                    evaluation_source=evaluation_source(), rdkit_version=rdBase.rdkitVersion)
    if destination.exists():
        old = read(destination)
        if old.get('_complete') and old['identity'] == identity:
            return str(destination)
        raise ValueError('Existing scores have a different identity: ' + str(destination))
    started = time.monotonic()

    def notify(message):
        print(folder.relative_to(eval_dir).as_posix(), seed, message, flush=True)
    results = {}
    for family, value in metric_families(payload['chunks'], prepared, seed, notify):
        results[family] = value
        write(folder/f'partial_score_{seed}.json', dict(identity=identity, families=results))
    metrics = {k: v for family in results.values() for k, v in family.items() if k in METRICS}
    if set(metrics) != set(METRICS):
        raise ValueError('Incomplete metric set')
    freeze(destination, dict(_complete=True, identity=identity, metrics=metrics, families=results,
                             elapsed_seconds=time.monotonic() - started))
    (folder/f'partial_score_{seed}.json').unlink()
    return str(destination)


def generated_folders(eval_dir, smoke=False):
    root = Path(eval_dir)/('smoke' if smoke else 'models')
    return sorted(p.parent for p in root.glob('*/*/*/protocol.json'))


def score(eval_dir, workers=3, smoke=False):
    eval_dir = Path(eval_dir)
    load_prepared(eval_dir)
    work = []
    for folder in generated_folders(eval_dir, smoke):
        spec = read(folder/'protocol.json')['protocol']
        for seed in spec['generation_seeds']:
            if not (folder/f'samples_seed{seed}.json').exists():
                print('NOT GENERATED', folder.relative_to(eval_dir).as_posix(), 'seed', seed, flush=True)
            else:
                work.append((str(folder), seed, str(eval_dir)))
    if workers <= 1:
        done = [score_seed(w) for w in work]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            done = list(pool.map(score_seed, work))
    for path in done:
        print('SCORED', Path(path).relative_to(eval_dir).as_posix(), flush=True)
    return done
