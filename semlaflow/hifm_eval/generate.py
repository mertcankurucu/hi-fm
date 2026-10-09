"""Unconditional generation from a completed checkpoint for a prepared split (GPU)."""
import argparse
import multiprocessing
import os
from pathlib import Path
import time

import torch

from hifm_eval import checkpoints, kernels
from hifm_eval.prepare import load_prepared
from hifm_eval.protocol import FRACTIONS, PAPER_UPDATES, SAMPLING, cohort_match, freeze, protocol, read, sha

# Prior noise is drawn inside the data-loader workers, so their number is part of the protocol.
NUM_WORKERS = SAMPLING['num_workers']


def model_folder(eval_dir, fraction, arm, seed, weights, smoke=False):
    return Path(eval_dir)/('smoke' if smoke else 'models')/fraction/f'{arm}_s{seed}'/weights


def build_dm(prepared, manifest, vocab, hparams, count, seed):
    split = prepared['split']
    if prepared['dataset'] == 'qm9':
        from semlaflow import scriptutil as util
        from semlaflow.data.hessian_qm9 import HessianQM9DM, HessianQM9Dataset
        from semlaflow.train_qm9 import interpolant
        selected = HessianQM9Dataset(manifest, split, vocab=vocab, load_hessian=False,
                    augment_rotation=False, verify_pack=False).sample(count, replacement=True)
        cfg = argparse.Namespace(coordinate_path='linear', coord_noise_std_dev=0., optimal_transport='none')
        dm = HessianQM9DM(None, None, selected, 8192,
                test_interpolant=interpolant(vocab, cfg, training=False),
                bucket_limits=util.QM9_BUCKET_LIMITS, bucket_cost_scale='linear', num_workers=NUM_WORKERS)
        identity = dict(rows=selected.rows.tolist(), lengths=selected.lengths.tolist())
        return dm, identity, selected.close
    from semlaflow import evaluate as native
    args = argparse.Namespace(dataset='geom-drugs', data_format='az-hdf5', dataset_split=split,
        data_path=prepared['split_audit']['data_path'], manifest_path=manifest, az_sampling_unit='molecule',
        az_charge_column=1, az_assume_neutral_charges=False, n_molecules=count, batch_cost=8192,
        bucket_cost_scale='linear', seed=seed, num_workers=NUM_WORKERS)
    dm = native.build_dm(args, hparams, vocab)
    selected = dm.test_dataset
    identity = dict(indices=selected.indices.tolist(), molecule_ids=selected.molecule_ids.tolist(),
                    lengths=selected.lengths.tolist())
    return dm, identity, selected.dataset.close


def generate(eval_dir, fraction, checkpoint, weights, updates=None, smoke=False, device='cuda'):
    import lightning as L
    from semlaflow import scriptutil as util
    from geom_core.protocol import lock
    prepared, prepared_sha = load_prepared(eval_dir)
    dataset = prepared['dataset']
    if fraction not in FRACTIONS or fraction not in prepared['manifests']:
        raise ValueError(f'Fraction {fraction!r} was not prepared in {eval_dir}')
    entry = prepared['manifests'][fraction]
    if sha(entry['path']) != entry['file_sha256']:
        raise ValueError('Prepared manifest file changed: ' + entry['path'])
    updates = PAPER_UPDATES[dataset] if updates is None else updates
    info = checkpoints.inspect(checkpoint, dataset, updates, allow_smoke=smoke)
    # Released checkpoints record the cluster manifests; a locally prepared one must have the same membership.
    cohort = cohort_match(dataset, fraction, info['manifest_sha256'], entry)
    if cohort is None:
        raise ValueError(f'Checkpoint was trained on a different manifest than the prepared {fraction} manifest')
    if NUM_WORKERS and multiprocessing.get_start_method() != 'fork':
        raise RuntimeError('Generation uses fork-started data-loader workers; run it on Linux')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Generation requires a GPU (use run.py --gpu N)')
    spec = protocol(dataset, prepared['split'], weights, smoke)
    identity = dict(protocol=spec, prepared_sha256=prepared_sha, fraction=fraction, model=info, cohort=cohort)
    folder = model_folder(eval_dir, fraction, info['arm'], info['training_seed'], weights, smoke)
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    util.disable_lib_stdout()
    with lock(folder):
        freeze(folder/'protocol.json', identity)
        model, vocab = checkpoints.load_model(checkpoint, weights, device)
        count = spec['n_molecules']
        for seed in spec['generation_seeds']:
            path = folder/f'samples_seed{seed}.pt'
            marker = path.with_suffix('.json')
            expected = dict(identity, generation_seed=seed)
            if marker.exists():
                old = read(marker)
                if not old['_complete'] or old['identity'] != expected or sha(path) != old['sha256']:
                    raise ValueError('Committed samples changed: ' + str(path))
                continue
            if path.exists():
                raise FileExistsError('Uncommitted sample file exists; inspect it before retrying: ' + str(path))
            started = time.monotonic()
            L.seed_everything(seed, workers=True)
            dm, selection, close = build_dm(prepared, entry['path'], vocab, model.hparams, count, seed)
            if not smoke and selection != prepared['generation_references'][str(seed)]:
                raise ValueError('Generation selected different sizes/identities than the prepared draw')
            chunks = []
            try:
                with torch.inference_mode():
                    for batch in dm.test_dataloader():
                        prior = {k: v.to(device) for k, v in batch[0].items()}
                        generated = model._generate(prior, 100, 'log')
                        chunks.append({k: v.cpu() for k, v in generated.items()})
            finally:
                close()
            kernels.validate_chunks(chunks, selection['lengths'], vocab.size, count)
            tmp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
            with tmp.open('xb') as handle:
                torch.save(dict(seed=seed, selection=selection, chunks=chunks, identity=expected), handle)
                handle.flush(); os.fsync(handle.fileno())
            os.replace(tmp, path)
            freeze(marker, dict(_complete=True, identity=expected, sha256=sha(path),
                                elapsed_seconds=time.monotonic() - started))
            print('GENERATED', dataset, prepared['split'], weights, fraction, info['arm'],
                  info['training_seed'], 'seed', seed, count, flush=True)
    return folder
