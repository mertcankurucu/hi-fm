"""Tables for one prepared dataset split and one weight choice.

Hessian-QM9: generation replicates are averaged within each training seed;
the table reports the mean and SAMPLE SD (ddof=1) across training-seed means.
Hessian-GEOM: one training seed; the table reports the mean and POPULATION SD
(ddof=0) across the generation replicates. Any missing value gives NA.
"""
import csv
import io
from pathlib import Path

from hifm_eval.generate import model_folder
from hifm_eval.prepare import load_prepared
from hifm_eval.protocol import (ARMS, DATASET_NAMES, FRACTIONS, LABELS, METRICS, PAPER_EPOCH_HOMOTOPY_UPDATES,
                                PAPER_RDKIT, PAPER_TRAINING_SEEDS, PAPER_UPDATES, UNITS, aggregate_values,
                                digest, protocol, read, sha, write, write_text)

CONVENTIONS = {
    "qm9": "mean and sample SD (ddof=1) across training-seed means; each seed averages its generation replicates",
    "geom": "mean and population SD (ddof=0) across generation replicates of one training seed",
}


def csv_text(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    return out.getvalue()


def flat_values(value, prefix=''):
    for key, item in value.items():
        name = prefix + '/' + key if prefix else key
        if isinstance(item, dict):
            yield from flat_values(item, name)
        else:
            yield name, item


def load_models(eval_dir, prepared, prepared_sha, weights):
    """Every committed model of this split and weight choice, fully checked."""
    dataset, split = prepared['dataset'], prepared['split']
    spec = protocol(dataset, split, weights)
    models = []
    for path in sorted((Path(eval_dir)/'models').glob(f'*/*/{weights}/protocol.json')):
        folder = path.parent
        saved = read(path)
        info = saved['model']
        if (saved['protocol'] != spec or saved['prepared_sha256'] != prepared_sha
                or folder != model_folder(eval_dir, saved['fraction'], info['arm'], info['training_seed'], weights)):
            raise ValueError('Different split/weights/preparation in ' + str(folder))
        replicates = []
        for seed in spec['generation_seeds']:
            marker, scores = folder/f'samples_seed{seed}.json', folder/f'scores_seed{seed}.json'
            if not marker.exists() or not scores.exists():
                raise ValueError(f'Missing generation seed {seed} in {folder}; no partial averages')
            marker, result = read(marker), read(scores)
            identity = result['identity']
            if (not marker['_complete'] or marker['identity'] != dict(saved, generation_seed=seed)
                    or not result['_complete'] or identity['sample_sha256'] != marker['sha256']
                    or identity['reference_sha256'] != prepared['references'][str(seed)]['content_sha256']
                    or identity['prepared_sha256'] != prepared_sha or identity['protocol_sha256'] != digest(saved)
                    or set(result['metrics']) != set(METRICS)):
                raise ValueError(f'Changed or incomplete replicate {seed} in {folder}')
            replicates.append(dict(seed=seed, result=result, path=folder/f'scores_seed{seed}.json'))
        models.append(dict(fraction=saved['fraction'], arm=info['arm'], seed=info['training_seed'],
                           model=info, replicates=replicates))
    if not models:
        raise ValueError(f'No scored {weights} models in {eval_dir}')
    return models


def summarize(dataset, models, allow_partial_grid=False, keys=None):
    """Average replicates within a seed first; every cell needs the same complete set of seeds."""
    groups = {}
    for m in models:
        groups.setdefault((m['fraction'], m['arm']), []).append(m)
    seeds = {tuple(sorted(m['seed'] for m in group)) for group in groups.values()}
    if len(seeds) != 1:
        raise ValueError('Methods/fractions have different training seeds; no partial averages')
    seeds = seeds.pop()
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate training seed')
    if dataset == 'geom' and len(seeds) != 1:
        raise ValueError('The GEOM convention reports one training seed')
    present = [(f, a) for f in FRACTIONS for a in ARMS if (f, a) in groups]
    if len(present) != len(FRACTIONS) * len(ARMS) and not allow_partial_grid:
        missing = [(f, a) for f in FRACTIONS for a in ARMS if (f, a) not in groups]
        raise ValueError(f'Incomplete method/fraction grid, missing {missing}; use --allow-partial-grid')
    rows = []
    for fraction, arm in present:
        selected = groups[fraction, arm]
        for metric in METRICS:
            if dataset == 'qm9':
                mean, sd = aggregate_values([m['mean'][metric] for m in selected], ddof=1)
            else:
                mean, sd = selected[0]['mean'][metric], selected[0]['generation_sd'][metric]
            rows.append(dict(keys or dict(dataset=dataset), fraction=fraction, arm=arm,
                             method=LABELS[arm], metric=metric, unit=UNITS[metric], mean=mean, sd=sd,
                             training_seeds=len(seeds), generation_replicates_per_seed=3,
                             sd_convention=CONVENTIONS[dataset]))
    return rows, seeds, present


def table(rows, columns, present):
    lookup = {(r['fraction'], r['arm'], r['metric']): r for r in rows}
    lines = ['| Data | Method | ' + ' | '.join(c[1] for c in columns) + ' |',
             '| --- | --- | ' + ' | '.join('---' for _ in columns) + ' |']
    for fraction, arm in present:
        cells = []
        for metric, label, scale, digits in columns:
            value = lookup[fraction, arm, metric]
            if value['mean'] is None:
                cells.append('NA')
            elif value['sd'] is None:
                cells.append(f"{value['mean']*scale:.{digits}f} ± NA")
            else:
                cells.append(f"{value['mean']*scale:.{digits}f} ± {value['sd']*scale:.{digits}f}")
        lines.append('| ' + fraction.replace('pct', '%') + ' | ' + LABELS[arm] + ' | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def aggregate(eval_dir, weights, allow_partial_grid=False):
    eval_dir = Path(eval_dir)
    prepared, prepared_sha = load_prepared(eval_dir)
    dataset, split = prepared['dataset'], prepared['split']
    models = load_models(eval_dir, prepared, prepared_sha, weights)
    seed_rows, replicate_rows, coverage_rows = [], [], []
    keys = dict(dataset=dataset, split=split, weights=weights)
    for m in models:
        m['mean'], m['generation_sd'] = {}, {}
        for metric in METRICS:
            m['mean'][metric], m['generation_sd'][metric] = aggregate_values(
                [r['result']['metrics'][metric] for r in m['replicates']], ddof=0)
            seed_rows.append(dict(keys, fraction=m['fraction'], arm=m['arm'], training_seed=m['seed'], metric=metric,
                                  unit=UNITS[metric], mean=m['mean'][metric], generation_sd=m['generation_sd'][metric],
                                  generation_replicates=len(m['replicates'])))
        for r in m['replicates']:
            ids = dict(keys, fraction=m['fraction'], arm=m['arm'], training_seed=m['seed'], generation_seed=r['seed'])
            for metric in METRICS:
                replicate_rows.append(dict(ids, metric=metric, unit=UNITS[metric], value=r['result']['metrics'][metric],
                    score_file=r['path'].relative_to(eval_dir).as_posix(), score_sha256=sha(r['path'])))
            for family, fields in r['result']['families'].items():
                for key in ('coverage', 'coverage_fractions'):
                    for name, count in flat_values(fields.get(key, {})):
                        coverage_rows.append(dict(ids, family=family, field=key + '/' + name, value=count))
    rows, seeds, present = summarize(dataset, models, allow_partial_grid, keys)
    budgets = sorted({m['model']['updates'] for m in models})
    ramps = sorted({m['model']['epoch_homotopy_updates'] for m in models if m['arm'] == 'hifm-epoch'})
    rdkit = sorted({r['result']['identity']['rdkit_version'] for m in models for r in m['replicates']})
    sources = sorted({r['result']['identity']['evaluation_source'] for m in models for r in m['replicates']})
    if len(budgets) != 1 or len(ramps) > 1 or len(rdkit) != 1 or len(sources) != 1:
        raise ValueError(f'Mixed training budgets {budgets}, epoch-homotopy ramps {ramps}, RDKit {rdkit} '
                         f'or evaluation sources {sources}; not one comparable table')
    paper = dict(training_seeds=list(seeds) == list(PAPER_TRAINING_SEEDS[dataset]),
                 full_grid=len(present) == len(FRACTIONS) * len(ARMS), updates=budgets[0] == PAPER_UPDATES[dataset],
                 epoch_homotopy_updates=ramps in ([], [PAPER_EPOCH_HOMOTOPY_UPDATES[dataset]]),
                 rdkit=rdkit[0] == PAPER_RDKIT, split=split == 'test', weights=weights == 'ema',
                 cohorts=bool(prepared['split_audit'].get('paper_manifests')
                              or prepared['split_audit'].get('paper_membership')))
    if dataset == 'geom':  # reported models: four GPUs, two-stage continuation
        paper.update(four_gpus=all(m['model']['world_size'] == 4 for m in models),
                     continuation=all(m['model']['continuation'] for m in models))
    title = f"## {DATASET_NAMES[dataset]}: {split} split, {weights.upper()} weights"
    report = [title, '',
        f"Frozen checkpoints after {budgets[0]:,} optimizer updates; training seeds {', '.join(map(str, seeds))}; "
        f"generation seeds 42/43/44 with 10,000 molecules each. {CONVENTIONS[dataset].capitalize()}.", '',
        'Native graph metrics use predicted bonds and formal charges. Energy and converged strain use MMFF94 '
        '(kcal mol^-1 atom^-1). Bond-length W1 in 10^-3 Å, bond-angle W1 in degrees; CSV files keep Å and fractions. '
        f"RDKit {rdkit[0]}. Reference: {prepared['split_audit']['reference']}.", '',
        ('Matches the reported protocol and grid.' if all(paper.values()) else
         'Differs from the reported protocol in: ' + ', '.join(k for k, v in paper.items() if not v) + '.'), '',
        table(rows, [('validity', 'Validity (%) ↑', 100, 2), ('energy-per-atom', 'Energy/atom ↓', 1, 3),
            ('converged-strain-per-atom', 'Strain/atom ↓', 1, 3), ('BondLengthsW1', 'Length W1 (10^-3 Å) ↓', 1000, 3),
            ('BondAnglesW1', 'Angle W1 (°) ↓', 1, 3)], present), '',
        table(rows, [('atom-stability', 'Atom stability (%) ↑', 100, 3),
            ('molecule-stability', 'Molecule stability (%) ↑', 100, 2), ('uniqueness', 'Uniqueness (%) ↑', 100, 3)], present), '']
    output = eval_dir/'tables'/weights
    write_text(output/'RESULTS.md', '\n'.join(report))
    files = (('all_metrics.csv', rows), ('training_seed_metrics.csv', seed_rows),
             ('generation_replicates.csv', replicate_rows), ('scoring_coverage.csv', coverage_rows))
    for filename, values in files:
        write_text(output/filename, csv_text(values))
    write(output/'summary.json', dict(_complete=True, dataset=dataset, split=split, weights=weights,
        prepared_sha256=prepared_sha, training_seeds=list(seeds), updates=budgets[0], epoch_homotopy_updates=ramps,
        rdkit_version=rdkit[0], evaluation_source=sources[0], matches_reported_protocol=paper,
        sd_convention=CONVENTIONS[dataset], models=len(models),
        generation_replicates=sum(len(m['replicates']) for m in models), rows=rows,
        files={name: sha(output/name) for name in ['RESULTS.md'] + [f for f, _ in files]}))
    print('\n'.join(report).encode('ascii', 'replace').decode('ascii'), flush=True)
    return output
