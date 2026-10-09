"""Final evaluation: prepare -> generate (GPU) -> score (CPU) -> aggregate.

One evaluation directory holds one dataset and one split. The split is fixed
by `prepare`; the weights (ema or raw) are chosen explicitly for every model.
"""
import argparse

from hifm_eval.protocol import DATASETS, FRACTIONS, SPLITS, WEIGHTS


def manifest_argument(value):
    fraction, sep, path = value.partition('=')
    if not sep or fraction not in FRACTIONS or not path:
        raise argparse.ArgumentTypeError(f'use FRACTION=PATH with FRACTION in {FRACTIONS}')
    return fraction, path


def parser():
    p = argparse.ArgumentParser(prog='python -m hifm_eval', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('prepare', help='freeze the W1 references and size draws of one split (CPU)')
    s.add_argument('--dataset', choices=DATASETS, required=True)
    s.add_argument('--split', choices=SPLITS, required=True, help='test for the reported tables')
    s.add_argument('--manifest', action='append', type=manifest_argument, required=True,
                   metavar='FRACTION=PATH', help='prepared manifest of a training fraction; repeat for each fraction')
    s.add_argument('--data-path', help='GEOM HDF5 shard directory')
    s.add_argument('--reference-fraction', choices=FRACTIONS, default='10pct')
    s.add_argument('--eval-dir', required=True)
    s = sub.add_parser('generate', help='sample from one completed checkpoint (GPU)')
    s.add_argument('--eval-dir', required=True)
    s.add_argument('--fraction', choices=FRACTIONS, required=True)
    s.add_argument('--checkpoint', required=True, help='a completed final.ckpt')
    s.add_argument('--weights', choices=WEIGHTS, required=True, help='ema for the reported tables')
    s.add_argument('--updates', type=int, help='training budget (default: 33000 QM9, 1045600 GEOM)')
    s.add_argument('--smoke', action='store_true', help='32 molecules, seed 42, kept apart and never aggregated')
    s = sub.add_parser('score', help='score every generated population (CPU)')
    s.add_argument('--eval-dir', required=True)
    s.add_argument('--workers', type=int, default=3)
    s.add_argument('--smoke', action='store_true')
    s = sub.add_parser('aggregate', help='tables for one weight choice')
    s.add_argument('--eval-dir', required=True)
    s.add_argument('--weights', choices=WEIGHTS, required=True)
    s.add_argument('--allow-partial-grid', action='store_true',
                   help='tabulate a subset of the 4 fractions x 4 methods')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'prepare':
        from hifm_eval.prepare import prepare
        manifests = dict(args.manifest)
        if len(manifests) != len(args.manifest):
            raise SystemExit('Each fraction may be given once')
        prepare(args.dataset, args.split, manifests, args.eval_dir, args.data_path, args.reference_fraction)
    elif args.command == 'generate':
        from hifm_eval.generate import generate
        generate(args.eval_dir, args.fraction, args.checkpoint, args.weights, args.updates, args.smoke)
    elif args.command == 'score':
        from hifm_eval.score import score
        score(args.eval_dir, args.workers, args.smoke)
    else:
        from hifm_eval.aggregate import aggregate
        aggregate(args.eval_dir, args.weights, args.allow_partial_grid)


if __name__ == '__main__':
    main()
