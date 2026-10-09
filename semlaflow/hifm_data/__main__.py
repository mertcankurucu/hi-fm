"""Download/preprocess fixed paper cohorts on CPU; never start training."""
import argparse


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='dataset', required=True)
    q = sub.add_parser('qm9', help='public raw download + frozen labels + cached eigensystems')
    q.add_argument('--download', action='store_true', help='download the pinned public source if absent')
    q.add_argument('--cache', default='data/downloads/qm9')
    q.add_argument('--output', default='data/qm9')
    g = sub.add_parser('geom', help='stored Hessian shards -> canonical splits -> finite-Hessian cohorts')
    g.add_argument('--data-path', required=True, help='directory of released X/C/A/hessian HDF5 shards')
    g.add_argument('--output', default='data/geom/prepared')
    g.add_argument('--workers', type=int, default=4)
    g.add_argument('--split-file', help='original canonical geom_split.npz; required unless --rebuild-splits is explicit')
    g.add_argument('--identity-index', help='matching original geom_smiles_index.npz')
    g.add_argument('--rebuild-splits', action='store_true', help='explicitly reconstruct indices; historical membership is not certified')
    a = p.parse_args(argv)
    if a.dataset == 'qm9':
        from .qm9 import prepare
    else:
        from .geom import prepare
        if a.workers < 1:
            p.error('--workers must be positive')
    prepare(a)


if __name__ == '__main__':
    main()
