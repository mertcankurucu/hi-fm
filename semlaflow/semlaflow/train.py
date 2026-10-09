"""Model and training-data builders shared by the Hessian-QM9 and GEOM entry points."""
from functools import partial
from pathlib import Path

import semlaflow.scriptutil as util
from semlaflow.data.datamodules import GeometricInterpolantDM
from semlaflow.data.datasets import GeometricDataset
from semlaflow.data.interpolate import GeometricInterpolant, GeometricNoiseSampler
from semlaflow.models.fm import Integrator, MolecularCFM
from semlaflow.models.semla import EquiInvDynamics, SemlaGenerator

DEFAULT_ARCH = "semla"

DEFAULT_D_MODEL = 384
DEFAULT_N_LAYERS = 12
DEFAULT_D_MESSAGE = 128
DEFAULT_D_EDGE = 128
DEFAULT_N_COORD_SETS = 64
DEFAULT_N_ATTN_HEADS = 32
DEFAULT_D_MESSAGE_HIDDEN = 128
DEFAULT_COORD_NORM = "length"
DEFAULT_SIZE_EMB = 64

DEFAULT_MAX_ATOMS = 256

DEFAULT_LR = 0.0003
DEFAULT_ACC_BATCHES = 1
DEFAULT_GRADIENT_CLIP_VAL = 1.0
DEFAULT_TYPE_LOSS_WEIGHT = 0.2
DEFAULT_CHARGE_LOSS_WEIGHT = 1.0
DEFAULT_CATEGORICAL_STRATEGY = "uniform-sample"
DEFAULT_LR_SCHEDULE = "constant"
DEFAULT_BUCKET_COST_SCALE = "linear"

DEFAULT_N_VALIDATION_MOLS = 2000
DEFAULT_VAL_CHECK_EPOCHS = 10
DEFAULT_NUM_INFERENCE_STEPS = 100
DEFAULT_TYPE_DIST_TEMP = 1.0
DEFAULT_TIME_ALPHA = 2.0
DEFAULT_TIME_BETA = 1.0


def build_model(args, dm, vocab):
    # Get hyperparameeters from the datamodule, pass these into the model to be saved
    hparams = {
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "gradient_clip_val": args.gradient_clip_val,
        "dataset": args.dataset,
        "precision": "32",
        "architecture": args.arch,
        **dm.hparams,
    }

    # Add 1 for the time (0 <= t <= 1 for flow matching)
    n_atom_feats = vocab.size + 1
    n_bond_types = util.get_n_bond_types(args.categorical_strategy)

    if args.arch == "semla":
        dynamics = EquiInvDynamics(
            args.d_model,
            args.d_message,
            args.n_coord_sets,
            args.n_layers,
            n_attn_heads=args.n_attn_heads,
            d_message_hidden=args.d_message_hidden,
            d_edge=args.d_edge,
            bond_refine=True,
            self_cond=args.self_condition,
            coord_norm=args.coord_norm,
        )
        egnn_gen = SemlaGenerator(
            args.d_model,
            dynamics,
            vocab.size,
            n_atom_feats,
            d_edge=args.d_edge,
            n_edge_types=n_bond_types,
            self_cond=args.self_condition,
            size_emb=args.size_emb,
            max_atoms=args.max_atoms,
        )

    else:
        raise ValueError(f"Unknown architecture '{args.arch}'; this package supports `semla`")

    if args.dataset == "qm9":
        coord_scale = util.QM9_COORDS_STD_DEV
    elif args.dataset == "geom-drugs":
        coord_scale = util.GEOM_COORDS_STD_DEV
    else:
        raise ValueError(f"Unknown dataset {args.dataset}")

    type_mask_index = None
    bond_mask_index = None

    if args.categorical_strategy == "mask":
        type_mask_index = vocab.indices_from_tokens(["<MASK>"])[0]
        bond_mask_index = util.BOND_MASK_INDEX
        train_strategy = "mask"
        sampling_strategy = "mask"

    elif args.categorical_strategy == "uniform-sample":
        train_strategy = "ce"
        sampling_strategy = "uniform-sample"

    elif args.categorical_strategy == "dirichlet":
        train_strategy = "ce"
        sampling_strategy = "dirichlet"

    else:
        raise ValueError(
            f"Interpolation '{args.categorical_strategy}' is not supported. "
            + "Supported are: `mask`, `uniform-sample` and `dirichlet`"
        )

    budget_epochs = 1 if args.trial_run else args.epochs
    train_steps = (
        args.max_steps
        if args.max_steps is not None and not args.trial_run
        else util.calc_train_steps(dm, budget_epochs, args.acc_batches)
    )
    # AZ rows have durable shard:row IDs, not SMILES. Iterating this lazy
    # dataset here would also eigendecompose every Hessian before training.
    train_smiles = None if args.trial_run or args.data_format == "az-hdf5" else [mols.str_id for mols in dm.train_dataset]

    print(f"Total training steps {train_steps}")

    integrator = Integrator(
        args.num_inference_steps,
        type_strategy=sampling_strategy,
        bond_strategy=sampling_strategy,
        cat_noise_level=args.cat_sampling_noise_level,
        type_mask_index=type_mask_index,
        bond_mask_index=bond_mask_index,
    )

    fm_model = MolecularCFM(
        egnn_gen,
        vocab,
        args.lr,
        integrator,
        coord_scale=coord_scale,
        type_strategy=train_strategy,
        bond_strategy=train_strategy,
        type_loss_weight=args.type_loss_weight,
        bond_loss_weight=args.bond_loss_weight,
        charge_loss_weight=args.charge_loss_weight,
        pairwise_metrics=False,
        use_ema=args.use_ema,
        compile_model=False,
        self_condition=args.self_condition,
        distill=False,
        lr_schedule=args.lr_schedule,
        warm_up_steps=args.warm_up_steps,
        total_steps=train_steps,
        train_smiles=train_smiles,
        type_mask_index=type_mask_index,
        bond_mask_index=bond_mask_index,
        **hparams,
    )
    return fm_model


def build_dm(args, vocab):
    if args.data_format == "az-hdf5":
        return build_az_dm(args, vocab)

    if args.dataset == "qm9":
        coord_std = util.QM9_COORDS_STD_DEV
        padded_sizes = util.QM9_BUCKET_LIMITS

    elif args.dataset == "geom-drugs":
        coord_std = util.GEOM_COORDS_STD_DEV
        padded_sizes = util.GEOM_DRUGS_BUCKET_LIMITS

    else:
        raise ValueError(f"Unknown dataset {args.dataset}. Available datasets are `qm9` and `geom-drugs`.")

    data_path = Path(args.data_path)

    n_bond_types = util.get_n_bond_types(args.categorical_strategy)
    transform = partial(util.mol_transform, vocab=vocab, n_bonds=n_bond_types, coord_std=coord_std)

    # Load generated dataset with different transform fn if we are distilling a model
    # if args.distill:
    #     distill_transform = partial(util.distill_transform, coord_std=coord_std)
    #     train_dataset = GeometricDataset.load(data_path / "distill.smol", transform=distill_transform)
    # else:
    #     train_dataset = GeometricDataset.load(data_path / "train.smol", transform=transform)

    train_dataset = GeometricDataset.load(data_path / "train.smol", transform=transform)
    val_dataset = GeometricDataset.load(data_path / "val.smol", transform=transform)
    val_dataset = val_dataset.sample(args.n_validation_mols)

    type_mask_index = None
    bond_mask_index = None

    if args.categorical_strategy == "mask":
        type_mask_index = vocab.indices_from_tokens(["<MASK>"])[0]
        bond_mask_index = util.BOND_MASK_INDEX
        categorical_interpolation = "unmask"
        categorical_noise = "mask"

    elif args.categorical_strategy == "uniform-sample":
        categorical_interpolation = "unmask"
        categorical_noise = "uniform-sample"

    elif args.categorical_strategy == "dirichlet":
        categorical_interpolation = "dirichlet"
        categorical_noise = "uniform-dist"

    else:
        raise ValueError(
            f"Interpolation '{args.categorical_strategy}' is not supported. "
            + "Supported are: `mask`, `uniform-sample` and `dirichlet`"
        )

    scale_ot = False
    batch_ot = False
    equivariant_ot = False

    if args.optimal_transport == "batch":
        batch_ot = True
    elif args.optimal_transport == "equivariant":
        equivariant_ot = True
    elif args.optimal_transport == "scale":
        scale_ot = True
        equivariant_ot = True
    elif args.optimal_transport not in ["None", "none", None]:
        raise ValueError(
            f"Unknown value for optimal_transport '{args.optimal_transport}'. "
            + "Acceted values: `batch`, `equivariant` and `scale`."
        )

    # train_fixed_time = 0.5 if args.distill else None
    train_fixed_time = None

    prior_sampler = GeometricNoiseSampler(
        vocab.size,
        n_bond_types,
        coord_noise="gaussian",
        type_noise=categorical_noise,
        bond_noise=categorical_noise,
        scale_ot=scale_ot,
        zero_com=True,
        type_mask_index=type_mask_index,
        bond_mask_index=bond_mask_index,
    )
    train_interpolant = GeometricInterpolant(
        prior_sampler,
        coord_interpolation="linear",
        type_interpolation=categorical_interpolation,
        bond_interpolation=categorical_interpolation,
        coord_noise_std=args.coord_noise_std_dev,
        type_dist_temp=args.type_dist_temp,
        equivariant_ot=equivariant_ot,
        batch_ot=batch_ot,
        time_alpha=args.time_alpha,
        time_beta=args.time_beta,
        fixed_time=train_fixed_time,
    )
    eval_interpolant = GeometricInterpolant(
        prior_sampler,
        coord_interpolation="linear",
        type_interpolation=categorical_interpolation,
        bond_interpolation=categorical_interpolation,
        equivariant_ot=False,
        batch_ot=False,
        fixed_time=0.9,
    )

    dm = GeometricInterpolantDM(
        train_dataset,
        val_dataset,
        None,
        args.batch_cost,
        train_interpolant=train_interpolant,
        val_interpolant=eval_interpolant,
        test_interpolant=None,
        bucket_limits=padded_sizes,
        bucket_cost_scale=args.bucket_cost_scale,
        pad_to_bucket=False,
    )
    return dm


def build_az_dm(args, vocab):
    """Build the lazy AZ HDF5 datamodule without changing Semla defaults."""
    from semlaflow.data.az_geom import AZGeomHessianDataset, AZGeomHessianDM, HessianGeometricInterpolant

    if args.dataset != "geom-drugs":
        raise ValueError("The AZ HDF5 adapter is only defined for --dataset geom-drugs")
    if args.manifest_path is None:
        raise ValueError("--manifest_path is required with --data_format az-hdf5")

    coord_std = util.GEOM_COORDS_STD_DEV
    padded_sizes = util.GEOM_DRUGS_BUCKET_LIMITS
    n_bond_types = util.get_n_bond_types(args.categorical_strategy)

    if args.categorical_strategy == "mask":
        type_mask_index = vocab.indices_from_tokens(["<MASK>"])[0]
        bond_mask_index = util.BOND_MASK_INDEX
        categorical_interpolation = "unmask"
        categorical_noise = "mask"
    elif args.categorical_strategy == "uniform-sample":
        type_mask_index = None
        bond_mask_index = None
        categorical_interpolation = "unmask"
        categorical_noise = "uniform-sample"
    elif args.categorical_strategy == "dirichlet":
        type_mask_index = None
        bond_mask_index = None
        categorical_interpolation = "dirichlet"
        categorical_noise = "uniform-dist"
    else:
        raise ValueError(f"Unsupported categorical strategy '{args.categorical_strategy}'")

    scale_ot = args.optimal_transport == "scale"
    batch_ot = args.optimal_transport == "batch"
    equivariant_ot = args.optimal_transport in {"equivariant", "scale"}
    if args.optimal_transport not in {"batch", "equivariant", "scale", "None", "none", None}:
        raise ValueError(f"Unknown optimal_transport '{args.optimal_transport}'")

    dataset_kwargs = {
        "data_path": args.data_path,
        "manifest_path": args.manifest_path,
        "vocab": vocab,
        "n_bonds": n_bond_types,
        "coord_std": coord_std,
        "charge_column": args.az_charge_column,
        "assume_neutral_charges": args.az_assume_neutral_charges,
    }
    train_dataset = AZGeomHessianDataset(
        split="train",
        load_hessian=args.coordinate_path != "linear",
        augment_rotation=True,
        **dataset_kwargs,
    )
    val_dataset = AZGeomHessianDataset(
        split="val",
        load_hessian=False,
        augment_rotation=True,
        **dataset_kwargs,
    )
    # The upstream recipe validates on a fixed 2,000-item subset.  AZ contains
    # many conformers per molecule, so select molecule identities uniformly and
    # retain one conformer for each instead of evaluating all ~563k rows.
    val_dataset = val_dataset.sample_molecules(args.n_validation_mols, replacement=False)

    prior_sampler = GeometricNoiseSampler(
        vocab.size,
        n_bond_types,
        coord_noise="gaussian",
        type_noise=categorical_noise,
        bond_noise=categorical_noise,
        scale_ot=scale_ot,
        zero_com=True,
        type_mask_index=type_mask_index,
        bond_mask_index=bond_mask_index,
    )
    train_interpolant = HessianGeometricInterpolant(
        prior_sampler,
        coordinate_path=args.coordinate_path,
        cond_number=args.hifm_cond_number,
        kappa=args.hifm_kappa,
        hyperbolize=args.hifm_hyperbolize,
        homotopy_budget_fraction=args.hifm_homotopy_budget_fraction,
        type_interpolation=categorical_interpolation,
        bond_interpolation=categorical_interpolation,
        coord_noise_std=args.coord_noise_std_dev,
        type_dist_temp=args.type_dist_temp,
        equivariant_ot=equivariant_ot,
        batch_ot=batch_ot,
        time_alpha=args.time_alpha,
        time_beta=args.time_beta,
    )
    val_interpolant = HessianGeometricInterpolant(
        prior_sampler,
        coordinate_path="linear",
        type_interpolation=categorical_interpolation,
        bond_interpolation=categorical_interpolation,
        equivariant_ot=False,
        batch_ot=False,
        fixed_time=0.9,
    )
    return AZGeomHessianDM(
        train_dataset,
        val_dataset,
        None,
        args.batch_cost,
        train_interpolant=train_interpolant,
        val_interpolant=val_interpolant,
        test_interpolant=None,
        bucket_limits=padded_sizes,
        bucket_cost_scale=args.bucket_cost_scale,
        pad_to_bucket=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )
