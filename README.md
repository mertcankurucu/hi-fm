# Hessian-Informed Flow Matching

Code and data for **Hessian-Informed Flow Matching (HI-FM)**.

[**Paper**](https://arxiv.org/abs/2410.11433) · [**Hessian-GEOM-Drugs dataset**](https://huggingface.co/datasets/MertCanKurucu/Hessian-GEOM-Drugs) · [**Pretrained models**](#pretrained-models) · [**Citation**](#citation)

HI-FM uses **local energy Hessians** to build flow-matching training paths that better reflect the physical structure of molecules. In our experiments, this improves **data efficiency**, reaches baseline energy and strain levels in **fewer training updates**, and improves the energetic and geometric quality of generated molecules. Hessians guide training only; generation requires no energy or Hessian evaluations.

This repository implements **direct HI-FM**, **flow-time homotopy**, and **epoch homotopy** with [SemlaFlow](https://github.com/rssrwn/semla-flow), evaluated on **Hessian-QM9** and **GEOM-Drugs**.

We also prepared **Hessian-GEOM-Drugs**, a dataset of approximately 5.65 million GEOM-Drugs conformations with precomputed **MMFF94 energy Hessians**. See [download and preparation instructions](#hessian-geom-drugs).

## Setup

Run all commands from the repository root. The examples use Bash and an **NVIDIA GPU with CUDA** for training and generation.

The full workflow supports **Linux, including WSL2 on Windows**; a separate Linux installation is not needed.
```bash
conda env create -f semlaflow/environment.yaml
conda activate hifm-semla
python -m pip install -e ./semlaflow --no-deps
```

## Data

Data preparation runs on CPU and is needed only once per dataset. Both workflows prepare the paper's **10%, 25%, 50%, and 100% training fractions** using fixed splits. The commands below use downloaded Hessians; you do not need to compute them yourself.

### Hessian-QM9

```bash
python run.py semla-data qm9 --download --output data/qm9
```

This downloads the public [Hessian-QM9 dataset](https://figshare.com/articles/dataset/_b_Hessian_QM9_Dataset_b_/26363959) (about **6.3 GB**) and prepares the training fractions using the paper's fixed splits and graph labels. No manual conversion is required.

### Hessian-GEOM-Drugs

**[Download Hessian-GEOM-Drugs on Hugging Face](https://huggingface.co/datasets/MertCanKurucu/Hessian-GEOM-Drugs/tree/main)**

Use the archive and both `.npz` files together to reproduce the paper's splits. The archive is **364 GB** compressed and **472 GB** extracted. Allow about **840 GB** to keep both, plus space for preprocessing.

Once the four files below appear on Hugging Face, run these commands from the repository root with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and GNU tar. Start with a fresh `data/geom` directory.

```bash
(
    set -e
    hf download MertCanKurucu/Hessian-GEOM-Drugs --repo-type dataset \
        Geom_wHessians.tar.gz geom_split.npz geom_smiles_index.npz SHA256SUMS \
        --local-dir data/geom
    cd data/geom
    sha256sum -c SHA256SUMS
    mkdir hdf5
    tar -xzf Geom_wHessians.tar.gz -C hdf5 --no-same-owner \
        --transform='s|.*/||' --wildcards --no-anchored '*.h5'
)
```

After verifying the checksums and extracting the HDF5 files, run preprocessing.

```bash
python run.py semla-data geom --data-path data/geom/hdf5 \
    --split-file data/geom/geom_split.npz \
    --identity-index data/geom/geom_smiles_index.npz \
    --output data/geom/prepared
```

This preserves the paper's splits, applies its training-data Hessian quality checks, and prepares all four training fractions.

## Training

Choose a method with `--coordinate-path` for QM9 or `coordinate_path` in a GEOM configuration:

| Method | Path setting |
| --- | --- |
| SemlaFlow baseline | `linear` |
| SemlaFlow-HI-FM-D (direct) | `hifm` |
| SemlaFlow-HI-FM-T (flow-time homotopy) | `hifm-time` |
| SemlaFlow-HI-FM-E (epoch homotopy) | `hifm-epoch` |

The paper uses **`c = 2` and `kappa = 1`** for all three HI-FM variants. Re-running an interrupted training command resumes from its last checkpoint.

### Hessian-QM9

Each model trains on **one GPU for 33,000 updates**. For example, to train direct HI-FM on 10% of the data:

```bash
python run.py --gpu 0 semla-qm9 train \
    --manifest data/qm9/10pct/manifest.json \
    --coordinate-path hifm --seed 12345 --max-steps 33000 \
    --output runs/qm9/10pct/hifm_s12345
```

The paper trains every method on every fraction with seeds **12345, 12346, and 12347**. Change `--manifest`, `--coordinate-path`, `--seed`, and `--output` for each run.

### Hessian-GEOM-Drugs

Each model trains on **four GPUs in two stages**: first to **522,800 updates**, then continuing to **1,045,600 total updates**. The included configurations train the 10% SemlaFlow baseline with seed 12345:

```bash
python run.py --gpus 0,1,2,3 semla-geom train --config semlaflow/configs/geom/stage1.json
python run.py --gpus 0,1,2,3 semla-geom train --config semlaflow/configs/geom/stage2.json
```

For other methods or fractions, copy both configuration files and change `coordinate_path`, `data_label`, `manifest`, and `output`. In stage 2, set `continue_from` to the corresponding stage-1 output. Paths are relative to the configuration file.

To train on a single GPU, replace `--gpus 0,1,2,3` with `--gpu 0`. The global batch size remains unchanged.

## Evaluation

Final results use the **EMA weights of the final checkpoint** on the **test split**. Training curves use validation data. Each model generates **10,000 molecules** for each of three generation seeds (**42, 43, and 44**), using **100 log-grid sampling steps**.

### Hessian-QM9

Prepare the evaluation data, generate molecules, score them, and aggregate the results:

```bash
python run.py semla-eval prepare --dataset qm9 --split test \
    --eval-dir evals/qm9-test \
    --manifest 10pct=data/qm9/10pct/manifest.json \
    --manifest 25pct=data/qm9/25pct/manifest.json \
    --manifest 50pct=data/qm9/50pct/manifest.json \
    --manifest 100pct=data/qm9/100pct/manifest.json

python run.py --gpu 0 semla-eval generate \
    --eval-dir evals/qm9-test --fraction 10pct --weights ema \
    --checkpoint runs/qm9/10pct/hifm_s12345/checkpoints/final.ckpt

python run.py semla-eval score --eval-dir evals/qm9-test

python run.py semla-eval aggregate \
    --eval-dir evals/qm9-test --weights ema --allow-partial-grid
```

Repeat `generate` for each trained model.

### Hessian-GEOM-Drugs

Prepare a separate evaluation directory:

```bash
python run.py semla-eval prepare --dataset geom --split test \
    --eval-dir evals/geom-test \
    --data-path data/geom/hdf5 \
    --manifest 10pct=data/geom/prepared/10pct/manifest.json \
    --manifest 25pct=data/geom/prepared/25pct/manifest.json \
    --manifest 50pct=data/geom/prepared/50pct/manifest.json \
    --manifest 100pct=data/geom/prepared/100pct/manifest.json
```

Then run `generate`, `score`, and `aggregate` as above, using `--eval-dir evals/geom-test` and the **stage-2 checkpoints**. Set `--fraction` to match the model being evaluated.

The evaluation reports validity, atom and molecule stability, uniqueness, MMFF94 energy and strain per atom, and bond-length and bond-angle Wasserstein-1 (W1) distances to the test-set reference.

### Pretrained models

Download SemlaFlow and direct HI-FM checkpoints trained on 10% and 100% of the data.

- [Hessian-QM9 checkpoints](https://github.com/mertcankurucu/hi-fm/releases/download/v1.0.0/hifm-qm9-checkpoints.zip)
- [GEOM-Drugs checkpoints](https://github.com/mertcankurucu/hi-fm/releases/download/v1.0.0/hifm-geom-checkpoints.zip)

To generate and evaluate molecules **without retraining**, extract the archive into `checkpoints/` so that it contains `qm9/` or `geom/`. Complete setup and data preparation, then run the corresponding evaluation `prepare` command above.

For example, to evaluate the direct HI-FM checkpoint trained on 10% of Hessian-QM9:

```bash
python run.py --gpu 0 semla-eval generate \
    --eval-dir evals/qm9-test --fraction 10pct --weights ema \
    --checkpoint checkpoints/qm9/10pct/hifm_s12345.ckpt

python run.py semla-eval score --eval-dir evals/qm9-test

python run.py semla-eval aggregate \
    --eval-dir evals/qm9-test --weights ema --allow-partial-grid
```

Use `linear_s12345.ckpt` for the SemlaFlow baseline. For a full-data model, change both the checkpoint path and `--fraction` from `10pct` to `100pct`. For GEOM, use the corresponding checkpoint and `evals/geom-test`.

**A single QM9 checkpoint represents one training seed; the paper averages results across three training seeds.**

## Outputs

| Output | Location |
| --- | --- |
| Training metrics and checkpoints | `metrics/` and `checkpoints/` inside each run's output directory |
| Generated molecules and scores | `evals/<dataset>-test/models/` |
| Results tables | `evals/<dataset>-test/tables/ema/RESULTS.md`, with CSV exports alongside |

## Repository layout

| Path | Contents |
| --- | --- |
| [`semlaflow/semlaflow/data/hifm_paths.py`](semlaflow/semlaflow/data/hifm_paths.py) | HI-FM coordinate paths and homotopies |
| [`semlaflow/semlaflow/data/az_geom.py`](semlaflow/semlaflow/data/az_geom.py) | Hessian data loading and augmentation |
| [`semlaflow/semlaflow/train_qm9.py`](semlaflow/semlaflow/train_qm9.py) | Hessian-QM9 training |
| [`semlaflow/geom_core/`](semlaflow/geom_core/) | Hessian-GEOM-Drugs training |
| [`semlaflow/configs/geom/`](semlaflow/configs/geom/) | GEOM training configurations |
| [`semlaflow/hifm_data/`](semlaflow/hifm_data/) | Data download and preprocessing |
| [`semlaflow/hifm_eval/`](semlaflow/hifm_eval/) | Generation, scoring, and result aggregation |
| [`run.py`](run.py) | Launcher for all commands |
| [`tests/`](tests/), [`semlaflow/tests/`](semlaflow/tests/) | Tests |

## Citation

If you use HI-FM, this implementation, or the Hessian-GEOM-Drugs data, please cite **Hessian-Informed Flow Matching**.

```bibtex
@inproceedings{spraguekurucu2027hessian,
  title     = {{Hessian-Informed Flow Matching}},
  author    = {Sprague, Christopher Iliffe and Kurucu, Mert Can and
               Tedoldi, Riccardo and Tibo, Alessandro and
               Janet, Jon Paul and Azizpour, Hossein},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2410.11433v2}
}
```

## Acknowledgements

Built on [SemlaFlow](https://github.com/rssrwn/semla-flow), with geometry metrics following [MiDi](https://github.com/cvignac/MiDi). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution and license terms.
