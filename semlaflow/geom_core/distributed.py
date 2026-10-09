"""Data-parallel execution of the SemlaFlow objective with unchanged global batches."""
import contextlib
import os
import random
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from lightning.pytorch.plugins.io import TorchCheckpointIO

from semlaflow.data.az_geom import AZGeomHessianDM, DistributedAZBucketBatchSampler
from semlaflow.data.datamodules import GeometricDM
from semlaflow.models.fm import MolecularCFM


def rank():
    return dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))


def world():
    return dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", 1))


def setup(device="cuda"):
    if device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world() > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device == "cuda" else "gloo", timeout=timedelta(minutes=20))


def rank_zero_call(function):
    """Propagate errors as well as results, so a rank-zero failure cannot deadlock peers."""
    payload = [None]
    if rank() == 0:
        try:
            payload[0] = (True, function())
        except Exception as error:
            payload[0] = (False, type(error).__name__ + ": " + str(error))
    if world() > 1:
        dist.broadcast_object_list(payload, src=0)
    if not payload[0][0]:
        raise RuntimeError(payload[0][1])
    return payload[0][1]


@contextlib.contextmanager
def run_lock(directory):
    from geom_core.protocol import lock
    guard = lock(directory) if rank() == 0 else None
    rank_zero_call(lambda: guard.__enter__())
    try:
        yield
    finally:
        if guard is not None:
            guard.__exit__(None, None, None)


class TaggedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        index, global_max = item
        return self.dataset[index], global_max

    @property
    def hparams(self):
        return self.dataset.hparams

    @property
    def lengths(self):
        return self.dataset.lengths

    def close(self):
        self.dataset.close()


class GlobalMaxSampler(DistributedAZBucketBatchSampler):
    """Same permutation/drop-last/global batches as the parent; attach global max N."""
    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        batches = []
        for bucket, local_size, global_size, count in zip(
                self.buckets, self.local_batch_sizes, self.global_batch_sizes, self.batches_per_bucket):
            if not count:
                continue
            full = rng.permutation(bucket)[:count * global_size].reshape(count, global_size)
            left = self.rank * local_size
            for indices in full:
                maximum = int(self.lengths[indices].max())
                batches.append([(int(i), maximum) for i in indices[left:left + local_size]])
        random.Random((self.seed << 32) + self.epoch).shuffle(batches)
        yield from batches


class GlobalBatchDM(AZGeomHessianDM):
    """DataLoader workers receive padding metadata; no collectives inside workers."""
    def _sampler(self, dataset, drop_last=False):
        if not drop_last:
            return super()._sampler(dataset, drop_last=False)
        sampler = GlobalMaxSampler(self.bucket_limits, dataset.lengths, self.batch_cost,
                                   self._get_bucket_costs(), seed=self.seed)
        self._train_sampler = sampler
        return sampler

    def _collate(self, batch, dataset):
        if dataset != "train":
            return super()._collate(batch, dataset)
        samples, maxima = zip(*batch)
        if len(set(maxima)) != 1:
            raise ValueError("A rank's batch mixes different global batches")
        self._global_padding = int(maxima[0])
        try:
            objects = self.train_interpolant.interpolate(list(samples), source_n_atoms=self._global_padding)
            return GeometricDM._collate(self, list(zip(*objects)), dataset)
        finally:
            self._global_padding = None

    def _get_padded_size(self, batch):
        maximum = getattr(self, "_global_padding", None)
        if maximum is not None:
            if max(batch.seq_length) > maximum:
                raise ValueError("Invalid global padding metadata")
            return maximum
        return super()._get_padded_size(batch)


def adapt_dm(dm):
    dm.__class__ = GlobalBatchDM
    dm.train_dataset = TaggedDataset(dm.train_dataset)
    return dm


class GlobalBatchCFM(MolecularCFM):
    def training_step(self, batch, b_idx):
        # Keep the native one Bernoulli decision per GLOBAL batch for self-conditioning.
        # A dedicated CPU RNG stream prevents differing rank-local RNG consumption
        # (including validation) from changing the decision across ranks.
        # Reproducible by update; not bitwise equal to the native process-wide RNG draw.
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator(device="cpu").manual_seed(int(self.trainer.datamodule.seed) + int(self.global_step))
            torch.set_rng_state(generator.get_state())
            return super().training_step(batch, b_idx)

    def log(self, name, value, *args, **kwargs):
        if name.startswith("train-"):
            kwargs["sync_dist"] = world() > 1
        return super().log(name, value, *args, **kwargs)

    def validation_step(self, batch, b_idx):
        # Preserve native 2000-molecule global validation/uniqueness exactly in
        # population size and metric definitions. Others participate in loop/hooks
        # but never generate/score a duplicated population.
        if rank() == 0:
            return super().validation_step(batch, b_idx)

    def on_validation_epoch_end(self):
        def compute():
            generated=int(self.gen_metrics["validity"].total.item())
            if not self.trainer.sanity_checking and generated!=len(self.trainer.datamodule.val_dataset):
                raise ValueError("Validation population duplicated or incomplete")
            metrics = {**self.stability_metrics.compute(), **self.gen_metrics.compute()}
            if self.pairwise_metrics:
                metrics.update(self.pair_metrics.compute())
            result = {key: float(value.detach().cpu()) for key, value in metrics.items()}
            result["generated-count"]=generated
            self.stability_metrics.reset()
            self.gen_metrics.reset()
            if self.pairwise_metrics:
                self.pair_metrics.reset()
            return result
        values = rank_zero_call(compute)
        for name, value in values.items():
            self.log("val-" + name, torch.tensor(float(value), device=self.device),
                     on_epoch=True, logger=True, sync_dist=False)


def local_metric_only():
    return False


def adapt_model(model):
    model.__class__ = GlobalBatchCFM
    # Only rank zero computes the full native population; no TorchMetrics
    # collectives may occur inside that rank-zero-only computation.
    for module in model.modules():
        from torchmetrics import Metric
        if isinstance(module, Metric):
            module.sync_on_compute = False
            module.dist_sync_on_step = False
            # TorchMetrics caches sync_on_compute in _to_sync at construction.
            # Use its public availability hook as well, so rank-zero compute
            # cannot enter a stale cached collective on supported versions.
            module.distributed_available_fn = local_metric_only
    return model


class AtomicCheckpointIO(TorchCheckpointIO):
    def save_checkpoint(self, checkpoint, path, storage_options=None):
        if storage_options is not None:
            raise ValueError("Only local shared-filesystem checkpoints supported")
        from geom_core.protocol import atomic_torch
        atomic_torch(path, checkpoint)


def replica_state_check(model):
    """Gate on identical raw/EMA weights and counters across all replicas."""
    import hashlib
    hasher = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not name.startswith(("gen.", "ema_gen.")):
            continue
        hasher.update(name.encode())
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    result = hasher.hexdigest()
    copies = [None] * world()
    if world() > 1:
        dist.all_gather_object(copies, result)
    else:
        copies[0] = result
    if len(set(copies)) != 1:
        raise ValueError("Raw/EMA replicas disagree")
    return result
