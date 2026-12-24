"""Training on several GPUs of one machine (Kaggle's 2x T4) with DistributedDataParallel.

One process trains on each GPU. Start them with efficio.launch(train) from a notebook, or
with `torchrun --nproc_per_node=2 train.py`; Run finds out by itself that it is one of
several processes. The loader's batch_size stays the batch the optimizer sees: each process
gets its part of every batch, so training matches one GPU (up to floating-point rounding).
"""

import atexit
import datetime
import gc
import hashlib
import os
import random
import shutil
import socket
import subprocess
import sys
import traceback

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset, RandomSampler, Sampler, SequentialSampler

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy comes with torch in practice
    np = None

# Stop agreement codes, combined with max() across processes: the highest wins.
NOTHING, SAVE, BUDGET, SIGNAL, ERROR = 0, 1, 2, 3, 4
DEFAULT_TIMEOUT_S = 30 * 60  # processes wait for each other this long (saves, uploads)

RESTART_MESSAGE = (
    "[efficio] launch() can't start one process per GPU: CUDA was already used in this "
    "notebook, and a process that has used CUDA can't be forked safely. Restart the kernel "
    "(Kaggle: Run > Restart & clear cell outputs) and run the launch() cell before any cell "
    "that moves something to the GPU. Defining the model, data and train() function before "
    "it is fine, as long as nothing touches the GPU outside train()."
)


class Distributed:
    """This process's place in a multi-process run: rank, number of processes (world_size),
    GPU index on this machine (local_rank) and the device it trains on."""

    def __init__(self, rank, world_size, local_rank, device):
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.device = device
        backend = dist.get_backend()
        self._comm_device = device if backend == "nccl" else torch.device("cpu")

    @property
    def is_main(self):
        return self.rank == 0

    @classmethod
    def setup(cls, timeout_s=DEFAULT_TIMEOUT_S):
        """The Distributed of this process, creating the process group from torchrun's
        environment variables if needed; None when this is the only training process."""
        if not dist.is_available():
            return None
        if not dist.is_initialized():
            if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
                return None
            missing = [v for v in ("RANK", "MASTER_ADDR", "MASTER_PORT") if v not in os.environ]
            if missing:
                raise RuntimeError(
                    f"[efficio] WORLD_SIZE is {os.environ['WORLD_SIZE']} but {', '.join(missing)} "
                    "is not set. Start the processes with efficio.launch(train) or torchrun."
                )
            local = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
            if _use_nccl():
                torch.cuda.set_device(local)
            dist.init_process_group(
                "nccl" if _use_nccl() else "gloo",
                timeout=datetime.timedelta(seconds=timeout_s),
            )
            atexit.register(_destroy)
        world = dist.get_world_size()
        if world <= 1:
            return None
        rank = dist.get_rank()
        local = int(os.environ.get("LOCAL_RANK", rank))
        if dist.get_backend() == "nccl":
            torch.cuda.set_device(local)
            device = torch.device("cuda", local)
        else:
            device = torch.device("cpu")
        return cls(rank, world, local, device)

    def agree(self, code):
        """The highest code of all processes (each passes its own)."""
        t = torch.tensor([int(code)], dtype=torch.int64, device=self._comm_device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def all_gather(self, obj):
        """A list with every process's obj, in rank order."""
        out = [None] * self.world_size
        dist.all_gather_object(out, obj)
        return out

    def barrier(self):
        if dist.get_backend() == "nccl":
            dist.barrier(device_ids=[self.local_rank])
        else:
            dist.barrier()


def _use_nccl():
    return torch.cuda.is_available() and dist.is_nccl_available()


def _destroy():
    """Close the process group once every process is done with it. Without the barrier, a
    process that finishes first can close its connections while another still uses them,
    and gloo then aborts the other process (SIGABRT, seen on Linux CI). The DDP model is
    often held in reference cycles (Run, closures): collect it first, or it is freed after
    the process group is gone, which aborts the same way."""
    if dist.is_available() and dist.is_initialized():
        gc.collect()
        try:
            dist.barrier()
        except Exception:  # another process already failed; nothing left to wait for
            pass
        dist.destroy_process_group()


def reseed(rank):
    """Give this process its own random streams (dropout, augmentation), derived from the
    current state so the result is the same every time for the same checkpoint."""
    digest = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).digest()
    seed = (int.from_bytes(digest[:8], "little") + rank) % 2**63
    torch.manual_seed(seed)  # also seeds every CUDA device
    random.seed(seed)
    if np is not None:
        np.random.seed(seed % 2**32)


# ---------- splitting the batches ----------
def shard_bounds(n, world_size):
    """(start, end) of each process's part of n samples; the parts differ by at most one."""
    base, extra = divmod(n, world_size)
    bounds, start = [], 0
    for r in range(world_size):
        end = start + base + (1 if r < extra else 0)
        bounds.append((start, end))
        start = end
    return bounds


class _Sharding:
    """Global batches of batch_size from n samples, as on one GPU, and this process's part."""

    def __init__(self, n, batch_size, drop_last, rank, world_size):
        if batch_size < world_size:
            raise ValueError(
                f"[efficio] batch_size {batch_size} is smaller than the number of GPU processes "
                f"({world_size}); each process needs at least one sample per batch"
            )
        self.n, self.batch_size, self.drop_last = n, batch_size, drop_last
        self.rank, self.world_size = rank, world_size

    def __len__(self):
        full, rest = divmod(self.n, self.batch_size)
        # A last batch with fewer samples than processes can't be split: it is skipped.
        return full + (1 if rest and not self.drop_last and rest >= self.world_size else 0)

    def global_size(self, i):
        """Samples in global batch i."""
        full = self.n // self.batch_size
        return self.batch_size if i < full else self.n - full * self.batch_size

    def share(self, i):
        """(samples this process gets, samples in the whole batch) for batch i."""
        size = self.global_size(i)
        start, end = shard_bounds(size, self.world_size)[self.rank]
        return end - start, size

    def part(self, i):
        """(start, end) of this process's part of batch i, as positions in the epoch's order."""
        size = self.global_size(i)
        start, end = shard_bounds(size, self.world_size)[self.rank]
        offset = i * self.batch_size
        return offset + start, offset + end


class ShardedBatchSampler(Sampler):
    """Cuts the sampler's order into the batches one GPU would see, and yields this process's
    part of each. Every process must get the same order from the sampler (sequential, or a
    RandomSampler with a seeded generator, which Run sets up)."""

    def __init__(self, sampler, batch_size, drop_last, rank, world_size):
        self.sampler = sampler
        self.sharding = _Sharding(len(sampler), batch_size, drop_last, rank, world_size)

    def __len__(self):
        return len(self.sharding)

    def share(self, i):
        return self.sharding.share(i)

    def __iter__(self):
        order = list(self.sampler)
        for i in range(len(self.sharding)):
            start, end = self.sharding.part(i)
            yield order[start:end]


class _RankSeed:
    """worker_init_fn that gives each process's DataLoader workers their own random seeds
    (otherwise both processes' workers would draw the same augmentations)."""

    def __init__(self, rank, user_fn):
        self.rank, self.user_fn = rank, user_fn

    def __call__(self, worker_id):
        seed = (torch.initial_seed() + self.rank * 1_000_003) % 2**63
        torch.manual_seed(seed)
        random.seed(seed)
        if np is not None:
            np.random.seed(seed % 2**32)
        if self.user_fn is not None:
            self.user_fn(worker_id)


def shard_loader(loader, rank, world_size):
    """A DataLoader that yields this process's part of each batch. Returns (loader, sharder);
    sharder.share(i) gives (samples here, samples in the batch) for batch i."""
    if not isinstance(loader, DataLoader):
        raise TypeError(
            f"[efficio] multi-GPU training needs a torch DataLoader or a GPULoader, not "
            f"{type(loader).__name__}"
        )
    if isinstance(loader.dataset, IterableDataset):
        raise TypeError(
            "[efficio] multi-GPU training can't split an IterableDataset into the same batches "
            "on every GPU; use a map-style Dataset"
        )
    if loader.batch_size is None:
        raise TypeError(
            "[efficio] multi-GPU training doesn't support a DataLoader with its own "
            "batch_sampler; pass batch_size= and shuffle= instead"
        )
    sampler = loader.sampler
    if type(sampler) is RandomSampler and sampler.generator is None:
        raise TypeError("[efficio] internal: the shuffling sampler has no seeded generator")
    if type(sampler) not in (RandomSampler, SequentialSampler):
        raise TypeError(
            f"[efficio] multi-GPU training supports shuffle=True or shuffle=False, not a "
            f"custom sampler ({type(sampler).__name__}): every GPU must get the same order"
        )
    batch_sampler = ShardedBatchSampler(
        sampler, loader.batch_size, loader.drop_last, rank, world_size
    )
    kwargs = dict(
        batch_sampler=batch_sampler,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        timeout=loader.timeout,
        worker_init_fn=_RankSeed(rank, loader.worker_init_fn),
        generator=loader.generator,
    )
    if loader.num_workers > 0:
        kwargs.update(
            persistent_workers=loader.persistent_workers,
            prefetch_factor=loader.prefetch_factor,
            multiprocessing_context=loader.multiprocessing_context,
        )
    return DataLoader(loader.dataset, **kwargs), batch_sampler


# ---------- starting the processes ----------
def _gpu_count():
    """Number of GPUs, found without initializing CUDA in this process (forking after that
    is unsafe)."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=20)
            if out.returncode == 0:
                return sum(1 for line in out.stdout.splitlines() if line.startswith("GPU "))
        except (OSError, subprocess.SubprocessError):
            pass
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    return torch.cuda.device_count()


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, fn, args, kwargs, world_size, port, timeout_s=DEFAULT_TIMEOUT_S):
    """Body of each started process: set up the process group, run fn, clean up."""
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_WORLD_SIZE=str(world_size),
    )
    nccl = _use_nccl()
    if nccl:
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if nccl else "gloo", timeout=datetime.timedelta(seconds=timeout_s)
    )
    try:
        fn(*args, **kwargs)
    except BaseException as e:
        # The traceback keeps fn's locals (the DDP model) alive; if they were freed after the
        # process group is closed, gloo would abort at exit. Line info stays for the message.
        traceback.clear_frames(e.__traceback__)
        _destroy()
        raise
    _destroy()


def launch(fn, *args, num_gpus=None, **kwargs):
    """Run fn(*args, **kwargs) once per GPU, each process training on its own GPU with
    DistributedDataParallel. Use it in a notebook (Kaggle 2x T4) or a script:

        def train():
            run = efficio.Run(budget="11h")
            ...  # the usual Efficio training code

        efficio.launch(train)

    With one GPU or none (Colab, CPU) it simply calls fn() in this process and returns its
    result, so the same notebook runs everywhere. With several GPUs it returns None once all
    processes have finished, and raises if one of them failed.

    num_gpus: how many GPUs to use (default: all). Needs Linux, and CUDA must not have been
    used in this process before (restart the notebook's kernel if it was)."""
    already = dist.is_available() and dist.is_initialized()
    if already or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError(
            "[efficio] launch() was called inside a process that is already one of several "
            "(torchrun or another launch()). Call the training function directly."
        )
    available = _gpu_count()
    n = available if num_gpus is None else int(num_gpus)
    if n > available:
        raise ValueError(f"[efficio] num_gpus={n}, but this machine has {available} GPU(s)")
    if n <= 1:
        return fn(*args, **kwargs)
    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            "[efficio] launch() with several GPUs needs Linux (Kaggle, Colab or a Linux "
            "machine); on Windows and macOS, train on one GPU"
        )
    if torch.cuda.is_initialized():
        raise RuntimeError(RESTART_MESSAGE)
    print(f"[efficio] launch: starting {n} processes, one per GPU")
    torch.multiprocessing.start_processes(
        _worker,
        args=(fn, args, kwargs, n, _free_port()),
        nprocs=n,
        join=True,
        start_method="fork",
    )
    return None
