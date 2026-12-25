"""The Run class: the one object users interact with.

Usage:
    run = efficio.Run(budget="2h")
    model, optimizer = run.prepare(model, optimizer)
    for batch in run.loop(loader, epochs=20):
        with run.autocast():
            loss = compute_loss(model, batch)
        run.backward(loss)
        run.clip_grad_norm(1.0)      # optional, works with fp16 and gradient accumulation
        run.step()
    run.report()

Out-of-memory recovery: replace autocast() + backward() with backward_batch(), which splits
a batch that doesn't fit into micro-batches and does it again:
    loss = run.backward_batch(batch, loss_fn, loss_reduction="mean")

Several GPUs (Kaggle 2x T4): put the training code in a function and start it with
efficio.launch(train), or run the script with torchrun. Run then trains with
DistributedDataParallel; the loader's batch_size stays the batch the optimizer sees.
"""

import contextlib
import itertools
import time

import torch

from .budget import shutdown
from .checkpoint import CheckpointManager
from .checkpoint.manager import _rng_state, _set_rng_state, run_fingerprint
from .checkpoint.session import CheckpointSession, open_remote
from .data.image_cache import CachedImageDataset
from .env import default_checkpoint_dir, describe, detect_hardware
from .interfaces import Budget, TrainState
from .report.profiler import GpuUtilSampler, Profiler, tips, withheld_tips_note
from .speed.batch_size import REDUCTIONS, MicroBatcher
from .speed.dataloader import optimize_loader, seeded_shuffle
from .speed.gpu_data import GPULoader, fits_on_gpu
from .speed.memory_format import use_channels_last
from .speed.multigpu import ERROR, Distributed, reseed, shard_loader

_END = object()


_QUANTIZED_PARAMS = ("Params4bit", "Int8Params")  # bitsandbytes, matched by name: never imported


def _already_placed(model):
    """Why prepare() must not call model.to(): the model was loaded with a device_map
    (transformers places it, and may refuse .to()), or it holds bitsandbytes-quantized
    weights, which .to() can't move or would re-quantize. None for ordinary models."""
    if getattr(model, "hf_device_map", None):
        return "it was loaded with a device_map"
    if any(type(p).__name__ in _QUANTIZED_PARAMS for p in model.parameters()):
        return "it has 8-bit or 4-bit (bitsandbytes) weights"
    return None


def _move(obj, device, channels_last=False):
    if torch.is_tensor(obj):
        if channels_last and obj.dim() == 4 and obj.is_floating_point():
            return obj.to(device, non_blocking=True, memory_format=torch.channels_last)
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move(v, device, channels_last) for k, v in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # namedtuple: fields by position
        return type(obj)(*(_move(v, device, channels_last) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move(v, device, channels_last) for v in obj)
    return obj


def _decodes_image_files(dataset):
    """True for datasets that read and decode image files on every access, such as
    torchvision ImageFolder or a custom dataset with a list of image paths (report tip)."""
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    if dataset is None or isinstance(dataset, CachedImageDataset):
        return False
    if any(hasattr(dataset, a) for a in ("samples", "imgs", "image_paths", "img_paths")):
        return True
    return "image" in type(dataset).__name__.lower()


def _session_attr(name, doc=None):
    """A Run attribute kept on its CheckpointSession, so both always agree."""
    return property(
        lambda self: getattr(self._session, name),
        lambda self, value: setattr(self._session, name, value),
        doc=doc,
    )


def _make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)  # PyTorch 2.3+
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)  # older PyTorch


class Run:
    """One training run: device and precision choice, data loading, checkpoints, the time
    budget and the end-of-run report.

    budget: e.g. "2h" or "90m"; the run saves and stops 10 minutes before it ends.
    checkpoint_dir: where checkpoints go (default: a sensible folder per platform).
    save_every_minutes: periodic checkpoint interval.
    grad_accum_steps: loader batches (accumulation batches) per optimizer step.
    resume: "auto" (default) or True: continue from the latest checkpoint (in checkpoint_dir,
        or in storage if that one is newer). A checkpoint saved by a different run (other
        parameter names or shapes, or another optimizer type) is never resumed: with "auto"
        a warning is printed and training starts fresh, with True it raises
        CheckpointMismatchError. False: always start fresh.
    optimize_data: tune DataLoaders passed to loop() (workers, pinned memory, prefetching).
    channels_last: "auto", True or False; channels_last memory format for conv models on GPU.
    checkpoint_mode: how checkpoints are stored; any mode can resume from any other.
        "exact" (default, safest): everything at full precision, bit-identical resume.
        "light": weights at full precision, optimizer state in 8 bits; about 2x smaller for
        Adam, the weights resume exactly and the effect on training is tiny.
        "smallest": light plus fp16 weights; about 3x smaller, a slight effect after resume.
    save_trainable_only: "auto" (default: only when some parameters are frozen), True or
        False. Frozen parameters are left out of checkpoints; resuming checks that the
        model's frozen weights are the same ones.
    async_save: write periodic checkpoints in a background thread (default True). Budget,
        shutdown-signal and final saves always finish before training stops.
    storage: also keep checkpoints outside this machine, so the run survives the end of the
        session and can resume on another platform: "hf://user/repo" (a private Hugging Face
        repo, needs efficio[hub]), a folder path such as a mounted Google Drive folder, or an
        efficio.storage.Storage object. Each checkpoint is uploaded in the background after
        it is saved; budget, shutdown-signal and final saves wait for the upload. When there
        is no newer checkpoint on this machine, prepare() downloads the latest one from there.
    keep_remote: how many checkpoints to keep in storage (default 3).
    overwrite_storage: if storage already holds checkpoints of a different run (other
        parameter names or shapes, or another optimizer type), prepare() refuses to start
        unless this is True (default False). With True, that run's checkpoints are never
        resumed and are replaced by this run's as it saves.
    upload_timeout: seconds a budget, shutdown-signal or final save waits for its upload.
    shutdown_when_done: on Colab, release the runtime after run.report() once the final
        checkpoint is confirmed in storage, so no GPU quota is wasted (default False).
    micro_batch_size: for backward_batch() only. None (default): each batch runs whole and
        is split into micro-batches only after an out-of-memory error. A number: never put
        more samples than this in one forward pass (still halved if that doesn't fit).
    sync_batchnorm: multi-GPU only. False (default): each GPU's BatchNorm layers normalize
        its part of the batch, which changes training slightly (a warning says so). True:
        convert them to SyncBatchNorm, which uses the whole batch, at some speed cost.

    With several GPU processes (efficio.launch(train) or torchrun), every process runs the
    same code. Process 0 prints, saves and uploads; all processes stop at the same step. The
    loss passed to backward() must be a mean over the samples of the batch, as most losses
    are by default.
    """

    def __init__(
        self,
        budget=None,
        checkpoint_dir=None,
        save_every_minutes=15,
        grad_accum_steps=1,
        resume="auto",
        verbose=True,
        optimize_data=True,
        channels_last="auto",
        checkpoint_mode="exact",
        save_trainable_only="auto",
        async_save=True,
        storage=None,
        keep_remote=3,
        overwrite_storage=False,
        upload_timeout=120,
        shutdown_when_done=False,
        micro_batch_size=None,
        sync_batchnorm=False,
    ):
        if save_trainable_only not in ("auto", True, False):
            raise ValueError(
                f'save_trainable_only must be "auto", True or False, not {save_trainable_only!r}'
            )
        if resume not in ("auto", True, False):
            raise ValueError(f'resume must be "auto", True or False, not {resume!r}')
        if micro_batch_size is not None and (
            isinstance(micro_batch_size, bool)
            or not isinstance(micro_batch_size, int)
            or micro_batch_size < 1
        ):
            raise ValueError(
                f"micro_batch_size must be None or a whole number >= 1, not {micro_batch_size!r}"
            )
        self.profiler = Profiler()  # setup time is measured from here
        # Several training processes (launch() or torchrun): one GPU each, process 0 talks.
        self._dist = Distributed.setup(timeout_s=max(1800, upload_timeout + 600))
        self.hw = detect_hardware()
        self.device = self._dist.device if self._dist else torch.device(self.hw.device)
        time_budget = Budget.parse(budget)
        self.state = TrainState(grad_accum_steps=grad_accum_steps)
        self.verbose = verbose and self.is_main
        ckpt = CheckpointManager(
            checkpoint_dir
            or default_checkpoint_dir(self.hw.platform, session_disk=storage is not None),
            mode=checkpoint_mode,
            async_save=async_save,
        )
        remote = (  # only process 0 reads and writes storage
            open_remote(storage, keep_remote, ckpt.directory, self.hw.platform, self._log)
            if storage is not None and self.is_main
            else None
        )
        # Resume, save, upload, budget-stop and shutdown decisions; shared with the adapters.
        self._session = CheckpointSession(
            ckpt,
            remote,
            time_budget,
            resume=resume,
            overwrite_storage=overwrite_storage,
            upload_timeout=upload_timeout,
            save_every=save_every_minutes * 60,
            log=self._log,
        )
        self.shutdown_when_done = shutdown_when_done
        self.save_trainable_only = save_trainable_only
        self.optimize_data = optimize_data
        self.channels_last_setting = channels_last
        self.channels_last = False
        self.optimizations = [self.hw.precision]  # what Efficio applied, for the report
        self._gpu = GpuUtilSampler(interval=1.0)
        self._loader_logged = False
        self._gpu_loader_fits = False  # report tip: the dataset could live on the GPU
        self._image_files = False  # report tip: images decoded from files every epoch
        self._shuffle_seed = None  # base seed of a shuffling DataLoader, saved for resume
        self._set_epoch = None

        self.model = self.optimizer = self.scheduler = None
        self.scaler = _make_scaler(self.hw.precision == "fp16")
        self._micro = 0  # accumulation batches since the last optimizer step
        self._micro_batch_size = micro_batch_size
        self._batcher = MicroBatcher(micro_batch_size, self.hw.vram_gb)
        self._resumed_from = None
        self.sync_batchnorm = sync_batchnorm
        self._ddp = None  # the DistributedDataParallel wrapper, made in prepare()
        self._sharder = None  # the loader's split of each batch over the processes
        self._loss_scale = 1.0  # this process's share of the batch, for uneven splits
        self._log(describe(self.hw))
        if self._dist:
            n = self._dist.world_size
            self.optimizations.append(f"{n} GPUs (DistributedDataParallel)")
            self._log(
                f"[efficio] multi-GPU: {n} processes, one per GPU (DistributedDataParallel). "
                "batch_size is the whole batch; each GPU trains on its part of it"
            )
        elif self.hw.gpu_count > 1:
            self._log(
                f"[efficio] note: training on 1 of {self.hw.gpu_count} GPUs. To use all of them, "
                "put the training code in a function train() and call efficio.launch(train)"
            )
        if self.hw.device == "cuda":
            torch.backends.cudnn.benchmark = True
            self.optimizations.append("cudnn.benchmark")
            self._log("[efficio] cudnn.benchmark on")
        if self.remote is not None:
            self._log(
                f"[efficio] storage: {self.remote.storage.describe()} (keeps the last "
                f"{self.remote.keep}); each checkpoint is uploaded in the background"
            )
        if shutdown_when_done:
            self._log(shutdown.startup_notice(self.hw.platform, self.remote is not None))

    # Kept on the CheckpointSession; the names are the ones Run always had.
    ckpt = _session_attr("ckpt", "The CheckpointManager.")
    remote = _session_attr("remote", "The storage's RemoteCheckpoints, or None.")
    budget = _session_attr("budget", "The time Budget.")
    resume = _session_attr("resume")
    overwrite_storage = _session_attr("overwrite_storage")
    upload_timeout = _session_attr("upload_timeout")
    save_every = _session_attr("save_every", "Seconds between periodic saves.")
    _frozen = _session_attr("frozen_tensors")  # frozen parameter tensors, counted in prepare()
    _final_upload = _session_attr("final_upload")  # (path, status) of the last waited upload
    _saves = _session_attr("saves")
    _last_save = _session_attr("last_save")
    _stop_reason = _session_attr("stop_reason")
    _signal_received = _session_attr("signal_received")

    @property
    def is_main(self):
        """True in the process that prints, saves and uploads (process 0, or the only one)."""
        return self._dist is None or self._dist.is_main

    @property
    def world_size(self):
        """The number of training processes (1, or one per GPU with launch()/torchrun)."""
        return self._dist.world_size if self._dist else 1

    # ---------- setup ----------
    def prepare(self, model, optimizer, scheduler=None):
        """Move the model to the device, apply channels_last if chosen and resume from the
        latest checkpoint. Returns (model, optimizer). A model loaded with a device_map or
        quantized with bitsandbytes (QLoRA) is already placed and is left where it is."""
        placed = _already_placed(model)
        if placed:
            self.model = model
            self._log(f"[efficio] model left where it is: {placed}")
        else:
            self.model = model.to(self.device)
        self.optimizer, self.scheduler = optimizer, scheduler
        if self._dist:
            self._prepare_batchnorm()
        use, reason = use_channels_last(self.channels_last_setting, self.hw.device, self.model)
        if use:
            self.model = self.model.to(memory_format=torch.channels_last)
            self.channels_last = True
            self.optimizations.append("channels_last")
            self._log("[efficio] channels_last on (conv model on GPU)")
        elif self.channels_last_setting is True:
            self._log(f"[efficio] channels_last skipped: {reason}")
        frozen = self._frozen = sum(1 for p in self.model.parameters() if not p.requires_grad)
        self.ckpt.trainable_only = (
            frozen > 0 if self.save_trainable_only == "auto" else bool(self.save_trainable_only)
        )
        if self.ckpt.mode == "light":
            self._log(
                "[efficio] checkpoints: light mode (full-precision weights, 8-bit optimizer state)"
            )
        elif self.ckpt.mode == "smallest":
            self._log("[efficio] checkpoints: smallest mode (fp16 weights, 8-bit optimizer state)")
        if self.ckpt.trainable_only and frozen:
            self._log(
                f"[efficio] checkpoints: trainable parameters only "
                f"({frozen} frozen tensors are checked, not saved)"
            )
        self.ckpt.fingerprint = run_fingerprint(self.model, optimizer)
        if self._dist is None:
            self._resume()
            return self.model, self.optimizer
        # Process 0 checks storage and downloads first; the others then load the same file.
        error = None
        if self._dist.is_main:
            try:
                self._resume()
            except BaseException as e:  # tell the others before raising, or they wait forever
                error = e
        if self._dist.agree(ERROR if error is not None else 0) == ERROR:
            if error is not None:
                raise error
            raise RuntimeError("[efficio] process 0 failed while resuming; see its error above")
        if not self._dist.is_main:
            self._resume()
        self._restore_rank_rng()
        from torch.nn.parallel import DistributedDataParallel

        ids = [self._dist.local_rank] if self.device.type == "cuda" else None
        self._ddp = DistributedDataParallel(self.model, device_ids=ids)
        return self._ddp, self.optimizer

    def _resume(self):
        if self.remote is not None:
            self._session.check_storage_owner()
        if not self.resume:
            return
        saved = self._session.load_latest(self.model, self.optimizer, self.scheduler, self.scaler)
        if saved is not None:
            for k, v in saved.items():
                setattr(self.state, k, v)
            self._resumed_from = (saved["epoch"], saved["batch_in_epoch"])
            self._shuffle_seed = self.ckpt.extra.get("shuffle_seed")
            self._resume_micro_batch(self.ckpt.extra.get("micro_batch"))
            self._log(
                f"[efficio] resumed from epoch {saved['epoch']}, "
                f"batch {saved['batch_in_epoch']}, step {saved['step']}"
            )

    def _restore_rank_rng(self):
        """Multi-GPU: each process gets its own random streams back after a resume with the
        same number of processes; otherwise (fresh start, other GPU count) processes other
        than 0 get new ones derived from the restored state."""
        rank = self._dist.rank
        saved = self.ckpt.extra.get("rank_rng") if self._resumed_from else None
        same = saved and self.ckpt.extra.get("world_size") == self._dist.world_size
        if same and rank < len(saved):
            _set_rng_state(saved[rank])
        elif rank > 0:
            reseed(rank)
        if self._resumed_from and not same:
            self._log(
                "[efficio] resumed with a different number of GPUs: the data order is the same, "
                "random draws such as dropout differ from an uninterrupted run"
            )

    def _prepare_batchnorm(self):
        norms = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)
        if not any(isinstance(m, norms) for m in self.model.modules()):
            return
        if self.sync_batchnorm:
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            self.optimizations.append("SyncBatchNorm")
            self._log("[efficio] BatchNorm layers use the whole batch across GPUs (SyncBatchNorm)")
        else:
            self._log(
                "[efficio] WARNING: the model has BatchNorm layers. Each GPU normalizes its part "
                "of the batch with its own statistics, which changes training slightly compared "
                "with one GPU. Pass Run(sync_batchnorm=True) to use the whole batch (slower)."
            )

    def _resume_micro_batch(self, saved):
        size = MicroBatcher.resume_size(saved, self._micro_batch_size, self.hw.vram_gb)
        self._batcher.size = size
        if size is not None and self._micro_batch_size is None:
            self._batcher.batch_size = saved.get("batch_size")
            self._log(
                f"[efficio] micro-batches: starting at {size} samples per pass, the size this "
                "run needed before the resume"
            )

    @contextlib.contextmanager
    def autocast(self):
        """Mixed precision context for the forward pass: fp16 or bf16 on GPU, no-op on CPU.
        Multi-GPU with gradient accumulation: also skips the gradient exchange between GPUs on
        the batches before an optimizer step (it happens once, on the last one)."""
        with contextlib.ExitStack() as stack:
            if self._ddp is not None and self._micro + 1 < self.state.grad_accum_steps:
                stack.enter_context(self._ddp.no_sync())
            if self.hw.precision != "fp32" and self.device.type == "cuda":
                dtype = torch.bfloat16 if self.hw.precision == "bf16" else torch.float16
                stack.enter_context(torch.autocast(device_type="cuda", dtype=dtype))
            yield

    @contextlib.contextmanager
    def evaluate_mode(self):
        """For validation: model.eval(), no gradients and the run's mixed precision. The
        model's previous train/eval mode is restored afterwards."""
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad(), self.autocast():
                yield
        finally:
            self.model.train(was_training)

    # ---------- training loop ----------
    def loop(self, loader, epochs, gpu_transform=None):
        """Yields batches already on the right device. Skips work done before a resume
        and stops cleanly (with a checkpoint) when the time budget runs low.

        gpu_transform: optional function applied to each batch after it is on the device
        (without gradients), e.g. efficio.on_inputs(augment) for GPU augmentation. Its
        randomness comes from the global torch RNG, which checkpoints save."""
        loader = self._prepare_loader(loader)
        prof = self.profiler
        if self._stop_reason == "finished":  # an earlier loop() ended normally; train again
            self._stop_reason = None
        old_handler = self._session.install_signal_handler()
        try:
            for epoch in range(self.state.epoch, epochs):
                self.state.epoch = epoch
                skip = start = self.state.batch_in_epoch
                if hasattr(loader, "set_epoch"):
                    loader.set_epoch(epoch)
                if self._set_epoch is not None:
                    self._set_epoch(epoch)  # same shuffle order as before a resume
                rng_before_skip = None
                if skip and hasattr(loader, "set_start_batch"):
                    loader.set_start_batch(skip)  # GPULoader: jump there without loading
                else:
                    start = 0
                    if skip:
                        # Loading the skipped batches may draw random augmentations; put the
                        # RNG back afterwards so the next batch continues the saved stream.
                        rng_before_skip = _rng_state()
                batches = iter(loader)
                for i in itertools.count(start):
                    if rng_before_skip is not None and i == skip:
                        _set_rng_state(rng_before_skip)
                        rng_before_skip = None
                    wait_start = time.perf_counter()
                    batch = next(batches, _END)
                    if batch is _END:
                        break
                    if i < skip:  # already trained before the resume
                        continue  # (DataLoader: data is still loaded, then dropped)
                    fetched = time.perf_counter()
                    if self.state.batch_size == 0 and getattr(loader, "batch_size", None):
                        self.state.batch_size = loader.batch_size
                    if self._sharder is not None:  # uneven split: weight this GPU's share
                        here, whole = self._sharder.share(i)
                        self._loss_scale = self.world_size * here / whole
                    self.state.batch_in_epoch = i + 1
                    # Time up to the first trained batch (worker start-up, resume skipping) is setup
                    first = prof.first_batch_at is None
                    if first:
                        prof.first_batch(fetched)
                        # Start sampling only now: DataLoader workers are already forked
                        # (forking with a running thread can deadlock) and setup is excluded
                        if self.hw.device == "cuda" and self.is_main:
                            self._gpu.start()
                    batch = _move(batch, self.device, self.channels_last and not gpu_transform)
                    if gpu_transform is not None:
                        with torch.no_grad():
                            batch = gpu_transform(batch)
                        if self.channels_last:  # the transform makes new float images
                            batch = _move(batch, self.device, True)
                    yield batch
                    prof.add_step(
                        0.0 if first else fetched - wait_start, time.perf_counter() - fetched
                    )
                    if self._stop_reason:
                        return
                if rng_before_skip is not None:  # epoch shorter than the skip
                    _set_rng_state(rng_before_skip)
                self.state.epoch, self.state.batch_in_epoch = epoch + 1, 0
            self._stop_reason = self._stop_reason or "finished"
            self.save()
        finally:
            self._gpu.stop()
            prof.finish()
            self._session.restore_signal_handler(old_handler)

    def _prepare_loader(self, loader):
        if isinstance(loader, GPULoader):
            self._note_optimization("GPULoader (data on the GPU)")
            if self._dist:
                loader.to(self.device)  # each process keeps the data on its own GPU
                loader.shard(self._dist.rank, self._dist.world_size)
                self._sharder = loader
                self.state.batch_size = loader.batch_size
            return loader
        if self.hw.device == "cuda":
            self._gpu_loader_fits = fits_on_gpu(getattr(loader, "dataset", None), self.device)
        self._image_files = _decodes_image_files(getattr(loader, "dataset", None))
        if self.optimize_data:
            loader, changes = optimize_loader(loader, self.hw, processes=self.world_size)
            applied = [c for c in changes if not c.startswith(("unchanged", "already", "note"))]
            if applied:
                self._note_optimization(f"dataloader ({', '.join(applied)})")
            if not self._loader_logged:
                self._log(f"[efficio] dataloader: {', '.join(changes)}")
                self._loader_logged = True
        loader, self._set_epoch = seeded_shuffle(loader, self._shuffle_seed)
        if self._set_epoch is not None:
            self._shuffle_seed = self._set_epoch.base_seed
        if self._dist:
            self.state.batch_size = loader.batch_size
            loader, self._sharder = shard_loader(loader, self._dist.rank, self._dist.world_size)
        return loader

    def _note_optimization(self, text):
        if text not in self.optimizations:  # loop() may be called more than once
            self.optimizations.append(text)

    def backward(self, loss):
        """Backward pass with gradient scaling (fp16) and gradient accumulation."""
        if self._loss_scale != 1.0:  # multi-GPU, uneven split of this batch
            loss = loss * self._loss_scale
        self.scaler.scale(loss / self.state.grad_accum_steps).backward()

    def backward_batch(self, batch, loss_fn, loss_reduction, split_fn=None):
        """Forward and backward pass for one batch, with out-of-memory recovery. Use it
        instead of `with run.autocast(): loss = ...` plus run.backward(loss).

        loss_fn(batch) returns the scalar loss of a batch (or of a piece of it). It runs
        under autocast and may run more than once, so it must not have side effects such as
        adding to a metric. On torch.cuda.OutOfMemoryError the batch is split into smaller
        micro-batches whose gradients add up to the whole batch's, and done again; the
        optimizer still sees the whole batch, and the smaller size is kept for later batches.

        loss_reduction (required, Efficio can't detect it): "mean" if the loss is a mean
        over the samples, "sum" if it is a sum, or a function count(batch) -> number when
        it is a mean over something else, e.g. non-padding tokens:
        lambda b: (b["labels"] != -100).sum().
        split_fn(batch, start, end): optional, returns samples start:end of the batch, for
        batches Efficio can't split itself (tensors along dimension 0, dicts, tuples, lists,
        namedtuples).

        Returns the detached loss of the whole batch, for logging. Don't split losses that
        compare samples in the batch (contrastive, triplet, batch-wise Dice or F1): use
        run.backward() for those.
        """
        if self.model is None:
            raise RuntimeError("call run.prepare(model, optimizer) before backward_batch()")
        if not (loss_reduction in REDUCTIONS or callable(loss_reduction)):
            raise ValueError(
                'loss_reduction must be "mean", "sum" or a function count(batch) -> number, '
                f"not {loss_reduction!r}"
            )
        if self._batcher.failed:
            raise RuntimeError(
                "backward_batch() failed earlier in this run because one sample did not fit in "
                "GPU memory; run the same code again to resume from the last checkpoint"
            )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_world_size() > 1:
                raise RuntimeError(
                    "backward_batch() supports one training process; out-of-memory recovery "
                    "with several GPUs is planned for a later release. Use autocast() and "
                    "backward() with multi-GPU training"
                )
        return self._batcher.run(
            batch,
            loss_fn,
            loss_reduction,
            model=self.model,
            params=self._grad_params(),
            autocast=self.autocast,
            backward=self.backward,
            split_fn=split_fn,
        )

    def _grad_params(self):
        """The model's and the optimizer's parameters, each once."""
        seen, params = set(), []
        groups = [{"params": list(self.model.parameters())}] + list(self.optimizer.param_groups)
        for group in groups:
            for p in group["params"]:
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def clip_grad_norm(self, max_norm, norm_type=2.0):
        """Clip the gradient norm of the optimizer's parameters. Call it between backward()
        and step(). With fp16 the gradients are unscaled first, so max_norm is in real units.
        With gradient accumulation it only acts on the micro-batch where step() will update
        the weights. Returns the total norm before clipping, or None when it did nothing."""
        if self._micro + 1 < self.state.grad_accum_steps:
            return None  # gradients are still accumulating
        self.scaler.unscale_(self.optimizer)  # no-op when the scaler is disabled
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        return torch.nn.utils.clip_grad_norm_(params, max_norm, norm_type)

    def step(self):
        """Optimizer and scheduler step once enough micro-batches have accumulated; also
        saves periodically and stops when the time budget runs low."""
        self._micro += 1
        if self._micro < self.state.grad_accum_steps:
            return
        self._micro = 0
        if self._dist is None:  # with several processes: in _maybe_save_or_stop()
            self._session.check()  # raise a failed background save or upload here, not later
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()
        self.state.step += 1
        self._maybe_save_or_stop()

    # ---------- checkpointing and budget ----------
    def save(self, blocking=True):
        """Save a checkpoint now and return its path. By default it waits until the file is
        written; blocking=False writes it in the background when async_save is on. With
        storage set, the file is then uploaded; a blocking save also waits for the upload
        (up to upload_timeout seconds) and says whether it succeeded."""
        if self._batcher.failed:
            raise RuntimeError(
                "not saving: backward_batch() failed because one sample did not fit in GPU "
                "memory, so this point in the epoch was never trained. The last checkpoint is "
                "from the last complete step; run the same code again to resume from it."
            )
        extra = {}
        if self._shuffle_seed is not None:
            extra["shuffle_seed"] = self._shuffle_seed
        micro = self._batcher.to_extra()
        if micro is not None:
            extra["micro_batch"] = micro
        if self._dist:  # every process calls save(); process 0 writes
            rngs = self._dist.all_gather(_rng_state())
            path = None
            if self._dist.is_main:
                extra.update(rank_rng=rngs, world_size=self._dist.world_size)
                path = self._session.save(
                    self.state,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    self.scaler,
                    extra=extra,
                    blocking=blocking,
                )
            if blocking:  # the others wait until the file (and its upload) is done
                self._dist.barrier()
            return path
        return self._session.save(
            self.state,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            extra=extra or None,
            blocking=blocking,
        )

    def _maybe_save_or_stop(self):
        if self._dist:
            action = self._agreed_action()
        else:
            action = self._session.poll()
        if action == "stop":
            self.save()  # waits for any background save, then writes
        elif action == "save":
            self.save(blocking=False)

    def _agreed_action(self):
        """Multi-GPU: all processes take the same decision after each step, or one would wait
        for the others forever. The highest wish wins: an error in one process, a shutdown
        signal, the budget, then a periodic save (process 0's clock decides those)."""
        error = None
        try:
            self._session.check()
        except Exception as e:
            error = e
        wish = self._session.wanted(periodic=self._dist.is_main)
        agreed = self._dist.agree(ERROR if error is not None else wish)
        if agreed == ERROR:
            if error is not None:
                raise error
            raise RuntimeError("[efficio] another GPU process failed; see its error above")
        return self._session.apply(agreed)

    @property
    def should_stop(self):
        """True when the run stopped early (time budget or shutdown signal)."""
        return self._session.should_stop

    # ---------- reporting ----------
    def report(self):
        """Print the end-of-run report: progress, time split, GPU use and tips. With several
        GPU processes only process 0 prints it."""
        if not self.is_main:
            return
        mins = self.budget.elapsed() / 60
        lines = [
            "[efficio] ---- run report ----",
            f"  platform/device : {self.hw.platform} / {self.hw.device} ({self.hw.precision})",
            f"  resumed from    : {self._resumed_from or 'fresh start'}",
            f"  reached         : epoch {self.state.epoch}, step {self.state.step}",
            f"  time this run   : {mins:.1f} min",
            f"  checkpoints     : {self._saves} saved to {self.ckpt.directory}",
            f"  ended because   : {self._stop_reason or 'loop not finished'}",
        ]
        micro_line = self._batcher.report_line()
        if micro_line:
            lines.append(micro_line)
        lines += self._session.report_lines()
        prof = self.profiler
        util = self._gpu.average
        lines += [
            f"  setup / training: {prof.setup_s / 60:.1f} min / {prof.train_s / 60:.1f} min "
            f"(setup {prof.setup_pct:.0f}% of total)",
            f"  data-wait       : {prof.data_wait_pct:.0f}% of training time",
            f"  GPU utilization : {f'{util:.0f}% average' if util is not None else 'not measured'}"
            + (" (GPU 0)" if self._dist and util is not None else ""),
        ]
        if self.hw.device == "cuda":
            lines.append(f"  GPU session used: {mins:.1f} min")
        applied = list(self.optimizations)
        if self._batcher.last_split is not None:
            applied.append(f"micro-batches of {self._batcher.last_split[2]}")
        lines.append(f"  optimizations   : {', '.join(applied)}")
        advice = (
            tips(
                prof.data_wait_pct,
                util,
                prof.setup_pct,
                on_gpu=self.hw.device == "cuda",
                gpu_loader_fits=self._gpu_loader_fits,
                image_files=self._image_files,
                train_s=prof.train_s,
            )
            if prof.steps
            else []
        )
        if advice:
            lines.append("  tips:")
            lines += ["    - " + t.replace("\n", "\n        ") for t in advice]
        note = (
            withheld_tips_note(
                prof.data_wait_pct,
                util,
                prof.setup_pct,
                prof.train_s,
                on_gpu=self.hw.device == "cuda",
                gpu_loader_fits=self._gpu_loader_fits,
                image_files=self._image_files,
            )
            if prof.steps
            else None
        )
        if note:
            lines.append("  note: " + note)
        print("\n".join(lines))
        self._maybe_shut_down()

    def _maybe_shut_down(self):
        """shutdown_when_done: release the Colab runtime, only once training ended and the
        final checkpoint is confirmed in storage."""
        self._session.maybe_shut_down(self.hw.platform, self.shutdown_when_done)

    def _log(self, msg):
        if self.verbose:
            print(msg)
