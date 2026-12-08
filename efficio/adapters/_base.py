"""What the Hugging Face Trainer and Lightning adapters share: the settings that mirror
efficio.Run, the CheckpointSession, choosing the checkpoint to resume from, the budget and
shutdown-signal decision after each optimizer step, and the end-of-run report.

The framework owns the training loop, so the adapters react in its callback hooks and can
only ask it to stop (see docs/adapters-design.md).
"""

import time

from ..budget import shutdown
from ..checkpoint import CheckpointManager
from ..checkpoint.manager import DifferentRunError, parameters_match, run_fingerprint
from ..checkpoint.session import CheckpointSession, open_remote
from ..env import default_checkpoint_dir, describe, detect_hardware
from ..interfaces import Budget, TrainState
from ..report.profiler import GpuUtilSampler

# The optimizer type in a fingerprint before the framework has created the optimizer.
_NO_OPTIMIZER_YET = "optimizer not created yet"


class AdapterBase:
    """Settings as in efficio.Run: budget, checkpoint_dir, save_every_minutes, resume,
    checkpoint_mode, save_trainable_only, async_save, storage, keep_remote,
    overwrite_storage, upload_timeout, shutdown_when_done and verbose."""

    framework = "the framework"

    def __init__(
        self,
        budget=None,
        checkpoint_dir=None,
        save_every_minutes=15,
        resume="auto",
        checkpoint_mode="exact",
        save_trainable_only="auto",
        async_save=True,
        storage=None,
        keep_remote=3,
        overwrite_storage=False,
        upload_timeout=120,
        shutdown_when_done=False,
        verbose=True,
    ):
        if save_trainable_only not in ("auto", True, False):
            raise ValueError(
                f'save_trainable_only must be "auto", True or False, not {save_trainable_only!r}'
            )
        if resume not in ("auto", True, False):
            raise ValueError(f'resume must be "auto", True or False, not {resume!r}')
        self.verbose = verbose
        self.hw = detect_hardware()
        time_budget = Budget.parse(budget)  # the budget clock starts here
        ckpt = CheckpointManager(
            checkpoint_dir
            or default_checkpoint_dir(self.hw.platform, session_disk=storage is not None),
            mode=checkpoint_mode,
            async_save=async_save,
        )
        remote = (
            open_remote(storage, keep_remote, ckpt.directory, self.hw.platform, self._log)
            if storage is not None
            else None
        )
        self.session = CheckpointSession(
            ckpt,
            remote,
            time_budget,
            resume=resume,
            overwrite_storage=overwrite_storage,
            upload_timeout=upload_timeout,
            save_every=save_every_minutes * 60,
            log=self._log,
        )
        self.state = TrainState()
        self.save_trainable_only = save_trainable_only
        self.shutdown_when_done = shutdown_when_done
        self.resumed_from = None  # (epoch, step) of the checkpoint resumed from
        self._resumed_fingerprint = None
        self._prepared = False  # resume_from() was called
        self._started = False  # training started (the real fingerprint is known)
        self._start_time = time.time()
        self._gpu = GpuUtilSampler(interval=1.0)
        self._old_handler = None
        self._log(describe(self.hw))
        if remote is not None:
            self._log(
                f"[efficio] storage: {remote.storage.describe()} (keeps the last "
                f"{remote.keep}); each checkpoint is uploaded in the background"
            )
        if shutdown_when_done:
            self._log(shutdown.startup_notice(self.hw.platform, remote is not None))

    @property
    def ckpt(self):
        return self.session.ckpt

    @property
    def remote(self):
        return self.session.remote

    @property
    def budget(self):
        """The time Budget, as run.budget. Its safety_margin_seconds (default 600) is how
        long before the end training stops and saves."""
        return self.session.budget

    @property
    def should_stop(self):
        """True when training stopped early (time budget or shutdown signal)."""
        return self.session.should_stop

    # ---------- before training ----------
    def _check_single_process(self, world_size):
        if world_size and world_size > 1:
            raise RuntimeError(
                f"Efficio's {self.framework} adapter supports one training process; this run "
                f"has {world_size}. Multi-GPU training (DDP) is planned for a later release. "
                "One process on several GPUs (DataParallel) is supported."
            )

    def _prepare_model(self, model):
        """Before choosing a checkpoint: trainable-only setting, a fingerprint that is
        completed once the optimizer exists, and the storage owner check."""
        frozen = sum(1 for p in model.parameters() if not p.requires_grad)
        self.session.frozen_tensors = frozen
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
        self.ckpt.fingerprint = run_fingerprint(model, _NO_OPTIMIZER_YET)
        self.session.fingerprint_model = model
        if self.remote is not None:
            self.session.check_storage_owner()
        self._prepared = True

    def _read_resume(self, model):
        """The read() payload of the checkpoint to resume from (on this machine, or a newer
        one downloaded from storage), or None. A different run's checkpoint is skipped with a
        warning (resume="auto") or raises (resume=True)."""
        if not self.session.resume:
            return None
        path = self.session.resume_file()
        if path is None:
            return None
        payload = self.ckpt.read(path)
        saved = payload["meta"].get("fingerprint")
        if not parameters_match(saved, model):
            where = f"{path} (step {payload['train_state']['step']})"
            return self.session.handle_different_run(
                DifferentRunError(where, saved, self.ckpt.fingerprint)
            )
        self._resumed_fingerprint = saved
        ts = payload["train_state"]
        self.resumed_from = (ts["epoch"], ts["step"])
        return payload

    def _require_prepared(self, call):
        if not self._prepared:
            raise RuntimeError(
                f"call {call} before training starts, also on a fresh start: Efficio chooses "
                "the checkpoint to resume from there and checks the storage"
            )

    # ---------- training ----------
    def _training_started(self, model, optimizer):
        """The optimizer exists now: complete the fingerprint, catch shutdown signals and
        start the GPU utilization sampler."""
        fp = run_fingerprint(model, optimizer)
        saved = self._resumed_fingerprint
        if saved and saved.get("optimizer") not in (None, fp["optimizer"]):
            print(
                f"[efficio] WARNING: resumed a checkpoint saved with {saved.get('optimizer')}, "
                f"but this run uses {fp['optimizer']}. The optimizer state may not fit; new "
                "checkpoints are saved for this run's optimizer."
            )
        self.ckpt.fingerprint = fp
        self.session.fingerprint_model = None
        self._started = True
        if self.hw.device == "cuda":
            self._gpu.start()

    def _decide(self):
        """After an optimizer step: "stop" (save and wait, then stop), "save" (a periodic
        background save) or None."""
        self.session.check()  # raise a failed background save or upload here
        return self.session.poll()

    def _training_ended(self):
        self._gpu.stop()
        self.session.restore_signal_handler(self._old_handler)
        self._old_handler = None

    # ---------- report ----------
    def report(self):
        """Print the end-of-run report: progress, checkpoints, storage and GPU use."""
        mins = (time.time() - self._start_time) / 60
        util = self._gpu.average
        lines = [
            "[efficio] ---- run report ----",
            f"  platform/device : {self.hw.platform} / {self.hw.device}",
            f"  trainer         : {self.framework}",
            "  resumed from    : "
            + (
                f"epoch {self.resumed_from[0]}, step {self.resumed_from[1]}"
                if self.resumed_from
                else "fresh start"
            ),
            f"  reached         : epoch {self.state.epoch}, step {self.state.step}",
            f"  time this run   : {mins:.1f} min",
            f"  checkpoints     : {self.session.saves} saved to {self.ckpt.directory}",
            f"  ended because   : {self.session.stop_reason or 'training not finished'}",
        ]
        lines += self.session.report_lines()
        lines.append(
            f"  GPU utilization : {f'{util:.0f}% average' if util is not None else 'not measured'}"
        )
        print("\n".join(lines))
        self.session.maybe_shut_down(self.hw.platform, self.shutdown_when_done)

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def _warn_once(self, key, msg):
        seen = self.__dict__.setdefault("_warned", set())
        if key not in seen:
            seen.add(key)
            print(f"[efficio] WARNING: {msg}")


def unwrap_model(model):
    """The model inside DataParallel / DistributedDataParallel (no "module." prefix in the
    fingerprint, so a Kaggle 2x T4 run resumes on a 1-GPU Colab)."""
    import torch

    wrappers = (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)
    while isinstance(model, wrappers):
        model = model.module
    return model


def unwrap_optimizer(optimizer):
    """The torch optimizer inside accelerate's AcceleratedOptimizer or Lightning's
    LightningOptimizer, so the fingerprint names the real optimizer type."""
    import torch

    for _ in range(3):
        if type(optimizer).__name__ not in ("AcceleratedOptimizer", "LightningOptimizer"):
            break
        inner = getattr(optimizer, "optimizer", None) or getattr(optimizer, "_optimizer", None)
        if not isinstance(inner, torch.optim.Optimizer):
            break
        optimizer = inner
    return optimizer
