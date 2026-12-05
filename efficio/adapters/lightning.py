"""Efficio for PyTorch Lightning: time budget, checkpoint modes, storage and resume as a
Lightning Callback plus a checkpoint I/O plugin. Needs `pip install "efficio[lightning]"`
(the `lightning` package; `import lightning.pytorch as pl`).

    efficio_cb = LightningCallback(budget="2h", storage="hf://user/repo")  # create first
    trainer = pl.Trainer(max_epochs=20, precision="16-mixed", callbacks=[efficio_cb],
                         plugins=[efficio_cb.checkpoint_io], enable_checkpointing=False)
    trainer.fit(model, train_loader, ckpt_path=efficio_cb.resume_from(trainer, model))
    efficio_cb.report()

Lightning builds its own checkpoint dict (weights, optimizers, schedulers, loop progress,
callbacks, precision state). The plugin stores that dict in Efficio's format and mode, and
Lightning restores it itself from the path resume_from() returns. Efficio restores the
global RNG states, which Lightning does not.
"""

import os
import re

import lightning.pytorch as pl
from lightning.pytorch.plugins.io import TorchCheckpointIO

from ..checkpoint import CheckpointManager
from ..checkpoint.manager import _rng_state, _set_rng_state, _to_cpu, tensor_signature
from ._base import AdapterBase, unwrap_optimizer

_FILE = re.compile(r"ckpt_step\d+\.pt$")
_KEY = "lightning"  # the rest of Lightning's checkpoint dict, in the checkpoint's extra


class LightningCallback(AdapterBase, pl.Callback):
    """A Lightning Callback with Efficio's budget stop, checkpoints, storage and resume.
    The arguments are the ones of efficio.Run that Lightning doesn't own: budget,
    checkpoint_dir, save_every_minutes, resume, checkpoint_mode, save_trainable_only,
    async_save, storage, keep_remote, overwrite_storage, upload_timeout,
    shutdown_when_done and verbose. Precision, gradient accumulation and data loading stay
    the Trainer's settings.

    Create it before loading the model and data: the budget clock starts here. Pass it in
    callbacks=[...] and its checkpoint_io in plugins=[...], and pass
    resume_from(trainer, model) as trainer.fit(..., ckpt_path=...), also on a fresh start
    (it returns None then).
    """

    framework = "PyTorch Lightning"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if _version(pl.__version__) < (2, 5):
            self._warn_once(
                "version",
                f"lightning {pl.__version__} trains one extra step after resuming from a "
                "checkpoint saved during an epoch; use lightning 2.5 or newer.",
            )
        self.checkpoint_io = EfficioCheckpointIO(self)
        self._module = None
        self._rng_to_restore = None
        self._background = False  # the next save through checkpoint_io may run in background

    # ---------- resume ----------
    def resume_from(self, trainer, model):
        """Choose the checkpoint to resume from (this machine's, or a newer one in storage).
        Returns its path for trainer.fit(..., ckpt_path=...), or None to start fresh."""
        self._check_single_process(getattr(trainer, "world_size", 1))
        if trainer.strategy.checkpoint_io is not self.checkpoint_io:
            raise RuntimeError(
                "pass plugins=[efficio_cb.checkpoint_io] to pl.Trainer(...): Lightning "
                "saves and loads Efficio's checkpoints through it"
            )
        self._module = model
        self._prepare_model(model)
        payload = self._read_resume(model)
        if payload is None:
            return None
        if _KEY not in (payload.get("extra") or {}):
            from ..checkpoint.manager import CheckpointMismatchError

            raise CheckpointMismatchError(
                f"{payload['path']} was not saved by LightningCallback, so it has no "
                "Lightning state to resume from. Use another checkpoint_dir."
            )
        self.checkpoint_io.payload = payload  # read once; load_checkpoint() uses it
        ts = payload["train_state"]
        self._log(
            f"[efficio] resuming from epoch {ts['epoch']}, step {ts['step']} "
            f"({payload['meta'].get('mode', 'exact')} checkpoint {payload['path']})"
        )
        return payload["path"]

    # ---------- Lightning hooks ----------
    def on_fit_start(self, trainer, pl_module):
        # Lightning has read the checkpoint by now, but not yet created the training data
        # iterator, which draws the shuffle order from the global RNG.
        self._restore_rng()

    def _restore_rng(self):
        if self._rng_to_restore is not None:  # Lightning restores everything but the RNG
            _set_rng_state(self._rng_to_restore)
            self._rng_to_restore = None

    def on_train_start(self, trainer, pl_module):
        self._check_single_process(trainer.world_size)
        self._require_prepared("efficio_cb.resume_from(trainer, model)")
        self._module = pl_module
        optimizers = trainer.optimizers
        self._training_started(
            pl_module, unwrap_optimizer(optimizers[0]) if optimizers else "no optimizer"
        )
        self._restore_rng()  # strategies that load the checkpoint after on_fit_start
        if self.session.stop_reason == "finished":  # an earlier fit() ended; train again
            self.session.stop_reason = None
        self._check_settings(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if getattr(trainer, "received_sigterm", False):  # Lightning catches SIGTERM itself
            self.session.signal_received = True
        accumulate = max(1, int(trainer.accumulate_grad_batches))
        last = trainer.fit_loop.epoch_loop.batch_progress.is_last_batch
        if (batch_idx + 1) % accumulate and not last and not self.session.signal_received:
            return  # mid-accumulation: a save now would drop the partial gradients
        s = self.state
        s.step, s.epoch, s.batch_in_epoch = (
            trainer.global_step,
            trainer.current_epoch,
            batch_idx + 1,
        )
        s.grad_accum_steps = accumulate
        action = self._decide()
        if action == "stop":
            if self.session.signal_received:
                self._warn_once("sigterm", "shutdown signal: saving now; fit() then raises")
            self._save(trainer, blocking=True)
            trainer.should_stop = True
            if trainer.fit_loop.min_steps or trainer.fit_loop.min_epochs:
                self._warn_once(
                    "min",
                    "the Trainer's min_steps / min_epochs may keep training after the budget "
                    "stop was requested; the run can overrun the budget.",
                )
        elif action == "save":
            self._save(trainer, blocking=False)

    def on_train_end(self, trainer, pl_module):
        try:
            if self._started and not self.session.should_stop:
                s = self.state
                s.step, s.epoch, s.batch_in_epoch = trainer.global_step, trainer.current_epoch, 0
                self.session.stop_reason = "finished"
                self._save(trainer, blocking=True)
        finally:
            self._training_ended()

    def on_exception(self, trainer, pl_module, exception):
        # Lightning raises SIGTERMException at the end of the batch on which it caught a
        # shutdown signal, possibly after on_train_batch_end looked: save then.
        try:
            sigterm = type(exception).__name__ == "SIGTERMException"
            if sigterm and self._started and self.session.stop_reason is None:
                self.session.signal_received = True
                self.session.stop_reason = "shutdown signal"
                self._log("[efficio] stopping: shutdown signal")
                self.state.step, self.state.epoch = trainer.global_step, trainer.current_epoch
                self._save(trainer, blocking=True)
        finally:
            self._training_ended()

    # ---------- helpers ----------
    def _save(self, trainer, blocking):
        self._background = not blocking
        try:
            self.session.save_with(lambda: self._write(trainer), self.state, blocking=blocking)
        finally:
            self._background = False

    def _write(self, trainer):
        path = self.ckpt._path(self.state.step)
        trainer.save_checkpoint(path)  # Lightning builds the dict; checkpoint_io writes it
        return path

    def _check_settings(self, trainer):
        if trainer.checkpoint_callbacks:
            self._warn_once(
                "pl_save",
                "a ModelCheckpoint callback also saves checkpoints. That doubles disk use and "
                "save time, and its files are not uploaded to storage. Pass "
                "enable_checkpointing=False unless you need its best-model files.",
            )
        if self.hw.device == "cuda":
            precision = str(trainer.precision)
            if precision.startswith("32") or precision.startswith("64"):
                better = "bf16-mixed" if self.hw.bf16_native else "16-mixed"
                self._warn_once(
                    "precision",
                    f"Lightning trains in {precision} on {self.hw.gpu_name}; "
                    f'precision="{better}" is usually much faster.',
                )
            elif precision.startswith("bf16") and not self.hw.bf16_native:
                self._warn_once(
                    "precision",
                    f"bf16 is emulated and slow on {self.hw.gpu_name}; use "
                    'precision="16-mixed" instead.',
                )


def _version(text):
    parts = []
    for p in str(text).split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


class EfficioCheckpointIO(TorchCheckpointIO):
    """Writes Lightning checkpoints into Efficio's checkpoint folder in the chosen mode
    (exact / light / smallest, trainable-only), atomically, keeping the newest ones.
    Files outside that folder (a ModelCheckpoint's) are read and written as Lightning
    normally does."""

    def __init__(self, callback):
        super().__init__()
        self.callback = callback
        self.payload = None  # read by resume_from(), used by load_checkpoint()

    def _ours(self, path):
        path = os.path.abspath(str(path))
        folder = os.path.abspath(self.callback.ckpt.directory)
        return os.path.dirname(path) == folder and bool(_FILE.search(path))

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        if not self._ours(path):
            return super().save_checkpoint(checkpoint, path, storage_options)
        cb = self.callback
        ckpt = cb.ckpt
        rest = {k: v for k, v in checkpoint.items() if k not in ("state_dict", "optimizer_states")}
        model_sd = checkpoint.get("state_dict", {})
        frozen = set()
        if ckpt.trainable_only and cb._module is not None:
            frozen = {n for n, p in cb._module.named_parameters() if not p.requires_grad}
        frozen_sig = {k: tensor_signature(model_sd[k]) for k in sorted(frozen) if k in model_sd}
        optimizers = list(checkpoint.get("optimizer_states") or [])
        payload = {
            "train_state": cb.state.to_dict(),
            "model": {k: v for k, v in model_sd.items() if k not in frozen_sig},
            "optimizer": optimizers[0] if optimizers else {},
            "scheduler": None,
            "scaler": None,
            "rng": _rng_state(),
            "extra": {
                _KEY: _to_cpu(rest),
                "more_optimizer_states": _to_cpu(optimizers[1:]),
                "optimizer_count": len(optimizers),
                "adapter": "lightning",
            },
            "meta": {"trainable_only": bool(frozen_sig), "frozen": frozen_sig},
        }
        ckpt.save_payload(cb.state.step, payload, blocking=not cb._background)

    def load_checkpoint(self, path, map_location=None, weights_only=None):
        if not self._ours(path):
            return super().load_checkpoint(path, map_location, weights_only)
        cb = self.callback
        payload = self.payload
        if payload is None or os.path.abspath(payload["path"]) != os.path.abspath(str(path)):
            payload = cb.ckpt.read(str(path))
        self.payload = None
        extra = payload.get("extra") or {}
        model = cb._module
        state_dict = (
            CheckpointManager.complete_model_state(payload, model)
            if model is not None
            else payload["model"]
        )
        checkpoint = dict(extra.get(_KEY) or {})
        checkpoint["state_dict"] = state_dict
        count = extra.get("optimizer_count", 1)
        checkpoint["optimizer_states"] = (
            [payload["optimizer"]] + list(extra.get("more_optimizer_states") or [])
        )[:count]
        cb._rng_to_restore = payload.get("rng")
        return checkpoint
