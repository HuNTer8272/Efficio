"""Efficio for the Hugging Face Trainer: time budget, checkpoint modes, storage and
cross-platform resume as a TrainerCallback. Needs `pip install "efficio[hf]"`.

    efficio_cb = HFTrainerCallback(budget="2h", storage="hf://user/repo")  # create first
    args = TrainingArguments(output_dir="out", fp16=True, save_strategy="no")
    trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[efficio_cb])
    trainer.train(resume_from_checkpoint=efficio_cb.resume_from(trainer))
    efficio_cb.report()

Resume goes through the Trainer's own mechanism: resume_from() writes the chosen Efficio
checkpoint as a Trainer checkpoint folder, so the Trainer restores the weights, optimizer,
scheduler, gradient scaler and RNG itself and skips the batches already trained.
"""

import dataclasses
import json
import os
import shutil

import torch
from transformers import TrainerCallback

from ..checkpoint import CheckpointManager
from ..checkpoint.manager import CheckpointMismatchError
from ._base import AdapterBase, unwrap_model, unwrap_optimizer

_STATE_KEY = "hf_trainer_state"  # the Trainer's TrainerState JSON, in the checkpoint's extra


class HFTrainerCallback(AdapterBase, TrainerCallback):
    """A transformers TrainerCallback with Efficio's budget stop, checkpoints, storage and
    resume. The arguments are the ones of efficio.Run that the Trainer doesn't own: budget,
    checkpoint_dir, save_every_minutes, resume, checkpoint_mode, save_trainable_only,
    async_save, storage, keep_remote, overwrite_storage, upload_timeout,
    shutdown_when_done and verbose. Precision, gradient accumulation and data loading stay
    the Trainer's settings.

    Create it before loading the model and data: the budget clock starts here. Then call
    resume_from(trainer) and pass its result to trainer.train(resume_from_checkpoint=...),
    also on a fresh start (it returns None then).
    """

    framework = "Hugging Face Trainer"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._trainer = None
        self._resume_dir = None

    # ---------- resume ----------
    def resume_from(self, trainer):
        """Choose the checkpoint to resume from (this machine's, or a newer one in storage)
        and write it as a Trainer checkpoint folder. Returns that folder for
        trainer.train(resume_from_checkpoint=...), or None to start fresh."""
        self._check_single_process(trainer.args.world_size)
        self._trainer = trainer
        model = unwrap_model(trainer.model)
        self._prepare_model(model)
        payload = self._read_resume(model)
        if payload is None:
            return None
        hf_state = (payload.get("extra") or {}).get(_STATE_KEY)
        if hf_state is None:
            raise CheckpointMismatchError(
                f"{payload['path']} was not saved by HFTrainerCallback, so it has no Trainer "
                "state to resume from. Use another checkpoint_dir, or resume it with the "
                "training code that saved it."
            )
        step = payload["train_state"]["step"]
        parent = os.path.join(self.ckpt.directory, "hf_resume")
        shutil.rmtree(parent, ignore_errors=True)
        folder = os.path.join(parent, f"checkpoint-{step}")
        os.makedirs(folder)
        # Weights: load them into the live model and let the Trainer write its own format
        # (safetensors, PEFT adapter files), so Efficio never depends on those file names.
        model.load_state_dict(CheckpointManager.complete_model_state(payload, model))
        trainer.save_model(folder)
        torch.save(payload["optimizer"], os.path.join(folder, "optimizer.pt"))
        if payload.get("scheduler") is not None:
            torch.save(payload["scheduler"], os.path.join(folder, "scheduler.pt"))
        if payload.get("scaler") is not None:
            torch.save(payload["scaler"], os.path.join(folder, "scaler.pt"))
        with open(os.path.join(folder, "trainer_state.json"), "w", encoding="utf-8") as f:
            f.write(hf_state)
        torch.save(_trainer_rng_state(payload["rng"]), os.path.join(folder, "rng_state.pth"))
        self._resume_dir = parent
        ts = payload["train_state"]
        self._log(
            f"[efficio] resuming from epoch {ts['epoch']}, step {step} "
            f"({payload['meta'].get('mode', 'exact')} checkpoint {payload['path']})"
        )
        return folder

    # ---------- Trainer hooks ----------
    def on_init_end(self, args, state, control, **kwargs):
        self._check_settings(args)

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        self._check_single_process(args.world_size)
        self._require_prepared("efficio_cb.resume_from(trainer)")
        self._check_settings(args)  # again, for a callback added after Trainer(...)
        self._training_started(unwrap_model(model), unwrap_optimizer(optimizer))
        # The Trainer has no exception hook: if an earlier train() raised, on_train_end never
        # ran and our handler is still installed. Keep the handler from before that call, so
        # the one put back at the end is not ours (SIGTERM would then be ignored for good).
        previous = self.session.install_signal_handler()
        if self._old_handler is None:
            self._old_handler = previous
        if self.session.stop_reason == "finished":  # an earlier train() ended; train again
            self.session.stop_reason = None

    def on_step_end(self, args, state, control, **kwargs):
        self._remove_resume_dir()  # the Trainer has loaded it (the RNG just before step 1)
        self._update_state(args, state)
        action = self._decide()
        if action == "stop":
            self._save(args, state, kwargs, blocking=True)
            control.should_training_stop = True
        elif action == "save":
            self._save(args, state, kwargs, blocking=False)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        try:
            if self._started and not self.session.should_stop:
                self._update_state(args, state)
                self.session.stop_reason = "finished"
                self._save(args, state, kwargs, blocking=True)
        finally:
            self._remove_resume_dir()
            self._training_ended()

    # ---------- helpers ----------
    def _update_state(self, args, state):
        s = self.state
        s.step = state.global_step
        s.epoch = int(state.epoch or 0)
        s.batch_size = args.per_device_train_batch_size
        s.grad_accum_steps = args.gradient_accumulation_steps
        # Informational only (manifest, report): the Trainer skips trained batches itself.
        per_epoch = 0
        if (args.max_steps or -1) <= 0 and args.num_train_epochs and state.max_steps:
            per_epoch = round(state.max_steps / args.num_train_epochs)
        s.batch_in_epoch = (
            (state.global_step % per_epoch) * args.gradient_accumulation_steps
            if per_epoch >= 1
            else 0
        )

    def _save(self, args, state, objects, blocking):
        trainer = self._trainer
        model = unwrap_model(_given(objects, "model", trainer.model))
        optimizer = unwrap_optimizer(_given(objects, "optimizer", trainer.optimizer))
        scheduler = _given(objects, "lr_scheduler", getattr(trainer, "lr_scheduler", None))
        scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
        extra = {_STATE_KEY: _state_json(state), "adapter": "hf_trainer"}
        self.session.save(
            self.state, model, optimizer, scheduler, scaler, extra=extra, blocking=blocking
        )

    def _remove_resume_dir(self):
        if self._resume_dir is not None:
            shutil.rmtree(self._resume_dir, ignore_errors=True)
            self._resume_dir = None

    def _check_settings(self, args):
        strategy = getattr(args, "save_strategy", "no")
        strategy = getattr(strategy, "value", strategy)  # an enum in transformers
        if strategy not in ("no", None):
            self._warn_once(
                "hf_save",
                f'the Trainer also saves its own checkpoints (save_strategy="{strategy}"). '
                "That doubles disk use and save time; Efficio already saves. Set "
                'save_strategy="no".',
            )
        if getattr(args, "load_best_model_at_end", False):
            self._warn_once(
                "best",
                "load_best_model_at_end=True replaces the weights after Efficio's final save, "
                "so the last checkpoint holds the last weights, not the best ones.",
            )
        if self.hw.device == "cuda":
            fp16, bf16 = getattr(args, "fp16", False), getattr(args, "bf16", False)
            if not fp16 and not bf16:
                better = "bf16=True" if self.hw.bf16_native else "fp16=True"
                self._warn_once(
                    "precision",
                    f"the Trainer trains in fp32 on {self.hw.gpu_name}; {better} in "
                    "TrainingArguments is usually much faster.",
                )
            elif bf16 and not self.hw.bf16_native:
                self._warn_once(
                    "precision",
                    f"bf16 is emulated and slow on {self.hw.gpu_name} (compute capability "
                    f"{self.hw.compute_capability[0]}.{self.hw.compute_capability[1]}); use "
                    "fp16=True instead.",
                )


def _given(objects, name, default):
    value = objects.get(name)
    return default if value is None else value


def _state_json(state):
    """The TrainerState as the Trainer writes trainer_state.json."""
    return json.dumps(dataclasses.asdict(state), indent=2, sort_keys=True) + "\n"


def _trainer_rng_state(rng):
    """Efficio's saved RNG states in the Trainer's rng_state.pth layout. The Trainer
    restores one CUDA state (GPU 0) when training in one process, so only that one is kept:
    a checkpoint from a 2-GPU machine resumes on a 1-GPU one."""
    import numpy as np

    state = {
        "python": rng["python"],
        "numpy": rng["numpy"] if "numpy" in rng else np.random.get_state(),
        "cpu": rng["torch"].cpu(),
    }
    cuda = rng.get("cuda")
    if cuda:
        state["cuda"] = cuda[0].cpu()
    return state
