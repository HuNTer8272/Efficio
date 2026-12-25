# Changelog

All notable changes to Efficio are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.3] - 2026-12-25

### Added

- LoRA and QLoRA fine-tuning with peft, through `Run` and `HFTrainerCallback`. Nothing new to call: checkpoints hold only the adapter, and `model.save_pretrained()` exports it as usual.
  - The check of the frozen base weights runs once per run instead of at every save, and sums in chunks, so a save no longer needs a float64 copy of the largest frozen tensor in GPU memory.
  - A 4-bit or 8-bit (bitsandbytes) base model, or one loaded with a `device_map`, is left in place by `run.prepare()`. Its quantization state is checked like the frozen weights, not saved.
  - Light mode stores an 8-bit optimizer's state (`PagedAdamW8bit`) as it is, instead of compressing its block scales again.
  - Verified on a Colab T4 with Qwen2.5-0.5B (`benchmarks/verify_peft.py`, 18/18 checks): LoRA checkpoints 12.7 MB instead of 1206 MB (95x), QLoRA 7.3 MB instead of 1235 MB (170x); a budget stop mid-epoch and resume was bit-identical for fp16 LoRA with `Run`, and within 0.0001 of the unbroken run's evaluation loss for QLoRA and the Hugging Face Trainer; a save needed 32 MB of extra GPU memory instead of 1039 MB.

### Fixed

- A trainable-only checkpoint of a 4-bit (bitsandbytes) model couldn't be resumed: its layers change their frozen biases from fp32 to fp16 during training, and the check of the frozen weights refused the freshly loaded fp32 ones. The same weights in another precision are now accepted.
- Trainable-only checkpoints saved a frozen weight tied to another layer (such as an output layer sharing the embedding, as in GPT-2 and Qwen2.5) in full under its second name. It is now checked and not saved.

- Trainable-only checkpoints (`save_trainable_only="auto"`, the default) of a model with a frozen tensor of more than about 16.7 million elements, such as the embedding of a 7B language model, failed to save with an `IndexError`. Checkpoints written before keep their frozen-weight signatures and still resume.

## [0.3.2] - 2026-12-24

### Added

- Training on several GPUs of one machine, such as Kaggle's 2x T4: put the training code in a function and call `efficio.launch(train)`, or start a script with `torchrun`. Each GPU gets its own process and `Run` trains with DistributedDataParallel.
  - The loader's `batch_size` stays the batch the optimizer sees: each GPU trains on its part, so the learning rate doesn't change, and batch `i` holds the same samples on one and on two GPUs. Uneven parts are weighted, assuming the loss is a mean over the samples.
  - Process 0 prints, saves and uploads. All processes stop at the same step when the budget runs out or a shutdown signal arrives, and an error in one process stops the others instead of leaving them waiting.
  - Checkpoints keep the same format plus every process's random states. A run stopped on two GPUs resumes on one (Colab) and the other way round, with the same batches.
  - `Run(sync_batchnorm=True)` makes BatchNorm use the whole batch across GPUs; by default Efficio warns that each GPU normalizes its own part.
  - On a machine with several GPUs, a plain `Run` still trains on one and says how to use all of them.
  - `launch()` needs Linux, and must run before the notebook uses the GPU. `run.backward_batch()` and the Hugging Face Trainer / Lightning callbacks don't support several GPUs yet.
  - Verified on Kaggle 2x T4 (`benchmarks/verify_multi_gpu.py`, 9/9 checks): ResNet-18 1.54x faster per epoch on two GPUs (1185 vs 770 epochs per hour); final loss within 0.0033 of a 1-GPU run; a budget stop on two GPUs resumed on one and finished within 0.0025 of the unbroken run. `nn.DataParallel` measured 0.32x, so it isn't used. Storage, the shutdown signal and the light/smallest modes with several GPUs are covered by CPU tests only.
  - Exact resume is promised for two GPUs: each process restores its own random state (CPU test with dropout, bit-identical).

## [0.3.1] - 2026-12-08

Training goes on when a batch doesn't fit in GPU memory (`run.backward_batch`), plus two fixes for the Hugging Face Trainer and Lightning callbacks.

### Added

- Out-of-memory recovery: `run.backward_batch(batch, loss_fn, loss_reduction)` replaces `run.autocast()` plus `run.backward()`. On `torch.cuda.OutOfMemoryError` it throws away the failed attempt (gradients, BatchNorm running statistics, random states), halves the micro-batch size and does the same batch again in micro-batches whose gradients add up to the whole batch's. The optimizer still sees the whole batch; gradients of earlier accumulation batches are kept.
  - `loss_reduction` is required: `"mean"`, `"sum"`, or a function counting what the loss is a mean over (for example non-padding tokens).
  - The size found is kept for later batches and saved in checkpoints; a resume on a GPU with the same or less memory starts at it. `Run(micro_batch_size=...)` sets a maximum from the start.
  - Pieces differ in size by at most one sample. With BatchNorm in training mode Efficio warns once and never goes below 2 samples per pass.
  - Batches of tensors, dicts, tuples, lists and namedtuples are split automatically; `split_fn=` handles anything else. An unsplittable batch raises an error that names the position, only when a split is needed.
  - If the smallest micro-batch still doesn't fit, it raises `torch.cuda.OutOfMemoryError` with the GPU's free memory, and `run.save()` refuses afterwards, so no checkpoint marks the failed batch as trained.
  - The report shows the split (`micro-batches : batch 64 split into 4 x 16 (2 out-of-memory retries)`).
  - Code that uses `run.backward()` behaves as before. Covered by CPU tests with a simulated out-of-memory error; Checked on a Colab T4 with real out-of-memory errors (`benchmarks/verify_oom_recovery.py`, 10/10 checks); BatchNorm models and gradient accumulation are covered by CPU tests only.

### Fixed

- `HFTrainerCallback` and `LightningCallback` now have a `budget` attribute, as `Run` does, so the safety margin can be raised (`efficio_cb.budget.safety_margin_seconds = 1200`). The 0.3.0 README advised raising it, but there was no way to.
- `HFTrainerCallback`: calling `trainer.train()` again after an earlier call raised an error no longer leaves Efficio's shutdown-signal handler installed for good. Before, a later SIGTERM only set a flag nobody read, so it no longer stopped the process.

## [0.3.0] - 2026-12-05

Efficio for the Hugging Face Trainer and PyTorch Lightning: callbacks that bring the time budget, checkpoint modes, storage and resume to code that trains with `Trainer.train()` or `Trainer.fit()`, plus a fix for namedtuple batches. Both were checked on a Colab T4: a budget stop in the middle of an epoch and the resume.

### Added

- Hugging Face Trainer and PyTorch Lightning callbacks: `efficio.adapters.HFTrainerCallback` (`pip install "efficio[hf]"`) and `efficio.adapters.LightningCallback` (`pip install "efficio[lightning]"`). They bring the time budget, checkpoint modes, trainable-only checkpoints, storage on the Hugging Face Hub or Google Drive, and resume to code that trains with `Trainer.train()` or `Trainer.fit()`. Call `resume_from(...)` before training, also on a fresh start, and pass its result to the framework.
  - The budget is checked after each optimizer step. Efficio saves, waits for the upload, then asks the framework to stop, so the saved state is exact but the stop time is approximate.
  - Resume goes through the framework's own mechanism: the Hugging Face Trainer gets a Trainer checkpoint folder written from Efficio's checkpoint, and Lightning reads Efficio's checkpoints through `checkpoint_io`, which you pass in `plugins=[...]`.
  - The Hugging Face Trainer restores one CUDA random state; Efficio writes the first GPU's, so a checkpoint from Kaggle's 2x T4 resumes on a 1-GPU Colab.
  - Multi-process training (`torchrun`, Lightning `strategy="ddp"`) raises an error for now.
  - Needs transformers 4.57 or newer, or lightning 2.5 or newer (`lightning.pytorch`). With transformers 5, a mid-epoch resume is bit-identical to an unbroken run in CPU tests; transformers 4.x's own resume is not.
  - Covered by CPU tests (transformers 4.57 and 5.26, lightning 2.5 and 2.6), and checked on a Colab T4 with fp16 (budget stop mid-epoch and resume, `benchmarks/verify_adapters.py`). Not yet checked on a GPU: storage, the light and smallest modes with the callbacks, and Kaggle's 2x T4.

### Fixed

- `run.loop()` no longer fails with a `TypeError` when the DataLoader yields namedtuple batches with more than one field; they are moved to the GPU and keep their type.

## [0.2.1] - 2026-11-16

Fixes and polish, no new features: CI now also runs on Windows and macOS, pre-commit hooks run ruff, there is a [troubleshooting guide](https://github.com/HuNTer8272/Efficio/blob/main/docs/TROUBLESHOOTING.md), the Colab quick-start notebook explains `budget` and `checkpoint_mode`, and short runs say why some report tips are withheld.

### Changed

- In a run shorter than 2 minutes of training, the report now says why the data-wait, batch-size and setup-time tips are not shown ("Tuning tips (data-wait, batch size, setup time) need about 120s of training to be reliable; this run was Xs. Not shown."). The line appears once, and only when at least one of those tips would have been given in a longer run. The GPULoader and ImageCache tips are unchanged.

## [0.2.0] - 2026-11-04

Never lose a training run, on any platform. This release adds:
- smaller checkpoints (light and smallest modes)
- trainable-only and background saves
- checkpoint storage on the Hugging Face Hub (`pip install "efficio[hub]"`) or a Google Drive folder, so a run continues after the session ends or on the other platform (verified from Kaggle 2x T4 to Colab T4)
- auto-shutdown of the Colab runtime once the final checkpoint is safely stored

### Added

- Checkpoint modes: `Run(checkpoint_mode="exact" | "light" | "smallest")`. Any mode resumes from checkpoints written in any other.
  - `"exact"` (default, unchanged): everything at full precision, bit-identical resume.
  - `"light"`: weights at full precision; large optimizer state tensors compressed with 8-bit blockwise quantization (pure PyTorch). About 2x smaller for Adam-trained models. The weights resume exactly; only the optimizer state is approximate.
  - `"smallest"`: like light, plus floating-point weights stored in fp16 (cast back on load). About 3x smaller, with a slight effect after resume.
  - In light and smallest, the scheduler, gradient scaler, RNG states and position are saved exactly.
- Trainable-only checkpoints: `Run(save_trainable_only="auto" | True | False)`. With `"auto"` (the default), frozen parameters are left out of the checkpoint when the model has any, and a signature of them is saved instead. Resuming with different frozen weights raises `CheckpointMismatchError` instead of continuing silently.
- Background saving: `Run(async_save=True)` (default) writes periodic checkpoints in a background thread after a fast copy to CPU memory. Budget, shutdown-signal and final saves wait for it and write synchronously. A failed background save raises at the next `run.step()`. `run.save(blocking=False)` starts a background save yourself.
- Checkpoint metadata (format version, Efficio version, mode, trainable-only flag, sizes), and report lines with the checkpoint mode, the last file size and the save time hidden by background saving.
- Checkpoint storage: `Run(storage="hf://user/repo")` (a Hugging Face repo, created private if missing), `Run(storage="/content/drive/MyDrive/run")` (a folder, such as a Google Drive folder you have mounted) or an `efficio.storage.Storage` object.
  - Each checkpoint is uploaded in a background thread after it is saved, one upload at a time, with 3 attempts. A failed upload raises at the next `run.step()`.
  - `manifest.json` lists each checkpoint's file, step, epoch, mode, size, sha256, Efficio version, platform and time. An entry is added only after its upload has finished, so a half-uploaded file is never the latest.
  - `keep_remote` (default 3) checkpoints are kept in storage; older ones are deleted after the new one is listed.
  - Budget, shutdown-signal and final saves wait for their upload (`upload_timeout`, default 120 s) and print whether it succeeded.
  - `run.prepare()` downloads the latest checkpoint when storage has a newer one than this machine, for example in a new session or on the other platform, and refuses it if its sha256 doesn't match. This works with every checkpoint mode and with trainable-only checkpoints.
  - The Hugging Face token comes from `HuggingFaceHub(token=...)`, the `HF_TOKEN` environment variable, or Colab or Kaggle secrets named `HF_TOKEN`. It is never printed, logged, saved or included in error messages.
  - The report shows the storage target, the last upload and the upload time hidden in the background.
  - New optional extra: `pip install "efficio[hub]"` (huggingface_hub).
- Run fingerprint: each checkpoint (and manifest entry) stores the model's parameter names and shapes and the optimizer type. A checkpoint from a different run is never resumed. The checkpoint mode may differ. Checkpoints without a fingerprint still resume.
  - Storage holding another run's checkpoints: `run.prepare()` refuses to start and writes nothing there. It raises `StorageInUseError` (a `CheckpointMismatchError`) naming the storage path, the other run's step and fingerprint, unless `Run(overwrite_storage=True)` is passed. With that, it warns and deletes the other run's checkpoints once this run's first checkpoint is uploaded.
  - Another run's checkpoint on this machine: with `resume="auto"` (the new default), Efficio warns, names the file and step, moves the other run's local checkpoints into an `other_run_<time>` subfolder and starts fresh. With `resume=True`, it raises `CheckpointMismatchError`.
- Auto-shutdown: `Run(shutdown_when_done=True)` (default off) releases the Colab runtime after `run.report()`, but only once the final checkpoint's upload is confirmed. On Kaggle and local machines it only prints that shutdown isn't supported there.
  - After releasing the runtime, Efficio waits up to 60 s for Colab to remove it, so code after `run.report()` doesn't run; if it is still there, a warning is printed.
- `benchmarks/verify_cloud_resume.py`: starts a run on one platform with a budget stop and finishes it on another through storage, with PASS/FAIL checks.
- `benchmarks/checkpoint_sizes.py`: file size, save time and resume quality (after one and three resumes, against an uninterrupted run and a tiny-noise baseline) for the three modes and trainable-only. `benchmarks/verify_light_resume.py`: budget stop and resume checks for light and smallest.

### Changed

- `Run(resume=...)` defaults to `"auto"`: it resumes like `True` did, but a local checkpoint from a different run gives a warning and a fresh start instead of an error. `resume=True` and `resume=False` work as before.
- Models with frozen parameters now get trainable-only checkpoints by default (`save_trainable_only="auto"`); pass `save_trainable_only=False` for the 0.1.x behaviour. Periodic saves now run in the background by default; pass `async_save=False` to write them synchronously as before.
- The report's general "GPU is waiting for data" tip (more DataLoader workers) is no longer shown when training took less than 2 minutes, like the setup-time and batch-size tips in 0.1.1. In a short run, worker start-up alone makes the data-wait share large. The GPULoader and ImageCache tips still show, because they depend on the dataset.

### Fixed

- Resuming on a machine with fewer GPUs than the one that saved the checkpoint (for example Kaggle 2x T4 to Colab 1x T4) failed with `IndexError` while restoring the CUDA random number states. Efficio now restores the states of the GPUs both machines have; training uses GPU 0.

### Compatibility

- Checkpoints written by Efficio 0.1.x load and resume unchanged. Exact-mode checkpoints of models without frozen parameters keep the 0.1.x layout (plus a metadata entry).

## [0.1.1] - 2026-10-27

Patch release, no new features.

### Changed

- The report no longer shows the setup-time tip or the "larger batch size" tip when training took less than 2 minutes. In a short run, setup is naturally a large share of the time and GPU utilization is measured over too little time, so these tips were misleading. Fixes the known issue listed for 0.1.0.

### Removed

- The `hub`, `light` and `monitor` extras. The features they were meant for (Hugging Face Hub storage, light checkpoints, monitoring) are not released yet. `pip install efficio[dev]` still works.

## [0.1.0] - 2026-10-27

First public release.

### Added

- `efficio.Run`: one object for a training run.
  - GPU-aware mixed precision (`run.autocast()`): fp16 with gradient scaling on a T4 and older GPUs, bf16 on Ampere and newer, fp32 on CPU.
  - Time budget (`Run(budget="2h")`): saves and stops before the time runs out; SIGTERM also triggers a save.
  - Checkpoints with model, optimizer, scheduler, gradient scaler, RNG states and the exact position in the epoch. Saves are atomic. Periodic and emergency saves.
  - Exact mid-epoch resume from the latest checkpoint (`run.prepare(...)`), including the same data order for shuffled DataLoaders (per-epoch seeded shuffle).
  - Gradient accumulation (`grad_accum_steps`), gradient clipping that works with fp16 and accumulation (`run.clip_grad_norm`), and a validation helper (`run.evaluate_mode()`).
  - Automatic DataLoader tuning (workers, pinned memory, persistent workers, prefetching), channels_last for convolutional models and `cudnn.benchmark` on the GPU.
  - GPU augmentation for any DataLoader through `run.loop(..., gpu_transform=...)` and `efficio.on_inputs`.
  - End-of-run report (`run.report()`): setup vs training time, data-wait, average GPU utilization, GPU minutes used, applied optimizations and tips.
- `efficio.GPULoader`: keeps a small dataset on the GPU and builds batches there (`from_torchvision`, `from_tensors`), with a seeded per-epoch order and instant resume skipping.
- `efficio.ImageCache` and `efficio.CachedImageDataset`: decode and resize a large image dataset once (parallel reads and decoding, resumable build) and train from a uint8 array.
- `efficio.gpu_augment`: batched GPU augmentation (random crop, resized crop, affine, horizontal flip, brightness and contrast, resize, normalize, to-float, repeat channels).
- Platform and GPU detection (`efficio.detect_platform`, `efficio.detect_hardware`) for Colab, Kaggle and local machines.

### Known issues

- The report's setup-time tip ("Setup took N% of this run...") also appears on very short runs, where setup is naturally a large share of a few seconds. It can be ignored there.

### Known limitations

- PyTorch only; single GPU; Python 3.10 or newer.
- On Windows and macOS, DataLoader workers are not added automatically.
- Planned features (light checkpoints, Hub and Drive storage, automatic batch size, pre-flight check, budget planner, auto-shutdown, multi-GPU, notifications, framework adapters) are not included; their modules raise `NotImplementedError`.

[0.3.3]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.3.3
[0.3.2]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.3.2
[0.3.1]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.3.1
[0.3.0]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.3.0
[0.2.1]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.2.1
[0.2.0]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.2.0
[0.1.1]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.1.1
[0.1.0]: https://github.com/HuNTer8272/Efficio/releases/tag/v0.1.0
