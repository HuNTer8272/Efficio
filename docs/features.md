# Efficio features

Back to the [README](../README.md). Details and examples are in the [usage guide](usage.md).

## Speed

- **GPU-aware mixed precision:** fp16 with gradient scaling on a T4 and older GPUs, bf16 on Ampere and newer, fp32 on CPU (`run.autocast()`).
- **Automatic DataLoader tuning:** more workers, pinned memory, persistent workers and prefetching, applied by `run.loop()` on Linux (Colab, Kaggle).
- **channels_last** memory format for convolutional models on the GPU, plus `cudnn.benchmark`.
- **GPULoader:** keeps a small dataset (CIFAR, MNIST, FashionMNIST) on the GPU and builds and augments batches there, with no CPU work per batch.
- **ImageCache:** decodes and resizes a large image dataset once, using all CPU cores and parallel file reads, into one uint8 array that later sessions reuse. The build is resumable.
- **GPU augmentation** for any DataLoader: crop, resized crop, affine, flip, brightness and contrast, normalize (`efficio.gpu_augment`, used through `run.loop(..., gpu_transform=...)`).

## Time budget and checkpoints

- **Budget stop:** `Run(budget="2h")` saves and stops before the time runs out. A shutdown signal (SIGTERM) also triggers a save.
- **Full checkpoints:** model, optimizer, scheduler, gradient scaler, RNG states and the exact position in the epoch.
- **Atomic saves**, so a crash in the middle of a save never corrupts the last good checkpoint. Periodic and emergency saves.
- **Exact mid-epoch resume:** the same step count, and the same data order with GPULoader or unshuffled data.
- **Gradient accumulation** (`Run(grad_accum_steps=...)`) and a validation helper (`run.evaluate_mode()`: eval mode, no gradients, mixed precision).
- **Gradient clipping that works with fp16 and gradient accumulation** (`run.clip_grad_norm(max_norm)`). Verified on a Colab T4 with efficio 0.1.1 from PyPI (`benchmarks/verify_gpu_features.py`, 4/4 checks passed).
- **Smaller checkpoints** (`Run(checkpoint_mode="light")` or `"smallest"`): light keeps the weights at full precision and stores the optimizer state in 8 bits; smallest also stores the weights in fp16. Measured on a Colab T4: light is 2.0x smaller for a transformer with AdamW and 1.6x for ResNet-18 with SGD, smallest 2.9x and 2.6x (see [Checkpoint options](usage.md#checkpoint-options)). Available since 0.2.0.
- **Trainable-only checkpoints** (`Run(save_trainable_only="auto")`): with a frozen backbone, only the trainable parameters are saved, and resuming checks that the frozen weights are the same. Verified on Colab T4. Available since 0.2.0.
- **Background checkpoint saving** (`Run(async_save=True)`): periodic saves are written in a background thread; budget, shutdown and final saves always finish first. Verified on Colab T4. Available since 0.2.0.
- **Checkpoints saved to the Hugging Face Hub or Google Drive** (`Run(storage=...)`): background upload after each save, a manifest with sha256 checksums, the last 3 checkpoints kept in storage, budget and final saves that wait for the upload. Hugging Face storage needs `pip install "efficio[hub]"`. Verified on Kaggle (2x T4) and Colab (T4). Available since 0.2.0.
- **Resume on another machine or platform:** start on Kaggle and continue on Colab. The latest checkpoint is downloaded and its sha256 checked. Verified from Kaggle (2x T4) to Colab (T4). Available since 0.2.0.
- **Auto-shutdown on Colab** (`Run(shutdown_when_done=True)`): releases the runtime after the final checkpoint is confirmed in storage. Verified on Colab T4. Available since 0.2.0.
- Resume quality of the checkpoint modes was checked on the T4 against a noise baseline (an exact resume with tiny weight noise); see [Checkpoint options](usage.md#checkpoint-options).
- **Hugging Face Trainer and PyTorch Lightning callbacks** (`efficio.adapters`): the time budget, checkpoints and resume for code that trains with `Trainer.train()` or `Trainer.fit()`. Verified on Colab T4 (fp16): a budget stop in the middle of an epoch and the resume, for both. Storage, the light and smallest modes and Kaggle's 2x T4 are covered by CPU tests only or not yet with the callbacks. See [Hugging Face Trainer and PyTorch Lightning](usage.md#hugging-face-trainer-and-pytorch-lightning). Available since 0.3.0.
- **Out-of-memory recovery** (`run.backward_batch(...)`): when a batch doesn't fit in GPU memory, Efficio splits it into smaller micro-batches and does it again. The optimizer still sees the whole batch, and the smaller size is kept and saved in checkpoints. Verified on a Colab T4 (`benchmarks/verify_oom_recovery.py`, 10/10 checks); BatchNorm models and gradient accumulation are covered by CPU tests only. See [Out-of-memory recovery](usage.md#out-of-memory-recovery). Available since 0.3.1.
- **Training on both of Kaggle's T4 GPUs** (`efficio.launch(train)` or `torchrun`): one process per GPU with DistributedDataParallel. The loader's `batch_size` stays the whole batch, process 0 saves, all processes stop together at the budget, and checkpoints resume on any number of GPUs. On Kaggle 2x T4 (`benchmarks/verify_multi_gpu.py`, 9/9 checks): ResNet-18 trained 1.54x faster per epoch on two GPUs than on one (1185 vs 770 epochs per hour); a 2-GPU run ended within 0.0033 of a 1-GPU run's final loss; a budget stop running out in one process stopped both at the same step with one checkpoint, which resumed on one GPU and finished within 0.0025 of the unbroken run. Storage, the shutdown signal and the light/smallest modes with several GPUs are covered by CPU tests only. See [Several GPUs](usage.md#several-gpus-kaggle-2x-t4). Available since 0.3.2.
- **LoRA and QLoRA fine-tuning with peft**, through `Run` and `HFTrainerCallback`: checkpoints hold only the adapter; the frozen base model (also a 4-bit or 8-bit base, and weights tied between layers) is checked once per run instead of saved; 8-bit optimizers keep their state exactly in light mode; quantized or `device_map` models are left in place by `run.prepare()`. On a Colab T4 with Qwen2.5-0.5B (`benchmarks/verify_peft.py`, 18/18 checks): fp16 LoRA checkpoints were 12.7 MB instead of the 1206 MB full model state (95x smaller), 4-bit QLoRA 7.3 MB instead of 1235 MB (170x). Stopped by the time budget mid-epoch and resumed: fp16 LoRA with `Run` bit-identical to an unbroken run; QLoRA with `PagedAdamW8bit` in light mode and LoRA with the Hugging Face Trainer within 0.0001 of the unbroken run's evaluation loss. A save needed 32 MB of extra GPU memory (a one-pass float64 check of the largest frozen tensor would have needed 1039 MB). Lightning with peft is covered by CPU tests only. See [LoRA and QLoRA fine-tuning](usage.md#lora-and-qlora-fine-tuning). Available since 0.3.3.

## Visibility

- **End-of-run report:** setup vs training time, time spent waiting for data, average GPU utilization, GPU minutes used, the optimizations applied, and plain-language tips (for example: use GPULoader, use ImageCache, or try a larger batch).
- **ImageCache tip for image datasets decoded from files every epoch.** Verified on a Colab T4 with efficio 0.1.1 from PyPI (`benchmarks/verify_gpu_features.py`, 4/4 checks passed).

## Available, needs GPU verification

These work and are covered by CPU tests, but haven't been confirmed on a GPU yet:

- **Same data order after a resume with a shuffled DataLoader** (per-epoch seeded shuffle).

The large-image features (ImageCache, CachedImageDataset, GPU augmentation through `gpu_transform`, `evaluate_mode`) have been verified on Kaggle (Tesla T4) but not yet on Colab.
