# Efficio

[![PyPI version](https://img.shields.io/pypi/v/efficio)](https://pypi.org/project/efficio/)
[![PyPI downloads](https://img.shields.io/pypi/dm/efficio)](https://pypi.org/project/efficio/)
[![Python versions](https://img.shields.io/pypi/pyversions/efficio)](https://pypi.org/project/efficio/)
[![CI](https://img.shields.io/github/actions/workflow/status/HuNTer8272/Efficio/ci.yml?branch=main&label=CI)](https://github.com/HuNTer8272/Efficio/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HuNTer8272/Efficio/blob/main/examples/colab_quickstart.ipynb)

**Get more training out of every GPU hour on Colab, Kaggle and your own GPU.** Efficio is a small PyTorch library that picks the right mixed precision, keeps the GPU fed with data, stops cleanly before your time runs out and resumes exactly where it stopped.

```bash
pip install efficio
```

## Quick start on Colab

```python
!pip install -q efficio
import efficio, torch

run = efficio.Run(budget="2h")                        # save and stop 10 minutes before 2 h
model, optimizer = run.prepare(model, optimizer)      # resumes from the last checkpoint
for x, y in run.loop(train_loader, epochs=20):        # batches arrive on the GPU
    with run.autocast():                              # fp16 on a T4, bf16 on newer GPUs
        loss = torch.nn.functional.cross_entropy(model(x), y)
    run.backward(loss)
    run.step()
run.report()                                          # time split, GPU use and tips
```

Run the same cell again after a disconnect or in a new session and training continues from the last checkpoint. A complete CIFAR-10 example is in the [Colab quick-start notebook](https://github.com/HuNTer8272/Efficio/blob/main/examples/colab_quickstart.ipynb). If something goes wrong, see [Troubleshooting](https://github.com/HuNTer8272/Efficio/blob/main/docs/TROUBLESHOOTING.md).

## What it does for you

Free GPUs on Colab and Kaggle have strict time limits, and much of that time is wasted: slow data loading, full-precision math and runs lost when a session dies.

- **On Colab and Kaggle:** faster training, less wasted quota, and progress saved before the limit hits, so you can continue after the reset or on the other platform.
- **On your own GPU:** faster training and crash safety (power cuts, restarts, out-of-memory crashes). Local GPUs have no quota, so there the benefit is speed and safety, not extra time.

## Measured results

Single runs on free notebook GPUs, so read them as examples, not guarantees. The baseline is plain PyTorch in fp32 without any Efficio feature.

| Workload | Plain PyTorch | With Efficio | Speedup |
|---|---|---|---|
| ResNet-18 on CIFAR-10, Colab T4 (with GPULoader) | 75.6 epochs per hour | 270.4 epochs per hour | 3.58x |
| ResNet-18 on CIFAR-10, Kaggle T4 | 80.3 epochs per hour | 244.3 epochs per hour | 3.04x |
| Large X-ray images decoded from disk, Kaggle T4 | 103.0 epochs per hour | 625.6 epochs per hour | about 6x |

Setup, caveats and the other runs are in the [full results](https://github.com/HuNTer8272/Efficio/blob/main/docs/results.md).

## Main features

- **Faster training:** GPU-aware mixed precision, DataLoader tuning, `channels_last`, `GPULoader` for small datasets, `ImageCache` and GPU augmentation for large image sets.
- **Out-of-memory recovery:** `run.backward_batch(...)` splits a batch that doesn't fit and retries it; the optimizer still sees the whole batch.
- **A time budget:** `Run(budget="2h")` saves and stops before the time runs out. A shutdown signal also triggers a save.
- **Exact resume:** model, optimizer, scheduler, gradient scaler, random states and the position in the epoch, written atomically.
- **Smaller checkpoints:** `"light"` and `"smallest"` modes (about 2x and 3x smaller), and trainable-only checkpoints for frozen backbones.
- **Storage that outlives the session:** Hugging Face Hub or Google Drive, with resume on another machine or platform (Kaggle to Colab).
- **Colab auto-shutdown:** releases the runtime once the final checkpoint is confirmed in storage, so idle time doesn't use quota.
- **Both of Kaggle's T4 GPUs:** `efficio.launch(train)` trains with DistributedDataParallel, 1.54x faster per epoch on Kaggle 2x T4, and a run stopped on two GPUs resumes on one.
- **LoRA and QLoRA fine-tuning:** with peft, checkpoints hold only the adapter (12.7 MB instead of 1206 MB for Qwen2.5-0.5B on a Colab T4), and 4-bit or 8-bit base models stay where they were loaded.
- **Framework callbacks:** Hugging Face Trainer and PyTorch Lightning (`efficio.adapters`).
- **An end-of-run report:** where the time went, GPU use and plain-language tips.

Every feature, with what has been verified on a GPU and what has not, is in the [feature list](https://github.com/HuNTer8272/Efficio/blob/main/docs/features.md). Examples and options are in the [usage guide](https://github.com/HuNTer8272/Efficio/blob/main/docs/usage.md).

## Works with

- PyTorch 2.0 or newer, Python 3.10 or newer
- Google Colab and Kaggle notebooks
- A local NVIDIA GPU, or CPU (for development and testing)
- Optional: the Hugging Face Trainer (`pip install "efficio[hf]"`, transformers 4.57 or newer) and PyTorch Lightning (`pip install "efficio[lightning]"`, lightning 2.5 or newer)

## Known limitations

- **PyTorch only.** TensorFlow/Keras support is planned.
- **Several GPUs need `efficio.launch(train)`** (or `torchrun`), on Linux. Without it, `Run` trains on one GPU. Verified on Kaggle 2x T4 (1.54x faster per epoch); the callbacks and `run.backward_batch()` still use one GPU. See [Several GPUs](https://github.com/HuNTer8272/Efficio/blob/main/docs/usage.md#several-gpus-kaggle-2x-t4).
- **Framework callbacks run in one process.** Multi-process training (`torchrun`, Lightning `strategy="ddp"`) raises an error.
- **GPULoader** needs a dataset with `.data` and `.targets` (`from_torchvision`), or tensors passed to `GPULoader.from_tensors`.
- **Windows and macOS:** Efficio doesn't add DataLoader workers automatically there, because worker processes need a picklable dataset and an `if __name__ == "__main__":` guard. Set `num_workers` yourself to use them.

## Roadmap

- **Released:** 0.3.3 (LoRA and QLoRA fine-tuning), 0.3.2 (training on both of Kaggle's T4 GPUs), 0.3.1 (out-of-memory recovery), 0.3.0 (Hugging Face Trainer and Lightning callbacks), 0.2.x (cross-platform resume, checkpoint modes, storage, Colab auto-shutdown), 0.1.0 (budget stop, exact resume, mixed precision, GPULoader, ImageCache, report). See the [changelog](https://github.com/HuNTer8272/Efficio/blob/main/CHANGELOG.md).
- **Next, one feature per release:** 0.3.4 continue a run that was trained without Efficio.
- **Later, not planned in detail:** quota awareness, notifications, safe `torch.compile` support, streaming-dataset resume, a command-line interface, TensorFlow/Keras support.

## Contributing

See [CONTRIBUTING.md](https://github.com/HuNTer8272/Efficio/blob/main/CONTRIBUTING.md) for the development setup, tests and pull request rules. If something goes wrong, see [Troubleshooting](https://github.com/HuNTer8272/Efficio/blob/main/docs/TROUBLESHOOTING.md).

## License

MIT. See [LICENSE](https://github.com/HuNTer8272/Efficio/blob/main/LICENSE).
