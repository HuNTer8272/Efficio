# Benchmarks

These scripts measure how much more training Efficio gets out of a GPU hour. Each workload is trained twice, once with plain PyTorch and once through Efficio. Both runs use the same model, data, batch size, seed and learning-rate schedule.

## ResNet-18 on CIFAR-10

| Script | What it does |
|---|---|
| `resnet_cifar_baseline.py` | Plain PyTorch in fp32, with no Efficio and no optimizations. This is the reference run. Do not add speed-ups to it. |
| `resnet_cifar_efficio.py` | The same training, run through `efficio.Run` (mixed precision chosen for the GPU, checkpointing on). |
| `common.py` | Shared model, data, optimizer, timing and result saving. It does not import Efficio. |
| `compare.py` | Prints all saved results as a table, plus the Efficio speedup per platform. |

The model is torchvision's ResNet-18 with a CIFAR stem (3x3 first conv, no max-pool). It trains with SGD (lr 0.1, momentum 0.9, weight decay 5e-4) and a OneCycle schedule. CIFAR-10 is stored in `./data` (change it with `--data-dir`), which git ignores. Before downloading, `common.py` looks for an attached copy under `/kaggle/input` (a `cifar-10-batches-py` folder or `cifar-10-python.tar.gz`) and copies or extracts it, because the download can be very slow on Kaggle. It prints which source it used. On Kaggle, attach a CIFAR-10 dataset to the notebook to skip the download.

## What is measured

Each run saves these numbers:

- time per epoch, and the average epoch time without the first (warm-up) epoch
- epochs per hour (the headline number)
- images per second
- peak GPU memory
- average GPU utilization (sampled with `nvidia-smi` every 0.5 s)
- test accuracy

In the Efficio run, the last epoch's time also includes the final checkpoint save.

## How to run

Run these from the repo root on a GPU machine (Colab, Kaggle or local):

```bash
pip install -e .
python benchmarks/resnet_cifar_baseline.py --epochs 5
python benchmarks/resnet_cifar_efficio.py --epochs 5
python benchmarks/compare.py
```

Both scripts also accept `--batch-size` (default 128) and `--data-dir` (default `./data`). Use the same batch size for both.

To measure the DataLoader tuning and channels_last separately, run the Efficio script with `--no-optimize-data` as well. That run keeps mixed precision but turns off those two optimizations, and is saved as `efficio-no-data-opt`:

```bash
python benchmarks/resnet_cifar_efficio.py --epochs 5 --no-optimize-data
```

To measure the GPU data pipeline, add `--gpu-data`. The training set is then kept on the GPU with `GPULoader` and augmented there with the same augmentation as the baseline (random crop 32 with padding 4, horizontal flip, the same normalization), the same batch size and `drop_last=True`. The test set still uses the normal loader. The run is saved as `efficio-gpu-data`, or `efficio-gpu-data-no-data-opt` together with `--no-optimize-data`. GPULoader shuffles with its own seeded order, so the sample order differs from the baseline's DataLoader.

```bash
python benchmarks/resnet_cifar_efficio.py --epochs 5 --gpu-data
```

## Image folder (large images decoded from disk)

This benchmark measures the case GPULoader can't handle: images that don't fit in GPU memory and are decoded from files every epoch, as with a 100k-image X-ray dataset.

| Script | What it does |
|---|---|
| `image_folder_baseline.py` | Plain PyTorch in fp32. A Dataset opens, decodes, resizes and augments every PNG on the CPU in each epoch (torchvision transforms, 2 DataLoader workers). Do not add speed-ups to it. |
| `image_folder_efficio.py` | Builds an ImageCache once (timed and saved as `cache_build_s`; reused in later runs), then reads uint8 arrays and runs the same augmentation on the GPU through `gpu_transform`, with mixed precision and the DataLoader tuning. |
| `image_common.py` | Shared data, split, model (ResNet-18, multi-label head), image size (224), batch size (64), augmentation settings and seed. It does not import Efficio. |

Both use the same augmentation: resize to 224, random resized crop (scale 0.8-1.0), small random affine (7 degrees, 5% shift, 0.95-1.05 scale), horizontal flip, brightness/contrast 0.1, grayscale to 3 channels, ImageNet normalization.

The Efficio run also tests budget stop and resume. After 2 full epochs, the time budget is set to run out halfway through epoch 3. The run saves and stops, then a fresh `Run` resumes and finishes. The result file records where it stopped, where it resumed and whether the final step count matches (`resume.ok`). The split epoch is left out of the epoch-time average.

Data sources:

```bash
# Generated data: 5,000 grayscale 512x512 PNGs (written once to ./data/image_folder)
python benchmarks/image_folder_baseline.py --fake --epochs 6
python benchmarks/image_folder_efficio.py --fake --epochs 6

# A real dataset: an image folder plus a CSV (filename + one 0/1 column per label)
python benchmarks/image_folder_baseline.py --images /kaggle/input/xrays/images --labels /kaggle/input/xrays/labels.csv --limit 10000
python benchmarks/image_folder_efficio.py --images /kaggle/input/xrays/images --labels /kaggle/input/xrays/labels.csv --limit 10000
python benchmarks/compare.py
```

Results are saved as `imagefolder-baseline` and `imagefolder-efficio` with `"benchmark": "image-folder"`, and `compare.py` computes speedups per benchmark. The fake labels are random, so accuracy and AUROC on `--fake` data only confirm that training runs; compare speed there, not accuracy. `test_acc_pct` is the mean per-label accuracy at threshold 0.5, and `val_auroc` is the mean ROC AUC.

## Checkpoint sizes, save time and resume quality

`checkpoint_sizes.py` compares the exact, light and smallest checkpoint modes (plus trainable-only for the frozen backbone) for three setups:

- ResNet-18 (CIFAR stem) with SGD and momentum
- a small transformer encoder with AdamW
- a frozen ResNet-18 backbone with a small trainable head

Each is trained for 20 steps on synthetic data whose labels the model can learn. For every mode it reports:

- the file size
- the time a synchronous save blocks training
- with background saving: the time training is blocked (the copy to CPU memory) and the time written in the background
- resume quality against an uninterrupted run of the same steps:
  - the max weight difference right after loading
  - the loss and accuracy after one resume and 20 more steps
  - the same after three consecutive save, load and train cycles

A "noise baseline" row shows the same differences for an exact resume with 1e-6 relative noise on the weights. Training is sensitive, so differences of that size are normal variation, not damage from a checkpoint mode.

`verify_light_resume.py` stops a ResNet-18 run with the time budget in the middle of an epoch and resumes it with a fresh `Run`, in light and in smallest mode. It prints PASS or FAIL for: the stop, the checkpoint mode, the resume, exact weights after loading (light) or fp16 rounding at most (smallest), the final step, and the final loss and accuracy against an uninterrupted run.

```bash
python benchmarks/checkpoint_sizes.py            # GPU if available
python benchmarks/checkpoint_sizes.py --quick    # smaller models, a CPU smoke test
python benchmarks/verify_light_resume.py         # add --quick for a CPU smoke test
```

Results of `checkpoint_sizes.py` are saved as `checkpoint_sizes_{platform}_{timestamp}.json`.

## Resume on another platform through storage

`verify_cloud_resume.py` checks that a run started on one machine can finish on another through checkpoint storage. It runs in two phases.

**Phase start** (for example on Kaggle):

- trains ResNet-18 on synthetic data with `resume=False`
- the time budget stops it in the middle of epoch 2; `--budget 11m` uses a real time budget instead
- checks that the stop checkpoint's upload was confirmed before training returned and that it is the manifest's latest
- stores the run settings next to the checkpoints

**Phase finish** (for example on Colab):

- starts from an empty local folder, so the checkpoint must be downloaded
- resumes and finishes the run
- checks that it resumed from the stored checkpoint at the stop step and that the sha256 matches the manifest
- checks that it ends at the same final step as an uninterrupted run
- compares the final loss and accuracy with an uninterrupted run on the same machine. The gaps may be at most 3x those of a noise baseline: the same run stopped and resumed locally with 1e-6 relative weight noise. The floors are 0.05 loss and 3 accuracy points.

On Colab, run it with `%run` in a notebook cell, because Colab secrets (`HF_TOKEN`) are only available inside the notebook kernel.

```bash
python benchmarks/verify_cloud_resume.py --phase start  --storage hf://USER/efficio-verify
python benchmarks/verify_cloud_resume.py --phase finish --storage hf://USER/efficio-verify
python benchmarks/verify_cloud_resume.py --phase both --storage ./verify_store --quick  # CPU
```

## Final GPU check before a release

`verify_gpu_features.py` prints PASS, FAIL or SKIP for the features that need a GPU to verify: `run.clip_grad_norm` with the real fp16 GradScaler (with and without gradient accumulation), the ImageCache report tip for image files decoded every epoch, and a budget stop with resume. On CPU the CUDA-only checks print SKIP. It uses the installed `efficio` package.

```bash
python benchmarks/verify_gpu_features.py
```

## Hugging Face Trainer and Lightning adapters

`verify_adapters.py` stops a run of each adapter with the time budget in the middle of an epoch, resumes it with a new callback and compares the final loss with an uninterrupted run. Mixed precision is on (fp16 on a T4), so the gradient scaler is saved and restored too. It prints PASS or FAIL for the stop, the step it stopped at, the checkpoint, the resume step, the final step and the loss gap (limit 0.05). It needs `pip install "efficio[hf,lightning]"`.

```bash
python benchmarks/verify_adapters.py                    # both adapters; --only hf or --only lightning
python benchmarks/verify_adapters.py --quick            # CPU smoke test
# across machines: stop on one (e.g. Kaggle 2x T4), resume on another (e.g. Colab)
python benchmarks/verify_adapters.py --only hf --phase stop   --storage hf://USER/efficio-verify
python benchmarks/verify_adapters.py --only hf --phase resume --storage hf://USER/efficio-verify
```

`verify_oom_recovery.py` checks out-of-memory recovery (`run.backward_batch`) with real out-of-memory errors: it sets a memory limit with `torch.cuda.set_per_process_memory_fraction`, between the measured peak memory of a quarter batch and of the whole batch. It prints PASS or FAIL for: the recovery, gradients against the same split done by hand and against the whole batch's (fp32), the failed attempt's memory being freed, two recoveries in one run, the final loss of mixed-precision training against an unsplit run (limit 0.05), and a budget stop whose resume starts at the saved micro-batch size with no new retry. It also prints the measured time of the recovered step. It needs a CUDA GPU.

```bash
python benchmarks/verify_oom_recovery.py
python benchmarks/verify_oom_recovery.py --batch-size 8192                 # if the GPU has little memory
```

## Several GPUs (Kaggle 2x T4)

`verify_multi_gpu.py` checks multi-GPU training on a machine with two GPUs. All training happens in started processes, so the script itself never uses CUDA. It prints PASS or FAIL for:

- `efficio.launch()` training on both GPUs
- a 2-GPU run ending with the same number of steps and a final loss within 0.05 of a 1-GPU run (small CNN on synthetic images, GPULoader, mixed precision)
- a budget stop in the middle of an epoch that runs out in one process only, with both processes stopping at the same step and process 0 writing one checkpoint
- a resume of that checkpoint on one GPU that finishes at the right step with a final loss within 0.05 of the unbroken 1-GPU run
- 2 GPUs being faster than 1 (ResNet-18, CIFAR stem, GPULoader)

It also prints the measured epochs per hour for one GPU, two GPUs (DDP) and `nn.DataParallel`.

```bash
python benchmarks/verify_multi_gpu.py            # Kaggle: Accelerator "GPU T4 x2"
python benchmarks/verify_multi_gpu.py --quick    # fewer samples and epochs
```

## LoRA and QLoRA (Colab T4)

`verify_peft.py` fine-tunes `Qwen/Qwen2.5-0.5B` (ungated, no token needed) on this repository's own docs in three setups: fp16 LoRA with `Run`, 4-bit QLoRA with `PagedAdamW8bit` and light checkpoints, and fp16 LoRA with the Hugging Face Trainer callback. Each is trained unbroken, stopped by the time budget mid-epoch, and resumed. It prints PASS or FAIL for:

- the budget stop step and the resume finishing at the right step
- only adapter tensors in the checkpoint, and the checkpoint under 5% of the full model state
- the resumed run's evaluation loss within 0.05 of the unbroken run
- a save needing under 256 MB of extra GPU memory
- the 4-bit model being left in place by `run.prepare()`

It also prints the checkpoint and full model sizes, and the save time with and without the cached checks of the frozen base weights.

```bash
pip install peft bitsandbytes "efficio[hf]"
python benchmarks/verify_peft.py              # Colab: Runtime > Change runtime type > T4 GPU
python benchmarks/verify_peft.py --quick      # tiny random GPT-2 on CPU, no QLoRA
```

## Results

Each run writes a JSON file to `benchmarks/results/`, named `{run}_{platform}_{timestamp}.json`. Commit these files so the whole team can compare results across platforms. Only report numbers that came from a real run.

## Planned next

- A DistilBERT fine-tune
