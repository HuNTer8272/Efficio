# Efficio usage guide

Back to the [README](../README.md). The list of features is in [features](features.md).

## Keep a small dataset on the GPU

```python
from efficio import GPULoader, gpu_augment as A

loader = GPULoader.from_torchvision(
    train_set,
    batch_size=128,
    shuffle=True,
    transform=A.Compose(
        [A.RandomCrop(32, padding=4), A.RandomHorizontalFlip(), A.Normalize(mean, std)]
    ),
)
for x, y in run.loop(loader, epochs=20):
    ...
```

`from_torchvision` reads `train_set.data` and `train_set.targets` and ignores the dataset's own CPU transform, so pass the GPU version as `transform`. For other data use `GPULoader.from_tensors(x, y, batch_size)`. GPULoader refuses datasets that would need more than 30% of free GPU memory; use a normal DataLoader for those.

## Large image datasets

```python
from torch.utils.data import DataLoader
import efficio
from efficio import CachedImageDataset, ImageCache, gpu_augment as A

ImageCache.build(paths, labels, "/content/cache/train", size=(224, 224), grayscale=True)
loader = DataLoader(
    CachedImageDataset("/content/cache/train"), batch_size=64, shuffle=True, num_workers=2
)
augment = A.Compose(
    [
        A.ToFloat(),
        A.RepeatChannels(3),
        A.RandomResizedCrop(224, scale=(0.8, 1.0)),
        A.RandomHorizontalFlip(),
        A.Normalize(mean, std),
    ]
)
for x, y in run.loop(loader, epochs=10, gpu_transform=efficio.on_inputs(augment)):
    ...
```

`labels` can be class ids or a multi-hot array. Building the cache needs no GPU: to save GPU quota, build it in a CPU-only session, keep the folder (Google Drive on Colab; notebook output or a private dataset on Kaggle) and train in a GPU session. With `workers > 1` on Windows or macOS, call `ImageCache.build` under `if __name__ == "__main__":`.

## Gradient clipping and validation

```python
run.backward(loss)
run.clip_grad_norm(1.0)  # between backward and step; real units, also with fp16
run.step()

with run.evaluate_mode():  # eval mode, no gradients, mixed precision
    val_loss = loss_fn(model(x_val), y_val)
```

## Several GPUs (Kaggle 2x T4)

On Kaggle 2x T4 (`benchmarks/verify_multi_gpu.py`, 9/9 checks): ResNet-18 trained 1.54x faster per epoch on two GPUs than on one (1185 vs 770 epochs per hour); a 2-GPU run ended within 0.0033 of a 1-GPU run's final loss; a budget stop running out in one process stopped both at the same step with one checkpoint, which resumed on one GPU and finished within 0.0025 of the unbroken run. `nn.DataParallel` measured 0.32x (slower than one GPU), so Efficio doesn't use it.

New in 0.3.2. Kaggle gives two T4 GPUs; a plain `Run` trains on one of them. To use both, put the training code in a function and start it with `efficio.launch`:

```python
import efficio
import torch

# Defining data, model classes and functions here is fine, but don't move anything to the
# GPU outside train().


def train():
    run = efficio.Run(budget="11h30m", storage="hf://your-username/my-run")
    model = MyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model, optimizer = run.prepare(model, optimizer)  # wrapped in DistributedDataParallel
    for x, y in run.loop(train_loader, epochs=20):  # each GPU gets its part of every batch
        with run.autocast():
            loss = torch.nn.functional.cross_entropy(model(x), y)
        run.backward(loss)
        run.step()
    run.report()  # printed once


efficio.launch(train)  # one process per GPU; on Colab or one GPU it just calls train()
```

- **One process per GPU.** `launch()` starts a copy of `train()` for each GPU, and every copy runs the same code. Process 0 prints, saves checkpoints, uploads to storage and prints the report. All processes stop at the same step when the budget runs out or the session is shut down.
- **Your own `print()` runs in every process**, so in a notebook the lines of both processes can appear mixed together. Print only once with `if run.is_main: print(...)`.
- **`batch_size` is the whole batch.** With a batch of 128 on two GPUs, each GPU trains on 64, and the optimizer still sees the gradient of 128. You don't change the learning rate, and a run can move between Kaggle 2x T4 and Colab 1x T4: batch `i` contains the same samples on one and on two GPUs. When a batch doesn't divide evenly, the GPUs get parts that differ by one sample and Efficio weights them, which assumes your loss is a mean over the samples (the default for PyTorch losses).
- **Run `launch()` before anything uses the GPU.** A notebook process that has used CUDA can't start the GPU processes safely. If a cell moved something to the GPU earlier, restart the kernel, then run the cells that define things and the `launch()` cell. Efficio refuses with a message that says so.
- **Or use `torchrun`.** Write the code to a file (`%%writefile train.py`, with `train()` called at the end) and run `!torchrun --nproc_per_node=2 train.py`. Efficio finds out it is one of several processes by itself.
- **Data:** a `DataLoader` with `shuffle=True` or `False`, or a `GPULoader` (each GPU keeps the data on itself). Custom samplers, a DataLoader with its own `batch_sampler` and `IterableDataset` aren't supported yet, because every GPU must cut the same batches.
- **BatchNorm:** each GPU normalizes its part of the batch, which changes training slightly; Efficio warns. `Run(sync_batchnorm=True)` uses the whole batch across GPUs, at some speed cost.
- **Resuming with another number of GPUs** continues with the same batches. With the same number of GPUs the resume is exact; with a different number, random draws such as dropout differ from an uninterrupted run.
- **Exact means two GPUs.** Each GPU process saves and restores its own random state, so a stop and resume on two processes gives the same weights as an unbroken run, dropout included (CPU tests). With two GPUs the gradient sum has one order. With more than two, DDP can group gradients differently after a resume, which changes the order of the additions: training stays correct, but bit-identical results aren't promised.
- **Not yet with multiple GPUs:** `run.backward_batch()` (out-of-memory recovery) and the Hugging Face Trainer / Lightning callbacks. Linux only (Kaggle, a Linux machine); Colab has one GPU.
- **Speed:** not yet measured on two GPUs. Kaggle gives the notebook 4 CPU cores, which the two processes share for DataLoader workers, so data loading may limit the speed-up; GPULoader and ImageCache need little CPU.

## Out-of-memory recovery

New in 0.3.1, checked on a Colab T4 (see below). Use `run.backward_batch` instead of `run.autocast()` plus `run.backward()`:

```python
def loss_fn(batch):
    x, y = batch
    return torch.nn.functional.cross_entropy(model(x), y)  # a mean over the samples


for batch in run.loop(train_loader, epochs=20):
    loss = run.backward_batch(batch, loss_fn, loss_reduction="mean")
    run.clip_grad_norm(1.0)  # optional, as before
    run.step()
```

On `torch.cuda.OutOfMemoryError`, Efficio throws away that attempt (its gradients, BatchNorm statistics and random draws), halves the micro-batch size and does the same batch again in pieces whose gradients add up to the whole batch's. Gradients of earlier accumulation batches are kept. Later batches start at the smaller size, and a resume on a GPU with the same or less memory starts there too. `Run(micro_batch_size=16)` sets a size from the start.

- **`loss_reduction` is required:** `"mean"` for a mean over the samples, `"sum"` for a sum, or a function that counts what the loss averages over, such as non-padding tokens: `lambda b: (b["labels"] != -100).sum()`. A wrong value gives wrong gradients, and Efficio can't detect it.
- **`loss_fn` may run more than once** for the same batch, so don't update metrics inside it. Use the loss that `backward_batch` returns.
- **Don't use it for losses that compare samples within the batch** (contrastive losses such as CLIP or SimCLR, triplet mining, Dice or F1 computed over the whole batch). Use `run.backward()` for those.
- **BatchNorm** in training mode normalizes each micro-batch with its own statistics, which changes training slightly; Efficio warns and never goes below 2 samples per micro-batch. GroupNorm and LayerNorm aren't affected.
- **Batches it can split:** tensors (along dimension 0), dicts, tuples, lists and namedtuples of them, `None` and 0-dim tensors. For anything else, or a tensor shared by all samples whose length happens to equal the batch size, pass `split_fn=lambda batch, start, end: ...`.
- **Not covered:** out-of-memory errors when moving the model or a batch to the GPU, in `optimizer.step()`, validation or checkpoint saves. If even the smallest micro-batch doesn't fit, it raises; run the same code again to resume from the last checkpoint.

**Checked on a Colab T4** (`benchmarks/verify_oom_recovery.py`, fp16 hardware, single run, 10/10 checks, with real out-of-memory errors forced by a memory limit): a batch of 16,384 recovered with one retry at 8,192; its gradients were identical to the same split done by hand and within 2.7e-07 (relative) of the whole batch's; no memory was left over from the failed attempt; two recoveries in one training run ended with the same final loss as an unsplit run (gap 0.0000); and a budget stop resumed at the saved size without a new retry. Splitting changes floating-point rounding: with a larger model and 16 pieces of 256, the gradients differed from the whole batch's by 4.8e-04 (relative), exactly as the same split in plain PyTorch did. BatchNorm models and gradient accumulation are covered by CPU tests only.

## Checkpoint options

```python
run = efficio.Run(
    budget="2h",
    checkpoint_mode="exact",  # or "light" (~2x smaller) or "smallest" (~3x smaller)
    save_trainable_only="auto",  # "auto": skip frozen parameters when some are frozen
    async_save=True,  # periodic saves written in the background
)
```

Three checkpoint modes. Any mode can resume from a checkpoint written in any other mode.

| Mode | What is stored | Size (Adam) | Resume | Use it when |
|---|---|---|---|---|
| `"exact"` (default) | everything at full precision | 1x | bit-identical | you want the safest choice |
| `"light"` | full-precision weights, 8-bit optimizer state | about 2x smaller | weights exact; optimizer state approximate, a tiny effect on training | you want smaller files without rounding any weights |
| `"smallest"` | fp16 weights, 8-bit optimizer state | about 3x smaller | weights rounded to fp16, a slight effect after resume | file size matters most (slow uploads, little disk space) |

Checkpoint sizes measured on a Colab T4 (`benchmarks/checkpoint_sizes.py`). These are results for these models, not a guarantee; the saving depends on the model and the optimizer.

| Model | Optimizer | exact | light | smallest | trainable only |
|---|---|---|---|---|---|
| ResNet-18 (CIFAR stem) | SGD + momentum | 85.36 MB | 53.75 MB | 32.42 MB | - |
| Small transformer encoder | AdamW | 59.69 MB | 30.26 MB | 20.32 MB | - |
| Frozen ResNet-18 backbone + small head | AdamW | 44.23 MB | 43.47 MB | 21.90 MB | 1.61 MB |

With a frozen backbone, the optimizer state only covers the head, so light saves little; trainable-only saving is what shrinks those checkpoints.

Resume quality was checked on the same T4 with `benchmarks/verify_light_resume.py`: a ResNet-18 run stopped by the time budget mid-epoch and resumed with a fresh `Run`, 27 of 27 checks passed. Compared with an uninterrupted run:

- **Exact:** bit-identical.
- **Restored state:** in every mode the gradient scaler, scheduler and step count came back exactly, and none of the 11,173,962 second-moment values was zeroed or halved.
- **Final loss gaps:** noise baseline (an exact resume with 1e-6 weight noise) 0.0005, light 0.0012, smallest 0.0001. Accuracy gap 0.0 points everywhere.

- **Light and smallest** compress large optimizer state tensors (for example Adam's `exp_avg` and `exp_avg_sq`, SGD momentum) with 8-bit blockwise quantization. For Adam, `exp_avg_sq` is stored as its square root and `exp_avg` as its ratio to it, so the update direction after a resume matches the saved one within one quantization step. With SGD the saving is smaller (1.6x for light in the table above), because momentum is half of the checkpoint.
- **Smallest** also stores floating-point weights in fp16 and casts them back to their original dtype on load. Integer buffers are unchanged.
- In both modes, the scheduler, gradient scaler, RNG states and position are saved exactly.
- **`save_trainable_only="auto"`** (default) leaves frozen parameters (`requires_grad=False`) out of the checkpoint when the model has any, and saves a signature of them instead (names, shapes, dtypes and a checksum). On resume, the model must have the same frozen weights, so load the same pretrained model and freeze the same layers before `run.prepare()`. If they differ, Efficio raises an error instead of resuming. `True` and `False` force it on or off. Buffers such as BatchNorm statistics are always saved.
- **`async_save=True`** (default) copies the state to CPU memory at a periodic save and writes the file in a background thread, so training continues. Only one save runs at a time. Saves for the time budget, a shutdown signal and the end of training wait for any background save and then write synchronously. If a background save fails, the error is raised at the next `run.step()`. `run.save()` called by you waits until the file is written.

Checkpoints written by Efficio 0.1.x still load and resume. The end-of-run report shows the checkpoint mode, the size of the last file and how much save time was hidden by background saving.

## Save to Hugging Face Hub or Google Drive

When a Colab or Kaggle session ends, checkpoints on its disk are lost. With `storage=`, every checkpoint is also copied to a place that lasts. A new session, on the same platform or the other one, continues from there.

```python
run = efficio.Run(budget="2h", storage="hf://your-username/my-run")  # a private HF repo
# or on Colab, after you have mounted Google Drive yourself:
run = efficio.Run(budget="2h", storage="/content/drive/MyDrive/my-run")
```

- **Hugging Face Hub** needs `pip install "efficio[hub]"`. If the repo doesn't exist, Efficio creates it as a private repo. If the repo exists and is public, Efficio prints a warning. With `hf://user/repo/folder`, the run's files go in a folder of the repo.
- **Google Drive, or any other folder.** Mount Drive first with `from google.colab import drive; drive.mount('/content/drive')`. Efficio doesn't mount Drive for you, and it refuses a `/content/drive/...` path while Drive isn't mounted. Every file is copied under a temporary name and then renamed, so you never see a half-copied file under its real name.
- **Background uploads.** After each local save, the file is uploaded in a background thread, one file at a time. A failed upload is tried 3 times, with a pause between tries. If it still fails, the error is raised at the next `run.step()`. The local checkpoint is kept either way.
- **The manifest.** `manifest.json` in the storage lists each checkpoint with its file name, step, epoch, mode, size, sha256, Efficio version, platform and time. A checkpoint is added only after its upload has finished, so a half-uploaded file never becomes the latest. Storage keeps the newest `keep_remote` checkpoints (default 3). Older ones are deleted only after the new one is listed.
- **Budget, shutdown-signal and final saves** wait up to `upload_timeout` seconds (default 120) for their upload. They print whether the upload succeeded, or that the checkpoint is only on this machine.
- **Resuming.** If storage has a newer checkpoint than this machine (in a new session there is none locally), `run.prepare()` downloads the latest one from the manifest. It checks the sha256 and then resumes as usual. This works with all three checkpoint modes and with trainable-only checkpoints. If the sha256 doesn't match, Efficio refuses to resume.
- **Only this run's checkpoints are resumed.** Each checkpoint stores a run fingerprint: the model's parameter names and shapes and the optimizer type. The checkpoint mode isn't part of it, so changing the mode still resumes. Checkpoints from before this check have no fingerprint and still resume.
  - **Storage that holds another run's checkpoints:** `run.prepare()` refuses to start and writes nothing there, whatever `resume` is. The error (`StorageInUseError`, a `CheckpointMismatchError`) names the storage path, the other run's step and its fingerprint summary. Use a different storage path, or pass `overwrite_storage=True` to replace that run's checkpoints. With `overwrite_storage=True`, Efficio prints a warning, never resumes the other run's checkpoints, and deletes them once this run's first checkpoint is uploaded.
  - **Another run's checkpoint on this machine:** with the default `resume="auto"`, Efficio prints a warning naming the file and step, moves the other run's local checkpoints into an `other_run_<time>` subfolder (nothing is deleted) and starts fresh. With `resume=True`, it raises `CheckpointMismatchError` instead.
- **The report** shows the storage target, the last upload's file, size and time, and how much upload time was hidden in the background.

**The Hugging Face token.** Never type the token into your code.

1. Create a token with write access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Save it as a secret named `HF_TOKEN`:
   - **Colab:** click the key icon in the left sidebar, add `HF_TOKEN`, and turn on notebook access.
   - **Kaggle:** open Add-ons, then Secrets, add `HF_TOKEN`, and tick it for the notebook. Internet must be on in the notebook settings.
   - **Elsewhere:** set the `HF_TOKEN` environment variable.

Efficio looks for the token in this order: `efficio.storage.HuggingFaceHub("user/repo", token=...)`, the `HF_TOKEN` environment variable, Colab secrets, then Kaggle secrets. It never prints, logs or saves the token, never puts it in a checkpoint or the manifest, and removes it from error messages.

**Kaggle to Colab.** Use the same training code on both platforms; only the budget differs.

```python
# Kaggle (GPU on, Internet on, HF_TOKEN secret attached)
run = efficio.Run(budget="11h30m", storage="hf://your-username/my-run")
model, optimizer = run.prepare(model, optimizer)
for x, y in run.loop(train_loader, epochs=50):
    ...
run.report()  # stopped by the budget; the stop checkpoint is uploaded first

# Later on Colab (HF_TOKEN secret with notebook access)
run = efficio.Run(budget="3h", storage="hf://your-username/my-run")
model, optimizer = run.prepare(model, optimizer)  # downloads the latest checkpoint, resumes
for x, y in run.loop(train_loader, epochs=50):
    ...
run.report()
```

**Auto-shutdown on Colab.** `Run(storage=..., shutdown_when_done=True)` releases the Colab runtime (`google.colab.runtime.unassign()`) after `run.report()`, so it stops using GPU quota. Two conditions must hold: training has ended, and the final checkpoint's upload is confirmed. If the upload failed or isn't confirmed, the runtime stays on. Colab removes the machine a few seconds after it is released, and Efficio waits up to 60 s for that, so code after `run.report()` doesn't run. If the runtime is still there after 60 s, Efficio prints a warning. Make `run.report()` the last line. The default is off. Kaggle sessions can't be stopped from code, and on a local machine there is nothing to shut down, so in both places Efficio only prints a note.

**Results on free GPUs** (`benchmarks/verify_cloud_resume.py` and a Colab Drive check, single runs):

| Check | Result |
|---|---|
| Kaggle (2x T4): budget stop, upload to a private HF repo | stopped at step 97 of 192, 128 MB upload confirmed before training returned (3/3 checks) |
| Colab (T4): download from HF, resume, finish | sha256 verified, resumed at step 97, ended at step 192 like the uninterrupted run (7/7 checks) |
| Final loss / accuracy gap to an uninterrupted run | 0.0014 / 0.2 points (noise baseline: 0.0009 / 0.0; limits 0.05 / 3.0) |
| Colab (T4): Google Drive folder, budget stop, resume after deleting the local checkpoints | 7/7 checks; final weights bit-identical to an uninterrupted run |
| Colab (T4): `shutdown_when_done=True` | runtime released after the final checkpoint was confirmed on Drive |

Checkpoints are loaded with Python's pickle, as `torch.load` does. Only resume from a repo or folder you control.

## Hugging Face Trainer and PyTorch Lightning

If a framework runs your training loop, add Efficio as a callback instead of using `Run`. You get the time budget, checkpoint modes, trainable-only checkpoints, storage and resume. Precision, gradient accumulation and data loading stay the framework's settings.

```python
# pip install "efficio[hf]"
from transformers import Trainer, TrainingArguments
from efficio.adapters import HFTrainerCallback

# Create it first: the budget clock starts here.
efficio_cb = HFTrainerCallback(budget="2h", storage="hf://user/repo")
args = TrainingArguments(output_dir="out", num_train_epochs=3, fp16=True, save_strategy="no")
trainer = Trainer(model=model, args=args, train_dataset=train_ds, callbacks=[efficio_cb])
trainer.train(resume_from_checkpoint=efficio_cb.resume_from(trainer))  # None on a fresh start
efficio_cb.report()
```

```python
# pip install "efficio[lightning]"
import lightning.pytorch as pl
from efficio.adapters import LightningCallback

efficio_cb = LightningCallback(budget="2h", storage="hf://user/repo")
trainer = pl.Trainer(
    max_epochs=20,
    precision="16-mixed",
    callbacks=[efficio_cb],
    plugins=[efficio_cb.checkpoint_io],
    enable_checkpointing=False,
)
trainer.fit(model, train_loader, ckpt_path=efficio_cb.resume_from(trainer, model))
efficio_cb.report()
```

- **Always call `resume_from(...)`**, also on a fresh start. That's where Efficio picks the checkpoint to resume from (this machine's, or a newer one in storage) and checks the storage. It returns `None` when there is nothing to resume.
- **The callbacks take `Run`'s checkpoint arguments:** `budget`, `checkpoint_dir`, `save_every_minutes`, `resume`, `checkpoint_mode`, `save_trainable_only`, `async_save`, `storage`, `keep_remote`, `overwrite_storage`, `upload_timeout`, `shutdown_when_done` and `verbose`.
- **The stop time is approximate.** Efficio can only check the budget after an optimizer step and ask the framework to stop. Work the framework does after that (an evaluation, `load_best_model_at_end`) isn't covered. If you evaluate rarely but for a long time, raise the safety margin (default 10 minutes) from 0.3.1 on: `efficio_cb.budget.safety_margin_seconds = 1200`. The saved state itself is exact.
- **Turn off the framework's own checkpoints** (`save_strategy="no"`, `enable_checkpointing=False`). Otherwise there are two sets of checkpoints on the disk. Efficio warns if they are on.
- **Resume:** with transformers 5, a run resumed mid-epoch continues exactly where it stopped (same data order, dropout and optimizer state as an unbroken run, in CPU tests). transformers 4.x resumes at the right step, but its own resume isn't bit-identical, with or without Efficio. With Lightning that holds for a stop at the end of an epoch; a mid-epoch resume continues the step count, but Lightning itself doesn't promise the same data order there.
- **On a shutdown signal (SIGTERM)**, Lightning raises `SIGTERMException` from `fit()` after Efficio has saved.
- **Checked on a Colab T4** (`benchmarks/verify_adapters.py`, fp16, single runs, 12/12 checks): both stopped at step 193 of 384 and finished at step 384 after resuming. Final loss gap to an uninterrupted run: 0.0000 with the Hugging Face Trainer, 0.0050 with Lightning (limit 0.05).
- **Versions:** tested with transformers 4.57 and 5.26, and Lightning 2.5 and 2.6 (`lightning.pytorch`; the older `pytorch_lightning` package isn't supported yet).
- **One process only.** One process using DataParallel (as on Kaggle's 2x T4) is allowed, but the callbacks haven't been checked there yet; multi-process training (`torchrun`, `strategy="ddp"`) is refused for now.

## LoRA and QLoRA fine-tuning

New in 0.3.3. Efficio works with [peft](https://github.com/huggingface/peft) models through `Run` and through `HFTrainerCallback` (TRL's `SFTTrainer` is a `Trainer`, so the callback works there too). Nothing changes in your code; Efficio never imports peft.

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float16)
model = get_peft_model(base, LoraConfig(r=8, target_modules=["q_proj", "v_proj"]))
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)

run = efficio.Run(budget="2h", storage="hf://user/repo")
model, optimizer = run.prepare(model, optimizer)
# ... the usual run.loop / run.autocast / run.backward / run.step ...
model.save_pretrained("my-adapter")  # the usual PEFT adapter folder, for sharing or inference
```

- **Only the adapter is saved.** The frozen base model is checked, not saved (trainable-only checkpoints, on by default when weights are frozen). That makes a checkpoint a few MB instead of the whole model, so saving and uploading every few minutes stays cheap. On resume, Efficio checks that the base weights are the same ones and refuses otherwise.
- **The check of the base weights is done once per run.** Later saves reuse it unless a frozen weight was changed in place. A weight shared between two layers (an embedding tied to the output layer) is checked under both names and not saved.
- **QLoRA (4-bit or 8-bit base with bitsandbytes):** a model loaded with `quantization_config` or a `device_map` is left where it is by `run.prepare()`. The quantization state of the base (`absmax`, `quant_map`) is checked like the weights, not saved.
- **8-bit optimizers** (`bitsandbytes.optim.PagedAdamW8bit`, `optim="paged_adamw_8bit"`) work in every checkpoint mode. Light mode stores their state as it is, because it is already 8-bit.
- **Changing the LoRA settings** (rank, target modules) changes the trainable parameters, so Efficio treats it as a new run: with the default `resume="auto"` it moves the old checkpoints into an `other_run_<time>` folder and starts fresh.
- **Verified on a Colab T4.** On a Colab T4 with Qwen2.5-0.5B (`benchmarks/verify_peft.py`, 18/18 checks): fp16 LoRA checkpoints were 12.7 MB instead of the 1206 MB full model state (95x smaller), 4-bit QLoRA 7.3 MB instead of 1235 MB (170x). Stopped by the time budget mid-epoch and resumed: fp16 LoRA with `Run` bit-identical to an unbroken run; QLoRA with `PagedAdamW8bit` in light mode and LoRA with the Hugging Face Trainer within 0.0001 of the unbroken run's evaluation loss. A save needed 32 MB of extra GPU memory (a one-pass float64 check of the largest frozen tensor would have needed 1039 MB). The QLoRA resume isn't bit-identical (largest LoRA weight difference 0.02), likely because the 4-bit GPU kernels aren't fully deterministic.
- **CPU tests:** a LoRA GPT-2 stopped by the budget mid-epoch and resumed gives the same weights as an unbroken run, with `Run` and with the Hugging Face Trainer (transformers 5).
- Several GPUs with a quantized base model aren't supported yet.
