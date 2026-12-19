# Troubleshooting

Common problems with Efficio 0.2.x and 0.3.x, what causes them and what to do. Each entry follows what the code does today. Error messages are quoted as Efficio prints them, so you can search this page for the text you see.

- [Hugging Face token not found](#hugging-face-token-not-found)
- [Resume fails: the checkpoint was saved by a different run](#resume-fails-the-checkpoint-was-saved-by-a-different-run)
- [Resume fails: frozen weights don't match](#resume-fails-frozen-weights-dont-match)
- [StorageInUseError: the storage holds another run's checkpoints](#storageinuseerror-the-storage-holds-another-runs-checkpoints)
- [Resuming on a machine with a different number of GPUs](#resuming-on-a-machine-with-a-different-number-of-gpus)
- [The Colab runtime did not shut down after run.report()](#the-colab-runtime-did-not-shut-down-after-runreport)
- [Hugging Face Trainer and Lightning callbacks](#hugging-face-trainer-and-lightning-callbacks)
- [Training on several GPUs](#training-on-several-gpus)
- [Out of memory during training](#out-of-memory-during-training)
- [pip install problems with the hub extra](#pip-install-problems-with-the-hub-extra)
- [Other storage errors](#other-storage-errors)

## Hugging Face token not found

**Symptom:** `StorageError: Could not open or create the Hugging Face repo user/name (...)`, followed by the lines "Add a secret named HF_TOKEN holding a Hugging Face token with write access".

**Cause:** Efficio found no token. It looks in this order: the `token=` argument of `HuggingFaceHub`, the `HF_TOKEN` environment variable, a Colab secret named `HF_TOKEN`, a Kaggle secret named `HF_TOKEN`. If none is found, it falls back to a saved `huggingface-cli login`, if any. A secret with a different name, or one that notebook access is not turned on for, is not found, and Efficio does not report why: it simply gets no value.

**Fix:**
- Name the secret exactly `HF_TOKEN`.
- Colab: open the key icon in the left sidebar, add the secret and turn on notebook access.
- Kaggle: open Add-ons > Secrets and tick the secret for this notebook.
- Elsewhere: set the `HF_TOKEN` environment variable.
- The token needs write access (create it at huggingface.co/settings/tokens).
- When the connection works, Efficio logs `Hugging Face token: from <source>`. Check that line to see where the token came from. The token itself is never printed.

If a token was found but the error remains, the message in brackets (for example a permission or repo-name error) comes from the Hugging Face Hub, with the token removed. `repo_id` must look like `user/repo-name`.

## Resume fails: the checkpoint was saved by a different run

**Symptom:** `DifferentRunError: <checkpoint> was saved by a different run (...) than this one (...): the model's parameter names or shapes, or the optimizer type, differ. Use another checkpoint_dir or storage for this run.` With the default `resume="auto"` you see a warning instead: `WARNING: not resuming from ...: it was saved by a different run ... Starting fresh.`

**Cause:** Each checkpoint stores a fingerprint of the run: the model's parameter names and shapes, and the optimizer type. If either differs from the model and optimizer you pass to `run.prepare()` (a changed layer, a renamed module, `SGD` instead of `AdamW`), the checkpoint is not resumed. The checkpoint mode and settings such as the learning rate are not part of the fingerprint. Checkpoints written without a fingerprint (older versions) are accepted.

**What happens:**
- `resume="auto"` (default): Efficio warns, moves the other run's local checkpoints into an `other_run_<time>` folder inside `checkpoint_dir`, and starts fresh.
- `resume=True`: the error is raised and nothing is changed.

**Fix:**
- To continue the old run, build the same model and optimizer as before `run.prepare()`.
- To start a new run, use a different `checkpoint_dir` (and a different `storage`).
- To get the error instead of a fresh start, pass `resume=True`.

## Resume fails: frozen weights don't match

**Symptom:** `CheckpointMismatchError: <checkpoint> was saved with trainable parameters only, and the frozen parameters of this model don't match the ones it was trained with (...)`

**Cause:** For models with frozen parameters, checkpoints keep only the trainable weights (`save_trainable_only="auto"`) and store a signature of the frozen ones. The model you passed has different frozen weights, a different shape or dtype, or a different set of frozen layers. This error is not turned into a fresh start, even with `resume="auto"`.

**Fix:** Load the same pretrained weights and freeze the same layers before `run.prepare()`, or start a new run with a different `checkpoint_dir`.

## StorageInUseError: the storage holds another run's checkpoints

**Symptom:** `StorageInUseError: <storage> holds checkpoints of a different run (...). Nothing was written there. Use a different storage path, or pass overwrite_storage=True to replace that run's checkpoints.`

**Cause:** `run.prepare()` found checkpoints in `storage` whose fingerprint (see above) differs from this run's, for example two different experiments pointing at the same `hf://user/repo` or the same Drive folder. Efficio refuses before writing anything there. `StorageInUseError` is a kind of `DifferentRunError`, so `except DifferentRunError` catches both.

**Fix:**
- Give each run its own storage, for example `hf://user/repo/exp1` and `hf://user/repo/exp2`, or a separate folder.
- If the old checkpoints are not needed, pass `Run(overwrite_storage=True)`. Efficio then warns, does not resume them, and deletes them once this run's first checkpoint is uploaded.

Runs with the same parameter names and shapes and the same optimizer type have the same fingerprint, so Efficio treats them as one run.

## Resuming on a machine with a different number of GPUs

**What Efficio handles:** Checkpoints are loaded to the CPU first, and the random-number states of the GPUs that both machines have are restored. Resuming a checkpoint saved on Kaggle 2x T4 on a Colab 1x T4 works. This is the only direction verified on real hardware.

For other cases (for example 1 GPU to 2 GPUs), this is based on reading the code and on a unit test with a mocked GPU count, not on a test on real hardware: `_set_rng_state` in `efficio/checkpoint/manager.py` restores the CUDA random-number states one GPU at a time, for as many GPUs as both machines have (it does not use `torch.cuda.set_rng_state_all`, which failed on fewer GPUs). Efficio trains on GPU 0.

**Training on several GPUs** (0.3.2, `efficio.launch`): process 0 saves the random states of every process. A resume with the same number of GPUs restores each one; with a different number the batches are the same but random draws such as dropout differ. See [Training on several GPUs](#training-on-several-gpus).

**If it still fails:**
- `IndexError` while restoring CUDA random states: before 0.2.0, resuming a checkpoint from a machine with more GPUs on one with fewer failed this way. Upgrade to 0.2.0 or later.
- Any `DifferentRunError` or `CheckpointMismatchError` has nothing to do with the GPU count; see the entries above.

## The Colab runtime did not shut down after run.report()

**Symptom:** You passed `shutdown_when_done=True` but the runtime kept running.

**Cause and what Efficio prints:**

| Message | Cause |
| --- | --- |
| `shutdown_when_done: no storage is set, so the runtime will NOT be released` | Shutdown needs `storage=`, because the final checkpoint would be lost with the runtime. |
| `NOT shutting down: the final checkpoint is not confirmed in storage` | The final upload failed, or was still running after `upload_timeout` (default 120 seconds). Efficio only releases the runtime once the final upload is confirmed. |
| `not shutting down: run.loop() has not ended` | `run.report()` was called before the training loop finished. |
| `shutdown_when_done: Kaggle sessions can't be stopped from code ...` or `nothing to shut down on a local machine.` | Only Colab can be stopped from code. On Kaggle, stop the session yourself or use Save Version. |
| `WARNING: shutdown_when_done: the Colab runtime is still running 60 s after it was released` | Efficio released the runtime, but Colab had not removed it after 60 seconds. It may still use GPU quota. |

**Fix:** Set `storage=`, wait for the upload (raise `upload_timeout` for large checkpoints or slow connections), and call `run.report()` after the loop. If the 60-second warning appears, use Runtime > Disconnect and delete runtime. `shutdown_when_done` is off by default. Code after `run.report()` does not run when the shutdown works.

## Hugging Face Trainer and Lightning callbacks

| Message | Cause and fix |
| --- | --- |
| `call efficio_cb.resume_from(trainer) before training starts, also on a fresh start` (or `resume_from(trainer, model)` for Lightning) | `resume_from()` is where Efficio picks the checkpoint and checks the storage. Call it before `trainer.train()` / `trainer.fit()` every time, and pass its result (`None` on a fresh start) to `resume_from_checkpoint=` or `ckpt_path=`. |
| `pass plugins=[efficio_cb.checkpoint_io] to pl.Trainer(...)` | Lightning saves and loads Efficio's checkpoints through this plugin. Add it to `pl.Trainer(...)`. |
| `<checkpoint> was not saved by HFTrainerCallback` / `was not saved by LightningCallback` | The `checkpoint_dir` or storage holds checkpoints from `efficio.Run` or the other callback, which the framework can't resume. Use a separate `checkpoint_dir` and storage for each way of training. |
| `Efficio's ... adapter supports one training process; this run has N` | Multi-process training (`torchrun`, Lightning `strategy="ddp"`) isn't supported yet. Train in one process; DataParallel in one process is allowed. |
| `WARNING: the Trainer also saves its own checkpoints` / `a ModelCheckpoint callback also saves checkpoints` | Two sets of checkpoints on the disk. Set `save_strategy="no"` (Hugging Face) or `enable_checkpointing=False` (Lightning) unless you need the framework's own files. |
| `SIGTERMException` raised by `trainer.fit()` | Lightning raises it after a shutdown signal. Efficio has saved first; run the same code again to resume. |

The budget stop with the callbacks is approximate: Efficio checks the budget after each optimizer step and asks the framework to stop, so a long evaluation after that point isn't covered. If you evaluate rarely but for a long time, raise the safety margin (default 600 seconds): `efficio_cb.budget.safety_margin_seconds = 1200` (from 0.3.1 on; with `Run` it is `run.budget.safety_margin_seconds`).

## Training on several GPUs

New in 0.3.2 (`efficio.launch(train)` or `torchrun`), and not yet verified on two GPUs.

| Message or symptom | Cause and what to do |
|---|---|
| `launch() can't start one process per GPU: CUDA was already used in this notebook` | A cell used the GPU before `launch()`, and a process that has used CUDA can't be forked safely. Restart the kernel and run `launch()` before any cell that moves something to the GPU. Creating the model or data on the CPU outside `train()` is fine. |
| `launch() with several GPUs needs Linux` | Starting one process per GPU from a notebook needs Linux (Kaggle). On Windows and macOS, train on one GPU. |
| `launch() was called inside a process that is already one of several` | The script is already started by `torchrun` (or by `launch()`). Call `train()` directly. |
| `note: training on 1 of 2 GPUs` | A plain `Run` uses one GPU. Put the training code in `train()` and call `efficio.launch(train)`. |
| `batch_size ... is smaller than the number of GPU processes` | Each GPU needs at least one sample per batch. Use a batch size of at least the number of GPUs. |
| `multi-GPU training supports shuffle=True or shuffle=False, not a custom sampler`, or the messages about `batch_sampler` and `IterableDataset` | Every GPU must cut the same batches from the same order, which Efficio can only guarantee for a plain DataLoader or a GPULoader. |
| `another GPU process failed; see its error above` | Another process raised an error (for example a failed checkpoint save in process 0); look for its message above this one. All processes stop instead of waiting for each other. |
| `Expected to have finished reduction in the prior iteration` (a PyTorch error) | Some parameters were not used in the forward pass, which DistributedDataParallel doesn't allow by default. Make sure every parameter takes part, or remove the unused ones. |
| Training seems stuck at the start of `launch()` | Output of the started processes can take a moment to appear in a notebook. If nothing happens for minutes, the processes may be waiting for each other: check that every process calls the same Efficio functions (`run.save()` must be called by all of them, not only by process 0). |
| `backward_batch() supports one training process` | Out-of-memory recovery doesn't work with several GPUs yet; use `run.autocast()` and `run.backward()`. |

## Out of memory during training

**Symptom:** `torch.cuda.OutOfMemoryError` (or a CPU out-of-memory crash).

**Cause:** The batch, model or activations don't fit in memory. `run.backward()` doesn't handle this. Since 0.3.1, `run.backward_batch(batch, loss_fn, loss_reduction)` does: it splits a batch that doesn't fit into micro-batches and does it again, and the optimizer still sees the whole batch (see [Out-of-memory recovery](usage.md#out-of-memory-recovery)). The callbacks for the Hugging Face Trainer and Lightning don't have it, because the framework runs the forward pass.

**Messages from `backward_batch`:**
- `WARNING: out of GPU memory. Batch of 64 now runs as 2 micro-batches of 32`: recovered; nothing to do. The size is kept for later batches.
- `a micro-batch of 1 sample (the smallest Efficio tries) of the batch of 64 still does not fit`: even the smallest piece is too big. Use a smaller model, shorter inputs or smaller images. Run the same code again to resume from the last checkpoint; `run.save()` refuses after this error, so don't catch it to save.
- `BatchSplitError: can't split batch['texts'][0] (a str) into micro-batches`: the batch holds something Efficio can't split. Pass `split_fn=lambda batch, start, end: ...`.

**Other things to try:**
- A general PyTorch technique, not something Efficio has tested or guarantees: lower the batch size in your DataLoader and raise `Run(grad_accum_steps=...)` to keep the effective batch size.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set before PyTorch starts, can reduce fragmentation. Also a general PyTorch setting that Efficio doesn't set or test.
- Checkpoints still protect the run. After a crash, the latest checkpoint (periodic saves every `save_every_minutes`, default 15) is there, and running the same code again resumes from it.
- Efficio saves the position in the epoch as a batch number and skips that many batches when it resumes. It does not compare batch sizes. If you hit issues resuming after changing the batch size, try a fresh `checkpoint_dir`.
- `checkpoint_mode="light"` or `"smallest"` makes checkpoints smaller, but does not reduce training memory.

## pip install problems with the hub extra

**Symptom:** `ImportError: Saving to the Hugging Face Hub needs huggingface_hub: pip install "efficio[hub]"`, raised when you use `storage="hf://..."` or `HuggingFaceHub`.

**Cause:** The Hub support needs the optional `huggingface_hub` package (version 0.23 or newer), which `pip install efficio` does not install.

**Fix:** Install the extra, with the quotes, so your shell doesn't treat the brackets as a pattern:

```
pip install "efficio[hub]"
```

On Colab or Kaggle, put `!` in front. Efficio needs Python 3.10 or newer. The extra is only for the Hugging Face Hub; folder and Google Drive storage need nothing extra.

## Other storage errors

- **`Google Drive is not mounted, so <path> would be on the session's own disk and lost when the session ends`:** Mount Drive first (`from google.colab import drive; drive.mount('/content/drive')`). Efficio doesn't mount it for you.
- **`storage (<path>) must be a different folder from checkpoint_dir`:** `storage` holds copies of the checkpoints, so it can't be the same folder as `checkpoint_dir`.
- **`Uploading a checkpoint to <storage> failed: ...`:** An upload failed after 3 attempts. The message is raised at the next `run.step()`. The local checkpoint is fine; fix the cause (connection, token, permissions) and start again to resume from it.
- **`Could not read the checkpoint list in <storage>`:** Check the connection and token. With nothing local to resume from, pass `resume=False` to start fresh.
- **`doesn't match its sha256 in the manifest ... so it was not used`:** A downloaded checkpoint is damaged or was changed. Efficio did not use it. Delete the file and its manifest entry, or start without resume.
