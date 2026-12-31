# Design: continuing a run that was trained without Efficio (0.3.4)

Status: **design approved, implementation next**. The open questions in section 8 are answered in
"Decisions" at the end. Everything marked "measured" was run on CPU against 0.3.3 (torch 2.16,
transformers 5.27, lightning 2.6); nothing has run on a GPU.

## Goal

Someone trained with plain PyTorch, hit a Colab or Kaggle limit, and has only the checkpoint
their own code saved. 0.3.4 should let them continue from that file with Efficio, on the same
platform or another one, by adding one line:

```python
run = efficio.Run(budget="2h", storage="hf://user/repo")
run.import_checkpoint("old/checkpoint.pt")  # used once, while there is nothing newer to resume
model, optimizer = run.prepare(model, optimizer)
```

- **Adopt what is certain.** The weights must fit the model completely. The optimizer state is
  adopted when it demonstrably fits, and dropped with a warning when it doesn't.
- **One import, then ordinary Efficio.** The import writes a normal Efficio checkpoint. Resume,
  modes, storage and moving between platforms then work as they do today.
- **The line can stay in the script.** Later sessions find Efficio's own checkpoint and ignore it.

**An imported run is NOT bit-identical to the run it continues.** The file usually lacks the
random states, the position in the data and the data order, so Efficio resets them (section 3).
Efficio's exact resume applies from the import onwards, not across it.

Out of scope: a partial load into a changed model (transfer learning: use `load_state_dict` with
`strict=False` before `prepare()`), DeepSpeed/FSDP checkpoints, TensorFlow/Keras files, and
exporting Efficio checkpoints to other formats.

## 1. What already works: a framework's own checkpoint with its own trainer

Measured with the 0.3.3 callbacks, no new code. The user passes their old checkpoint whenever
Efficio has none:

```python
# Hugging Face Trainer
trainer.train(resume_from_checkpoint=efficio_cb.resume_from(trainer) or "out/checkpoint-500")
# Lightning
trainer.fit(model, loader, ckpt_path=efficio_cb.resume_from(trainer, model) or "last.ckpt")
```

| Test (CPU) | Result against an unbroken run |
|---|---|
| Trainer folder at step 5 of 16 (mid-epoch), tiny GPT-2 with dropout | reached step 16, weights identical |
| Lightning `.ckpt` at the end of epoch 1 of 2, small MLP, no shuffling | reached step 16, weights identical |

The framework restores everything it saved, **including the step, epoch and scheduler**, and
Efficio's checkpoints take over from the first save. Resetting the counters here would make a
resume that works today worse. So for these two cases the proposal is to support and document the
framework's own resume, not to convert the file (Q1).

`import_checkpoint()` is therefore mainly for `Run`: a plain PyTorch file, or a Trainer or
Lightning checkpoint whose owner is moving to their own training loop.

## 2. Accepted formats

The format is detected from the content, not from the file name.

| Input | Weights | Optimizer state |
|---|---|---|
| Raw state dict: every value is a tensor | the dict itself | none |
| Dict of parts | `model`, `model_state_dict`, `state_dict`, `net` or `network` | `optimizer`, `optimizer_state_dict`, `optim` or `opt` |
| HF Trainer folder `checkpoint-N/` | `model.safetensors`, its sharded form with `model.safetensors.index.json`, or `pytorch_model.bin` | `optimizer.pt` |
| Lightning `.ckpt`: has `state_dict` and `pytorch-lightning_version` | `state_dict` | `optimizer_states[0]`, if there is exactly one |

Details:
- **Ambiguous dicts.** If two weight keys are present (say `model` and `net`), Efficio raises and
  lists them; `model_key="net"` chooses. Unused entries are named in the log.
- **Prefixes.** `module.` (DataParallel, DDP), `_orig_mod.` (`torch.compile`) and `model.` (a
  network inside a LightningModule) are removed only when every key has the prefix and the names
  then match the model exactly. In the Lightning test, removing `model.` made both the weights
  and the optimizer state fit the inner network.
- **Tied weights.** `model.safetensors` leaves out a weight shared with another layer. In the
  GPT-2 test `lm_head.weight` was missing. A missing key is accepted when the live model shares
  its memory with a key that is present.
- **`safetensors`** is not an Efficio dependency. It is imported only for such a file, with a
  clear install message if it is missing.

Refused, each with a message saying what to do:
- a whole pickled model (`torch.save(model)`): load it yourself and save its `state_dict()`;
- an Efficio checkpoint: use `checkpoint_dir` or `storage`;
- a PEFT adapter folder (`adapter_model.safetensors`): its key names differ from the live
  model's. Load it with `PeftModel.from_pretrained(base, folder, is_trainable=True)` before
  `prepare()`, or continue with the HF callback as in section 1.

**Reading the file safely.** A pickle can run code when it is loaded, and these files may come
from anywhere. Efficio's own reader uses `weights_only=False` because it reads its own files; an
import should use `weights_only=True`. Measured: that reads a raw state dict, a dict with an
optimizer and an epoch, a Trainer's `optimizer.pt` and a plain `.ckpt`. It refuses a dict that also
holds a numpy metric or `argparse` arguments, both common in training scripts, so there has to be
an opt-in (Q6).

## 3. What is adopted and what is reset

| State | After the import |
|---|---|
| Weights and buffers (BatchNorm statistics) | **Adopted**, cast to the model's dtypes |
| Optimizer state (Adam moments, momentum, Adam's step count) | **Adopted** if it fits (section 5) |
| Learning rate, weight decay, betas | **From the script's optimizer**, not the file |
| Step, epoch, batch position | **Reset to 0** |
| Learning-rate scheduler | **Reset**: starts from its beginning (Q3) |
| Random states (python, numpy, torch, CUDA) | **Reset**: this session's |
| Data order | **Reset**: Efficio's own shuffle from epoch 0; samples of an unfinished epoch may be seen again |
| GradScaler | **Reset**: new loss scale; a few early fp16 steps may be skipped |

**`epochs` counts from the import.** After 12 of 20 epochs, the user passes `epochs=8` to
`run.loop()`. If the file has an `epoch` or `step` number, Efficio prints it as a reminder but
does not use it, because scripts disagree on whether it means "finished" or "current".

**Why the learning rate comes from the script.** `optimizer.load_state_dict()` also replaces the
learning rate with the saved, decayed one, which clashes with a scheduler that starts again.
Measured with `CosineAnnealingLR` over 100 steps, base rate 1e-3, saved at step 90: the rate was
2.45e-5 after loading, and still 2.45e-5 after one more step of the new scheduler. The import
therefore takes only `state` from the file and `param_groups` from the live optimizer, which gave
1e-3.

The log says all of this once:

```
[efficio] imported old/checkpoint.pt: 62 weight tensors, AdamW state for 62 parameters
[efficio] the file says epoch 12. Counters start at 0 here: pass only the remaining epochs to loop()
[efficio] reset: random states, data order, LR schedule. Not bit-identical to the original run
```

## 4. How it fits into the existing code

New module `efficio/checkpoint/importer.py` (torch code, so it belongs in `checkpoint/`). It reads
and checks a file and returns a payload. It writes nothing and does not change the model.

**`CheckpointManager.save_payload()`** is the way in. The importer builds the layout `read()`
returns, and the file is written atomically, in the run's mode:

```python
{
    "train_state": TrainState().to_dict(),
    "model": weights,  # without the frozen ones, if trainable-only
    "optimizer": {"state": from_file, "param_groups": from_live_optimizer},
    "scheduler": None,
    "scaler": None,
    "rng": _rng_state(),
    "extra": {"imported_from": "checkpoint.pt"},  # the name only, not the path
    "meta": {"trainable_only": ..., "frozen": ...},
}
```

`rng` must be a real state: `save_payload()` accepts `None`, but `restore()` then fails with a
`TypeError` (measured). With no optimizer state, `state` is `{}`.

The run then loads that file through the normal resume path, so the first session starts from the
same bytes any later session would. A CPU sketch of this route worked in all three modes: weights
identical in exact and light, off by at most 1.2e-4 in smallest (the usual fp16 rounding), Adam's
step count kept, and training went on to write the next checkpoint.

**`Run`.** `import_checkpoint()` only records the request; it raises if called after `prepare()`.
The work happens in `_resume()`:

| Situation in `prepare()` | What happens |
|---|---|
| This run has a checkpoint, local or in storage | Resume it; log that the import is not needed |
| Nothing to resume | Import, save, then load the new file |
| Another run's checkpoint in `checkpoint_dir` | As today: moved aside (`"auto"`) or raise (`True`); after moving, import |
| Another run's checkpoint in storage | As today: `StorageInUseError` unless `overwrite_storage=True` |
| `resume=False` | Import every time, after moving local checkpoints aside |

The last row needs the move. The import is step 0, and with checkpoints at steps 500 and 600 in
the folder, `keep_last=2` deleted the new step-0 file right after it was written (measured).

**Run fingerprint.** A foreign file has none, so the complete name and shape check of the weights
stands in for it. The imported checkpoint gets the live run's fingerprint, so later sessions, and
the storage owner check, recognise it as this run's.

**Storage.** The save goes through `CheckpointSession.save_with()` with `blocking=True`: the import
is uploaded, and confirmed or reported as failed, before the first training step. The run can then
move to another platform even if the session dies before its first periodic save. The old file is
only read, never changed or deleted, so a read-only `/kaggle/input` dataset works as the source.

**Multi-GPU.** Process 0 already resumes first in `prepare()`, so it does the import and the others
load the file it wrote. `_restore_rank_rng()` must not log "resumed with a different number of
GPUs" for an import.

**Adapters.** `import_checkpoint()` goes on `AdapterBase`, and `resume_from()` returns the given
path when Efficio has no checkpoint of its own. This is the `or` from section 1 with the format
checked first. It accepts only the framework's own format. For a plain PyTorch file it raises and
says to call `model.load_state_dict()` before building the trainer, which keeps the weights only.
Until the first Efficio save (15 minutes by default) nothing is in storage; the docs should say so.

**Report.** Today an import would show as "resumed from epoch 0, batch 0". It should say
`imported from checkpoint.pt (weights and optimizer state)`.

**`efficio/interfaces.py`: no change is needed.**

## 5. Error cases

All checks run before anything is written and before the model is changed.

| Case | Behaviour |
|---|---|
| Missing, unexpected or differently shaped weights | `CheckpointMismatchError` with the first five of each and the counts. No partial import. |
| No optimizer state in the file | Import the weights and warn: the optimizer starts cold, so the loss may jump at first |
| Optimizer state doesn't fit | `optimizer="auto"`: drop it, warn with the reason, keep the weights. `True`: raise. `False`: never read it (Q4) |
| Model has frozen parameters | See below |
| Damaged or half-written file | Raise, naming the file and suggesting an older one. Common when a session died during `torch.save` |

**Why Efficio must check the optimizer itself.** PyTorch mostly doesn't (measured):

| Saved -> live | `load_state_dict()` | First step |
|---|---|---|
| Adam <-> AdamW | accepted | works, but with the saved weight decay |
| Adam or AdamW -> SGD with momentum | accepted | `KeyError: 'momentum'` |
| SGD with momentum -> Adam or AdamW | `KeyError: 'step'` | |
| Two parameter groups -> one | `ValueError` | |
| Same parameters in another order | accepted | shape error |

The state is adopted only when all of these hold:
1. the number of groups, and of parameters in each group, are the same;
2. per-element state (`exp_avg`, `exp_avg_sq`, `momentum_buffer` and similar) has its parameter's
   shape;
3. the state names and hyperparameter names fit the live optimizer's type.

Adam and AdamW have the same names, so they can't be told apart. Adopting is still right, because
the moments mean the same and the weight decay comes from the script.

Two limits to document:
- **Parameters of equal shape in another order can't be detected.** The state holds positions, not
  names. The user must build the optimizer as before.
- **A Trainer's `optimizer.pt` rarely fits a hand-written optimizer.** The Trainer makes two groups
  (with and without weight decay; 10 and 18 parameters in the GPT-2 test), so
  `AdamW(model.parameters())` gets the weights only. The warning should say which groups to build.

**Frozen parameters and trainable-only checkpoints.** Three cases:
- **The file holds the frozen weights and they equal the model's.** Import; save the trainable part
  and the usual signatures.
- **The file lacks only frozen weights.** Import; the frozen ones come from the model. Warn that
  Efficio can't check that they are the ones the run was trained with.
- **The file holds different frozen weights**, for example from an earlier phase in which those
  layers were trained. Importing would work once and break the next session: the script loads its
  pretrained weights again, and the signature check refuses them (reproduced on CPU). So raise now,
  with two ways out: pass `save_trainable_only=False`, or load these weights in the script before
  `prepare()`, in every session.

## 6. Tests and verification

CPU tests (`tests/test_import.py`; the framework cases skip without the package):
- every accepted format, every prefix, tied weights, and each refusal;
- after an import, weights and optimizer state equal the file's, and the learning rate is the
  script's;
- every row of the tables in sections 4 and 5, including that a refused import leaves the model and
  the folder unchanged;
- import, budget stop, resume: bit-identical to an import that was not stopped;
- a second session ignores the import; one through storage with an empty local folder too;
- the scheduler warning: printed once after an import with a scheduler, never without one or in a
  later session that resumes;
- two gloo processes; the native hand-off of section 1 for both adapters.

GPU check (`benchmarks/verify_import.py`), with PASS/FAIL lines:
- Colab T4: plain PyTorch fp16 training is cut off mid-run, then imported into `Run`. Final loss
  against an unbroken plain run, with the limit set from a noise baseline as in
  `verify_cloud_resume.py`; also for a weights-only import, to show what the optimizer state gives;
- import on Kaggle with storage, then continue on Colab;
- the native hand-off for the Trainer and Lightning on a T4 with fp16.

The README says "Available" only after this passes, with its measured numbers.

## 7. Implementation plan

1. `checkpoint/importer.py`: detection, safe reading, prefixes, tied weights, checks, payload. The
   two plain formats first, then Trainer folders and Lightning `.ckpt` files.
2. `Run.import_checkpoint()`, the import step in `_resume()`, the log and report lines, the
   scheduler warning (Q3).
3. `import_checkpoint()` on the adapters.
4. Tests, then `verify_import.py`.
5. Usage guide ("Continue a run trained without Efficio", including how to set the LR schedule for
   the remaining epochs), troubleshooting, CHANGELOG.
6. GPU runs, then the README status.

## 8. Open questions

**Q1. A framework's own checkpoint with its own trainer: hand it over, or convert and reset?** The
request for this design was to reset the counters for every format. Proposal: hand it over
(section 1), so step, epoch and scheduler are kept, and reset only for imports into `Run`. The other
choice gives one rule for all formats, but makes the user repeat or recount epochs the framework
could have continued.

**Q2. Where does the call go?** Proposal: a method, `run.import_checkpoint(path)`, before
`prepare()`. The run already knows the folder, mode, storage and whether there is something newer to
resume. The other choice, a standalone `efficio.import_checkpoint(path, model, optimizer, ...)`,
could convert a file without training, but would repeat those arguments and could overwrite newer
progress unless it repeated the checks as well.

**Q3. Let the user continue the counters and the scheduler?** For example
`import_checkpoint(path, epoch=12)`, which would keep `epochs=20` and adopt a saved scheduler.
Resetting means a warmup runs again and a cosine schedule restarts at its full rate, which can undo
progress late in a run. Proposal: reset only in 0.3.4 and explain how to set the schedule for the
remaining epochs; add `epoch=` if users ask. This is the weakest point of the reset rule.

**Q4. Optimizer state that doesn't fit: warn or raise?** Proposal: `optimizer="auto"` warns and keeps
the weights, `True` raises, like `resume`. The weights are most of the value, and someone rescuing a
run should not be blocked by the rest.

**Q5. Learning rate and weight decay: from the script or the file?** Proposal: the script (section
3). A user without a scheduler who lowered the rate by hand must then set it in the script; the log
prints both values when they differ.

**Q6. Files that `weights_only=True` refuses.** Proposal: raise, explain that loading can run code
from the file, and offer `trust_file=True` for files the user made. The other choice, always loading
them, is easier but unsafe for downloaded checkpoints.

**Q7. All four formats in 0.3.4?** Proposal: yes. The two plain formats matter most; folders and
`.ckpt` files need little more once the checks exist. If time is short, drop importing those two
into `Run` first and keep the documented hand-off, which already works.

**Q8. Remove the `model.` prefix automatically?** It is a guess, unlike `module.`. Proposal: yes,
under the rule in section 2 (every key has it, and the result matches completely), with a log line.

## Decisions

All eight proposals were accepted, with one addition (Q3).

- **Q1 (framework checkpoints):** handed to their own trainer, which keeps the step, epoch and
  scheduler. Counters are reset only for imports into `Run`.
- **Q2 (where the call goes):** `run.import_checkpoint(path)`, before `prepare()`.
- **Q3 (counters and scheduler):** reset only in 0.3.4; no `epoch=` yet. **Addition:** when a
  scheduler is passed to `prepare()` and the import takes place, Efficio prints a one-time warning
  that the LR schedule restarts from its beginning, and points to the usage guide on setting it
  for the remaining epochs.
- **Q4 (optimizer state that doesn't fit):** `optimizer="auto"` warns and keeps the weights, `True`
  raises, `False` never reads it.
- **Q5 (learning rate and other hyperparameters):** from the script. Where the file's value differs,
  both are logged.
- **Q6 (unsafe files):** a file that `weights_only=True` refuses raises; `trust_file=True` opts in.
- **Q7 (formats):** all four in 0.3.4. The two plain formats are implemented first.
- **Q8 (`model.` prefix):** removed only when every key has it and the result matches the model
  exactly, with a log line.
