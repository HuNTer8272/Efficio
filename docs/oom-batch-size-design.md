# Design: out-of-memory recovery with automatic micro-batch size

Status: **implemented for 0.3.1, needs GPU verification** (`efficio/speed/batch_size.py`,
`Run.backward_batch`, `benchmarks/verify_oom_recovery.py`). The open questions were not answered
before implementation; the implementation follows each question's proposal, listed in
"Decisions taken in the implementation" at the end, and can change after review.

## Goal

When a batch does not fit in GPU memory, training should go on instead of crashing, **without
changing the user's training**:

- The effective batch size stays the same. The batch is split into smaller micro-batches whose
  gradients add up to the gradient of the whole batch, and one optimizer step happens as before.
- No sample is skipped and none counts twice in the gradients, whatever fails and is retried.
- Where Efficio cannot keep these promises, it raises an error or warns. It does not guess.

"Automatic batch size" therefore means an automatic **micro**-batch size. Efficio never changes
the batch size of the DataLoader and never makes a batch bigger.

## The constraint that shapes the API

With the 0.2 API the forward pass is in the user's own loop body:

```python
for batch in run.loop(loader, epochs=20):
    with run.autocast():
        loss = compute_loss(model, batch)  # the out-of-memory error usually happens here
    run.backward(loss)
    run.step()
```

Efficio cannot redo that line:

- An exception in a `for` loop body is not passed into the generator, so `run.loop()` never sees
  it.
- `run.autocast()` could catch and suppress it, but a context manager cannot run its block again.
  Execution would continue at `run.backward(loss)` with a missing or stale `loss`.

So recovery needs a method where **Efficio calls the forward pass** and can call it again.

## 1. Public API and defaults

One new method on `Run`, used instead of `run.autocast()` plus `run.backward()`:

```python
def loss_fn(batch):
    x, y = batch
    return torch.nn.functional.cross_entropy(model(x), y)  # reduction="mean"


for batch in run.loop(train_loader, epochs=20):
    loss = run.backward_batch(batch, loss_fn, loss_reduction="mean")
    run.clip_grad_norm(1.0)  # optional, unchanged
    run.step()  # unchanged
```

`run.backward_batch(batch, loss_fn, loss_reduction, split_fn=None)`:

- runs `loss_fn` under `run.autocast()` and the backward pass with the same scaling as
  `run.backward()`;
- returns the **detached** loss of the whole batch, for logging;
- on `torch.cuda.OutOfMemoryError`, splits the batch into smaller micro-batches and does the
  same batch again;
- calls `loss_fn` once per micro-batch, and again after a failure.

`loss_fn` takes one batch (or one piece of it) and returns a scalar loss. It must not have side
effects that matter if it runs twice, such as adding to a metric total. Use the returned loss for
logging.

`loss_reduction` is **required**. Efficio cannot detect it, and a wrong default would silently
change the gradients.

| Value | Meaning of `loss_fn`'s result | Weight of a piece |
|---|---|---|
| `"mean"` | mean over the samples in the batch | its samples / all samples |
| `"sum"` | sum over the samples | 1 |
| a function `count(batch) -> number` | mean over `count` items, e.g. non-padding tokens | `count(piece) / count(batch)` |

New `Run` argument: `micro_batch_size=None`.

- `None` (default): start with the whole batch and split only after an out-of-memory error.
- A number: never put more samples than this in one forward pass. Efficio still halves further
  if that does not fit.

**Opt-in.** Recovery happens only through `backward_batch()`. Code that uses `run.backward()`
behaves exactly as in 0.2. There is no extra switch: calling the method is the opt-in.

**What the user sees.**

- A warning (printed even with `verbose=False`) at each reduction, for example:
  `[efficio] WARNING: out of GPU memory. Batch of 64 now runs as 2 micro-batches of 32; the
  optimizer still sees 64. Redoing this batch.`
- If the model has BatchNorm layers in training mode, one extra warning (section 6).
- A report line:
  `micro-batches   : batch 64 split into 4 x 16 (2 out-of-memory retries)`.
- The split is added to the report's `optimizations` line.

**With `grad_accum_steps`.** The two are independent and multiply. `grad_accum_steps=N` still
means N loader batches per optimizer step. Splitting happens *inside* one loader batch:

- `Run._micro` still counts loader batches, so `step()`, `clip_grad_norm()` and `state.step` do
  not change.
- A piece's loss is multiplied by `weight / grad_accum_steps`.
- The effective batch size stays `batch_size * N`.

The existing name "micro-batch" in the `Run` docstring means a loader batch under gradient
accumulation. The docs should call those "accumulation batches" and keep "micro-batch" for the
pieces here.

## 2. Reactive recovery

### Where it hooks into `run.py`

- New method `Run.backward_batch()`, next to `Run.backward()`. The splitting and retry logic
  lives in `efficio/speed/batch_size.py`; `run.py` only passes in the model, optimizer, scaler,
  `autocast` and the current micro-batch size.
- `Run.backward()`, `Run.loop()` and `Run.step()` keep their behavior.
- `Run.prepare()` reads the saved micro-batch size, and `Run.save()` writes it (section 5).
- `Run.report()` adds the report line.

### One call, step by step

1. **Protect what is already there.**
   - Gradients: set the existing `.grad` of every parameter aside (keep the tensor, set
     `p.grad = None`). This covers the parameters of the model and of the optimizer. With
     `grad_accum_steps=1` there are none, so it costs nothing.
   - Model buffers (BatchNorm running statistics): copy them.
   - RNG states (Python, NumPy, torch, CUDA), with the same helpers the checkpoints use.
2. **Run the pieces** in order: autocast, `loss_fn`, scaled backward.
3. **On success,** add the set-aside gradients to the new ones and drop the copies.
4. **On `torch.cuda.OutOfMemoryError`:**
   - Discard all `.grad` from this attempt, including pieces that had succeeded.
   - Restore the buffers and RNG states.
   - Leave the `except` block **before** freeing memory. The exception's traceback holds the
     frames and therefore the tensors.
   - `gc.collect()`, then `torch.cuda.empty_cache()`.
   - Halve the micro-batch size (`size // 2`, minimum 1) and start again at step 2.
5. **If one sample still does not fit,** put the set-aside gradients, buffers and RNG back as
   they were and raise an error that names the batch size, the GPU and the free memory.

So the gradients of a failed attempt are thrown away completely, and the gradients accumulated
from **earlier** loader batches are kept. `zero_grad()` is never used for recovery: it would
silently drop those earlier batches.

The cost of step 1 with `grad_accum_steps > 1` is a second set of gradients, about the size of
the model's trainable parameters. After a first failure the set-aside gradients are moved to CPU
memory, so they do not take GPU memory from the retry (question Q3).

Only `torch.cuda.OutOfMemoryError` is caught. Every other error is raised unchanged.

### What recovery does not cover

An out-of-memory error elsewhere is raised as it is, because splitting cannot help or Efficio
does not own the call:

- moving the model or a batch to the GPU (`prepare()`, `loop()`), or a `gpu_transform`;
- `optimizer.step()`, including the first one that allocates Adam's state;
- `clip_grad_norm()`, checkpoint saves and validation.

`run.loop()` moves the whole batch to the GPU before `backward_batch()` sees it, so the batch
itself must fit (question Q4).

## 3. Splitting a batch

The batch size `B` is the length of dimension 0 of the batch's tensors.

| In the batch | What Efficio does |
|---|---|
| Tensor with `dim() >= 1` and `shape[0] == B` | slice along dimension 0 |
| 0-dim tensor | give every piece the same value |
| `None` | give every piece `None` |
| `dict` or other `Mapping` (includes Hugging Face `BatchEncoding`) | split each value; same keys |
| `tuple`, `list` | split each element; same type |
| namedtuple | split each field; rebuilt with `type(obj)(*fields)` |

**It raises an error, naming the position (for example `batch["texts"]`), when:**

- tensors in the batch have different first dimensions (Efficio will not guess which one is the
  batch dimension);
- there is no tensor with a batch dimension;
- a value is anything else: strings, numbers, a list of strings, a custom object;
- a tensor is sparse, nested or a `PackedSequence`, or the batch is a graph batch.

The check happens only when a split is needed. A run that never runs out of memory never fails
because of an unusual batch.

**One case it cannot detect:** a tensor shared by all samples whose first dimension happens to
equal `B`, for example class weights of length 64 with a batch size of 64, or a `B x B` matrix.
It would be sliced. `split_fn` is the way out, and the docs must say so.

**`split_fn(batch, start, end)`** returns the piece for samples `start:end`. With a `split_fn`,
the batch size comes from the first tensor with a batch dimension, and the function does the
rest.

**Piece sizes.** For a micro-batch size `m`, Efficio makes `ceil(B / m)` pieces whose sizes
differ by at most 1, rather than full pieces and a small remainder. A remainder of one sample
would make `BatchNorm1d` raise in training mode.

**A related bug to fix first:** `_move()` in `run.py` rebuilds tuples with
`type(obj)(generator)`, which raises `TypeError` for a namedtuple with more than one field. This
affects 0.2 today, independently of this feature. It should be a separate fix with its own test.

## 4. Probe at the start, or reactive only

**Recommendation: reactive only.** The first batch acts as the probe.

| | Probe before training | Reactive only |
|---|---|---|
| Cost | extra forward and backward passes in every session | nothing until an error; then one failed attempt per halving |
| Variable input sizes (text, image sizes) | misleading: it measures one batch | handled whenever it happens |
| Side effects | must protect BatchNorm, RNG and the data order for passes that are thrown away | the same protection, only when needed |
| Data | must take a batch from the loader and give it back, or invent one | uses the real batch |
| Code | a second path to test | one path |

A probe would not remove the need for reactive recovery, because a later batch can be longer or
memory can fragment. `micro_batch_size=` already covers a user who knows the right size.

## 5. Interaction with the rest of Efficio

**GradScaler (fp16).** All pieces of a batch are scaled with the same factor, because the scale
only changes in `scaler.update()` inside `step()`. A failed attempt calls neither
`scaler.step()` nor `update()`, so the scaler state is untouched. An overflow in any piece makes
the whole step be skipped by the scaler, as an overflow in the whole batch would.

**`run.clip_grad_norm`.** No change. It is called after `backward_batch()`, when the gradients of
the whole batch are complete, and it acts on the accumulation boundary as today.

**Budget stop and SIGTERM.** No change. Both are checked in `step()`, after the optimizer step.
`SIGTERM` during a retry only sets the flag, and the save happens at the next `step()`. A
checkpoint is therefore never written between pieces or with partial gradients. Retries make that
one step longer; the safety margin has to cover it.

**An unrecoverable error.** The exception leaves `run.loop()` without a save, so the last
checkpoint is from an earlier, complete step. `state.batch_in_epoch` already counts the failed
batch at that point, so the docs must tell users not to catch the error and call `run.save()`.
An implementation option is to make `save()` refuse after such a failure.

**CheckpointSession.** No change. `Run.save()` already passes an `extra` dict through the session
to the checkpoint. This is added to it:

```python
extra["micro_batch"] = {
    "size": 16,  # the size in use, or None if never split
    "batch_size": 64,  # the loader batch it was found with
    "gpu_vram_gb": 14.6,  # HardwareInfo.vram_gb where it was found
}
```

**Which size a resume uses:**

| Situation on resume | Starting micro-batch size |
|---|---|
| `Run(micro_batch_size=...)` given | the given value |
| this GPU has the same VRAM or less than the saved one | the saved size |
| this GPU has more VRAM | the whole batch again (reactive search) |
| no saved value (older checkpoint, or never split) | the whole batch |

Starting from the saved size avoids repeating the failures already known. It does **not** promise
that a smaller GPU will not run out of memory: it may need an even smaller size, and then halves
again. Efficio does not scale the size by the VRAM ratio, because memory use is not proportional
to batch size.

Older Efficio versions ignore the unknown `extra` key. The run fingerprint is unchanged, and so
is the checkpoint format. `TrainState.batch_size` stays the loader's batch size.

## 6. Correctness

### What Efficio guarantees

Given a `loss_fn` whose loss is a mean or sum over independent samples, and the matching
`loss_reduction`:

- The optimizer sees the gradient of the whole batch, up to floating-point rounding.
- One optimizer step and one scheduler step per `grad_accum_steps` loader batches, as before.
- Every sample contributes to the gradient exactly once; retries leave no trace in gradients,
  buffers or the scaler.
- An error, not a silent change, when the batch cannot be split.

It is **not** bit-identical to training without a split. Summation order differs, and so do
random draws.

### What changes, and is only warned about or documented

- **BatchNorm.** In training mode each micro-batch is normalized with its own statistics, and
  the running statistics are updated once per piece. This changes the training. Efficio warns at
  the first split when such a layer exists. GroupNorm, LayerNorm and BatchNorm in eval mode are
  not affected. See question Q1.
- **Dropout and random augmentation inside `loss_fn`.** Masks and draws differ from the unsplit
  batch. Mixup or CutMix inside `loss_fn` only mixes samples within a piece.
- **Extra terms in the loss.** With `"mean"`, a term that does not depend on the batch (an L2
  penalty) is preserved, because the weights add up to 1. With `"sum"` it is counted once per
  piece, which is wrong. The docs must say to add such terms only with `"mean"`.
- **Parameters outside the model and optimizer** that receive gradients in `loss_fn` are not
  protected, so a retry would add their gradients twice.

### Losses that must not be split

Efficio cannot detect these, and splitting them gives different training:

- in-batch negatives or pairs: contrastive losses (CLIP, SimCLR), triplet mining;
- statistics over the batch: Dice or F1 computed over the whole batch, batch-wise variance terms.

The docs must list them and say to use `run.backward()`.

**Weighted and masked means.** `"mean"` weighs pieces by number of samples. If the loss is a mean
over something else, the user passes a count function, or the gradients are wrong:

- language models with padding: `lambda b: (b["labels"][:, 1:] != -100).sum()`;
- segmentation with `ignore_index`: the number of non-ignored pixels;
- class-weighted cross-entropy: the sum of the target classes' weights.

A piece whose count is 0 has an undefined mean loss. Its forward pass runs, and no backward is
done for it.

## 7. Tests

### On CPU, with a mocked out-of-memory error

`torch.cuda.OutOfMemoryError` exists in CPU builds, so a `loss_fn` can raise it when a piece has
more than N samples. A tensor hook can raise it during the backward pass, which leaves partial
gradients behind.

- Gradients after a split equal the unsplit gradients (float64, no dropout or BatchNorm), for
  `"mean"`, `"sum"` and a count function, including uneven piece sizes.
- With `grad_accum_steps=4`, a failure in the third batch keeps the first two batches' gradients.
- An error during backward, after some pieces succeeded: no gradient is counted twice.
- Buffers and RNG states are as before a failed attempt.
- Every sample id reaches a successful attempt exactly once, over a whole epoch.
- Failure at size 1 raises, with gradients, buffers and RNG unchanged.
- Splitting: each supported container, and each error case with its message.
- `clip_grad_norm`, budget stop and a SIGTERM raised during a retry.
- Checkpoint `extra` round trip and the four resume rows of section 5 (mocked VRAM).
- `run.backward()` code behaves as before; `batch_size` leaves the planned list in
  `tests/test_public_api.py`.

### Needs a real T4

CPU tests cannot show that memory is really freed. `torch.cuda.set_per_process_memory_fraction`
gives real out-of-memory errors at a chosen limit, which also imitates a smaller GPU.

- Recovery succeeds after a real error in forward and in backward, several times in one run.
- Memory use after the retry shows the failed attempt was freed.
- fp16 with GradScaler: final loss and accuracy against an unsplit run, judged with the noise
  baseline used by the existing verify scripts.
- Which error types a conv model raises when memory runs out (question Q2).
- Time lost per retry, and the slowdown of a split batch. Only measured numbers are reported.
- A budget stop and resume that starts at the saved size.

A new `benchmarks/verify_oom_recovery.py` with PASS/FAIL checks would hold these. The README
status stays "needs GPU verification" until it passes.

## 8. Open questions

**Q1. BatchNorm: warn or refuse?** The goal says Efficio never changes the training, and a split
changes what BatchNorm computes. The choices:

- (a) split and warn (the proposal above);
- (b) raise unless the user passes `allow_batchnorm_split=True`;
- (c) freeze the running statistics during a split, which is a different change of training.

(b) follows the rule most strictly. It also means the feature does nothing by default for
ResNet-style models. Needs a decision before implementation.

**Q2. Other out-of-memory errors.** cuDNN and some libraries can report lack of memory as a plain
`RuntimeError`. Should Efficio match their messages? Proposal: no, until one is seen on a T4.

**Q3. Where to keep the set-aside gradients.** CPU always (no GPU cost, a copy on every
accumulation batch), or GPU first and CPU after a failure (the proposal)? Needs a T4 timing.

**Q4. A batch that does not fit before the forward pass.** Should `backward_batch()` be able to
take a batch that is still on the CPU, and move piece by piece? That needs a `run.loop()` option
to not move batches.

**Q5. Growing back.** After one unusually long text batch, the size stays small for the rest of
the run. Retrying a larger size now and then costs a failed attempt each time. Proposal: do not
grow within a run in 0.3.0.

**Q6. The old three-line loop.** Should `run.autocast()` catch an out-of-memory error, print a
hint about `backward_batch()` and raise it again? It helps discovery and changes no behavior, but
`autocast()` currently does nothing at all in fp32.

**Q7. More than a loss.** Users often want logits for training accuracy. Should `loss_fn` be able
to return `(loss, outputs)`, with the outputs of successful pieces joined? Proposal: not in the
first version.

**Q8. Allocator settings.** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` can reduce
fragmentation. Setting it changes the process's environment, so the proposal is to mention it in
the troubleshooting guide only.

**Q9. Adapters and DDP.** `transformers.Trainer` and Lightning own their forward pass, so this
method does not apply to them. With DDP (also planned for 0.3.0), all ranks must agree on the
size and on a retry. The DDP design has to cover it; until then `backward_batch()` raises with
more than one process.

## `efficio/interfaces.py`

**No change is needed.** The micro-batch size goes in the checkpoint's `extra` dict, and
`HardwareInfo.vram_gb` already gives the memory size. `efficio/adapters/` is not touched.

## Implementation plan (after this design is approved)

1. Fix `_move()` for namedtuples, with a test (separate change).
2. Splitting and its errors in `efficio/speed/batch_size.py`, CPU tests.
3. Retry logic with gradient, buffer and RNG protection, CPU tests with the mocked error.
4. `Run.backward_batch()`, `micro_batch_size`, checkpoint `extra`, report line.
5. `benchmarks/verify_oom_recovery.py` and the T4 run.
6. README, CHANGELOG and the "Out of memory during training" section of the troubleshooting
   guide.

## Decisions taken in the implementation

Pending review of Q1-Q9; each follows the proposal above.

- **Q1 BatchNorm:** (a) split and warn once. In addition, a micro-batch never has fewer than 2
  samples when the model has BatchNorm in training mode (one sample makes it raise), and piece
  sizes are chosen so that no piece has one sample.
- **Q2:** only `torch.cuda.OutOfMemoryError` is caught.
- **Q3:** set-aside gradients stay where they are and move to CPU memory after the first failure.
- **Q4:** the batch must fit on the GPU; `run.loop()` still moves it whole.
- **Q5:** the size never grows within a run. A resume on a GPU with more memory starts from the
  whole batch again.
- **Q6:** `run.autocast()` is unchanged; the troubleshooting guide points to `backward_batch()`.
- **Q7:** `loss_fn` returns only the loss.
- **Q8:** `expandable_segments` is mentioned in the troubleshooting guide only.
- **Q9:** `backward_batch()` raises when `torch.distributed` runs more than one process.

Other details:

- Buffers that are protected: those of BatchNorm and InstanceNorm modules (`_NormBase`), the ones a
  forward pass changes. Other buffers changed inside `loss_fn` are not restored after a failed
  attempt.
- Any other error inside `backward_batch()` also discards that attempt's gradients, buffers and
  random draws, gives back the earlier batches' gradients, and is raised unchanged.
- After an unrecoverable error, `run.save()` and `backward_batch()` raise, so no checkpoint marks
  the failed batch as trained.
- With a count function for `loss_reduction`, it is only called when a batch is split; an
  unsplit batch runs exactly like `run.autocast()` plus `run.backward()`.
