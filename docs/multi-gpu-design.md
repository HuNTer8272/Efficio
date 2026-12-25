# Design: training on both of Kaggle's T4 GPUs (multi-GPU)

Status: **implemented in 0.3.2, verified on Kaggle 2x T4 (9/9 checks)** (`efficio/speed/multigpu.py`, `Run`,
`GPULoader.shard`, `benchmarks/verify_multi_gpu.py`). The open questions were not answered before
implementation; the implementation follows each question's proposal, listed in "Decisions taken
in the implementation" at the end, and can change after review.

## Goal

Kaggle gives every notebook two Tesla T4 GPUs, and `efficio.Run` trains on one of them, so half
of the free GPU sits idle. 0.3.2 should let a `Run` train on both, with the same promises
Efficio makes on one GPU:

- **The same training.** The optimizer sees the same batches and the same gradients (up to
  floating-point rounding) as on one GPU, so a user does not have to change the learning rate.
- **Budget stop and exact resume still work**, including the case that matters most on free
  GPUs: a run stopped on Kaggle 2x T4 continues on Colab 1x T4, and the other way round.
- **Opt-in, with nothing changed for one-GPU users.** Code that works today keeps working and
  keeps training on one GPU.

Success is measured as before, in epochs per hour, on Kaggle 2x T4 against one T4, with the
existing ResNet-18 / CIFAR-10 benchmark. Only measured numbers are reported.

Out of scope: more than one machine, FSDP/DeepSpeed, model parallelism, and Windows (PyTorch's
fast GPU backend, NCCL, is Linux-only). Colab has one GPU, so nothing changes there.

## The constraint that shapes the API

PyTorch has two ways to use several GPUs:

- **`nn.DataParallel` (DP)**: one Python process. Each forward pass copies the model to every
  GPU, splits the batch, and gathers the outputs on GPU 0. It works inside a notebook cell with
  no special launch, but it is limited by Python's GIL and the copies, and PyTorch's docs
  recommend DDP over it. Its speedup on two T4s is unknown until measured.
- **`DistributedDataParallel` (DDP)**: one process per GPU, each with its own copy of the
  model; gradients are averaged across processes during `backward()`. This is the fast,
  recommended way, but it needs **several processes**.

A notebook cell runs in one process. There are two ways to get one process per GPU from a
notebook:

1. **Write the training code to a file and run `torchrun`:**
   `%%writefile train.py` in one cell, `!torchrun --nproc_per_node=2 train.py` in the next.
   Robust, and the same command works on a local Linux machine, but the code leaves the
   notebook.
2. **Start the processes from the notebook by forking it**
   (`torch.multiprocessing.start_processes(..., start_method="fork")`). The training function
   can be defined in the notebook and nothing needs to be pickled. Hugging Face Accelerate's
   `notebook_launcher` and Lightning's `ddp_notebook` strategy work this way (to check on
   Kaggle). The catch: **CUDA must not have been used in the notebook before the fork**. A
   process that has initialized CUDA can't be forked safely, so a notebook that already moved
   something to the GPU has to restart its kernel first.

So DDP in a notebook needs the training code inside a function, and that function has to be
started by a launcher. That is a bigger change for users than any feature so far, and it is
why multi-GPU must be opt-in.

## 1. Public API

Proposal: support DDP in two layers.

**`Run` works inside DDP.** When it finds the variables `torchrun` sets (`RANK`, `LOCAL_RANK`,
`WORLD_SIZE`) or an initialized process group, it trains with DDP. The training code is the
same as on one GPU:

```python
# train.py, started with: torchrun --nproc_per_node=2 train.py
run = efficio.Run(budget="11h30m", storage="hf://user/repo")
model, optimizer = run.prepare(model, optimizer)  # wraps the model in DDP
for x, y in run.loop(train_loader, epochs=20):  # each GPU gets its part of every batch
    with run.autocast():
        loss = loss_fn(model(x), y)
    run.backward(loss)
    run.step()
run.report()  # printed once, by the first process
```

**`efficio.launch(fn)` starts the processes from a notebook.** It forks one process per GPU,
sets the same variables `torchrun` would, and calls `fn` in each. With one GPU (Colab) or on
CPU it simply calls `fn()`, so the same notebook runs everywhere:

```python
def train():
    run = efficio.Run(budget="11h30m")
    ...  # the same code as above


efficio.launch(train)  # 2 processes on Kaggle 2x T4, 1 on Colab
```

Without either, a `Run` on a machine with two GPUs keeps training on one GPU as today. The
start-up line and the report say that the second GPU is idle and how to use it.

`launch()` refuses with a clear message when CUDA was already used in the notebook ("restart
the kernel and run this cell before any cell that uses the GPU"), when the platform has no
`fork` (Windows, macOS), and when it is called inside a process that `torchrun` started.

## 2. What `Run` does in each process

All processes run the same code. Process 0 (rank 0) is the one that talks to the user and to
storage.

**Start-up**
- Each process uses GPU `LOCAL_RANK` (`torch.cuda.set_device`), and `Run` creates the process
  group (`nccl`) if it doesn't exist yet. Its timeout must be longer than the longest wait
  in Efficio (`upload_timeout` plus a margin), because the other processes wait while rank 0
  saves and uploads.
- Only rank 0 prints log lines and the report.

**`prepare()`**
- Resume happens on the plain model **before** it is wrapped, so checkpoints never contain the
  `module.` prefix DDP adds. That is what lets a 2-GPU checkpoint resume on one GPU.
- With storage, only rank 0 checks the storage owner and downloads the checkpoint; the others
  wait at a barrier and then load the same local file. On Kaggle both processes share a disk.
- Then the model is wrapped in `DistributedDataParallel(device_ids=[local_rank])` and the
  wrapper is returned, because the forward pass must go through it for gradients to be
  averaged. The run fingerprint is taken from the plain model.

**`loop()`**: the data is split, see section 3.

**`backward()` and gradient accumulation**: DDP averages gradients in every `backward()`. With
`grad_accum_steps > 1` that communication is wasted on all but the last micro-batch; DDP's
`no_sync()` skips it. `run.autocast()` would enter `no_sync()` on those micro-batches. This
is only a speed-up: the result is correct without it.

**`step()`, `clip_grad_norm()`, the gradient scaler**: after `backward()` all processes hold
the same averaged gradients, so the optimizer step, clipping and the fp16 scaler's overflow
check give the same result everywhere. Nothing changes.

## 3. Splitting the data

**What a batch means.** Proposal: the loader's `batch_size` stays the size of the batch the
**optimizer** sees. With two GPUs each one gets half of it. A batch of 128 is still a batch of
128: same learning rate, same number of steps per epoch, and a resume on one GPU continues
with the same batches. (Plain DDP code usually means the opposite, a per-GPU batch, which
doubles the batch on two GPUs. That is question Q3.)

**DataLoader.** `loop()` replaces the sampler with a distributed one whose global order is the
same as on one GPU: the epoch's permutation comes from the same seed (`seeded_shuffle`), it is
cut into batches of `batch_size`, and process `r` takes its part of each batch. Batch `i` of an
epoch then contains the same samples on one GPU and on two, which keeps mid-epoch resume
exact when the number of GPUs changes. PyTorch's `DistributedSampler` with a per-process batch
of `batch_size / world_size` gives the same grouping when its permutation matches; the
implementation will either check that or use a small sampler of Efficio's own.

**GPULoader.** Each process keeps the whole dataset on its own GPU (CIFAR-10 is about 150 MB)
and takes its part of each batch from the same seeded permutation. No data moves between
GPUs.

**Uneven batches.** When `batch_size` (or the last batch of an epoch) does not divide by the
number of GPUs, the processes get different numbers of samples. DDP averages the processes'
gradients with equal weight, so this would weight the samples unequally, and a process with no
samples at all would leave the others waiting. See Q4.

**CPU cores.** Kaggle gives 4 CPU cores. Two processes, each with DataLoader workers, share
them, so data loading may become the limit on two GPUs. `optimize_loader` would size the
workers per process. GPULoader and ImageCache avoid most CPU work and are the likeliest to
show a full speedup. The benchmark will show this.

## 4. Checkpoints, budget stop and shutdown signal

**Saving.** With an ordinary optimizer, DDP keeps the model and optimizer state identical in
every process, so rank 0's copy is the complete state. Only rank 0 writes checkpoints and
uploads them; periodic saves can stay in the background as today.

The checkpoint format stays the same. `extra` gains `world_size`, and the random states:
- Every process has its own random generators (dropout, augmentation). Rank 0 collects all of
  them (`gather_object`) and saves a list.
- On resume with the same number of GPUs each process restores its own state, so the resume
  is exact. With a different number, process `r` restores entry `r` if there is one;
  otherwise its generators get a new seed. The data order stays exact (section 3), but
  dropout and random augmentation draws differ from an unbroken run. That is Q8.
- A checkpoint from one GPU (0.3.1 or earlier) resumes on two GPUs the same way.
- "Exact" is promised for two processes only. With two, each gradient element is a sum of
  two numbers, which has one result whatever the order. With more than two, DDP rebuilds its
  gradient buckets after a resume and can reduce them in another grouping, so the additions
  happen in a different order: correct training, but not bit-identical. Kaggle has two GPUs,
  so this is outside v1's target and is documented rather than worked around.
  `test_stop_and_resume_on_two_processes_keeps_each_process_random_state` stops and resumes
  two processes with dropout and requires bit-identical weights; it fails if only process 0's
  random state is restored.

**Stopping together.** This is the part that can hang a run. If process 0 stops at step 500
and process 1 goes on, process 1 waits in its next gradient average forever. So the stop
decision must be taken together:
- After each optimizer step, every process puts its own reason to stop (budget nearly used,
  shutdown signal received) into a one-element tensor, and an `all_reduce` (max) combines
  them. All processes then stop at the same step. This costs one tiny communication per step;
  Q9 is whether to do it less often.
- On a stop, rank 0 saves synchronously and waits for the upload, and the others wait at a
  barrier, so `loop()` returns in all processes only once the checkpoint is safe.
- A periodic save is rank 0's business only. The other processes keep going and wait for it
  in the next gradient average.

**Background save and upload errors** are raised in rank 0. Rank 0 then has to tell the others
before it exits, or they hang. The same step-wise `all_reduce` can carry an "error" flag.

## 5. The rest of Efficio

| Feature | With multi-GPU |
|---|---|
| Mixed precision, `cudnn.benchmark`, `channels_last` | Per process, unchanged |
| Checkpoint modes, trainable-only, storage, run fingerprint | Unchanged; rank 0 saves the plain model |
| Colab auto-shutdown | Not affected (Colab has one GPU) |
| `run.evaluate_mode()` | Each process evaluates what it is given; adding up a metric across GPUs is up to the user (an `all_reduce` helper could come later) |
| Report | Rank 0 prints it; GPU utilization for both GPUs (the sampler asks `nvidia-smi` for GPU 0 only today) |
| BatchNorm | Each GPU normalizes its half of the batch with its own statistics, as with micro-batches. Q5 |
| `run.backward_batch()` (out-of-memory recovery) | Today it refuses with more than one process. Q6 |
| Hugging Face Trainer and Lightning callbacks | Today they refuse more than one process. Q7 |

## 6. Correctness

**Guaranteed (and tested on CPU with two processes):**
- The gradients after `backward()` equal those of the same batch on one process, up to
  floating-point rounding, when every process gets the same number of samples.
- Every sample is used exactly once per epoch, and batch `i` holds the same samples on one and
  on two GPUs.
- Only rank 0 writes files. All processes stop at the same step.
- A checkpoint written by two processes resumes in one process and the other way round, at
  the same step and batch position.

**Changes that are warned about or documented:**
- BatchNorm statistics per GPU (unless Q5 picks SyncBatchNorm).
- Random draws after a resume with a different number of GPUs (Q8).
- Uneven batches (Q4).

## 7. Tests

**On CPU, in CI.** PyTorch's `gloo` backend runs DDP on CPU. The tests start two processes
with `torch.multiprocessing` and check: gradient equality with one process, the sampler's
grouping, rank-0-only saving, a stop decided by one process stopping both, 2 to 1 and 1 to 2
resume, and that `launch()` refuses after CUDA was used. These tests are slower; they may run
on Linux only, if `gloo` with several processes proves unreliable on the Windows and macOS
runners.

**On Kaggle 2x T4**, a new `benchmarks/verify_multi_gpu.py` with PASS/FAIL checks:
- `launch()` from a notebook cell starts two processes on two GPUs.
- Final loss against a one-GPU run of the same steps (limit to be fixed from a noise baseline,
  as in `verify_cloud_resume.py`).
- A budget stop mid-epoch with both processes stopping at the same step, then a resume on two
  GPUs and, through storage, on Colab 1x T4.
- Epochs per hour for one T4, DataParallel and DDP, with the DataLoader and with GPULoader.

The ResNet-18 benchmark scripts get a `--gpus 2` option on the Efficio side only; the
baseline stays plain PyTorch on one GPU.

## 8. Open questions

**Q1. Opt-in or automatic?** Using both GPUs automatically would need DDP, which needs a
launcher, which needs the training code in a function, so it can't be automatic for existing
code. Proposal: opt-in through `launch()` or `torchrun`; a plain `Run` on two GPUs keeps
training on one and the report says so.

**Q2. Also offer DataParallel?** It would work with no code change (`Run(gpus=2)` wrapping the
model in `nn.DataParallel`). Proposal: measure it in the benchmark, and add it only if its
speedup on two T4s is worth having, because two ways to do the same thing make the docs and
the tests harder.

**Q3. Does `batch_size` mean the whole batch or each GPU's part?** Proposal: the whole batch
(section 3), so training doesn't change with the number of GPUs and resume between Kaggle and
Colab stays exact. The other choice is the usual DDP convention (each GPU's part), which
doubles the batch and needs a learning-rate change. Either way the docs must say it clearly.

**Q4. Uneven batches.** Proposal: split as evenly as possible and scale each process's loss by
its share of the samples (times the number of processes), so DDP's equal-weight average gives
the right mean. A batch smaller than the number of GPUs is skipped with a warning. The other
choice is to drop samples that don't divide, which changes the data compared with one GPU.

**Q5. BatchNorm: warn or convert to SyncBatchNorm?** SyncBatchNorm computes the statistics over
the whole batch across GPUs, which keeps training as on one GPU but adds communication in
every BatchNorm layer. Its parameters and buffers have the same names, so checkpoints don't
change. Proposal: warn by default, and offer `Run(sync_batchnorm=True)`.

**Q6. Out-of-memory recovery with DDP.** An out-of-memory error in one process while the other
waits in the gradient average hangs both. Proposal: keep refusing in 0.3.2 and make the
processes agree on a micro-batch size in a later release.

**Q7. The callbacks.** The Hugging Face Trainer and Lightning have their own multi-GPU launchers
(`accelerate`/`torchrun`, Lightning's `ddp_notebook`). The callbacks would need rank-0-only
saving and a stop that all processes agree on, through each framework's own mechanism.
Proposal: `Run` first; the callbacks in a later release, keeping their clear error until then.

**Q8. Random states when the number of GPUs changes.** Proposal as in section 4: exact with
the same number of GPUs; with a different number, the data order is exact and the other random
draws are reseeded, which is documented. Making that exact too would mean one generator per
sample, which is out of scope.

**Q9. How often to agree on stopping.** Proposal: after every optimizer step. It is one
4-byte `all_reduce`, and the benchmark will measure what it costs. If it shows, every few
seconds instead, at the price of a slightly later stop.

**Q10. Fork safety.** If `import efficio` or the notebook's own code initializes CUDA before
`launch()`, forking is unsafe. Proposal: `launch()` checks `torch.cuda.is_initialized()` and
refuses with the "restart the kernel" message; `import efficio` and `detect_hardware()` must
not initialize CUDA in the parent (to check: `torch.cuda.get_device_properties` does).

**Q11. What Kaggle's quota charges for 2x T4.** The headline claim (more training per quota
hour) holds only if a 2x T4 session costs the same quota as a single-GPU one. This must be
confirmed from Kaggle's own documentation before the README claims it.

## `efficio/interfaces.py`

No change is needed. `HardwareInfo.gpu_count` already exists; rank and world size live in
`Run` and the checkpoint's `extra`, not in the shared objects. Budget and report code stay free
of torch imports.

## Implementation plan (after this design is approved)

1. `efficio/speed/multigpu.py`: process-group set-up, the distributed batch sampler, the
   stop/error agreement, `launch()`. Replaces the planned-module stub.
2. `Run`: per-process device, DDP wrap after resume, rank-0-only logging and saving, the
   stop agreement in `step()`, `no_sync()` for accumulation, per-rank random states.
3. GPULoader sharding; `optimize_loader` workers per process; the GPU sampler for all GPUs.
4. CPU tests with `gloo` (section 7).
5. `benchmarks/verify_multi_gpu.py` and `--gpus 2` in the Efficio benchmark scripts.
6. README, usage guide, troubleshooting (fork and kernel restart, Windows), CHANGELOG.
7. Kaggle 2x T4 run, then the README status, only with measured numbers.

## Decisions taken in the implementation

Each open question was implemented with its proposal. Any of them can change after review.

- **Q1 (opt-in):** `efficio.launch(train)` or `torchrun`. A plain `Run` on a 2-GPU machine trains
  on one GPU and prints a note saying how to use both.
- **Q2 (DataParallel):** not offered by `Run`. Measured on Kaggle 2x T4 (ResNet-18, GPULoader):
  one GPU 770 epochs per hour, DDP 1185 (1.54x), DataParallel 250 (0.32x).
- **Q3 (batch size):** the loader's `batch_size` is the whole batch. Each process gets its part
  (`ShardedBatchSampler`, `GPULoader.shard`), and batch `i` holds the same samples on one and on
  two GPUs.
- **Q4 (uneven parts):** the parts differ by at most one sample, and `run.backward()` scales each
  process's loss by `world_size * part / batch`, so DDP's average is the mean over the whole
  batch. This assumes the loss is a mean over the samples (documented). A last batch with fewer
  samples than processes is skipped on every process; `batch_size` below the number of
  processes raises.
- **Q5 (BatchNorm):** a warning by default; `Run(sync_batchnorm=True)` converts the layers to
  SyncBatchNorm before the DDP wrap (the optimizer keeps the same parameter objects).
- **Q6 (out-of-memory recovery):** `backward_batch()` still refuses with several processes.
- **Q7 (callbacks):** unchanged; they still refuse multi-process training.
- **Q8 (random states):** process 0 gathers every process's random states at each save
  (`extra["rank_rng"]`, `extra["world_size"]`). With the same number of processes each restores
  its own; otherwise process 0 restores its own and the others get new seeds derived from the
  restored state (`reseed`). On a fresh start processes other than 0 are reseeded too, so dropout
  and augmentation differ between GPUs. DataLoader workers get per-process seeds (`_RankSeed`).
- **Q9 (stop agreement):** after every optimizer step, one `all_reduce(max)` of a code: an error
  in any process (4), a shutdown signal (3), the budget (2), or a periodic save (1, process 0's
  clock only). A failed background save or upload in process 0 is raised there and makes the
  others raise `RuntimeError` instead of waiting. In `prepare()`, an error while process 0 checks
  storage or resumes is passed on the same way.
- **Q10 (fork safety):** `launch()` counts GPUs with `nvidia-smi -L` (NVML as a fallback), so it
  doesn't initialize CUDA itself, and refuses with the restart message if
  `torch.cuda.is_initialized()`. It also refuses on Windows/macOS with several GPUs, and inside a
  process that is already one of several.
- **Q11 (Kaggle quota):** still to confirm; the README makes no quota claim for two GPUs.

Other details:
- The process group timeout is `max(30 min, upload_timeout + 10 min)` for `torchrun`, 30 min with
  `launch()`, because the other processes wait while process 0 saves and uploads.
- Only process 0 opens the storage, prints, samples GPU utilization (GPU 0) and prints the report.
- `optimize_loader` splits the CPU cores between the processes when it adds DataLoader workers.
- `run.save()` must be called by every process (it gathers the random states); `loop()` does that.
- Tests: `tests/test_multigpu.py` runs two real processes with the gloo backend on CPU, on Windows
  and Linux: training equal to one process (uneven parts, gradient accumulation with `no_sync`,
  DataLoader and GPULoader), stop in one process stopping both, a single checkpoint file, resume
  from two processes on one and from one on two (weights equal to an unbroken run), an error in
  process 0 stopping process 1. `verify_multi_gpu.py`'s training checks also ran on Linux CPU
  through `launch()`'s fork path. Nothing has run on two GPUs yet.
