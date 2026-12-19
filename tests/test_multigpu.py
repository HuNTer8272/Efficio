"""Multi-GPU training (DistributedDataParallel) tested on CPU: two real processes talk
through PyTorch's gloo backend, the same code path as two GPUs with nccl."""

import os

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset

import efficio
from efficio.speed import multigpu
from efficio.speed.multigpu import ShardedBatchSampler, shard_bounds

needs_gloo = pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()),
    reason="torch.distributed with gloo is not available",
)

N, DIM, CLASSES, BATCH, EPOCHS = 40, 6, 3, 7, 3  # batches of 7 split 4 + 3; last batch 5


def _data():
    g = torch.Generator().manual_seed(123)
    x = torch.randn(N, DIM, generator=g)
    return x, torch.randint(0, CLASSES, (N,), generator=g)


def _train(
    ckdir, out, loader_kind="dataloader", stop_at=None, stop_rank=None, accum=2, dropout=0.0
):
    """Trains EPOCHS epochs (or stops at step stop_at); process 0 saves the result to out."""
    torch.manual_seed(0)
    x, y = _data()
    layers = [nn.Linear(DIM, 16), nn.ReLU(), nn.Linear(16, CLASSES)]
    if dropout:  # random draws that differ per process
        layers.insert(2, nn.Dropout(dropout))
    model = nn.Sequential(*layers)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    run = efficio.Run(
        checkpoint_dir=ckdir,
        verbose=False,
        optimize_data=False,
        async_save=False,
        grad_accum_steps=accum,
    )
    model, opt = run.prepare(model, opt)
    rank = run._dist.rank if run._dist else 0
    if stop_at is not None and stop_rank in (None, rank):
        state = run.state
        run.budget.nearly_out = lambda: state.step >= stop_at
    if loader_kind == "gpuloader":
        loader = efficio.GPULoader.from_tensors(x, y, BATCH, shuffle=True, seed=5, device="cpu")
    else:
        gen = torch.Generator().manual_seed(1)
        loader = DataLoader(TensorDataset(x, y), batch_size=BATCH, shuffle=True, generator=gen)
    for xb, yb in run.loop(loader, epochs=EPOCHS):
        with run.autocast():
            loss = nn.functional.cross_entropy(model(xb), yb)
        run.backward(loss)
        run.step()
    if run.is_main:
        torch.save(
            {
                "weights": {k: v.clone() for k, v in run.model.state_dict().items()},
                "step": run.state.step,
                "stopped": run.should_stop,
                "world_size": run.world_size,
            },
            out,
        )


def _fail_in_rank0(ckdir, out_dir):
    """Process 0's background save 'fails' at step 2: both processes must stop, not hang."""
    torch.manual_seed(0)
    x, y = _data()
    model = nn.Linear(DIM, CLASSES)
    run = efficio.Run(checkpoint_dir=ckdir, verbose=False, optimize_data=False)
    model, opt = run.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
    rank = run._dist.rank
    if rank == 0:
        state, check = run.state, run._session.check

        def failing_check():
            if state.step >= 2:
                raise OSError("disk full (test)")
            check()

        run._session.check = failing_check
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH)
    try:
        for xb, yb in run.loop(loader, epochs=EPOCHS):
            run.backward(nn.functional.cross_entropy(model(xb), yb))
            run.step()
        result = "no error"
    except Exception as e:
        result = f"{type(e).__name__}: {e}"
    with open(os.path.join(out_dir, f"rank{rank}.txt"), "w") as f:
        f.write(result)


def _spawn(fn, *args, n=2):
    torch.multiprocessing.start_processes(
        multigpu._worker,
        args=(fn, args, {}, n, multigpu._free_port(), 120),
        nprocs=n,
        join=True,
        start_method="spawn",
    )


def _weights(path):
    return torch.load(path, weights_only=False)


def _assert_same_weights(a, b):
    for k in a["weights"]:
        torch.testing.assert_close(a["weights"][k], b["weights"][k], rtol=1e-5, atol=1e-6)


# ---------- splitting the batches ----------
def test_shard_bounds_differ_by_at_most_one():
    assert shard_bounds(7, 2) == [(0, 4), (4, 7)]
    assert shard_bounds(8, 2) == [(0, 4), (4, 8)]
    assert shard_bounds(5, 3) == [(0, 2), (2, 4), (4, 5)]


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("shuffle", [False, True])
def test_the_parts_of_all_processes_are_the_batches_of_one_gpu(shuffle, drop_last):
    data = list(range(23))

    def sampler():
        if not shuffle:
            return SequentialSampler(data)
        return RandomSampler(data, generator=torch.Generator().manual_seed(3))

    single = list(torch.utils.data.BatchSampler(sampler(), 5, drop_last))
    parts = [list(ShardedBatchSampler(sampler(), 5, drop_last, r, 2)) for r in range(2)]
    assert len(parts[0]) == len(parts[1]) == len(single)
    for i, batch in enumerate(single):
        assert parts[0][i] + parts[1][i] == batch
        assert abs(len(parts[0][i]) - len(parts[1][i])) <= 1


def test_a_last_batch_smaller_than_the_number_of_processes_is_skipped():
    s = ShardedBatchSampler(SequentialSampler(range(11)), 5, False, 0, 2)  # last batch: 1
    assert len(s) == 2 and len(list(s)) == 2
    assert s.share(0) == (3, 5)
    with pytest.raises(ValueError, match="smaller than the number of GPU processes"):
        ShardedBatchSampler(SequentialSampler(range(11)), 1, False, 0, 2)


def test_gpuloader_parts_are_the_batches_of_one_gpu():
    x, y = torch.arange(23).float(), torch.arange(23)
    single = [b[1].tolist() for b in efficio.GPULoader.from_tensors(x, y, 5, device="cpu")]
    parts = []
    for r in range(2):
        loader = efficio.GPULoader.from_tensors(x, y, 5, device="cpu")
        loader.shard(r, 2)
        parts.append([b[1].tolist() for b in loader])
    for i, batch in enumerate(single):
        assert parts[0][i] + parts[1][i] == batch


# ---------- launch() ----------
def test_launch_without_several_gpus_runs_here(monkeypatch):
    monkeypatch.setattr(multigpu, "_gpu_count", lambda: 0)
    assert efficio.launch(lambda a, b=0: a + b, 2, b=3) == 5


def test_launch_refuses(monkeypatch):
    monkeypatch.setattr(multigpu, "_gpu_count", lambda: 2)
    with pytest.raises(ValueError, match="has 2 GPU"):
        efficio.launch(print, num_gpus=3)
    monkeypatch.setattr(multigpu.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="needs Linux"):
        efficio.launch(print)
    monkeypatch.setattr(multigpu.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        efficio.launch(print)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="already one of several"):
        efficio.launch(print)


# ---------- training in two processes ----------
@needs_gloo
@pytest.mark.parametrize("loader_kind", ["dataloader", "gpuloader"])
def test_two_processes_train_like_one(tmp_path, loader_kind):
    """Uneven parts (4 + 3, last batch 3 + 2) and gradient accumulation with no_sync."""
    _train(str(tmp_path / "one"), str(tmp_path / "one.pt"), loader_kind)
    _spawn(_train, str(tmp_path / "two"), str(tmp_path / "two.pt"), loader_kind)
    one, two = _weights(tmp_path / "one.pt"), _weights(tmp_path / "two.pt")
    assert two["world_size"] == 2 and one["world_size"] == 1
    assert one["step"] == two["step"] == EPOCHS * 3
    _assert_same_weights(one, two)


@needs_gloo
def test_stop_on_two_processes_resume_on_one_and_back(tmp_path):
    ref = tmp_path / "ref.pt"
    _train(str(tmp_path / "ref"), str(ref))

    # Two processes, the budget runs out in process 1 only: both stop at step 4.
    ck = tmp_path / "two_then_one"
    _spawn(_train, str(ck), str(tmp_path / "stopped.pt"), "dataloader", 4, 1)
    stopped = _weights(tmp_path / "stopped.pt")
    assert stopped["stopped"] and stopped["step"] == 4
    files = [f for f in os.listdir(ck) if f.endswith(".pt")]
    assert len(files) == 1  # written once, by process 0
    extra = torch.load(ck / files[0], weights_only=False)["extra"]
    assert extra["world_size"] == 2 and len(extra["rank_rng"]) == 2
    _train(str(ck), str(tmp_path / "finished_on_one.pt"))  # resume in one process
    finished = _weights(tmp_path / "finished_on_one.pt")
    assert finished["step"] == EPOCHS * 3
    _assert_same_weights(_weights(ref), finished)

    # One process stops at step 4, two processes finish.
    ck2 = tmp_path / "one_then_two"
    _train(str(ck2), str(tmp_path / "stopped1.pt"), stop_at=4)
    _spawn(_train, str(ck2), str(tmp_path / "finished_on_two.pt"))
    finished2 = _weights(tmp_path / "finished_on_two.pt")
    assert finished2["step"] == EPOCHS * 3
    _assert_same_weights(_weights(ref), finished2)


@needs_gloo
def test_stop_and_resume_on_two_processes_keeps_each_process_random_state(tmp_path):
    """Dropout draws differ per process: a resume on the same number of processes must
    restore every process's own random state, or the weights drift from an unbroken run."""
    _spawn(
        _train, str(tmp_path / "ref"), str(tmp_path / "ref.pt"), "dataloader", None, None, 2, 0.5
    )
    ck = tmp_path / "ck"
    _spawn(_train, str(ck), str(tmp_path / "stopped.pt"), "dataloader", 4, 1, 2, 0.5)
    assert _weights(tmp_path / "stopped.pt")["step"] == 4
    _spawn(_train, str(ck), str(tmp_path / "resumed.pt"), "dataloader", None, None, 2, 0.5)
    ref, resumed = _weights(tmp_path / "ref.pt"), _weights(tmp_path / "resumed.pt")
    assert resumed["step"] == ref["step"] == EPOCHS * 3
    for k in ref["weights"]:
        assert torch.equal(ref["weights"][k], resumed["weights"][k]), k


@needs_gloo
def test_an_error_in_one_process_stops_both(tmp_path):
    _spawn(_fail_in_rank0, str(tmp_path / "ck"), str(tmp_path))
    rank0 = (tmp_path / "rank0.txt").read_text()
    rank1 = (tmp_path / "rank1.txt").read_text()
    assert rank0.startswith("OSError: disk full")
    assert rank1.startswith("RuntimeError") and "another GPU process failed" in rank1
