"""Out-of-memory recovery with micro-batches (Run.backward_batch), on CPU: the loss
functions raise torch.cuda.OutOfMemoryError themselves when a piece is too large."""

import collections
import random

import pytest
import torch
from torch import nn

import efficio
from efficio.speed.batch_size import (
    BatchSplitError,
    MicroBatcher,
    batch_size_of,
    piece_bounds,
    split_batch,
)


def _oom(msg="mock: CUDA out of memory"):
    return torch.cuda.OutOfMemoryError(msg)


def _run(tmp_path, model, lr=0.1, **kw):
    run = efficio.Run(checkpoint_dir=str(tmp_path / "ck"), verbose=False, resume=False, **kw)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    return run, *run.prepare(model, opt)


def _data(n=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=g, dtype=torch.float64)
    y = torch.randint(0, 3, (n,), generator=g)
    return x, y


def _model():
    torch.manual_seed(0)
    return nn.Linear(4, 3).double()


def _grads(model):
    return [p.grad.clone() for p in model.parameters()]


def _limited(fn, limit):
    """fn, but raising out-of-memory for a piece of more than `limit` samples."""

    def loss_fn(batch):
        if batch[0].shape[0] > limit:
            raise _oom()
        return fn(batch)

    return loss_fn


# ---------------------------------------------------------------- splitting
def test_piece_sizes_differ_by_at_most_one():
    assert piece_bounds(10, 4) == [(0, 4), (4, 7), (7, 10)]
    assert piece_bounds(10, 5) == [(0, 5), (5, 10)]
    assert piece_bounds(3, 8) == [(0, 3)]
    sizes = [e - s for s, e in piece_bounds(65, 16)]
    assert sum(sizes) == 65 and max(sizes) - min(sizes) <= 1 and max(sizes) <= 16
    assert piece_bounds(5, 2) == [(0, 2), (2, 4), (4, 5)]
    assert piece_bounds(5, 2, min_size=2) == [(0, 3), (3, 5)]  # BatchNorm: no single sample


def test_split_supported_containers():
    Pair = collections.namedtuple("Pair", "x y")
    x = torch.arange(12).reshape(6, 2)
    batch = {
        "pair": Pair(x, torch.arange(6)),
        "list": [x, None],
        "tuple": (torch.tensor(3.0),),
    }
    assert batch_size_of(batch) == 6
    piece = split_batch(batch, 2, 4)
    assert isinstance(piece["pair"], Pair)
    assert torch.equal(piece["pair"].x, x[2:4]) and torch.equal(piece["pair"].y, torch.arange(2, 4))
    assert torch.equal(piece["list"][0], x[2:4]) and piece["list"][1] is None
    assert piece["tuple"][0].item() == 3.0  # a 0-dim tensor goes to every piece


def test_split_rebuilds_a_mapping_type():
    class Encoding(collections.UserDict):  # like a Hugging Face BatchEncoding
        pass

    piece = split_batch(Encoding({"ids": torch.arange(4)}), 0, 2)
    assert isinstance(piece, Encoding) and torch.equal(piece["ids"], torch.arange(2))


@pytest.mark.parametrize(
    "batch, where",
    [
        ({"x": torch.zeros(4, 2), "y": torch.zeros(5)}, "different first dimensions"),
        ({"n": torch.tensor(1.0)}, "no tensor with a batch dimension"),
        ({"x": torch.zeros(4, 2), "texts": ["a", "b", "c", "d"]}, "batch['texts'][0]"),
        ((torch.zeros(4, 2), 7), "batch[1]"),
    ],
)
def test_unsplittable_batches_raise_with_the_position(batch, where):
    with pytest.raises(BatchSplitError, match=__import__("re").escape(where)):
        batch_size_of(batch)


def test_packed_sequence_is_refused():
    packed = nn.utils.rnn.pack_sequence([torch.ones(3, 2), torch.ones(2, 2)])
    with pytest.raises(BatchSplitError, match="PackedSequence"):
        batch_size_of((packed, torch.zeros(2)))


def test_an_unsplittable_batch_is_fine_until_a_split_is_needed(tmp_path):
    model = _model()
    run, model, _ = _run(tmp_path, model)
    x, y = _data(4)
    batch = (x, y, ["a", "b", "c", "d"])
    run.backward_batch(batch, lambda b: nn.functional.cross_entropy(model(b[0]), b[1]), "mean")
    with pytest.raises(BatchSplitError, match=r"batch\[2\]\[0\]"):
        run.backward_batch(
            batch,
            _limited(lambda b: nn.functional.cross_entropy(model(b[0]), b[1]), 2),
            "mean",
        )


# ---------------------------------------------------------------- gradients
def _ignore_some(y):
    y = y.clone()
    y[:2] = -100  # the first piece of 2 has no counted item at all
    y[5] = -100
    return y


@pytest.mark.parametrize("reduction", ["mean", "sum", "count"])
@pytest.mark.parametrize("limit, given", [(3, None), (9, 4)])
def test_split_gradients_match_the_whole_batch(tmp_path, reduction, limit, given):
    x, y = _data(10)
    if reduction == "count":
        y = _ignore_some(y)
    red = "sum" if reduction == "sum" else "mean"

    def loss_of(model, b):
        return nn.functional.cross_entropy(model(b[0]), b[1], reduction=red, ignore_index=-100)

    ref = _model()
    whole = loss_of(ref, (x, y))
    whole.backward()

    model = _model()
    run, model, _ = _run(tmp_path, model, micro_batch_size=given)
    count = (lambda b: (b[1] != -100).sum()) if reduction == "count" else reduction
    loss = run.backward_batch((x, y), _limited(lambda b: loss_of(model, b), limit), count)
    for a, b in zip(_grads(ref), _grads(model)):
        assert torch.allclose(a, b, atol=1e-12)
    assert torch.allclose(loss.double(), whole.detach(), atol=1e-6)
    assert run._batcher.size <= limit


def test_earlier_accumulation_batches_are_kept(tmp_path):
    batches = [_data(8, seed=s) for s in range(3)]
    ref = _model()
    for x, y in batches:
        (nn.functional.cross_entropy(ref(x), y) / 4).backward()

    model = _model()
    run, model, _ = _run(tmp_path, model, grad_accum_steps=4)

    def loss_fn(b):
        return nn.functional.cross_entropy(model(b[0]), b[1])

    run.backward_batch(batches[0], loss_fn, "mean")
    run.backward_batch(batches[1], loss_fn, "mean")
    run.backward_batch(batches[2], _limited(loss_fn, 3), "mean")  # out of memory, split
    for a, b in zip(_grads(ref), _grads(model)):
        assert torch.allclose(a, b, atol=1e-12)


def test_an_error_during_backward_counts_no_gradient_twice(tmp_path):
    x, y = _data(10)
    ref = _model()
    nn.functional.cross_entropy(ref(x), y).backward()

    model = _model()
    run, model, _ = _run(tmp_path, model, micro_batch_size=5)
    calls = {"n": 0}

    def loss_fn(b):
        out = model(b[0])
        calls["n"] += 1
        if calls["n"] == 2:  # the second piece fails in its backward pass

            def fail(grad):
                raise _oom()

            out.register_hook(fail)
        return nn.functional.cross_entropy(out, b[1])

    run.backward_batch((x, y), loss_fn, "mean")
    assert run._batcher.size == 2 and run._batcher.retries == 1
    for a, b in zip(_grads(ref), _grads(model)):
        assert torch.allclose(a, b, atol=1e-12)


# ---------------------------------------------------------------- retries leave no trace
class _BNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.bn = nn.BatchNorm1d(4)
        self.head = nn.Linear(4, 3)

    def forward(self, x):
        return self.head(self.bn(self.lin(x)))


def test_a_retry_starts_from_the_same_buffers_and_rng(tmp_path, capsys):
    torch.manual_seed(0)
    model = _BNModel()
    run, model, _ = _run(tmp_path, model)
    x, y = _data(8)
    x = x.float()
    seen = []

    def loss_fn(b):
        seen.append((b[0].shape[0], model.bn.running_mean.clone(), torch.rand(1), random.random()))
        out = model(b[0] + 0.01 * torch.rand_like(b[0]))  # updates the running statistics
        if b[0].shape[0] > 4:
            raise _oom()
        return nn.functional.cross_entropy(out, b[1])

    run.backward_batch((x, y), loss_fn, "mean")
    (n0, mean0, r0, p0), (n1, mean1, r1, p1) = seen[0], seen[1]
    assert (n0, n1) == (8, 4)
    assert torch.equal(mean0, mean1) and torch.equal(r0, r1) and p0 == p1
    out = capsys.readouterr().out
    assert "Batch of 8 now runs as 2 micro-batches of 4" in out
    assert out.count("BatchNorm layers in training mode") == 1


def test_the_smallest_micro_batch_not_fitting_raises_and_changes_nothing(tmp_path):
    torch.manual_seed(0)
    model = _BNModel()
    run, model, _ = _run(tmp_path, model, grad_accum_steps=2)
    x, y = _data(4)
    x = x.float()

    def loss_fn(b):
        return nn.functional.cross_entropy(model(b[0]), b[1])

    run.backward_batch((x, y), loss_fn, "mean")  # an earlier accumulation batch
    grads = _grads(model)
    buffers = [b.clone() for b in model.buffers()]
    rng = torch.get_rng_state()

    def never_fits(b):
        model(b[0])
        torch.rand(3)
        raise _oom()

    with pytest.raises(
        torch.cuda.OutOfMemoryError,
        match="micro-batch of 2 samples .*BatchNorm needs 2.* batch of 4 still does not fit",
    ):
        run.backward_batch((x, y), never_fits, "mean")
    for a, b in zip(grads, _grads(model)):
        assert torch.equal(a, b)
    for a, b in zip(buffers, model.buffers()):
        assert torch.equal(a, b)
    assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(RuntimeError, match="not saving"):
        run.save()
    with pytest.raises(RuntimeError, match="failed earlier"):
        run.backward_batch((x, y), loss_fn, "mean")


def test_other_errors_are_raised_unchanged(tmp_path):
    model = _model()
    run, model, _ = _run(tmp_path, model)

    def broken(b):
        raise KeyError("labels")

    with pytest.raises(KeyError):
        run.backward_batch(_data(4), broken, "mean")
    assert not run._batcher.failed


def test_every_sample_is_trained_exactly_once_over_an_epoch(tmp_path):
    ids = torch.arange(30)
    x, y = _data(30)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y, ids), batch_size=8, shuffle=True
    )
    model = _model()
    run, model, _ = _run(tmp_path, model, optimize_data=False)
    trained = []
    attempts = {"n": 0}

    def loss_fn(b):
        attempts["n"] += 1
        if attempts["n"] in (2, 3) or b[0].shape[0] > 6:  # two retries, then a limit of 6
            raise _oom()
        trained.append(b[2])
        return nn.functional.cross_entropy(model(b[0]), b[1])

    for batch in run.loop(loader, epochs=1):
        trained.clear()
        run.backward_batch(batch, loss_fn, "mean")
        assert torch.equal(torch.cat(trained).sort().values, batch[2].sort().values)
        run.step()
    assert run.state.step == 4 and run._batcher.retries >= 2


# ---------------------------------------------------------------- the rest of Run
def test_checkpoint_keeps_the_size_and_resume_uses_it(tmp_path, capsys):
    x, y = _data(8)
    model = _model()
    run, model, _ = _run(tmp_path, model)
    loss_fn = _limited(lambda b: nn.functional.cross_entropy(model(b[0]), b[1]), 3)
    run.backward_batch((x, y), loss_fn, "mean")
    assert run.clip_grad_norm(1.0) is not None
    run.step()
    run.save()
    run.report()
    out = capsys.readouterr().out
    assert "micro-batches   : batch 8 split into 4 x 2 (2 out-of-memory retries)" in out
    assert "micro-batches of 2" in out

    run2 = efficio.Run(checkpoint_dir=str(tmp_path / "ck"), verbose=False)
    model2 = _model()
    run2.prepare(model2, torch.optim.SGD(model2.parameters(), lr=0.1))
    assert run2._batcher.size == 2 and run2._batcher.batch_size == 8

    run3 = efficio.Run(checkpoint_dir=str(tmp_path / "ck"), verbose=False, micro_batch_size=4)
    model3 = _model()
    run3.prepare(model3, torch.optim.SGD(model3.parameters(), lr=0.1))
    assert run3._batcher.size == 4


def test_resume_size_rules():
    saved = {"size": 16, "batch_size": 64, "gpu_vram_gb": 14.6}
    assert MicroBatcher.resume_size(saved, 8, 14.6) == 8  # given wins
    assert MicroBatcher.resume_size(saved, None, 14.6) == 16  # same GPU
    assert MicroBatcher.resume_size(saved, None, 7.5) == 16  # smaller GPU: start there
    assert MicroBatcher.resume_size(saved, None, 39.4) is None  # bigger GPU: whole batch
    assert MicroBatcher.resume_size(None, None, 14.6) is None
    assert MicroBatcher.resume_size({"size": None}, None, 14.6) is None


def test_backward_batch_arguments_are_checked(tmp_path):
    model = _model()
    run, model, _ = _run(tmp_path, model)
    with pytest.raises(ValueError, match="loss_reduction"):
        run.backward_batch(_data(4), lambda b: model(b[0]).sum(), "avg")
    with pytest.raises(ValueError, match="scalar"):
        run.backward_batch(_data(4), lambda b: model(b[0]), "mean")
    with pytest.raises(ValueError, match="micro_batch_size"):
        efficio.Run(micro_batch_size=0, verbose=False)


def test_split_fn_is_used(tmp_path):
    x, y = _data(6)
    ref = _model()
    nn.functional.cross_entropy(ref(x), y).backward()
    model = _model()
    run, model, _ = _run(tmp_path, model)
    batch = {"x": x, "y": y, "class_weights": torch.ones(6)}  # same length as the batch
    calls = []

    def split_fn(b, start, end):
        calls.append((start, end))
        return {"x": b["x"][start:end], "y": b["y"][start:end], "class_weights": b["class_weights"]}

    def loss_fn(b):
        if b["x"].shape[0] > 3:
            raise _oom()
        assert b["class_weights"].shape[0] == 6  # not sliced
        return nn.functional.cross_entropy(model(b["x"]), b["y"])

    run.backward_batch(batch, loss_fn, "mean", split_fn=split_fn)
    assert calls == [(0, 3), (3, 6)]
    for a, b in zip(_grads(ref), _grads(model)):
        assert torch.allclose(a, b, atol=1e-12)
