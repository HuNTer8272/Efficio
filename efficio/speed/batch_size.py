"""Out-of-memory recovery with an automatic micro-batch size (Run.backward_batch).

When a batch does not fit in GPU memory, it is split into smaller micro-batches whose
gradients add up to the gradient of the whole batch, and the same batch is done again. The
optimizer still sees the whole batch; no sample is skipped or counted twice. See
docs/oom-batch-size-design.md.
"""

import gc
import math
from collections.abc import Mapping

import torch

from ..checkpoint.manager import _rng_state, _set_rng_state

REDUCTIONS = ("mean", "sum")


class BatchSplitError(ValueError):
    """The batch can't be split into micro-batches; pass split_fn to backward_batch()."""


# ---------------------------------------------------------------- splitting a batch
def _unsplittable(obj, path, why):
    return BatchSplitError(
        f"can't split {path} ({why}) into micro-batches after an out-of-memory error. Pass "
        "split_fn=lambda batch, start, end: ... to backward_batch() to split it yourself, "
        "or use run.backward()."
    )


def _check_tensor(t, path):
    if t.is_sparse or getattr(t, "is_nested", False) or t.layout != torch.strided:
        raise _unsplittable(t, path, "a sparse or nested tensor")


def batch_size_of(batch, path="batch"):
    """The batch size: the length of dimension 0 of the batch's tensors. Raises
    BatchSplitError when tensors disagree, there is no tensor with a batch dimension, or a
    value can't be split."""
    sizes = {}
    _collect_sizes(batch, path, sizes)
    if not sizes:
        raise _unsplittable(batch, path, "no tensor with a batch dimension")
    distinct = set(sizes.values())
    if len(distinct) > 1:
        listed = ", ".join(f"{p}: {n}" for p, n in sizes.items())
        raise BatchSplitError(
            "can't tell the batch size: the tensors in the batch have different first "
            f"dimensions ({listed}). Pass split_fn to backward_batch() to split it yourself."
        )
    return distinct.pop()


def _collect_sizes(obj, path, sizes):
    if torch.is_tensor(obj):
        _check_tensor(obj, path)
        if obj.dim() >= 1:
            sizes[path] = obj.shape[0]
    elif obj is None:
        pass
    elif isinstance(obj, torch.nn.utils.rnn.PackedSequence):
        raise _unsplittable(obj, path, "a PackedSequence")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _collect_sizes(v, f"{path}[{k!r}]", sizes)
    elif isinstance(obj, (tuple, list)):
        for i, v in enumerate(obj):
            _collect_sizes(v, f"{path}[{i}]", sizes)
    else:
        raise _unsplittable(obj, path, f"a {type(obj).__name__}")


def split_batch(batch, start, end, path="batch"):
    """Samples start:end of the batch. Tensors with a batch dimension are sliced along
    dimension 0; 0-dim tensors and None are given to every piece; dicts (and other
    mappings), tuples, lists and namedtuples are split element by element."""
    if torch.is_tensor(batch):
        return batch if batch.dim() == 0 else batch[start:end]
    if batch is None:
        return None
    if isinstance(batch, Mapping):
        items = {k: split_batch(v, start, end, f"{path}[{k!r}]") for k, v in batch.items()}
        if type(batch) is dict:
            return items
        try:
            return type(batch)(items)  # e.g. a Hugging Face BatchEncoding
        except Exception:
            raise _unsplittable(batch, path, f"a {type(batch).__name__} that can't be rebuilt")
    if isinstance(batch, tuple) and hasattr(batch, "_fields"):  # namedtuple
        return type(batch)(
            *(split_batch(v, start, end, f"{path}[{i}]") for i, v in enumerate(batch))
        )
    if isinstance(batch, (tuple, list)):
        return type(batch)(split_batch(v, start, end, f"{path}[{i}]") for i, v in enumerate(batch))
    raise _unsplittable(batch, path, f"a {type(batch).__name__}")


def first_batch_dim(batch):
    """Length of dimension 0 of the first tensor with one (the batch size with split_fn)."""
    if torch.is_tensor(batch):
        return batch.shape[0] if batch.dim() >= 1 else None
    values = batch.values() if isinstance(batch, Mapping) else batch
    if isinstance(batch, (Mapping, tuple, list)):
        for v in values:
            n = first_batch_dim(v)
            if n is not None:
                return n
    return None


def piece_bounds(batch_size, micro_size, min_size=1):
    """(start, end) of ceil(batch_size / micro_size) pieces whose sizes differ by at most 1,
    rather than full pieces and a small remainder. With min_size=2 (BatchNorm in training
    mode refuses one sample) there are fewer pieces if needed, so none has fewer than 2."""
    count = math.ceil(batch_size / micro_size)
    if min_size > 1:
        count = max(1, min(count, batch_size // min_size))
    base, extra = divmod(batch_size, count)
    bounds, start = [], 0
    for i in range(count):
        end = start + base + (1 if i < extra else 0)
        bounds.append((start, end))
        start = end
    return bounds


# ---------------------------------------------------------------- one batch, with retries
def _has_batchnorm_in_training(model):
    return any(
        isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training for m in model.modules()
    )


def _norm_buffers(model):
    """Buffers that a forward pass changes: running statistics of BatchNorm (and
    InstanceNorm with track_running_stats)."""
    return [
        b
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._NormBase)
        for b in m.buffers(recurse=False)
        if b is not None
    ]


class MicroBatcher:
    """Runs one batch's forward and backward passes in micro-batches, halving their size
    after torch.cuda.OutOfMemoryError. Used by Run.backward_batch()."""

    def __init__(self, size=None, vram_gb=0.0):
        self.size = size  # the micro-batch size in use; None = the whole batch
        self.batch_size = None  # the loader batch size the current size was found with
        self.vram_gb = vram_gb
        self.retries = 0  # out-of-memory errors recovered from
        self.last_split = None  # (batch size, pieces, largest piece) of the last split batch
        self.failed = False  # the smallest micro-batch did not fit: the run can't go on
        self._bn_warned = False
        self._min_size = 1  # 2 with BatchNorm in training mode

    # ---------- checkpoint ----------
    def to_extra(self):
        if self.size is None:
            return None
        return {"size": self.size, "batch_size": self.batch_size, "gpu_vram_gb": self.vram_gb}

    @staticmethod
    def resume_size(saved, given, vram_gb):
        """The micro-batch size to start with after a resume (design section 5)."""
        if given is not None:
            return given
        if not saved or saved.get("size") is None:
            return None
        saved_vram = saved.get("gpu_vram_gb") or 0.0
        if vram_gb and saved_vram and vram_gb > saved_vram:
            return None  # more memory here: search again from the whole batch
        return int(saved["size"])

    # ---------- one batch ----------
    def run(
        self, batch, loss_fn, loss_reduction, *, model, params, autocast, backward, split_fn=None
    ):
        """Forward and backward for the whole batch, in micro-batches if needed. Returns the
        detached loss of the whole batch."""
        batch_size = None
        if self.size is not None:
            batch_size = self._batch_size(batch, split_fn)
        self._min_size = 2 if _has_batchnorm_in_training(model) else 1
        set_aside = {}
        for p in params:  # gradients of earlier accumulation batches
            if p.grad is not None:
                set_aside[p] = p.grad
                p.grad = None
        buffers = [(b, b.clone()) for b in _norm_buffers(model)]
        rng = _rng_state()

        def undo_attempt():  # no trace of a failed attempt in gradients, buffers or RNG
            for p in params:
                p.grad = None
            for b, saved in buffers:
                b.copy_(saved)
            _set_rng_state(rng)

        while True:
            pieces = 1 if batch_size is None or self.size >= batch_size else None
            error = None
            try:
                if pieces == 1:
                    loss = self._whole(batch, loss_fn, autocast, backward)
                else:
                    loss = self._split(
                        batch, batch_size, loss_fn, loss_reduction, autocast, backward, split_fn
                    )
            except torch.cuda.OutOfMemoryError as e:
                error = str(e)  # keep only the text: the exception holds the tensors
            except BaseException:  # another error: raised unchanged, earlier batches kept
                undo_attempt()
                self._give_back(set_aside)
                raise
            if error is None:
                break
            # Leave the except block first, so the failed attempt's tensors can be freed.
            undo_attempt()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if batch_size is None:
                try:
                    batch_size = self._batch_size(batch, split_fn)
                except BatchSplitError:
                    self._give_back(set_aside)
                    self.failed = True
                    raise
            current = min(self.size or batch_size, batch_size)
            if current <= self._min_size:
                self._give_back(set_aside)
                self.failed = True
                raise torch.cuda.OutOfMemoryError(_no_fit_message(current, batch_size, error))
            for p, g in list(set_aside.items()):  # keep GPU memory free for the retry
                if g.device.type != "cpu":
                    set_aside[p] = g.to("cpu")
            self.size, self.batch_size = max(current // 2, self._min_size), batch_size
            self.retries += 1
            self._warn_split(batch_size, model)
        self._give_back(set_aside)
        return loss

    def _batch_size(self, batch, split_fn):
        if split_fn is not None:
            n = first_batch_dim(batch)
            if n is None:
                raise BatchSplitError("the batch has no tensor with a batch dimension")
            return n
        return batch_size_of(batch)

    @staticmethod
    def _whole(batch, loss_fn, autocast, backward):
        with autocast():
            loss = loss_fn(batch)
        _check_loss(loss)
        backward(loss)
        return loss.detach()

    def _split(self, batch, batch_size, loss_fn, loss_reduction, autocast, backward, split_fn):
        bounds = piece_bounds(batch_size, self.size, self._min_size)
        total_count = None
        if callable(loss_reduction):
            total_count = float(loss_reduction(batch))
        result = None
        for start, end in bounds:
            piece = split_fn(batch, start, end) if split_fn else split_batch(batch, start, end)
            if loss_reduction == "mean":
                weight = (end - start) / batch_size
            elif loss_reduction == "sum":
                weight = 1.0
            else:
                weight = float(loss_reduction(piece)) / total_count if total_count else 0.0
            with autocast():
                loss = loss_fn(piece)
            _check_loss(loss)
            if weight == 0.0:  # no item counts in this piece: its mean loss is undefined
                del loss
                continue
            backward(loss * weight)
            part = loss.detach().float() * weight
            result = part if result is None else result + part
            del loss
        self.last_split = (batch_size, len(bounds), bounds[0][1] - bounds[0][0])
        if result is None:
            result = torch.tensor(float("nan"))
        return result

    @staticmethod
    def _give_back(set_aside):
        for p, g in set_aside.items():
            g = g.to(p.device)
            if p.grad is None:
                p.grad = g
            else:
                p.grad.add_(g)

    def _warn_split(self, batch_size, model):
        pieces = piece_bounds(batch_size, self.size, self._min_size)
        largest = pieces[0][1] - pieces[0][0]
        size = f"{largest}" if largest * len(pieces) == batch_size else f"up to {largest}"
        print(
            f"[efficio] WARNING: out of GPU memory. Batch of {batch_size} now runs as "
            f"{len(pieces)} micro-batches of {size}; the optimizer still sees {batch_size}. "
            "Redoing this batch."
        )
        if not self._bn_warned and _has_batchnorm_in_training(model):
            self._bn_warned = True
            print(
                "[efficio] WARNING: the model has BatchNorm layers in training mode. Each "
                "micro-batch is normalized with its own statistics and updates the running "
                "statistics once, which changes training slightly compared with the whole "
                "batch. GroupNorm and LayerNorm are not affected."
            )

    def report_line(self):
        if self.last_split is None and self.size is None:
            return None
        if self.last_split is None:
            return f"  micro-batches   : at most {self.size} samples per pass (not needed yet)"
        batch, pieces, largest = self.last_split
        retries = f"{self.retries} out-of-memory retr{'y' if self.retries == 1 else 'ies'}"
        return f"  micro-batches   : batch {batch} split into {pieces} x {largest} ({retries})"


def _check_loss(loss):
    if not torch.is_tensor(loss) or loss.dim() != 0:
        raise ValueError(
            "loss_fn must return a scalar loss tensor (one number for its batch), got "
            + (f"a tensor of shape {tuple(loss.shape)}" if torch.is_tensor(loss) else repr(loss))
        )


def _no_fit_message(size, batch_size, error):
    free = ""
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            name = torch.cuda.get_device_name()
            free = f" on {name} ({free_b / 2**30:.1f} of {total_b / 2**30:.1f} GB free)"
        except Exception:
            pass
    return (
        f"[efficio] a micro-batch of {size} sample{'s' if size > 1 else ''} (the smallest "
        f"Efficio tries{'; BatchNorm needs 2' if size == 2 else ''}) of the batch of "
        f"{batch_size} still does not fit in GPU memory{free}. The gradients of earlier "
        "batches were kept, but this run can't go on: use a smaller model, shorter inputs "
        "or a smaller image size, and run again to "
        f"resume from the last checkpoint. PyTorch said: {error}"
    )
