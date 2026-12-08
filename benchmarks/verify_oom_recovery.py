"""GPU check of out-of-memory recovery (Run.backward_batch): real out-of-memory errors at a
chosen memory limit, the gradients after a split, freed memory, fp16 training against an
unsplit run, and a budget stop and resume that starts at the saved micro-batch size. Prints
PASS or FAIL per check. Needs a CUDA GPU.

    python benchmarks/verify_oom_recovery.py
    python benchmarks/verify_oom_recovery.py --batch-size 8192                 # smaller GPU

torch.cuda.set_per_process_memory_fraction() makes PyTorch raise a real
torch.cuda.OutOfMemoryError above the limit, which also imitates a GPU with less memory.
The limit is set between the measured peak memory of a quarter batch and of the whole batch,
so the whole batch can't fit and a quarter can.
"""

import argparse
import contextlib
import gc
import os
import shutil
import tempfile
import time

import torch
from torch import nn

import efficio

MB = 2**20


def _data(n, dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    w = torch.randn(dim, 10, generator=g)
    return x, (x @ w).argmax(1)  # learnable labels


def _model(dim, hidden):
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 10),
    )


def _peak_reserved(model, x, y, precision):
    """Peak reserved memory of one plain forward and backward pass (no Efficio), with the
    gradients already allocated, as they are while later micro-batches run. Call it with
    everything on the GPU that training will also hold there (the whole batch)."""
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)

    def one_pass():
        with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
            loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()

    one_pass()  # allocates the gradients
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    one_pass()
    peak = torch.cuda.max_memory_reserved()
    model.zero_grad(set_to_none=True)
    return peak


def _set_limit(limit_bytes):
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_bytes / total), 0)


def _no_limit():
    torch.cuda.set_per_process_memory_fraction(1.0, 0)
    torch.cuda.empty_cache()


def _limit_between(model, x, y, precision):
    """A memory limit at which the whole batch runs out of memory and a quarter fits."""
    whole = _peak_reserved(model, x, y, precision)
    quarter = _peak_reserved(model, x[: len(x) // 4], y[: len(y) // 4], precision)
    return quarter + (whole - quarter) // 2, whole, quarter


def _new_run(folder, **kw):
    return efficio.Run(checkpoint_dir=folder, verbose=False, optimize_data=False, **kw)


def _split_by_hand(args, x, y, size):
    """The gradient of the same micro-batches added up in plain PyTorch (no Efficio), fp32."""
    model = _model(args.dim, args.hidden).cuda()
    for s in range(0, len(x), size):
        xs, ys = x[s : s + size], y[s : s + size]
        (nn.functional.cross_entropy(model(xs), ys) * (len(xs) / len(x))).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()]).cpu()


def check_recovery(args, folder):
    """A real out-of-memory error is recovered, the gradients match the whole batch's and
    the failed attempt's memory is freed."""
    results = {}
    x, y = _data(args.batch_size, args.dim)
    x, y = x.cuda(), y.cuda()
    ref = _model(args.dim, args.hidden).cuda()
    nn.functional.cross_entropy(ref(x), y).backward()  # fp32, whole batch, no limit
    ref_grad = torch.cat([p.grad.flatten() for p in ref.parameters()]).cpu()
    del ref

    run = _new_run(os.path.join(folder, "a"))
    model = _model(args.dim, args.hidden)
    model, opt = run.prepare(model, torch.optim.SGD(model.parameters(), lr=0.01))
    # fp32 for this run, to compare gradients without autocast rounding or loss scaling
    run.autocast = contextlib.nullcontext
    run.scaler = torch.amp.GradScaler("cuda", enabled=False)
    limit, whole, quarter = _limit_between(model, x, y, "fp32")
    print(
        f"[verify] peak reserved: whole batch {whole / MB:.0f} MB, quarter {quarter / MB:.0f} "
        f"MB; limit {limit / MB:.0f} MB"
    )

    def loss_fn(b):
        return nn.functional.cross_entropy(model(b[0]), b[1])

    gc.collect()
    before = torch.cuda.memory_allocated()  # model and batch on the GPU, no gradients
    _set_limit(limit)
    try:
        start = time.perf_counter()
        run.backward_batch((x, y), loss_fn, "mean")
        torch.cuda.synchronize()
        recovered_s = time.perf_counter() - start
        grad = torch.cat([p.grad.flatten() for p in model.parameters()]).cpu()
        model.zero_grad(set_to_none=True)
        extra = torch.cuda.memory_allocated() - before
        start = time.perf_counter()
        run.backward_batch((x, y), loss_fn, "mean")  # the same batch at the size found
        torch.cuda.synchronize()
        split_s = time.perf_counter() - start
    finally:
        _no_limit()
    b = run._batcher
    results["a real out-of-memory error was recovered"] = b.retries >= 1 and b.size < len(x)
    manual = _split_by_hand(args, x, y, b.size or len(x))
    rel = ((grad - manual).norm() / manual.norm()).item()
    results[f"gradients match the same split done by hand (relative error {rel:.1e})"] = rel < 1e-5
    rounding = ((manual - ref_grad).norm() / ref_grad.norm()).item()
    whole_rel = ((grad - ref_grad).norm() / ref_grad.norm()).item()
    results[
        f"gradients match the whole batch (relative error {whole_rel:.1e}; "
        f"plain PyTorch split: {rounding:.1e})"
    ] = whole_rel < max(1e-4, 2 * rounding)
    results[f"the failed attempts' memory was freed ({extra / MB:.1f} MB more than before)"] = (
        extra < 4 * MB
    )
    print(
        f"[verify] batch {len(x)}: {b.retries} retries to {b.size} samples per pass; "
        f"recovered step {recovered_s:.2f} s, the same batch split without errors {split_s:.2f} s"
    )
    return results


def _train(run, model, opt, x, y, steps, batch_size, loss_fn_of):
    losses = []
    loss_fn = loss_fn_of(model)
    for i in range(run.state.step, steps):
        s = (i * batch_size) % len(x)
        batch = (x[s : s + batch_size].cuda(), y[s : s + batch_size].cuda())
        losses.append(run.backward_batch(batch, loss_fn, "mean").item())
        run.step()
        if run.should_stop:
            break
    return losses


def _loss_fn_of(model):
    return lambda b: nn.functional.cross_entropy(model(b[0]), b[1])


def check_training(args, folder):
    """Mixed-precision training with splits ends near an unsplit run; several recoveries in
    one run (a second, tighter limit halfway)."""
    results = {}
    x, y = _data(args.batch_size * 8, args.dim, seed=1)
    final = {}
    for name in ("unsplit", "split"):
        run = _new_run(os.path.join(folder, f"t_{name}"), resume=False)
        model = _model(args.dim, args.hidden)
        model, opt = run.prepare(model, torch.optim.SGD(model.parameters(), lr=0.05))
        if name == "split":
            xb, yb = x[: args.batch_size].cuda(), y[: args.batch_size].cuda()
            limit, _, _ = _limit_between(model, xb, yb, run.hw.precision)
            del xb, yb
            _set_limit(limit)
        try:
            half = args.steps // 2
            losses = _train(run, model, opt, x, y, half, args.batch_size, _loss_fn_of)
            if name == "split":  # a tighter limit, so the size found must be halved again
                size = run._batcher.size or args.batch_size
                _no_limit()
                xb, yb = x[: args.batch_size].cuda(), y[: args.batch_size].cuda()
                tighter, _, _ = _limit_between(model, xb[:size], yb[:size], run.hw.precision)
                del xb, yb
                _set_limit(tighter)
            losses += _train(run, model, opt, x, y, args.steps, args.batch_size, _loss_fn_of)
        finally:
            _no_limit()
        final[name] = sum(losses[-5:]) / 5
        if name == "split":
            results[f"several recoveries in one run ({run._batcher.retries} retries)"] = (
                run._batcher.retries >= 2
            )
    gap = abs(final["split"] - final["unsplit"])
    print(
        f"[verify] final loss (mean of last 5): unsplit {final['unsplit']:.4f}, "
        f"split {final['split']:.4f}"
    )
    results[f"{run.hw.precision} training: final loss gap {gap:.4f} (limit 0.05)"] = gap < 0.05
    return results


def check_budget_resume(args, folder):
    """A budget stop saves the micro-batch size; a new Run starts at it and needs no retry."""
    results = {}
    ck = os.path.join(folder, "r")
    x, y = _data(args.batch_size * 4, args.dim, seed=2)
    xb, yb = x[: args.batch_size].cuda(), y[: args.batch_size].cuda()
    run = _new_run(ck, resume=False)
    model = _model(args.dim, args.hidden)
    model, opt = run.prepare(model, torch.optim.SGD(model.parameters(), lr=0.05))
    limit, _, _ = _limit_between(model, xb, yb, run.hw.precision)
    del xb, yb
    stop_at = 3
    run.budget.safety_margin_seconds = 0
    nearly_out = run.budget.nearly_out
    state = run.state
    run.budget.nearly_out = lambda: state.step >= stop_at or nearly_out()
    _set_limit(limit)
    try:
        _train(run, model, opt, x, y, 10, args.batch_size, _loss_fn_of)
        saved_size = run._batcher.size
        stopped, stop_step = run.should_stop, run.state.step
        del run, model, opt  # free the first run's GPU memory before the second starts
        gc.collect()
        torch.cuda.empty_cache()
        run2 = _new_run(ck)
        model2 = _model(args.dim, args.hidden)
        model2, opt2 = run2.prepare(model2, torch.optim.SGD(model2.parameters(), lr=0.05))
        start_size = run2._batcher.size
        _train(run2, model2, opt2, x, y, 10, args.batch_size, _loss_fn_of)
    finally:
        _no_limit()
    results[f"budget stop at step {stop_step} (asked {stop_at})"] = stopped and stop_step == stop_at
    results[f"resume starts at the saved size ({start_size}, saved {saved_size})"] = (
        saved_size is not None and start_size == saved_size
    )
    results[f"no retry after the resume ({run2._batcher.retries})"] = run2._batcher.retries == 0
    results[f"training finished after the resume (step {run2.state.step})"] = run2.state.step == 10
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--checkpoint-dir", help="keep checkpoints here (default: a temp dir)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("[verify] needs a CUDA GPU: out-of-memory errors can't happen on CPU")
    hw = efficio.detect_hardware()
    print(
        f"[verify] {hw.platform} / {hw.device} {hw.gpu_name} ({hw.precision}), "
        f"efficio {efficio.__version__}"
    )
    folder = args.checkpoint_dir or tempfile.mkdtemp(prefix="efficio_oom_")
    failed = 0
    try:
        for check in (check_recovery, check_training, check_budget_resume):
            for name, ok in check(args, folder).items():
                failed += not ok
                print(f"{'PASS' if ok else 'FAIL'}  {name}")
    finally:
        if not args.checkpoint_dir:
            shutil.rmtree(folder, ignore_errors=True)
    print("ALL PASSED" if not failed else f"{failed} FAILED")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
