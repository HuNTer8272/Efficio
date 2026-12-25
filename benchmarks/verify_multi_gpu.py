"""GPU check of multi-GPU training (efficio.launch, DistributedDataParallel) on a machine with
two GPUs, such as Kaggle's 2x T4. Prints PASS or FAIL per check and the measured speed.

    python benchmarks/verify_multi_gpu.py
    python benchmarks/verify_multi_gpu.py --quick     # fewer samples and epochs

Every training run happens in started processes, so this process never uses CUDA itself
(launch() can't fork a process that has).
"""

import argparse
import json
import os
import shutil
import tempfile
import time

import torch
from torch import nn

import efficio
from efficio.speed import multigpu


def _start(fn, n, *args):
    """Run fn(*args) in n started processes (n=1: one process, not distributed)."""
    torch.multiprocessing.start_processes(
        multigpu._worker,
        args=(fn, args, {}, n, multigpu._free_port()),
        nprocs=n,
        join=True,
        start_method="fork",
    )


def _write(folder, name, data):
    with open(os.path.join(folder, name), "w") as f:
        json.dump(data, f)


def _read(folder, name):
    with open(os.path.join(folder, name)) as f:
        return json.load(f)


def _images(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    # learnable labels: each class has its own colour, mixed with noise
    colours = torch.randint(0, 256, (10, 1, 1, 3), generator=torch.Generator().manual_seed(99))
    noise = torch.randint(0, 256, (n, 32, 32, 3), generator=g)
    x = ((colours[y] + noise) // 2).to(torch.uint8)
    return x, y


def _small_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1, stride=2),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 10),
    )


def _resnet18():
    import torchvision

    model = torchvision.models.resnet18(num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


# ---------- run in the started processes ----------
def report_device(folder):
    rank = int(os.environ.get("RANK", 0))
    run = efficio.Run(checkpoint_dir=os.path.join(folder, "dev"), verbose=False, resume=False)
    _write(folder, f"device{rank}.json", {"device": str(run.device), "world": run.world_size})


def train(folder, tag, samples, epochs, stop_at=None):
    """Small CNN on synthetic images, fp16 on a T4, GPULoader; process 0 records the result."""
    rank = int(os.environ.get("RANK", 0))
    torch.manual_seed(0)
    x, y = _images(samples)
    run = efficio.Run(checkpoint_dir=os.path.join(folder, tag), verbose=rank == 0)
    model = _small_cnn()
    model, opt = run.prepare(model, torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9))
    if stop_at is not None and rank == run.world_size - 1:  # the last process runs out
        state = run.state
        run.budget.nearly_out = lambda: state.step >= stop_at
    loader = efficio.GPULoader.from_tensors(x, y, batch_size=256, shuffle=True, seed=1)
    losses = []
    for xb, yb in run.loop(loader, epochs=epochs):
        with run.autocast():
            loss = nn.functional.cross_entropy(model(xb), yb)
        run.backward(loss)
        run.step()
        losses.append(loss.item())
    _write(folder, f"{tag}_rank{rank}.json", {"step": run.state.step, "stopped": run.should_stop})
    if run.is_main:
        files = [f for f in os.listdir(os.path.join(folder, tag)) if f.endswith(".pt")]
        _write(
            folder,
            f"{tag}.json",
            {"step": run.state.step, "loss": sum(losses[-5:]) / 5, "files": len(files)},
        )


def speed(folder, tag, samples, epochs, data_parallel=False):
    """Epochs per hour of ResNet-18 (CIFAR stem) with GPULoader, fp16."""
    rank = int(os.environ.get("RANK", 0))
    torch.manual_seed(0)
    x, y = _images(samples)
    run = efficio.Run(checkpoint_dir=os.path.join(folder, tag), verbose=False, resume=False)
    model = _resnet18()
    if data_parallel:
        model = nn.DataParallel(model)
    model, opt = run.prepare(model, torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9))
    loader = efficio.GPULoader.from_tensors(x, y, batch_size=256, shuffle=True, seed=1)
    starts = []  # time at the first batch of each epoch; the final save is not timed
    for xb, yb in run.loop(loader, epochs=epochs):
        if run.state.batch_in_epoch == 1:
            torch.cuda.synchronize()
            starts.append(time.perf_counter())
        with run.autocast():
            loss = nn.functional.cross_entropy(model(xb), yb)
        run.backward(loss)
        run.step()
    if rank == 0:
        durations = [b - a for a, b in zip(starts, starts[1:])][1:]  # without the warm-up
        avg = sum(durations) / len(durations)
        _write(folder, f"{tag}.json", {"epoch_s": avg, "epochs_per_hour": 3600 / avg})


# ---------- checks ----------
def check_launch(folder):
    efficio.launch(report_device, folder)
    devices = [_read(folder, f"device{r}.json") for r in range(2)]
    ok = [d["device"] for d in devices] == ["cuda:0", "cuda:1"] and all(
        d["world"] == 2 for d in devices
    )
    return {f"launch() trains on both GPUs ({', '.join(d['device'] for d in devices)})": ok}


def check_training(folder, samples, epochs):
    results = {}
    _start(train, 1, folder, "one", samples, epochs)
    _start(train, 2, folder, "two", samples, epochs)
    one, two = _read(folder, "one.json"), _read(folder, "two.json")
    gap = abs(one["loss"] - two["loss"])
    print(
        f"[verify] final loss (mean of last 5): 1 GPU {one['loss']:.4f}, 2 GPUs {two['loss']:.4f}"
    )
    results[f"same number of steps ({one['step']} and {two['step']})"] = one["step"] == two["step"]
    results[f"2 GPUs train like 1: final loss gap {gap:.4f} (limit 0.05)"] = gap < 0.05

    stop_at = one["step"] // 2 + 1  # in the middle of an epoch
    _start(train, 2, folder, "stop", samples, epochs, stop_at)
    ranks = [_read(folder, f"stop_rank{r}.json") for r in range(2)]
    stopped = _read(folder, "stop.json")
    both = all(r["stopped"] and r["step"] == stop_at for r in ranks)
    results[f"both processes stopped at step {stop_at} (budget ran out in process 1 only)"] = both
    results[f"one checkpoint file, written by process 0 ({stopped['files']})"] = (
        stopped["files"] == 1
    )
    _start(train, 1, folder, "stop", samples, epochs)  # resume on one GPU
    resumed = _read(folder, "stop.json")
    gap = abs(resumed["loss"] - one["loss"])
    results[f"resumed on 1 GPU and finished at step {resumed['step']}"] = (
        resumed["step"] == one["step"]
    )
    results[f"resumed run: final loss gap {gap:.4f} to the unbroken 1-GPU run (limit 0.05)"] = (
        gap < 0.05
    )
    return results


def check_speed(folder, samples, epochs):
    results = {}
    _start(speed, 1, folder, "speed1", samples, epochs)
    _start(speed, 2, folder, "speed2", samples, epochs)
    _start(speed, 1, folder, "speed_dp", samples, epochs, True)
    one, two, dp = (_read(folder, f"{t}.json") for t in ("speed1", "speed2", "speed_dp"))
    for name, r in (("1 GPU", one), ("2 GPUs (DDP)", two), ("DataParallel", dp)):
        print(
            f"[verify] ResNet-18, GPULoader, {samples} images: {name}: {r['epoch_s']:.1f} s per "
            f"epoch, {r['epochs_per_hour']:.0f} epochs per hour, "
            f"{r['epochs_per_hour'] / one['epochs_per_hour']:.2f}x"
        )
    speedup = two["epochs_per_hour"] / one["epochs_per_hour"]
    results[f"2 GPUs faster than 1 ({speedup:.2f}x)"] = speedup > 1.0
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer samples and epochs")
    args = parser.parse_args()
    available = multigpu._gpu_count()
    print(f"[verify] efficio {efficio.__version__}, {available} GPU(s)")
    if available < 2:
        raise SystemExit("[verify] needs a machine with two GPUs (Kaggle: Accelerator GPU T4 x2)")
    samples, epochs = (4096, 3) if args.quick else (20000, 4)  # speed: epochs - 2 timed
    folder = tempfile.mkdtemp(prefix="efficio_multigpu_")
    failed = 0
    try:
        for check in (check_launch, check_training, check_speed):
            extra = () if check is check_launch else (samples, epochs)
            for name, ok in check(folder, *extra).items():
                failed += not ok
                print(f"{'PASS' if ok else 'FAIL'}  {name}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print("ALL PASSED" if not failed else f"{failed} FAILED")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
