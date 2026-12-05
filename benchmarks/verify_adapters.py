"""GPU check of the Hugging Face Trainer and Lightning adapters: budget stop mid-epoch, then
resume with a new callback, compared with an unbroken run. Prints PASS or FAIL per check.

    pip install "efficio[hf,lightning]"
    python benchmarks/verify_adapters.py                 # both adapters, on this machine
    python benchmarks/verify_adapters.py --only hf --quick

Across machines (e.g. stop on Kaggle, resume on Colab), with storage that both can reach:
    python benchmarks/verify_adapters.py --only hf --phase stop --storage hf://user/repo
    python benchmarks/verify_adapters.py --only hf --phase resume --storage hf://user/repo

The budget is made to run out after --stop-at optimizer steps by shrinking the real Budget,
so the stop goes through the same path as a real time limit. Mixed precision is on (fp16 on
a T4, bf16 on compute capability 8.0+), so the gradient scaler is saved and restored too.
"""

import argparse
import os
import shutil
import tempfile

import torch
from torch import nn

import efficio


def _data(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 32, generator=g)
    w = torch.randn(32, 4, generator=g)
    y = (x @ w).argmax(1)  # learnable labels
    return x, y


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(32, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU()
        )
        self.head = nn.Linear(256, 4)

    def logits(self, x):
        return self.head(self.net(x))


def _shrink_budget_at(cb, step):
    """At `step` optimizer steps, make the callback's real time budget run out."""

    def nearly_out(budget=cb.session.budget, original=type(cb.session.budget).nearly_out):
        if cb.state.step >= step:
            budget.safety_margin_seconds = 0
            budget.total_seconds = max(budget.elapsed() - 1.0, 1e-6)
        return original(budget)

    cb.session.budget.nearly_out = nearly_out


# ------------------------------------------------------------------ Hugging Face Trainer
def _hf_run(args, folder, stop_at=None):
    import transformers

    from efficio.adapters import HFTrainerCallback

    class Model(_Body):
        def forward(self, x, labels=None):
            out = self.logits(x)
            return {"loss": nn.functional.cross_entropy(out, labels), "logits": out}

    x, y = _data(args.n)
    data = [{"x": x[i], "labels": y[i]} for i in range(len(x))]
    hw = efficio.detect_hardware()
    cb = HFTrainerCallback(checkpoint_dir=folder, storage=args.storage, verbose=args.verbose)
    if stop_at:
        _shrink_budget_at(cb, stop_at)
    torch.manual_seed(1)
    model = Model()
    targs = transformers.TrainingArguments(
        output_dir=os.path.join(folder, "hf_out"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=1e-3,
        save_strategy="no",
        report_to=[],
        seed=0,
        disable_tqdm=True,
        logging_strategy="no",
        fp16=hw.precision == "fp16",
        bf16=hw.precision == "bf16",
        use_cpu=hw.device == "cpu",
    )
    trainer = transformers.Trainer(model=model, args=targs, train_dataset=data, callbacks=[cb])
    trainer.train(resume_from_checkpoint=cb.resume_from(trainer))
    loss = _loss(model, x, y)
    cb.report()
    return cb, model, loss, trainer.state.global_step


# ------------------------------------------------------------------ PyTorch Lightning
def _pl_run(args, folder, stop_at=None):
    import lightning.pytorch as pl

    from efficio.adapters import LightningCallback

    class Module(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.body = _Body()

        def training_step(self, batch, batch_idx):
            xb, yb = batch
            return nn.functional.cross_entropy(self.body.logits(xb), yb)

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=1e-3)

    x, y = _data(args.n)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=args.batch_size, shuffle=True
    )
    hw = efficio.detect_hardware()
    precision = {"fp16": "16-mixed", "bf16": "bf16-mixed"}.get(hw.precision, "32-true")
    cb = LightningCallback(checkpoint_dir=folder, storage=args.storage, verbose=args.verbose)
    if stop_at:
        _shrink_budget_at(cb, stop_at)
    torch.manual_seed(1)
    model = Module()
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        precision=precision,
        devices=1,
        callbacks=[cb],
        plugins=[cb.checkpoint_io],
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=folder,
    )
    trainer.fit(model, loader, ckpt_path=cb.resume_from(trainer, model))
    loss = _loss(model.body, x, y)
    cb.report()
    return cb, model, loss, trainer.global_step


def _loss(model, x, y):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model.logits(x.to(device)) if hasattr(model, "logits") else model(x.to(device))
        if isinstance(logits, dict):
            logits = logits["logits"]
        return float(nn.functional.cross_entropy(logits.float(), y.to(device)))


# ------------------------------------------------------------------ checks
def _verify(name, run, args):
    steps_per_epoch = -(-args.n // args.batch_size)
    total = steps_per_epoch * args.epochs
    stop_at = args.stop_at or steps_per_epoch + steps_per_epoch // 2 + 1  # mid-epoch 2
    root = args.checkpoint_dir or tempfile.mkdtemp(prefix=f"efficio_verify_{name}_")
    folder = os.path.join(root, name)
    checks = {}
    if args.phase in ("all", "stop"):
        if args.phase == "all":
            shutil.rmtree(folder, ignore_errors=True)
        stopped, *_ = run(args, folder, stop_at=stop_at)
        checks["stopped by the budget"] = stopped.should_stop
        checks[f"stopped at step {stop_at}"] = stopped.state.step == stop_at
        checks["final checkpoint written"] = stopped.ckpt.latest() is not None
        if args.storage:
            status = (stopped.session.final_upload or (None, None))[1]
            checks["final upload confirmed"] = status == "ok"
    if args.phase in ("all", "resume"):
        if args.phase == "resume" and not args.storage:
            checks["resume phase needs --storage or --checkpoint-dir"] = bool(args.checkpoint_dir)
        resumed, _, loss_resumed, steps = run(args, folder)
        checks[f"resumed from step {stop_at}"] = (
            resumed.resumed_from is not None and resumed.resumed_from[1] == stop_at
        )
        checks[f"finished at step {total}"] = steps == total
        unbroken_dir = os.path.join(root, f"{name}_unbroken")
        shutil.rmtree(unbroken_dir, ignore_errors=True)
        args_local = argparse.Namespace(**{**vars(args), "storage": None})
        _, _, loss_unbroken, _ = run(args_local, unbroken_dir)
        gap = abs(loss_resumed - loss_unbroken)
        print(
            f"[{name}] final loss: resumed {loss_resumed:.4f}, unbroken {loss_unbroken:.4f}, "
            f"gap {gap:.4f}"
        )
        checks["final loss within 0.05 of an unbroken run"] = gap <= 0.05
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("hf", "lightning"))
    parser.add_argument("--phase", choices=("all", "stop", "resume"), default="all")
    parser.add_argument("--storage", help='e.g. "hf://user/repo" or a Google Drive folder')
    parser.add_argument("--checkpoint-dir", help="keep checkpoints here (default: a temp dir)")
    parser.add_argument("--quick", action="store_true", help="small run (CPU smoke test)")
    parser.add_argument("--n", type=int, help="samples (default 8192, quick 512)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stop-at", type=int, help="optimizer step of the budget stop")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    args.n = args.n or (512 if args.quick else 8192)
    hw = efficio.detect_hardware()
    print(f"[verify] {hw.platform} / {hw.device} {hw.gpu_name} ({hw.precision})")
    runs = {"hf": _hf_run, "lightning": _pl_run}
    failed = 0
    for name, run in runs.items():
        if args.only and name != args.only:
            continue
        for check, ok in _verify(name, run, args).items():
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  [{name}] {check}")
    print("ALL PASSED" if not failed else f"{failed} FAILED")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
