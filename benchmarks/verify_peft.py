"""GPU check of LoRA / QLoRA fine-tuning with Efficio (Colab T4). Prints PASS or FAIL per check.

    pip install peft bitsandbytes "efficio[hf]"
    python benchmarks/verify_peft.py                  # Qwen/Qwen2.5-0.5B: LoRA, QLoRA, HF Trainer
    python benchmarks/verify_peft.py --only qlora
    python benchmarks/verify_peft.py --quick          # tiny random GPT-2, CPU smoke test

Three setups, each trained three times (unbroken; stopped by the time budget in the middle of
an epoch; resumed with a fresh model and a fresh Run or callback):
- lora:  fp16 base model, LoRA adapters, AdamW, efficio.Run (exact checkpoints)
- qlora: 4-bit base model (bitsandbytes nf4), LoRA, PagedAdamW8bit, efficio.Run in light mode
- hf:    fp16 base model, LoRA, the Hugging Face Trainer with HFTrainerCallback

For each it checks that only adapter tensors are saved, the stop and resume steps, and the
evaluation loss of the resumed run against the unbroken one. For lora and qlora it also times
two saves (the first computes the frozen-weight checks, the second reuses them) and measures
the GPU memory a save needs on top of training. The text is this repository's own docs, so
nothing but the model is downloaded (ungated, no Hugging Face token needed).
"""

import argparse
import glob
import os
import shutil
import tempfile
import time

import torch

import efficio
from efficio.checkpoint import CheckpointManager
from efficio.checkpoint import manager as cm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ data and models
def _blocks(args, tokenizer):
    """Fixed-length token blocks of the repository's docs (learnable text)."""
    if tokenizer is None:  # --quick: a repeating pattern a tiny model can learn
        g = torch.Generator().manual_seed(0)
        pattern = torch.randint(0, 100, (37,), generator=g)
        ids = pattern.repeat(args.n_blocks * args.seq // 37 + 2)
    else:
        files = [os.path.join(ROOT, "README.md")] + sorted(
            glob.glob(os.path.join(ROOT, "docs", "*.md"))
        )
        text = "\n\n".join(open(f, encoding="utf-8").read() for f in files)
        ids = torch.tensor(tokenizer(text)["input_ids"])
    n = min(args.n_blocks, len(ids) // args.seq)
    return ids[: n * args.seq].reshape(n, args.seq)


def _model(args, quant=False):
    import peft

    if args.quick:
        import transformers

        cfg = transformers.GPT2Config(
            n_layer=2, n_embd=64, n_head=2, vocab_size=100, n_positions=64
        )
        torch.manual_seed(0)
        base = transformers.GPT2LMHeadModel(cfg)
        targets = ["c_attn"]
    else:
        from transformers import AutoModelForCausalLM

        kwargs = {"dtype": torch.float16}
        if quant:
            from transformers import BitsAndBytesConfig

            kwargs.update(
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
                device_map={"": 0},
            )
        base = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        if quant:
            base = peft.prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    torch.manual_seed(1)  # the same LoRA initialization in every run
    cfg = peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=targets)
    return peft.get_peft_model(base, cfg)


def _optimizer(model, args, quant):
    params = [p for p in model.parameters() if p.requires_grad]
    if quant:
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(params, lr=args.lr)
    return torch.optim.AdamW(params, lr=args.lr)


def _shrink_budget_at(budget, get_step, step):
    """At `step` optimizer steps, make the real time budget run out, so the stop goes
    through the same path as a real time limit."""
    original = type(budget).nearly_out

    def nearly_out():
        if get_step() >= step:
            budget.safety_margin_seconds = 0
            budget.total_seconds = max(budget.elapsed() - 1.0, 1e-6)
        return original(budget)

    budget.nearly_out = nearly_out


@torch.no_grad()
def _eval_loss(model, blocks, device):
    model.eval()
    ids = blocks[: min(8, len(blocks))].to(device)
    with torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        loss = model(input_ids=ids, labels=ids).loss.float().item()
    model.train()
    return loss


def _lora_tensors(model):
    return {k: v.detach().float().cpu() for k, v in model.state_dict().items() if "lora_" in k}


# ------------------------------------------------------------------ efficio.Run
def _run(args, blocks, folder, quant, stop_at=None):
    model = _model(args, quant)
    opt = _optimizer(model, args, quant)
    run = efficio.Run(
        checkpoint_dir=folder,
        budget="2h",
        checkpoint_mode="light" if quant else "exact",
        async_save=False,
        verbose=args.verbose,
    )
    model, opt = run.prepare(model, opt)
    if stop_at is not None:
        _shrink_budget_at(run.budget, lambda: run.state.step, stop_at)
    gen = torch.Generator().manual_seed(0)
    loader = torch.utils.data.DataLoader(
        blocks, batch_size=args.batch_size, shuffle=True, generator=gen
    )
    for ids in run.loop(loader, epochs=args.epochs):
        with run.autocast():
            loss = model(input_ids=ids, labels=ids).loss
        run.backward(loss)
        run.step()
    return run, model


def _save_cost(run):
    """Seconds of a save without and with the cached frozen-weight checks, and the extra GPU
    memory one save needs (MB)."""
    cuda = torch.cuda.is_available()
    cm._TOTALS.clear()  # as in the first save of a run
    if cuda:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    run.save()
    first = time.perf_counter() - t
    extra_mb = (torch.cuda.max_memory_allocated() - base) / 2**20 if cuda else 0.0
    t = time.perf_counter()
    run.save()
    second = time.perf_counter() - t
    return first, second, extra_mb


def _largest_frozen_mb(model):
    """float64 copy of the largest frozen tensor: what a one-pass sum would have allocated."""
    sizes = [p.numel() for p in model.parameters() if not p.requires_grad]
    return max(sizes, default=0) * 8 / 2**20


def check_run(args, blocks, quant, report):
    name = "qlora" if quant else "lora"
    work = tempfile.mkdtemp(prefix=f"efficio_peft_{name}_")
    try:
        steps = args.epochs * (len(blocks) // args.batch_size + (len(blocks) % args.batch_size > 0))
        stop_at = steps // 2 + 1
        run_a, model_a = _run(args, blocks, os.path.join(work, "a"), quant)
        device = run_a.device
        loss_a = _eval_loss(model_a, blocks, device)
        lora_a = _lora_tensors(model_a)
        first, second, extra_mb = _save_cost(run_a)
        full_mb = sum(v.numel() * v.element_size() for v in model_a.state_dict().values()) / 2**20
        one_pass_mb = _largest_frozen_mb(model_a)
        if quant:
            from efficio.run import _already_placed

            report(
                name,
                "4-bit model left where it is (not moved by prepare)",
                bool(_already_placed(model_a)),
            )
        del run_a, model_a
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        run_b, _ = _run(args, blocks, os.path.join(work, "b"), quant, stop_at=stop_at)
        report(
            name,
            f"budget stop at step {run_b.state.step} (asked {stop_at})",
            run_b.should_stop and run_b.state.step == stop_at,
        )
        del run_b
        payload = CheckpointManager(os.path.join(work, "b")).read()
        keys = list(payload["model"])
        ck_mb = os.path.getsize(payload["path"]) / 2**20
        report(
            name,
            f"only adapter tensors saved ({len(keys)} tensors)",
            bool(keys) and all("lora_" in k for k in keys),
        )
        print(
            f"[verify] {name}: checkpoint {ck_mb:.1f} MB, "
            f"full model state {full_mb:.0f} MB ({full_mb / ck_mb:.0f}x)"
        )
        if not args.quick:  # a tiny model's file is mostly pickle overhead
            report(
                name,
                f"checkpoint under 5% of the full model state ({ck_mb:.1f} of {full_mb:.0f} MB)",
                ck_mb < 0.05 * full_mb,
            )

        run_c, model_c = _run(args, blocks, os.path.join(work, "b"), quant)
        report(
            name,
            f"resumed and finished at step {run_c.state.step} of {steps}",
            run_c._resumed_from is not None and run_c.state.step == steps,
        )
        loss_c = _eval_loss(model_c, blocks, run_c.device)
        diff = max((lora_a[k] - v).abs().max().item() for k, v in _lora_tensors(model_c).items())
        print(
            f"[verify] {name}: eval loss unbroken {loss_a:.4f}, resumed {loss_c:.4f}; "
            f"largest LoRA weight difference {diff:.2e}"
        )
        report(
            name,
            f"resumed eval loss within 0.05 of the unbroken run (gap {abs(loss_a - loss_c):.4f})",
            abs(loss_a - loss_c) < 0.05,
        )
        print(
            f"[verify] {name}: save {first:.2f} s with the frozen-weight checks, "
            f"{second:.2f} s reusing them; extra GPU memory {extra_mb:.0f} MB "
            f"(a one-pass float64 sum would need {one_pass_mb:.0f} MB)"
        )
        if torch.cuda.is_available():
            report(
                name,
                f"a save needs under 256 MB of extra GPU memory ({extra_mb:.0f} MB)",
                extra_mb < 256,
            )
        del run_c, model_c
    finally:
        shutil.rmtree(work, ignore_errors=True)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


# ------------------------------------------------------------------ Hugging Face Trainer
def _hf(args, blocks, folder, stop_at=None):
    import transformers

    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(checkpoint_dir=folder, budget="2h", verbose=args.verbose)
    if stop_at is not None:
        _shrink_budget_at(cb.session.budget, lambda: cb.state.step, stop_at)
    model = _model(args)
    cuda = torch.cuda.is_available()
    targs = transformers.TrainingArguments(
        output_dir=os.path.join(folder, "out"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        fp16=cuda,
        use_cpu=not cuda,
        save_strategy="no",
        report_to=[],
        seed=0,
        disable_tqdm=True,
        logging_strategy="no",
    )
    data = [{"input_ids": b, "labels": b} for b in blocks]
    trainer = transformers.Trainer(model=model, args=targs, train_dataset=data, callbacks=[cb])
    trainer.train(resume_from_checkpoint=cb.resume_from(trainer))
    return cb, model


def check_hf(args, blocks, report):
    work = tempfile.mkdtemp(prefix="efficio_peft_hf_")
    try:
        steps = args.epochs * (len(blocks) // args.batch_size + (len(blocks) % args.batch_size > 0))
        stop_at = steps // 2 + 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _, model_a = _hf(args, blocks, os.path.join(work, "a"))
        loss_a = _eval_loss(model_a, blocks, device)
        del model_a
        cb_b, _ = _hf(args, blocks, os.path.join(work, "b"), stop_at=stop_at)
        report(
            "hf",
            f"budget stop at step {cb_b.state.step} (asked {stop_at})",
            cb_b.should_stop and cb_b.state.step == stop_at,
        )
        keys = list(CheckpointManager(os.path.join(work, "b")).read()["model"])
        report(
            "hf",
            f"only adapter tensors saved ({len(keys)} tensors)",
            bool(keys) and all("lora_" in k for k in keys),
        )
        cb_c, model_c = _hf(args, blocks, os.path.join(work, "b"))
        report(
            "hf",
            f"resumed and finished at step {cb_c.state.step} of {steps}",
            cb_c.resumed_from is not None and cb_c.state.step == steps,
        )
        loss_c = _eval_loss(model_c, blocks, device)
        print(f"[verify] hf: eval loss unbroken {loss_a:.4f}, resumed {loss_c:.4f}")
        report(
            "hf",
            f"resumed eval loss within 0.05 of the unbroken run (gap {abs(loss_a - loss_c):.4f})",
            abs(loss_a - loss_c) < 0.05,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("lora", "qlora", "hf"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="an ungated causal LM")
    parser.add_argument("--quick", action="store_true", help="tiny random GPT-2 (CPU smoke test)")
    parser.add_argument("--n-blocks", type=int, default=96)
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.seq, args.n_blocks, args.lr = 32, 48, 1e-2

    import peft
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    print(
        f"[verify] efficio {efficio.__version__}, peft {peft.__version__}, "
        f"transformers {transformers.__version__}, {gpu}"
    )
    tokenizer = None
    if not args.quick:
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    blocks = _blocks(args, tokenizer)
    print(
        f"[verify] {'tiny GPT-2' if args.quick else args.model}: {len(blocks)} blocks of "
        f"{args.seq} tokens, batch {args.batch_size}, {args.epochs} epochs"
    )

    results = []

    def report(name, check, ok):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  [{name}] {check}")

    todo = [args.only] if args.only else ["lora", "qlora", "hf"]
    if "qlora" in todo and (args.quick or not torch.cuda.is_available()):
        print("[verify] qlora skipped: 4-bit bitsandbytes needs a CUDA GPU")
        todo.remove("qlora")
    for name in todo:
        if name == "hf":
            check_hf(args, blocks, report)
        else:
            check_run(args, blocks, name == "qlora", report)
    failed = results.count(False)
    print("ALL PASSED" if not failed else f"{failed} FAILED")


if __name__ == "__main__":
    main()
