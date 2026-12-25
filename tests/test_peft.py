"""LoRA fine-tuning with peft, on CPU with a tiny GPT-2 built from a config (no download).
The peft tests skip when peft or transformers is not installed."""

import os

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

import efficio  # noqa: E402
from efficio.checkpoint import CheckpointManager  # noqa: E402
from efficio.interfaces import HardwareInfo  # noqa: E402

N, SEQ, VOCAB, BATCH = 48, 16, 100, 8  # 6 steps per epoch


@pytest.fixture
def cpu_only(monkeypatch):
    import efficio.run as run_module

    monkeypatch.setattr(run_module, "detect_hardware", lambda: HardwareInfo("local", "cpu"))


def _lora_model():
    """A tiny GPT-2 (tied embedding and output layer, like the real one) with LoRA on the
    attention, dropout on, so a resume has random draws to get right."""
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    cfg = transformers.GPT2Config(
        n_layer=2, n_embd=32, n_head=2, vocab_size=VOCAB, n_positions=SEQ, resid_pdrop=0.1
    )
    torch.manual_seed(0)
    base = transformers.GPT2LMHeadModel(cfg)
    lora = peft.LoraConfig(r=4, target_modules=["c_attn"], lora_dropout=0.1, task_type="CAUSAL_LM")
    return peft.get_peft_model(base, lora)


def _tokens():
    return torch.randint(0, VOCAB, (N, SEQ), generator=torch.Generator().manual_seed(1))


def _run(folder, stop_at=None, epochs=2, **run_args):
    model = _lora_model()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    run = efficio.Run(
        checkpoint_dir=str(folder), verbose=False, optimize_data=False, async_save=False, **run_args
    )
    model, opt = run.prepare(model, opt)
    if stop_at is not None:
        state = run.state
        run.budget.nearly_out = lambda: state.step >= stop_at
    loader = torch.utils.data.DataLoader(
        _tokens(), batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(2)
    )
    for ids in run.loop(loader, epochs=epochs):
        with run.autocast():
            loss = model(input_ids=ids, labels=ids).loss
        run.backward(loss)
        run.step()
    return run, model


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


def test_lora_with_run_saves_only_the_adapter_and_resumes_exactly(tmp_path, cpu_only):
    _, unbroken = _run(tmp_path / "a")
    run, _ = _run(tmp_path / "b", stop_at=4)  # stops in the middle of epoch 1
    assert run.should_stop and run.state.step == 4
    payload = CheckpointManager(str(tmp_path / "b")).read()
    assert payload["meta"]["trainable_only"]
    assert payload["model"] and all("lora_" in k for k in payload["model"])
    frozen = payload["meta"]["frozen"]
    assert any(k.endswith("lm_head.weight") for k in frozen)  # tied to the embedding
    resumed_run, resumed = _run(tmp_path / "b")
    assert resumed_run._resumed_from == (0, 4) and resumed_run.state.step == 12
    _same_weights(unbroken, resumed)


def test_lora_adapter_can_be_exported_with_save_pretrained(tmp_path, cpu_only):
    _, model = _run(tmp_path / "ck", epochs=1)
    model.save_pretrained(str(tmp_path / "adapter"))  # the model run.prepare() returned
    files = os.listdir(tmp_path / "adapter")
    assert "adapter_config.json" in files
    assert any(f.startswith("adapter_model") for f in files)


def _hf_run(tmp_path, folder, stop_at=None):
    transformers = pytest.importorskip("transformers")
    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(checkpoint_dir=str(folder), verbose=False)
    if stop_at is not None:
        cb.session.budget.nearly_out = lambda: cb.state.step >= stop_at
    model = _lora_model()
    data = [{"input_ids": t, "labels": t} for t in _tokens()]
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"),
        num_train_epochs=2,
        per_device_train_batch_size=BATCH,
        learning_rate=1e-2,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
        disable_tqdm=True,
        logging_strategy="no",
    )
    trainer = transformers.Trainer(model=model, args=args, train_dataset=data, callbacks=[cb])
    trainer.train(resume_from_checkpoint=cb.resume_from(trainer))
    return cb, model


def test_lora_with_the_hf_trainer_callback_stops_and_resumes(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    _, unbroken = _hf_run(tmp_path, tmp_path / "a")
    cb1, _ = _hf_run(tmp_path, tmp_path / "b", stop_at=4)
    assert cb1.should_stop and cb1.state.step == 4
    payload = CheckpointManager(str(tmp_path / "b")).read()
    assert payload["model"] and all("lora_" in k for k in payload["model"])
    cb2, resumed = _hf_run(tmp_path, tmp_path / "b")
    assert cb2.resumed_from[1] == 4 and cb2.state.step == 12
    if int(transformers.__version__.split(".")[0]) >= 5:  # 4.x's own resume isn't exact
        _same_weights(unbroken, resumed)


# ---------------------------------------------------------------- placed / quantized models
class Params4bit(nn.Parameter):
    """Stands in for bitsandbytes' 4-bit weight class; Efficio matches it by name only."""


def test_prepare_leaves_a_quantized_or_device_mapped_model_where_it_is(tmp_path, cpu_only):
    from efficio.run import _already_placed

    quantized = nn.Linear(4, 4)
    quantized.weight = Params4bit(quantized.weight.data, requires_grad=False)
    mapped = nn.Linear(4, 4)
    mapped.hf_device_map = {"": 0}
    assert "bitsandbytes" in _already_placed(quantized)
    assert "device_map" in _already_placed(mapped)
    assert _already_placed(nn.Linear(4, 4)) is None

    def refuse(*args, **kwargs):
        raise ValueError("`.to` is not supported for 4-bit or 8-bit bitsandbytes models")

    quantized.to = refuse
    run = efficio.Run(checkpoint_dir=str(tmp_path), verbose=False)
    model, _ = run.prepare(quantized, torch.optim.SGD([quantized.bias], lr=0.1))
    assert model is quantized
