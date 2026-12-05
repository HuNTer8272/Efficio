"""The Hugging Face Trainer and Lightning adapters, on CPU with tiny models. Skipped when
transformers / lightning are not installed (pip install "efficio[hf,lightning]")."""

import os

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from efficio.adapters._base import unwrap_model, unwrap_optimizer  # noqa: E402
from efficio.checkpoint import CheckpointManager  # noqa: E402


def _budget_stop_at(cb, step):
    """Make the callback's time budget run out once `step` optimizer steps are done."""
    cb.session.budget.nearly_out = lambda: cb.state.step >= step


def _files(folder):
    return sorted(f for f in os.listdir(folder) if f.startswith("ckpt_step"))


def test_unwrap_helpers():
    model = nn.Linear(2, 2)
    assert unwrap_model(nn.DataParallel(model)) is model
    assert unwrap_model(model) is model

    class HasModule(nn.Module):  # a user model with a child named "module" stays as is
        def __init__(self):
            super().__init__()
            self.module = nn.Linear(2, 2)

    m = HasModule()
    assert unwrap_model(m) is m
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    assert unwrap_optimizer(opt) is opt


# ---------------------------------------------------------------- Hugging Face Trainer
class _HFModel(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6, width), nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Linear(width, 3)

    def forward(self, x, labels=None):
        logits = self.head(self.body(x))
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}


def _hf_data(n=40):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 6, generator=g)
    y = torch.randint(0, 3, (n,), generator=g)
    return [{"x": x[i], "labels": y[i]} for i in range(n)]


def _hf_trainer(tmp_path, cb, model, epochs=3, **args):
    transformers = pytest.importorskip("transformers")
    targs = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        learning_rate=0.05,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        seed=0,
        disable_tqdm=True,
        logging_strategy="no",
        **args,
    )
    return transformers.Trainer(model=model, args=targs, train_dataset=_hf_data(), callbacks=[cb])


def _hf_run(tmp_path, folder, stop_at=None, model_fn=_HFModel, **cb_args):
    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(checkpoint_dir=str(folder), verbose=False, **cb_args)
    if stop_at is not None:
        _budget_stop_at(cb, stop_at)
    torch.manual_seed(1)
    model = model_fn()
    trainer = _hf_trainer(tmp_path, cb, model)
    trainer.train(resume_from_checkpoint=cb.resume_from(trainer))
    return cb, model


def test_hf_budget_stop_and_resume_match_an_unbroken_run(tmp_path):
    pytest.importorskip("transformers")
    _, unbroken = _hf_run(tmp_path, tmp_path / "a")  # 3 epochs x 10 steps
    cb1, _ = _hf_run(tmp_path, tmp_path / "b", stop_at=13)  # stops mid-epoch 2
    assert cb1.should_stop and cb1.state.step == 13
    assert _files(tmp_path / "b")[-1] == "ckpt_step000000013.pt"
    cb2, resumed = _hf_run(tmp_path, tmp_path / "b")
    assert cb2.resumed_from == (1, 13)
    assert cb2.state.step == 30 and cb2.session.stop_reason == "finished"
    assert not os.path.exists(tmp_path / "b" / "hf_resume")  # the temporary folder is gone
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        return  # transformers 4.x's own resume is not bit-identical either
    for a, b in zip(unbroken.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)  # same data order, dropout and optimizer state


def test_hf_light_and_trainable_only_resume(tmp_path):
    pytest.importorskip("transformers")

    def frozen_model():
        m = _HFModel()
        m.body.requires_grad_(False)
        return m

    run = dict(model_fn=frozen_model, checkpoint_mode="light")
    cb1, _ = _hf_run(tmp_path, tmp_path / "c", stop_at=7, **run)
    payload = CheckpointManager(str(tmp_path / "c")).read()
    assert payload["meta"]["mode"] == "light" and payload["meta"]["trainable_only"]
    assert all(k.startswith("head.") for k in payload["model"])
    cb2, _ = _hf_run(tmp_path, tmp_path / "c", **run)
    assert cb2.resumed_from[1] == 7 and cb2.state.step == 30


def test_hf_other_run_is_not_resumed(tmp_path, capsys):
    pytest.importorskip("transformers")
    _hf_run(tmp_path, tmp_path / "d", stop_at=5)
    cb, _ = _hf_run(tmp_path, tmp_path / "d", model_fn=lambda: _HFModel(width=16))
    assert cb.resumed_from is None and cb.state.step == 30
    assert "different run" in capsys.readouterr().out


def test_hf_resume_from_is_required(tmp_path):
    pytest.importorskip("transformers")
    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(checkpoint_dir=str(tmp_path / "e"), verbose=False)
    trainer = _hf_trainer(tmp_path, cb, _HFModel())
    with pytest.raises(RuntimeError, match="resume_from"):
        trainer.train()


def test_hf_warns_about_its_own_checkpointing(tmp_path, capsys):
    pytest.importorskip("transformers")
    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(checkpoint_dir=str(tmp_path / "f"), verbose=False)
    _hf_trainer(tmp_path, cb, _HFModel(), epochs=1).args.save_strategy  # noqa: B018
    cb._check_settings(type("A", (), {"save_strategy": "steps"})())
    assert 'save_strategy="no"' in capsys.readouterr().out


def test_hf_rng_file_keeps_gpu_0_only():
    pytest.importorskip("transformers")
    from efficio.adapters.hf_trainer import _trainer_rng_state
    from efficio.checkpoint.manager import _rng_state

    rng = _rng_state()
    rng["cuda"] = [torch.zeros(8, dtype=torch.uint8), torch.ones(8, dtype=torch.uint8)]
    out = _trainer_rng_state(rng)  # saved on 2 GPUs, the Trainer restores one
    assert torch.equal(out["cuda"], rng["cuda"][0])
    assert set(out) == {"python", "numpy", "cpu", "cuda"}


def test_more_than_one_process_is_refused(tmp_path):
    pytest.importorskip("transformers")
    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(checkpoint_dir=str(tmp_path / "g"), verbose=False)
    with pytest.raises(RuntimeError, match="one training process"):
        cb._check_single_process(2)


# ---------------------------------------------------------------- PyTorch Lightning
def _pl_module(width=8, freeze=False):
    pl = pytest.importorskip("lightning.pytorch")

    class Module(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(6, width), nn.ReLU(), nn.Dropout(0.2))
            self.head = nn.Linear(width, 3)
            if freeze:
                self.body.requires_grad_(False)

        def training_step(self, batch, batch_idx):
            x, y = batch
            return nn.functional.cross_entropy(self.head(self.body(x)), y)

        def configure_optimizers(self):
            opt = torch.optim.AdamW([p for p in self.parameters() if p.requires_grad], lr=0.05)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.5)
            return [opt], [{"scheduler": sched, "interval": "step"}]

    return Module()


def _pl_loader():
    g = torch.Generator().manual_seed(0)
    data = torch.utils.data.TensorDataset(
        torch.randn(40, 6, generator=g), torch.randint(0, 3, (40,), generator=g)
    )
    return torch.utils.data.DataLoader(data, batch_size=4, shuffle=True)


def _pl_run(tmp_path, folder, stop_at=None, epochs=3, plugin=True, **cb_args):
    pl = pytest.importorskip("lightning.pytorch")
    from efficio.adapters import LightningCallback

    freeze = cb_args.pop("freeze", False)
    width = cb_args.pop("width", 8)
    cb = LightningCallback(checkpoint_dir=str(folder), verbose=False, **cb_args)
    if stop_at is not None:
        _budget_stop_at(cb, stop_at)
    torch.manual_seed(1)
    model = _pl_module(width, freeze)
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        callbacks=[cb],
        plugins=[cb.checkpoint_io] if plugin else [],
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(model, _pl_loader(), ckpt_path=cb.resume_from(trainer, model))
    return cb, model, trainer


def test_lightning_stop_at_epoch_end_and_resume_match_an_unbroken_run(tmp_path):
    pytest.importorskip("lightning.pytorch")
    _, unbroken, _ = _pl_run(tmp_path, tmp_path / "a")  # 3 epochs x 10 steps
    cb1, _, _ = _pl_run(tmp_path, tmp_path / "b", stop_at=10)  # last batch of epoch 1
    assert cb1.should_stop and cb1.state.step == 10
    cb2, resumed, trainer = _pl_run(tmp_path, tmp_path / "b")
    assert cb2.resumed_from == (0, 10)
    assert trainer.global_step == 30 and cb2.session.stop_reason == "finished"
    for a, b in zip(unbroken.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)  # weights, optimizer, scheduler and RNG continued exactly


def test_lightning_mid_epoch_stop_resumes_the_step_count(tmp_path):
    pytest.importorskip("lightning.pytorch")
    cb1, _, _ = _pl_run(tmp_path, tmp_path / "c", stop_at=13)
    assert cb1.state.step == 13
    cb2, _, trainer = _pl_run(tmp_path, tmp_path / "c")
    assert cb2.resumed_from[1] == 13 and trainer.global_step == 30


def test_lightning_smallest_trainable_only(tmp_path):
    pytest.importorskip("lightning.pytorch")
    run = dict(checkpoint_mode="smallest", freeze=True)
    _pl_run(tmp_path, tmp_path / "d", stop_at=10, **run)
    payload = CheckpointManager(str(tmp_path / "d")).read()
    assert payload["meta"]["mode"] == "smallest" and payload["meta"]["trainable_only"]
    assert all(k.startswith("head.") for k in payload["model"])
    assert "loops" in payload["extra"]["lightning"]
    cb2, _, trainer = _pl_run(tmp_path, tmp_path / "d", **run)
    assert cb2.resumed_from[1] == 10 and trainer.global_step == 30


def test_lightning_other_run_is_not_resumed(tmp_path, capsys):
    pytest.importorskip("lightning.pytorch")
    _pl_run(tmp_path, tmp_path / "e", stop_at=4)
    cb, _, trainer = _pl_run(tmp_path, tmp_path / "e", width=16)
    assert cb.resumed_from is None and trainer.global_step == 30
    assert "different run" in capsys.readouterr().out


def test_lightning_needs_the_plugin(tmp_path):
    pytest.importorskip("lightning.pytorch")
    with pytest.raises(RuntimeError, match="checkpoint_io"):
        _pl_run(tmp_path, tmp_path / "f", plugin=False)


def test_hf_shutdown_signal_saves_and_stops(tmp_path):
    pytest.importorskip("transformers")
    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(checkpoint_dir=str(tmp_path / "h"), verbose=False)

    def signal_at_step_5():  # the SIGTERM handler sets the flag during step 5
        cb.session.signal_received = cb.session.signal_received or cb.state.step >= 4
        return False

    cb.session.budget.nearly_out = signal_at_step_5
    trainer = _hf_trainer(tmp_path, cb, _HFModel())
    trainer.train(resume_from_checkpoint=cb.resume_from(trainer))
    assert cb.session.stop_reason == "shutdown signal" and cb.state.step == 5
    assert _files(tmp_path / "h")[-1] == "ckpt_step000000005.pt"


def test_hf_safety_margin_can_be_raised(tmp_path):
    pytest.importorskip("transformers")
    from efficio.adapters import HFTrainerCallback

    cb = HFTrainerCallback(budget="2h", checkpoint_dir=str(tmp_path / "m"), verbose=False)
    assert cb.budget is cb.session.budget and cb.budget.safety_margin_seconds == 600
    cb.budget.safety_margin_seconds = 7200  # more than the budget: stop after the first step
    trainer = _hf_trainer(tmp_path, cb, _HFModel())
    trainer.train(resume_from_checkpoint=cb.resume_from(trainer))
    assert cb.should_stop and cb.state.step == 1


def test_hf_train_again_after_a_crash_restores_the_sigterm_handler(tmp_path):
    pytest.importorskip("transformers")
    import signal

    from efficio.adapters import HFTrainerCallback

    class Crashes(_HFModel):
        calls = 0

        def forward(self, x, labels=None):
            Crashes.calls += 1
            if Crashes.calls == 3:
                raise RuntimeError("crash in step 3")
            return super().forward(x, labels)

    original = signal.getsignal(signal.SIGTERM)
    cb = HFTrainerCallback(checkpoint_dir=str(tmp_path / "c"), verbose=False)
    trainer = _hf_trainer(tmp_path, cb, Crashes())
    with pytest.raises(RuntimeError, match="crash in step 3"):
        trainer.train(resume_from_checkpoint=cb.resume_from(trainer))
    trainer.train(resume_from_checkpoint=cb.resume_from(trainer))  # the user tries again
    assert cb.session.stop_reason == "finished"
    assert signal.getsignal(signal.SIGTERM) is original


def test_lightning_sigterm_saves_before_fit_raises(tmp_path):
    pl = pytest.importorskip("lightning.pytorch")
    from lightning.pytorch.utilities.exceptions import SIGTERMException

    from efficio.adapters import LightningCallback

    cb = LightningCallback(checkpoint_dir=str(tmp_path / "s"), verbose=False)
    trainer = pl.Trainer(
        max_epochs=3,
        accelerator="cpu",
        callbacks=[cb],
        plugins=[cb.checkpoint_io],
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )

    def sigterm_at_step_5():  # Lightning's own handler, after Efficio's check of that batch
        if cb.state.step >= 5:
            trainer._signal_connector.received_sigterm = True
        return False

    cb.session.budget.nearly_out = sigterm_at_step_5
    model = _pl_module()
    with pytest.raises(SIGTERMException):
        trainer.fit(model, _pl_loader(), ckpt_path=cb.resume_from(trainer, model))
    assert cb.session.stop_reason == "shutdown signal"
    assert _files(tmp_path / "s")[-1] == "ckpt_step000000005.pt"
