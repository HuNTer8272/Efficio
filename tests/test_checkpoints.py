"""Checkpoint modes, trainable-only saving and background saves. CPU only."""

import hashlib
import os
import random
import threading

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import efficio  # noqa: E402
from efficio.checkpoint import manager as cm  # noqa: E402
from efficio.checkpoint.light import (  # noqa: E402
    decode_optimizer,
    dequantize_blockwise,
    encode_optimizer,
    quantize_blockwise,
)
from efficio.checkpoint.manager import CheckpointManager, CheckpointMismatchError  # noqa: E402
from efficio.interfaces import HardwareInfo, TrainState  # noqa: E402


@pytest.fixture
def cpu_only(monkeypatch):
    """Run-based tests check CPU behaviour on every machine, also on a GPU runner."""
    import efficio.run as run_module

    monkeypatch.setattr(run_module, "detect_hardware", lambda: HardwareInfo("local", "cpu"))


def _adam_model(width=256, steps=3):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        model(torch.randn(8, width)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    return model, opt


# ---------- 0.1.x compatibility ----------


def _save_like_0_1_1(path, model, opt, step=5):
    """The exact payload Efficio 0.1.1 wrote (format 1, no metadata)."""
    torch.save(
        {
            "efficio_version": 1,
            "mode": "exact",
            "train_state": TrainState(epoch=1, step=step, batch_in_epoch=2).to_dict(),
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": None,
            "scaler": None,
            "rng": cm._rng_state(),
            "extra": {"shuffle_seed": 3},
        },
        path,
    )


def test_checkpoint_from_0_1_x_loads_and_resumes(tmp_path, cpu_only):
    model, opt = _adam_model()
    _save_like_0_1_1(tmp_path / "ckpt_step000000005.pt", model, opt)
    fresh, fresh_opt = _adam_model(steps=0)
    run = efficio.Run(checkpoint_dir=str(tmp_path), verbose=False)
    fresh, fresh_opt = run.prepare(fresh, fresh_opt)
    assert run.state.step == 5 and run._resumed_from == (1, 2)
    assert run.ckpt.extra == {"shuffle_seed": 3} and run.ckpt.meta == {}
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)
    assert torch.equal(
        opt.state_dict()["state"][0]["exp_avg"], fresh_opt.state_dict()["state"][0]["exp_avg"]
    )


@pytest.mark.parametrize("saved_gpus,here", [(2, 1), (1, 2), (2, 2)])
def test_cuda_rng_restored_across_gpu_counts(monkeypatch, saved_gpus, here):
    """A checkpoint from Kaggle (2 GPUs) resumes on Colab (1 GPU) and the other way round."""
    restored = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: here)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda s, i: restored.append(i))
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": [torch.zeros(16, dtype=torch.uint8)] * saved_gpus,
    }
    cm._set_rng_state(state)
    assert restored == list(range(min(saved_gpus, here)))


def test_exact_mode_is_bit_identical_and_has_metadata(tmp_path):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path))
    path = mgr.save(TrainState(step=1), model, opt)
    meta = torch.load(path, weights_only=False)["meta"]
    assert meta["format_version"] == 3 and meta["mode"] == "exact"
    assert meta["trainable_only"] is False and meta["sizes"]["model_bytes"] > 0
    fresh, fresh_opt = _adam_model(steps=0)
    mgr.load(fresh, fresh_opt)
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)
    for k in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(opt.state_dict()["state"][0][k], fresh_opt.state_dict()["state"][0][k])


# ---------- 8-bit quantization ----------


@pytest.mark.parametrize("shape", [(1000,), (64, 300), (7,), (128,)])
def test_quantize_error_bound(shape):
    torch.manual_seed(1)
    t = torch.randn(shape) * torch.logspace(-3, 1, shape[-1])
    packed = quantize_blockwise(t)
    assert packed["q"].dtype == torch.int8 and packed["q"].numel() == t.numel()
    back = dequantize_blockwise(packed)
    assert back.shape == t.shape
    flat, err = t.reshape(-1), (back - t).abs().reshape(-1)
    for i in range(0, flat.numel(), packed["block"]):  # per-block bound
        block = flat[i : i + packed["block"]]
        assert err[i : i + packed["block"]].max() <= block.abs().max() / 254 + 1e-7


def test_quantize_zeros_and_constant_blocks():
    t = torch.zeros(300)
    t[200:] = 5.0
    assert torch.equal(dequantize_blockwise(quantize_blockwise(t)), t)


def test_adam_state_round_trip_is_close_and_safe():
    model, opt = _adam_model()
    sd = opt.state_dict()
    back = decode_optimizer(encode_optimizer(sd))
    for pid, st in sd["state"].items():
        m, v = st["exp_avg"], st["exp_avg_sq"]
        if m.numel() < 1024:  # small tensors are stored exactly
            assert torch.equal(back["state"][pid]["exp_avg"], m)
            continue
        m2, v2 = back["state"][pid]["exp_avg"], back["state"][pid]["exp_avg_sq"]
        assert torch.equal(back["state"][pid]["step"], st["step"])  # exact
        assert (v2 >= 0).all()
        assert (v2.sqrt() - v.sqrt()).abs().max() <= v.sqrt().max() / 100
        # The Adam update direction m / (sqrt(v) + eps) stays close and bounded
        eps = sd["param_groups"][0]["eps"]
        upd, upd2 = m / (v.sqrt() + eps), m2 / (v2.sqrt() + eps)
        assert (upd2 - upd).abs().max() <= upd.abs().max() / 50
        assert upd2.abs().max() <= upd.abs().max() * 1.05


# ---------- light mode ----------


def test_size_ratio_per_mode(tmp_path):
    model, opt = _adam_model(width=512)
    size = {}
    for mode in ("exact", "light", "smallest"):
        path = CheckpointManager(str(tmp_path / mode), mode=mode).save(
            TrainState(step=1), model, opt
        )
        size[mode] = os.path.getsize(path)
    light_ratio, smallest_ratio = size["exact"] / size["light"], size["exact"] / size["smallest"]
    assert 1.8 <= light_ratio < 2.5, f"light: {light_ratio:.2f}x smaller"  # about 2x
    assert smallest_ratio >= 2.5, f"smallest: {smallest_ratio:.2f}x smaller"  # about 3x


def test_light_resume_has_the_exact_weights(tmp_path):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path), mode="light")
    payload = torch.load(mgr.save(TrainState(step=1), model, opt), weights_only=False)
    assert payload["model"]["0.weight"].dtype == torch.float32  # no rounding
    assert payload["meta"]["mode"] == "light" and payload["meta"]["model_dtypes"] == {}
    fresh, fresh_opt = _adam_model(steps=0)
    mgr.load(fresh, fresh_opt)
    for a, b in zip(model.state_dict().values(), fresh.state_dict().values()):
        assert torch.equal(a, b)
    # only the optimizer state is approximate
    m, m2 = opt.state_dict()["state"][0]["exp_avg"], fresh_opt.state_dict()["state"][0]["exp_avg"]
    assert not torch.equal(m, m2) and torch.allclose(m, m2, atol=m.abs().max().item() / 50)


def test_any_mode_loads_any_checkpoint(tmp_path):
    model, opt = _adam_model()
    for written in ("exact", "light", "smallest"):
        path = CheckpointManager(str(tmp_path / written), mode=written).save(
            TrainState(step=2), model, opt
        )
        for current in ("exact", "light", "smallest"):
            fresh, fresh_opt = _adam_model(steps=0)
            reader = CheckpointManager(str(tmp_path / written), mode=current)
            assert reader.load(fresh, fresh_opt, path=path)["step"] == 2
            assert reader.meta["mode"] == written


def test_early_light_checkpoint_loads_as_smallest(tmp_path):
    """Format 2 (early 0.2.0 builds): "light" meant fp16 weights + 8-bit optimizer state."""
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path), mode="smallest")
    path = mgr.save(TrainState(step=4), model, opt)
    payload = torch.load(path, weights_only=False)
    payload["format_version"] = payload["meta"]["format_version"] = 2
    payload["mode"] = payload["meta"]["mode"] = "light"
    torch.save(payload, path)
    fresh, fresh_opt = _adam_model(steps=0)
    assert mgr.load(fresh, fresh_opt)["step"] == 4
    assert mgr.meta["mode"] == "smallest" and "format 2" in mgr.meta["written_as"]
    assert fresh[0].weight.dtype == torch.float32
    assert (fresh[0].weight - model[0].weight).abs().max() < 1e-3  # fp16 tolerance
    assert not torch.equal(fresh[0].weight, model[0].weight)


def _train(ckpt_dir, epochs, mode="exact", stop_after=None, **run_kwargs):
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(256, 64), torch.randint(0, 4, (256,)))
    loader = DataLoader(data, batch_size=32, shuffle=False)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    run = efficio.Run(
        checkpoint_dir=str(ckpt_dir),
        verbose=False,
        checkpoint_mode=mode,
        optimize_data=False,
        **run_kwargs,
    )
    model, opt = run.prepare(model, opt)
    for n, (x, y) in enumerate(run.loop(loader, epochs=epochs)):
        loss = nn.functional.cross_entropy(model(x), y)
        run.backward(loss)
        run.step()
        if stop_after is not None and n + 1 == stop_after:
            run.save()
            return run, model, loss.item()
    return run, model, loss.item()


@pytest.mark.parametrize("mode", ["light", "smallest"])
def test_compressed_modes_resume_close_with_same_step_count(tmp_path, cpu_only, mode):
    full, full_model, full_loss = _train(tmp_path / "full", epochs=3)
    _train(tmp_path / mode, epochs=3, mode=mode, stop_after=13)
    resumed, model, loss = _train(tmp_path / mode, epochs=3, mode=mode)
    assert resumed._resumed_from == (1, 5)
    assert resumed.state.step == full.state.step == 24
    diff = max(
        (a - b).abs().max().item() for a, b in zip(model.parameters(), full_model.parameters())
    )
    assert diff < 5e-3, diff
    assert abs(loss - full_loss) < 0.05


def test_smallest_stores_fp16_weights_and_upcasts_on_load(tmp_path):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path), mode="smallest")
    payload = torch.load(mgr.save(TrainState(step=1), model, opt), weights_only=False)
    assert payload["model"]["0.weight"].dtype == torch.float16
    fresh, fresh_opt = _adam_model(steps=0)
    mgr.load(fresh, fresh_opt)
    assert fresh[0].weight.dtype == torch.float32
    assert (fresh[0].weight - model[0].weight).abs().max() < 1e-3


# ---------- trainable-only ----------


def _frozen_backbone(seed=0):
    torch.manual_seed(seed)
    backbone = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256))
    model = nn.Sequential(backbone, nn.ReLU(), nn.Linear(256, 4))
    for p in backbone.parameters():
        p.requires_grad_(False)
    torch.manual_seed(1)
    nn.init.normal_(model[2].weight)  # same head init
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    return model, opt


def _step(model, opt, n=3):
    torch.manual_seed(2)
    for _ in range(n):
        model(torch.randn(8, 256)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()


def test_trainable_only_much_smaller_and_resumes(tmp_path):
    model, opt = _frozen_backbone()
    _step(model, opt)
    full = CheckpointManager(str(tmp_path / "full")).save(TrainState(step=3), model, opt)
    mgr = CheckpointManager(str(tmp_path / "head"), trainable_only=True)
    head = mgr.save(TrainState(step=3), model, opt)
    assert os.path.getsize(full) > 10 * os.path.getsize(head)  # 18x for this model
    meta = torch.load(head, weights_only=False)["meta"]
    assert meta["trainable_only"] and set(meta["frozen"]) == {
        "0.0.weight",
        "0.0.bias",
        "0.2.weight",
        "0.2.bias",
    }
    fresh, fresh_opt = _frozen_backbone()
    assert mgr.load(fresh, fresh_opt)["step"] == 3
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)


def test_signature_of_a_frozen_tensor_over_16_million_elements():
    """float32 linspace rounds the last index past the end from 2**24 + 4 elements on (a
    LLaMA embedding has 131M): the signature must not raise IndexError."""
    big = torch.zeros(2**24 + 4, dtype=torch.uint8)
    big[-1] = 7
    sig = cm.tensor_signature(big)
    assert sig["shape"] == [2**24 + 4] and sig["sum"] == 7
    # Tensors that worked before keep their signature, so old checkpoints still resume.
    small = torch.arange(10_000, dtype=torch.float32)
    idx = torch.linspace(0, 9_999, steps=cm._SIGNATURE_SAMPLE).long()
    before = hashlib.sha1(small[idx].numpy().view("uint8").tobytes()).hexdigest()
    assert cm.tensor_signature(small)["sample_sha1"] == before


def test_frozen_signature_totals_are_computed_once_and_redone_after_a_change(tmp_path, monkeypatch):
    model, opt = _frozen_backbone()
    calls = []
    real = cm._total
    monkeypatch.setattr(cm, "_total", lambda flat: calls.append(flat.numel()) or real(flat))
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    mgr.save(TrainState(step=1), model, opt)
    first = len(calls)
    assert first == 4  # the four frozen tensors
    mgr.save(TrainState(step=2), model, opt)
    assert len(calls) == first  # cached: no new pass over the frozen weights
    with torch.no_grad():
        model[0][0].weight.add_(1.0)  # an in-place change bumps the version counter
    mgr.save(TrainState(step=3), model, opt)
    assert len(calls) == first + 1


def test_frozen_weight_changed_in_place_is_refused_at_resume(tmp_path):
    model, opt = _frozen_backbone()
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    mgr.save(TrainState(step=1), model, opt)  # also caches the totals
    with torch.no_grad():
        model[0][0].bias.mul_(3.0)
    with pytest.raises(CheckpointMismatchError, match="0.0.bias"):
        mgr.load(model, opt)


def test_tied_frozen_weight_is_checked_under_both_names_and_not_saved(tmp_path):
    torch.manual_seed(0)
    emb = nn.Embedding(50, 16)
    head = nn.Linear(16, 50, bias=False)
    head.weight = emb.weight  # tied, as in GPT-2 / Qwen2.5-0.5B
    emb.weight.requires_grad_(False)
    model = nn.ModuleDict({"emb": emb, "adapter": nn.Linear(16, 16), "head": head})
    opt = torch.optim.SGD(model["adapter"].parameters(), lr=0.1)
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    path = mgr.save(TrainState(step=1), model, opt)
    ck = torch.load(path, weights_only=False)
    assert set(ck["model"]) == {"adapter.weight", "adapter.bias"}
    assert set(ck["meta"]["frozen"]) == {"emb.weight", "head.weight"}
    assert mgr.load(model, opt)["step"] == 1


class _FakeQuantLinear(nn.Module):
    """Stores extra quantization state next to its frozen weight in the state dict, the way
    bitsandbytes' 4-bit layers do ("weight.absmax", "weight.quant_map")."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randint(0, 255, (64,), dtype=torch.uint8), False)
        self.absmax = torch.rand(4)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "weight.absmax"] = self.absmax

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "weight.absmax" in state_dict:
            self.absmax = state_dict.pop(prefix + "weight.absmax")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def test_quantization_state_of_a_frozen_weight_is_checked_not_saved(tmp_path):
    model = nn.ModuleDict({"base": _FakeQuantLinear(), "lora": nn.Linear(4, 4)})
    opt = torch.optim.SGD(model["lora"].parameters(), lr=0.1)
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    path = mgr.save(TrainState(step=1), model, opt)
    ck = torch.load(path, weights_only=False)
    assert set(ck["model"]) == {"lora.weight", "lora.bias"}
    assert set(ck["meta"]["frozen"]) == {"base.weight", "base.weight.absmax"}
    assert mgr.load(model, opt)["step"] == 1
    model["base"].absmax = model["base"].absmax * 2  # another quantization of the base
    with pytest.raises(CheckpointMismatchError, match="base.weight.absmax"):
        mgr.load(model, opt)


class _CastsBiasLinear(nn.Linear):
    """Casts its frozen bias to the input dtype in place at the first forward pass, as
    bitsandbytes' 4-bit layers do (fp32 after loading, fp16 once training has started)."""

    def forward(self, x):
        if self.bias.dtype != x.dtype:
            self.bias.data = self.bias.data.to(x.dtype)
        return nn.functional.linear(x, self.weight.to(x.dtype), self.bias)


def _casting_model(seed=0):
    torch.manual_seed(seed)
    base = _CastsBiasLinear(8, 8)
    base.requires_grad_(False)
    model = nn.ModuleDict({"base": base, "lora": nn.Linear(8, 8)})
    return model, torch.optim.SGD(model["lora"].parameters(), lr=0.1)


def test_frozen_bias_cast_in_place_during_training_still_resumes(tmp_path):
    model, opt = _casting_model()
    model["base"](torch.randn(2, 8, dtype=torch.float64))  # bias: float32 -> float64
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    path = mgr.save(TrainState(step=1), model, opt)
    assert torch.load(path, weights_only=False)["meta"]["frozen"]["base.bias"]["dtype"] == "float64"
    fresh, fresh_opt = _casting_model()  # freshly loaded: bias still float32
    assert mgr.load(fresh, fresh_opt)["step"] == 1
    other, other_opt = _casting_model(seed=5)  # other weights are still refused
    with pytest.raises(CheckpointMismatchError, match="base"):
        mgr.load(other, other_opt)


def test_light_mode_keeps_an_8bit_optimizer_state_exact():
    """bitsandbytes' 8-bit Adam keeps uint8 moments plus float32 block scales (absmax):
    the scales must not be quantized a second time."""
    g = torch.Generator().manual_seed(0)
    bnb_like = {
        "step": torch.tensor(5.0),
        "state1": torch.randint(0, 255, (4096,), dtype=torch.uint8, generator=g),
        "state2": torch.randint(0, 255, (4096,), dtype=torch.uint8, generator=g),
        "absmax1": torch.rand(2048, generator=g),
        "absmax2": torch.rand(2048, generator=g),
        "qmap1": torch.rand(256, generator=g),
    }
    adam = {"step": torch.tensor(5.0), "exp_avg": torch.randn(4096, generator=g)}
    adam["exp_avg_sq"] = adam["exp_avg"] ** 2
    sd = {"state": {0: bnb_like, 1: adam}, "param_groups": [{"params": [0, 1], "eps": 1e-8}]}
    decoded = decode_optimizer(encode_optimizer(sd))
    for key, t in bnb_like.items():
        assert torch.equal(decoded["state"][0][key], t), key
    assert not torch.equal(decoded["state"][1]["exp_avg_sq"], adam["exp_avg_sq"])  # still 8-bit


def test_trainable_only_refuses_different_frozen_weights(tmp_path):
    model, opt = _frozen_backbone(seed=0)
    _step(model, opt)
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    mgr.save(TrainState(step=3), model, opt)
    other, other_opt = _frozen_backbone(seed=99)  # another "pretrained" model
    with pytest.raises(CheckpointMismatchError, match="frozen parameters"):
        mgr.load(other, other_opt)


def test_run_auto_trainable_only(tmp_path, cpu_only):
    model, opt = _frozen_backbone()
    run = efficio.Run(checkpoint_dir=str(tmp_path / "a"), verbose=False)
    run.prepare(model, opt)
    assert run.ckpt.trainable_only is True  # some params frozen
    plain, plain_opt = _adam_model(steps=0)
    run2 = efficio.Run(checkpoint_dir=str(tmp_path / "b"), verbose=False)
    run2.prepare(plain, plain_opt)
    assert run2.ckpt.trainable_only is False  # nothing frozen
    with pytest.raises(ValueError):
        efficio.Run(checkpoint_dir=str(tmp_path / "c"), save_trainable_only="yes")


# ---------- background saving ----------


def test_background_save_writes_the_same_file(tmp_path):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path), async_save=True)
    path = mgr.save(TrainState(step=7), model, opt, blocking=False)
    _step_plain(model, opt)  # training goes on while it writes
    mgr.wait()
    saved = torch.load(path, weights_only=False)
    assert mgr.stats["background_s"] > 0 and mgr.stats["last_bytes"] == os.path.getsize(path)
    assert saved["train_state"]["step"] == 7
    assert not torch.equal(saved["model"]["0.weight"], model[0].weight.detach())  # snapshot


def _step_plain(model, opt):
    model(torch.randn(8, model[0].in_features)).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()


def test_interrupted_background_write_keeps_latest_checkpoint(tmp_path, monkeypatch):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path), async_save=True)
    good = mgr.save(TrainState(step=1), model, opt)
    real_save = torch.save

    def crash_mid_write(obj, f, *args, **kwargs):
        with open(f, "wb") as fh:
            fh.write(b"half a checkpoint")  # partial file, then the "crash"
        raise OSError("disk full")

    monkeypatch.setattr(cm.torch, "save", crash_mid_write)
    mgr.save(TrainState(step=2), model, opt, blocking=False)
    with pytest.raises(RuntimeError, match="disk full"):
        mgr.wait()
    monkeypatch.setattr(cm.torch, "save", real_save)
    assert mgr.latest() == good
    assert not any(f.endswith(".tmp") for f in os.listdir(tmp_path))
    fresh, fresh_opt = _adam_model(steps=0)
    assert mgr.load(fresh, fresh_opt)["step"] == 1


def test_background_error_surfaces_at_next_step(tmp_path, cpu_only, monkeypatch):
    run = efficio.Run(checkpoint_dir=str(tmp_path), verbose=False)
    model, opt = _adam_model(steps=0)
    run.prepare(model, opt)

    def fail(obj, f, *args, **kwargs):
        raise OSError("quota exceeded")

    monkeypatch.setattr(cm.torch, "save", fail)
    run.save(blocking=False)
    run.ckpt._thread.join()
    run.backward(model(torch.randn(2, 256)).sum())
    with pytest.raises(RuntimeError, match="quota exceeded"):
        run.step()


def test_emergency_save_waits_for_pending_background_save(tmp_path, cpu_only, monkeypatch):
    run = efficio.Run(checkpoint_dir=str(tmp_path), verbose=False)
    model, opt = _adam_model(steps=0)
    run.prepare(model, opt)
    release, order = threading.Event(), []
    real_save = torch.save

    def slow_save(obj, f, *args, **kwargs):
        if obj["train_state"]["step"] == 1:
            release.wait(5)  # background write still running
        order.append(obj["train_state"]["step"])
        real_save(obj, f, *args, **kwargs)

    monkeypatch.setattr(cm.torch, "save", slow_save)
    run.state.step = 1
    run.save(blocking=False)
    assert run.ckpt.pending
    threading.Timer(0.3, release.set).start()
    run.state.step = 2
    run._signal_received = True  # SIGTERM -> emergency save
    run._maybe_save_or_stop()
    assert order == [1, 2] and not run.ckpt.pending
    assert run.ckpt.latest().endswith("ckpt_step000000002.pt")
    assert run.ckpt.stats["waited_s"] > 0


def test_report_shows_checkpoint_mode_size_and_time(tmp_path, cpu_only, capsys):
    run, _, _ = _train(tmp_path, epochs=1, mode="light")
    run.report()
    out = capsys.readouterr().out
    assert "checkpoint mode : light" in out and "last file" in out
    assert "save time" in out


@pytest.mark.parametrize("mode", ["exact", "light", "smallest"])
def test_trainable_only_and_background_save_in_every_mode(tmp_path, mode):
    model, opt = _frozen_backbone()
    _step(model, opt)
    mgr = CheckpointManager(str(tmp_path), mode=mode, trainable_only=True, async_save=True)
    path = mgr.save(TrainState(step=3), model, opt, blocking=False)
    mgr.wait()
    meta = torch.load(path, weights_only=False)["meta"]
    assert meta["mode"] == mode and meta["trainable_only"] and len(meta["frozen"]) == 4
    fresh, fresh_opt = _frozen_backbone()
    assert mgr.load(fresh, fresh_opt)["step"] == 3
    tol = 1e-3 if mode == "smallest" else 0.0
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert (a - b).abs().max() <= tol
    other, other_opt = _frozen_backbone(seed=99)
    with pytest.raises(CheckpointMismatchError):
        mgr.load(other, other_opt)


def test_invalid_mode_is_refused(tmp_path, cpu_only):
    with pytest.raises(ValueError, match="smallest"):
        CheckpointManager(str(tmp_path), mode="tiny")
    with pytest.raises(ValueError, match="exact"):
        efficio.Run(checkpoint_dir=str(tmp_path), checkpoint_mode="light-ish", verbose=False)
    random.random()


# ---------- read / restore / save_payload as separate steps ----------


@pytest.mark.parametrize("mode", ["exact", "light", "smallest"])
def test_read_decodes_every_mode_and_changes_nothing(tmp_path, mode):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path), mode=mode)
    path = mgr.save(TrainState(epoch=2, step=6), model, opt, extra={"shuffle_seed": 4})
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng_before = torch.get_rng_state()
    payload = mgr.read()
    assert payload["path"] == path and payload["train_state"]["step"] == 6
    assert payload["extra"] == {"shuffle_seed": 4} and payload["meta"]["mode"] == mode
    assert mgr.extra == {} and mgr.meta == {}  # only restore() sets them
    assert torch.equal(torch.get_rng_state(), rng_before)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
    tol = 1e-3 if mode == "smallest" else 0.0  # weights: exact, or rounded to fp16
    for k, v in model.state_dict().items():
        assert payload["model"][k].dtype == v.dtype  # decoded back to full precision
        assert (payload["model"][k] - v).abs().max() <= tol
    sd = opt.state_dict()
    if mode != "exact":  # 8-bit optimizer state: exactly what the light decoder gives
        sd = decode_optimizer(encode_optimizer(sd))
    for pid, st in sd["state"].items():
        for k in ("exp_avg", "exp_avg_sq"):
            assert payload["optimizer"]["state"][pid][k].dtype == st[k].dtype
            assert torch.equal(payload["optimizer"]["state"][pid][k], st[k])


def test_read_returns_none_without_checkpoints(tmp_path):
    assert CheckpointManager(str(tmp_path)).read() is None


def test_read_refuses_another_runs_checkpoint(tmp_path):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path))
    mgr.fingerprint = cm.run_fingerprint(model, opt)
    mgr.save(TrainState(step=1), model, opt)
    other = nn.Linear(3, 3)
    other_fp = cm.run_fingerprint(other, torch.optim.SGD(other.parameters(), lr=0.1))
    with pytest.raises(cm.DifferentRunError):
        mgr.read(fingerprint=other_fp)
    assert mgr.read(fingerprint=mgr.fingerprint)["train_state"]["step"] == 1


def test_restore_loads_a_read_payload_and_the_rng(tmp_path):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path))
    mgr.save(TrainState(step=3), model, opt, extra={"shuffle_seed": 9})
    expected = torch.rand(4)  # what the RNG gives right after the save
    payload = mgr.read()
    torch.rand(100)  # move the RNG on
    fresh, fresh_opt = _adam_model(steps=0)
    assert mgr.restore(payload, fresh, fresh_opt)["step"] == 3
    assert torch.equal(torch.rand(4), expected)
    assert mgr.extra == {"shuffle_seed": 9} and mgr.meta["mode"] == "exact"
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)
    for k in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(opt.state_dict()["state"][0][k], fresh_opt.state_dict()["state"][0][k])


def test_restore_refuses_other_frozen_weights_before_changing_the_model(tmp_path):
    model, opt = _frozen_backbone()
    _step(model, opt)
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    mgr.save(TrainState(step=3), model, opt)
    payload = mgr.read()
    other, other_opt = _frozen_backbone(seed=99)
    head_before = other[2].weight.clone()
    with pytest.raises(CheckpointMismatchError, match="frozen parameters"):
        mgr.restore(payload, other, other_opt)
    assert torch.equal(other[2].weight, head_before)


@pytest.mark.parametrize("target", ["exact", "light", "smallest"])
def test_save_payload_rewrites_a_read_payload_in_any_mode(tmp_path, target):
    model, opt = _adam_model()
    source = CheckpointManager(str(tmp_path / "src"))
    source.fingerprint = cm.run_fingerprint(model, opt)
    source.save(TrainState(step=5), model, opt)
    payload = source.read()
    mgr = CheckpointManager(str(tmp_path / target), mode=target)  # no fingerprint of its own
    path = mgr.save_payload(5, payload)
    assert os.path.basename(path) == "ckpt_step000000005.pt"
    meta = torch.load(path, weights_only=False)["meta"]
    assert meta["mode"] == target and meta["fingerprint"] == source.fingerprint
    assert "path" not in torch.load(path, weights_only=False)
    fresh, fresh_opt = _adam_model(steps=0)
    assert mgr.load(fresh, fresh_opt, fingerprint=source.fingerprint)["step"] == 5
    tol = 1e-3 if target == "smallest" else 0.0
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert (a - b).abs().max() <= tol


def test_save_payload_in_background_snapshots_the_payload(tmp_path):
    model, opt = _adam_model()
    CheckpointManager(str(tmp_path / "src")).save(TrainState(step=2), model, opt)
    payload = CheckpointManager(str(tmp_path / "src")).read()
    expected = {k: v.clone() for k, v in payload["model"].items()}
    mgr = CheckpointManager(str(tmp_path / "bg"), async_save=True)
    mgr.save_payload(2, payload, blocking=False)
    for v in payload["model"].values():  # changed while the file may still be written
        v.add_(1.0)
    mgr.wait()
    written = mgr.read()["model"]
    for k, v in expected.items():
        assert torch.equal(written[k], v)


def test_complete_model_state_fills_checked_frozen_weights(tmp_path):
    model, opt = _frozen_backbone()
    _step(model, opt)
    mgr = CheckpointManager(str(tmp_path), trainable_only=True)
    mgr.save(TrainState(step=3), model, opt)
    payload = mgr.read()
    assert set(payload["model"]) == {"2.weight", "2.bias"}
    fresh, _ = _frozen_backbone()
    full = CheckpointManager.complete_model_state(payload, fresh)
    assert list(full) == list(model.state_dict())
    fresh.load_state_dict(full)  # strict: every key is there
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)
    other, _ = _frozen_backbone(seed=99)
    with pytest.raises(CheckpointMismatchError, match="frozen parameters"):
        CheckpointManager.complete_model_state(payload, other)


def test_complete_model_state_of_a_full_checkpoint_is_the_saved_state(tmp_path):
    model, opt = _adam_model()
    mgr = CheckpointManager(str(tmp_path))
    mgr.save(TrainState(step=1), model, opt)
    payload = mgr.read()
    assert CheckpointManager.complete_model_state(payload, model) is payload["model"]
