# Design: LoRA / PEFT fine-tuning (0.3.3)

Status: **implemented in 0.3.3, verified on a Colab T4 (18/18 checks)** (`checkpoint/manager.py`,
`checkpoint/light.py`, `run.py`, `adapters/lightning.py`, `tests/test_peft.py`,
`benchmarks/verify_peft.py`). The implementation follows each proposal; see "Decisions taken in
the implementation" at the end.

## Goal

On free GPUs, most people training a language model fine-tune it with LoRA (the `peft`
library), often on a 4-bit base model (QLoRA) and with the Hugging Face Trainer or TRL's
`SFTTrainer`. 0.3.3 should make that case work well with Efficio, with the usual promises:

- **Small checkpoints.** Only the adapter weights and their optimizer state are saved, not the
  frozen base model. That is what makes saving and uploading every few minutes affordable.
- **Budget stop and exact resume** with `Run` and with `HFTrainerCallback` (`SFTTrainer` is a
  `Trainer`, so the callback covers it).
- **No new dependency.** `import efficio` never imports `peft` or `bitsandbytes`; Efficio
  only looks at parameters, state dicts and their dtypes.

Out of scope: multi-GPU LoRA (0.3.2's DDP is not combined with quantized bases here), DeepSpeed
or FSDP, merging adapters, and training a quantized base itself.

## 1. What already works (measured on CPU, WSL, torch 2.16, peft 0.22)

A small GPT-2 (4 layers, 3.5M parameters) with LoRA on `c_attn` (r=8), trained with `Run`:

- `save_trainable_only="auto"` (the default) sees the 52 frozen tensors and saves only the
  LoRA weights: **1.45 MB per checkpoint against 14.88 MB** for the full model state.
- A fresh `Run` with a fresh PEFT model resumes at the right step with **identical weights**.

So for plain LoRA on a full-precision base, the core already works. The work in 0.3.3 is the
large-model and quantized-model cases below, plus GPU verification.

## 2. Problems found

**P1. Saving crashed for frozen tensors over ~16.7M elements (fixed, separate branch).**
`tensor_signature` sampled positions with float32 `linspace`; from 2**24 + 4 elements the last
position rounds past the end and the save raises `IndexError`. A 7B model's embedding has
131M elements, so trainable-only saves of large models were impossible. Fixed by clamping the
last position, which leaves every signature that worked before unchanged (old checkpoints still
resume). Branch `fix/large-frozen-tensors`, with a regression test.

**P2. Signatures are slow and memory-hungry for large bases.** Every save recomputes a
signature for every frozen tensor, including a full sum in float64. On CPU, one 4096 x 11008
tensor (one LLaMA-7B MLP matrix) takes 160 ms; a 7B model has about 224 of them, so about 36 s
per save before anything is written. On a GPU, `flat.double()` also allocates a float64 copy:
1 GB for a 7B embedding, on a 15 GB T4 that is already full. Not measured on a GPU yet.

**P3. Quantized bases (bitsandbytes 4-bit / 8-bit).** Unknown until checked on a GPU:
- the quantized weight is a frozen parameter (packed `uint8`), so it gets a signature, but its
  quantization state (`weight.absmax`, `weight.quant_map`, `weight.quant_state.*`) are
  state-dict entries that are not parameters, so today they would be saved in every
  checkpoint and loaded back on resume;
- `Run.prepare()` calls `model.to(device)`, which some transformers / bitsandbytes versions
  refuse for quantized models, and which is never needed for a model loaded with a
  `device_map`.

**P4. Light mode and 8-bit optimizers.** With `adamw_bnb_8bit` / `paged_adamw_8bit` the state
is already 8-bit (`state1`, `state2` as `uint8`, plus `qmap*` and `absmax*` in float32).
`encode_optimizer` leaves the `uint8` tensors alone but quantizes `absmax*` (the per-block
scales) a second time when it has 1024 or more elements, so after a resume every block's scale
is slightly off. It saves almost nothing (the scales are 1/256 of the state).

## 3. Proposals

**Signatures (P2).** Compute each frozen tensor's signature once per run and keep it in memory,
keyed by the tensor's storage pointer, shape, dtype and `t._version` (PyTorch increments it on
every in-place change, so a weight changed in place is re-signed). Compute the float64 sum in
chunks of a few million elements, so the extra memory is bounded (a few tens of MB) instead of
the size of the tensor. The chunked sum differs from the one-pass sum only by rounding, inside
the 1e-6 tolerance `_same_signature` already uses, so old checkpoints still match.

**Quantized bases (P3).**
- State-dict entries whose name starts with a frozen parameter's name plus `.` (the
  quantization state of that weight) are treated as frozen too: signed, not saved.
- `prepare()` skips `model.to(device)` when the model is already placed (it has an
  `hf_device_map`, or any parameter is a bitsandbytes `Params4bit` / `Int8Params`, detected
  by class name so bitsandbytes is never imported) and logs that it did.
- Both need the GPU check before any claim.

**8-bit optimizers in light mode (P4).** When a parameter's optimizer state already holds an
integer tensor, store that parameter's whole state exactly. Light mode then shrinks only
float states, which is what it promises.

**Exporting the adapter.** No new API: after training, `model.save_pretrained(path)` on the
model `run.prepare()` returned writes the usual PEFT adapter folder. The usage guide shows it.

## 4. Open questions

**Q1. Which entry points are verified on a GPU?** Proposal: `Run` and `HFTrainerCallback`
(with `SFTTrainer` if TRL installs cleanly on Colab), fp16 on a Colab T4. Lightning gets CPU
tests only, as most LoRA users train with the HF Trainer.

**Q2. Which model for the GPU check?** It must be ungated (no Hugging Face token), small enough
for a T4 in fp16 and in 4-bit, and a real transformer. Proposal: `Qwen/Qwen2.5-0.5B` for fp16
LoRA and 4-bit QLoRA, and one larger model (about 1.5B, 4-bit) for the signature timing.

**Q3. What happens when the LoRA settings change between runs?** A different rank or other
target modules change the trainable parameter shapes, so the run fingerprint differs and
Efficio treats it as another run (moves the old checkpoints aside and starts fresh, or raises
with `resume=True`). Proposal: keep that, and say it in the usage guide.

**Q4. `peft` in CI.** Proposal: install `peft` in the Ubuntu job next to the hf and lightning
extras, so the PEFT tests run there; skip them elsewhere. No `efficio[peft]` extra, since
Efficio never imports peft.

**Q5. Signature cache scope.** The cache could also be shared with resume (signatures computed
at resume are reused at the first save). Proposal: yes; it is the same computation.

## 5. Tests and verification

CPU tests (tests/test_peft.py, skipped without peft):
- LoRA with `Run`: only adapter tensors saved; budget stop mid-epoch and resume bit-identical
  to an unbroken run (dropout on).
- The same through `HFTrainerCallback`.
- Signature cache: the second save does not recompute; an in-place change of a frozen weight
  is detected at resume.
- Light mode with a synthetic 8-bit optimizer state: integer states and their scales come back
  exactly.

GPU check (benchmarks/verify_peft.py, Colab T4):
- fp16 LoRA and 4-bit QLoRA with `paged_adamw_8bit`, through `Run` and the HF callback:
  budget stop mid-epoch, resume, loss gap to an unbroken run;
- checkpoint size against the full model state;
- save time with and without the signature cache, and peak GPU memory during a save.

README and features.md say "Available" only after this check passes, with its measured numbers.

## Decisions taken in the implementation

- **P1:** fixed by clamping the last sampled position (`fix/large-frozen-tensors`, merged here).
- **P2:** `tensor_signature(t, cache=True)` keeps the float64 total of each frozen parameter,
  keyed by the parameter object (weak reference), its storage pointer, shape, dtype, device and
  `_version`. The sampled hash is recomputed on every save, so a change that slips past the
  version counter (`p.data.copy_`) is still caught unless it avoids all 4096 sampled elements.
  Totals are summed in chunks of 4M elements. The cache is shared with the check at resume.
- **Found while implementing: tied weights.** `named_parameters()` lists a shared tensor once,
  so a frozen embedding tied to the output layer was saved in full under its second name
  (`lm_head.weight`). Frozen parameters are now collected with `remove_duplicate=False`.
- **P3:** state-dict entries whose key starts with a frozen parameter's name plus `.` are
  signed and not saved. `Run.prepare()` leaves a model in place when it has an
  `hf_device_map` or a parameter whose class is named `Params4bit` or `Int8Params`.
- **Found on the Colab T4: biases cast in place.** bitsandbytes' 4-bit layers set
  `bias.data = bias.data.to(x.dtype)` at the first forward pass, so the saved signatures of
  the frozen q/k/v biases were fp16 while a freshly loaded model's biases are fp32, and the
  resume was refused. When the dtypes differ, the current tensor is now cast to the saved
  dtype and compared again: the same weights in another precision pass, other weights are
  still refused.
- **P4:** a parameter whose optimizer state holds a `uint8` or `int8` tensor is stored as is.
- **Export:** no new API; `model.save_pretrained()` is documented and tested.
- **Q1:** `Run` and `HFTrainerCallback` in `verify_peft.py`; Lightning shares the signature code
  and keeps its CPU tests.
- **Q2:** `Qwen/Qwen2.5-0.5B` for all three setups. A larger model for timing is left for a
  later run (`--model`).
- **Q3:** unchanged behaviour, documented in the usage guide.
- **Q4:** `peft` is installed in the Ubuntu CI job only.
- **Q5:** yes, the resume check fills the same cache.
- **GPU result (Colab T4, Qwen2.5-0.5B, 96 blocks of 256 tokens, 2 epochs, stop at step 13 of
  24):** LoRA 12.7 MB vs 1206 MB, resume bit-identical; QLoRA 7.3 MB vs 1235 MB, eval loss
  2.5971 vs 2.5972 (largest LoRA weight difference 0.02, not bit-identical); HF Trainer eval
  loss 2.6599 vs 2.6601. Save 0.20 s / 0.13 s (LoRA) and 0.30 s / 0.24 s (QLoRA) without / with
  the cached totals; 32 MB extra GPU memory per save against 1039 MB for a one-pass float64 sum.
