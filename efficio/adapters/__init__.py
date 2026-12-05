"""Efficio for training frameworks that own the training loop:

- HFTrainerCallback: the Hugging Face Trainer (`pip install "efficio[hf]"`)
- LightningCallback: PyTorch Lightning (`pip install "efficio[lightning]"`)

Each is imported the first time it is used, so `import efficio` never imports transformers
or lightning.
"""

import importlib

_CLASSES = {
    "HFTrainerCallback": ("hf_trainer", "hf", "transformers"),
    "LightningCallback": ("lightning", "lightning", "lightning"),
}

__all__ = list(_CLASSES)


def __getattr__(name):
    if name not in _CLASSES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, extra, package = _CLASSES[name]
    try:
        mod = importlib.import_module(f"{__name__}.{module}")
    except ImportError as e:
        if e.name and e.name.split(".")[0] == package:
            raise ImportError(
                f'efficio.adapters.{name} needs {package}: pip install "efficio[{extra}]"'
            ) from e
        raise
    return getattr(mod, name)
