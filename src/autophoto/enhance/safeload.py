"""Load PyTorch checkpoints without executing arbitrary pickled code.

Zip-format checkpoints go through torch's own weights_only loader. Legacy
(pre-1.6) checkpoints, which weights_only refuses, are read with an unpickler
that resolves only the handful of globals a plain state_dict needs.
"""

from __future__ import annotations

import pickle
import types
from pathlib import Path

import torch

_ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"),
    ("torch", "HalfStorage"),
    ("torch", "LongStorage"),
    ("torch", "IntStorage"),
}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load global {module}.{name}")
        return super().find_class(module, name)


_restricted = types.SimpleNamespace(Unpickler=_Unpickler, load=lambda f, **kw: _Unpickler(f, **kw).load(),
                                    __name__="autophoto_restricted_pickle")


def load_state(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        if "zipfile format" not in str(e):
            raise
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_restricted)
