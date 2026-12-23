"""
Shared pytest setup for Hexkit.

The pages call Streamlit at import time (st.set_page_config) and render with
st.* calls. Tests replace the `streamlit` module with a recorder before any
page is imported, so the pages' own render functions can run outside a
Streamlit server and their output can be asserted on: every call is logged
as a Call(method, text, args, kwargs).
"""

import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GROUP_COL = "experience_variant_label"


# ---------------------------------------------------------------------------
# Streamlit recorder
# ---------------------------------------------------------------------------

@dataclass
class Call:
    method: str
    text: str
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)


class StreamlitLog(list):
    """The recorded calls, with helpers for assertions."""

    def texts(self, *methods: str) -> str:
        return "\n".join(c.text for c in self if not methods or c.method in methods)

    def dataframes(self) -> list:
        return [c.args[0] for c in self if c.method == "dataframe" and c.args]


LOG = StreamlitLog()


class _Recorder:
    """Stand-in for any streamlit object: callable, context manager, iterable."""

    def __init__(self, name: str = "st"):
        self._name = name

    def __getattr__(self, item):
        return _Recorder(f"{self._name}.{item}")

    def __call__(self, *args, **kwargs):
        method = self._name.split(".")[-1]
        text = " ".join(str(a) for a in args if isinstance(a, (str, int, float)))
        LOG.append(Call(method, text, args, kwargs))
        if method == "columns":
            n = args[0] if isinstance(args[0], int) else len(args[0])
            return [_Recorder(self._name) for _ in range(n)]
        if method in ("cache_data", "cache_resource"):
            return args[0] if args and callable(args[0]) else (lambda f: f)
        return _Recorder(self._name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter([_Recorder(self._name) for _ in range(3)])

    def __bool__(self):
        return False


class _SessionState(dict):
    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value


_st = types.ModuleType("streamlit")
_st.session_state = _SessionState()
_st.cache_data = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
_st.cache_resource = _st.cache_data
_st.__getattr__ = lambda name: _Recorder(f"st.{name}")
sys.modules["streamlit"] = _st
# `import streamlit.components.v1 as components` (pre-test analysis' copyable tables).
_st.__path__ = []
_components = types.ModuleType("streamlit.components")
_components_v1 = types.ModuleType("streamlit.components.v1")
_components_v1.html = _Recorder("components.html")
_components.v1 = _components_v1
_st.components = _components
sys.modules["streamlit.components"] = _components
sys.modules["streamlit.components.v1"] = _components_v1


@pytest.fixture
def st_log() -> StreamlitLog:
    """The Streamlit calls made during the test (cleared before it runs)."""
    LOG.clear()
    _st.session_state.clear()
    yield LOG
    LOG.clear()


@pytest.fixture
def session_state() -> _SessionState:
    return _st.session_state


# ---------------------------------------------------------------------------
# Data builders (mirroring FOE's tests/test_continuous.py)
# ---------------------------------------------------------------------------

def make_df(groups: dict, kpi: str = "purchase_revenue") -> pd.DataFrame:
    """Long-format frame from {label: array-like}."""
    labels, values = [], []
    for label, arr in groups.items():
        arr = np.asarray(arr, dtype=float)
        labels.extend([label] * len(arr))
        values.append(arr)
    return pd.DataFrame({GROUP_COL: labels, kpi: np.concatenate(values)})


def gamma_with_mean(rng, shape: float, mean: float, n: int) -> np.ndarray:
    """Gamma draws rescaled to an exact sample mean (FOE's _gamma_with_mean)."""
    x = rng.gamma(shape, mean / shape, n)
    return x * (mean / x.mean())


def per_visitor(rng, shape: float, n: int = 8000, buyers: int = 400, mean: float = 120.0):
    """n visitors of whom `buyers` spend Gamma(shape) with an exact mean."""
    x = np.zeros(n)
    x[:buyers] = gamma_with_mean(rng, shape, mean, buyers)
    return x
