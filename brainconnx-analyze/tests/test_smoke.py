"""Smoke test — confirms the package imports and the toolchain is wired up."""

import bcx_analyze


def test_version():
    assert bcx_analyze.__version__ == "0.1.0"


def test_core_deps_importable():
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import pyarrow  # noqa: F401
