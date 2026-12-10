"""The public quick start (``docs/quickstart.py``) runs end to end — so the documented example cannot rot.

Small settings (few permutations); the synthetic study is the one the docs describe.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

QUICKSTART = Path(__file__).resolve().parents[1] / "docs" / "quickstart.py"


def _load():
    spec = importlib.util.spec_from_file_location("bcx_quickstart", QUICKSTART)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_quickstart_runs_and_finds_the_planted_effect(tmp_path):
    qs = _load()
    out = qs.main(tmp_path, n_permutations=99, n_class_permutations=19, verbose=False)
    assert Path(out["figure"]).is_file()
    assert (Path(out["mass_univariate_run"]) / "manifest.json").is_file()
    assert (Path(out["classification_run"]) / "manifest.json").is_file()
    assert out["n_planted_found"] == out["n_planted"] == 9       # the planted block, at FDR < .05
    assert out["n_fdr_significant"] <= 12                        # and little else
    assert out["bac"] > 0.7
    assert all(Path(p).is_relative_to(tmp_path) for k, p in out.items() if k.endswith(("_run", "_root", "figure")))
