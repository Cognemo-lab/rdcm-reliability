"""End-to-end test for the classification connectivity runner (results format §3.5).

Reuses the toy-bundle builders from ``test_massuniv_run`` (same on-disk bundle
format) so the two runners are exercised against identical inputs.
"""

from __future__ import annotations

from pathlib import Path


from bcx_analyze.connectivity import ClassificationSettings, run_classification
from bcx_analyze.core.results import ClassificationBlockResults
from test_massuniv_run import LABEL, OFFDIAG, _identical_bundles, _paired_bundles


def test_classification_end_to_end(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=16, effect_conn="R1->R2", effect=2.0, seed=1)
    settings = ClassificationSettings(top_k=4, n_permutations=8, seed=0)
    res = run_classification(
        lo, hi, LABEL, settings=settings,
        results_root=tmp_path / "results", run_id="clf_test",
    )

    d = Path(tmp_path / "results" / "clf_test")
    assert (d / "manifest.json").is_file()
    for block in ("ec_offdiag", "fc"):
        for prefix in ("features", "cv_folds", "permnull"):
            assert (d / f"{prefix}_{block}.parquet").is_file()

    m = res.manifest
    assert m["schema_version"] == "1"
    assert m["analysis"] == "classification_2group"
    assert m["design"] == "paired"
    assert m["model"] == "logreg"
    assert set(m["per_block"]) == {"ec_offdiag", "fc"}
    assert m["n_permutations"] == 8

    P = len(OFFDIAG)                                     # 6 off-diagonal connections
    for block in ("ec_offdiag", "fc"):
        blk = res.blocks[block]
        assert isinstance(blk, ClassificationBlockResults)
        # n_selected == min(top_k, P) in EVERY fold
        assert (blk.cv_folds["n_selected"] == min(settings.top_k, P)).all()
        assert m["per_block"][block]["n_selected"] == min(settings.top_k, P)
        # permnull persists n_permutations rows with bac AND auc
        assert len(blk.permnull) == 8
        assert list(blk.permnull.columns) == ["perm", "bac", "auc"]
        # features table spans full P with the meta echo and ML summaries
        assert len(blk.features) == P
        assert {"roi_source", "roi_target", "is_diagonal",
                "selection_frequency", "mean_coef"}.issubset(blk.features.columns)


def test_classification_planted_effect_beats_chance(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=20, effect_conn="R1->R2", effect=3.0, seed=4)
    res = run_classification(
        lo, hi, LABEL, settings=ClassificationSettings(top_k=6, n_permutations=8, seed=0),
        results_root=tmp_path / "results", run_id="clf_effect",
    )
    # EC carries the planted effect → above-chance BAC on the primary block.
    assert res.manifest["pooled_metrics"]["ec_offdiag"]["bac"] > 0.7
    assert res.manifest["p_perm"]["ec_offdiag"]["bac"] <= 0.2


def test_identical_bundles_run_and_sit_at_chance(tmp_path):
    """Identical low/high inputs: no guard here (unlike mass-univariate) — it must run.

    With the two conditions carrying byte-identical features the classifier cannot
    separate them, so pooled BAC sits at ~0.5. Recorded as expected behaviour.
    """
    lo, hi = _identical_bundles(tmp_path, n_subj=12, seed=0)
    res = run_classification(
        lo, hi, LABEL, settings=ClassificationSettings(top_k=4, n_permutations=5, seed=0),
        results_root=tmp_path / "results", run_id="clf_identical",
    )
    assert res.manifest["analysis"] == "classification_2group"
    for block in ("ec_offdiag", "fc"):
        bac = res.manifest["pooled_metrics"][block]["bac"]
        assert 0.3 <= bac <= 0.7


def test_default_settings_are_the_d27_choice_and_C_is_echoed_and_used():
    """D27: defaults moved from the original placeholder (500, 1.0) to (5000, 0.001)."""
    from bcx_analyze.connectivity.classify_run import _pipeline_builder
    from bcx_analyze.core.models import make_model

    s = ClassificationSettings()
    assert s.top_k == 5000 and s.C == 0.001
    assert make_model("logreg", C=0.001).get_params()["C"] == 0.001

    class _DS:  # the builder only reads n_features
        n_features = 10

    pipe = _pipeline_builder(_DS(), ClassificationSettings(top_k=4, C=0.5))()
    assert pipe.estimator.get_params()["C"] == 0.5
