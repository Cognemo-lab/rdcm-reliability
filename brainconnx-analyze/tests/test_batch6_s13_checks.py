"""Before the 0.1.0 tag: triage batch 6, sitting 13 (R140-R150) and D25's paired caveat (amendment
2026-12-07). The results artifact (run_id / schema_version guards, NaN / inf written as null, read_results
refusing unknown labels and versions, the failed-write cleanup) and the figure fixes. No statistic changes."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import bcx_analyze.core.results as results_mod
from bcx_analyze.connectivity import (
    ClassificationSettings,
    MassUnivSettings,
    PlscSettings,
    TuningSettings,
    render_run,
    run_classification,
    run_classification_tuning,
    run_mass_univariate,
    run_plsc,
)
from bcx_analyze.connectivity import viz as cviz
from bcx_analyze.connectivity._common import default_run_id
from bcx_analyze.connectivity.viz import (
    MASKED_COLOUR,
    PAIRED_CEILING_NOTE,
    plot_bsr_bars,
    plot_direction_pairs,
    plot_matrix,
    plot_within_bars,
)
from bcx_analyze.core.results import (
    KNOWN_ANALYSES,
    BlockResults,
    ResultsError,
    json_safe,
    read_results,
    write_results,
)
from bcx_analyze.core.viz import plot_cv_folds, plot_design_scores, plot_tuning_curve
from test_massuniv_run import LABEL, _paired_bundles
from test_nbs_run import _graph_bundles
from test_plsc_run import _bundles
from test_results import _blocks, _features, _permnull

GREY = np.array([int(MASKED_COLOUR[k:k + 2], 16) / 255.0 for k in (1, 3, 5)])


def _strict_loads(text: str):
    """json.loads that refuses the non-JSON tokens NaN / Infinity / -Infinity."""
    def refuse(token):
        raise ValueError(f"non-JSON token {token}")
    return json.loads(text, parse_constant=refuse)


# --- R140: run_id is one plain folder name -----------------------------------------------------

@pytest.mark.parametrize("bad", ["", " ", ".", "..", "a/b", "../escape", "a\\b", "/tmp/abs_run", None, 7])
def test_run_id_not_a_plain_folder_name_is_refused_before_writing(tmp_path, bad):
    root = tmp_path / "r"
    with pytest.raises(ResultsError, match="not a plain folder name"):
        write_results(root, bad, {}, _blocks())
    assert not root.exists()                                   # refused before touching the disk
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("prefix", ["mu", "clf", "nbs", "tune", "g1", "cvr", "plsc", "cluster"])
def test_runner_default_run_ids_pass(tmp_path, prefix):
    rid = default_run_id(prefix)
    path = write_results(tmp_path / "r", rid, {}, _blocks())
    assert path.name == rid and path.parent == tmp_path / "r"


# --- R141: schema_version is stamped, never the caller's --------------------------------------

def test_caller_supplied_schema_version_is_an_error(tmp_path):
    with pytest.raises(ResultsError, match="'schema_version' is stamped by write_results"):
        write_results(tmp_path / "r", "run01", {"schema_version": "2"}, _blocks())
    assert not (tmp_path / "r").exists()


# --- R142: NaN / inf written as null, strict JSON ----------------------------------------------

def test_nan_and_inf_in_the_manifest_are_written_as_null(tmp_path):
    manifest = {
        "analysis": "mass_univariate_2group",
        "a_nan": float("nan"),
        "an_inf": float("inf"),
        "nested": {"deep": [1.5, np.float64(np.nan), {"neg_inf": np.float32(-np.inf)}]},
        "a_tuple": (np.nan, 2),
        "an_array": np.array([0.25, np.nan, np.inf]),
        "finite": np.float64(0.1),
        "an_int": np.int64(3),
        "a_bool": np.bool_(True),
        "text": "NaN without halves",
    }
    path = write_results(tmp_path / "r", "run01", manifest, _blocks())
    text = (path / "manifest.json").read_text()
    m = _strict_loads(text)                                     # parses with a strict parser
    assert m["a_nan"] is None and m["an_inf"] is None
    assert m["nested"]["deep"] == [1.5, None, {"neg_inf": None}]
    assert m["a_tuple"] == [None, 2]
    assert m["an_array"] == [0.25, None, None]
    assert m["finite"] == 0.1 and m["an_int"] == 3 and m["a_bool"] is True
    assert m["text"] == "NaN without halves"                    # text is not touched
    assert read_results(path).manifest["nested"]["deep"][1] is None


def test_finite_manifest_text_is_unchanged_by_the_null_mapping(tmp_path):
    """Without a non-finite value the bytes are what json.dumps wrote before R142."""
    manifest = {"x": np.float32(0.1), "y": [np.int64(2), (3, 4.5)], "z": {"k": np.array([1.0, 2.0])}}
    path = write_results(tmp_path / "r", "run01", manifest, _blocks())
    stamped = json.loads((path / "manifest.json").read_text())
    expected = json.dumps({**stamped}, indent=2)
    assert (path / "manifest.json").read_text() == expected
    assert stamped["x"] == float(np.float32(0.1))


def test_json_safe_is_recursive_and_leaves_keys_alone():
    out = json_safe({1: {"a": [np.nan, np.float16(2.0)]}, "b": np.array([[np.inf, 1.0]])})
    assert out == {1: {"a": [None, 2.0]}, "b": [[None, 1.0]]}


def test_a_missed_non_finite_value_fails_loudly(tmp_path, monkeypatch):
    """allow_nan=False: if the mapping ever misses a case, the write fails (and leaves no folder)."""
    monkeypatch.setattr(results_mod, "json_safe", lambda obj: obj)
    with pytest.raises(ValueError, match="not JSON compliant"):
        write_results(tmp_path / "r", "run01", {"x": float("nan")}, _blocks())
    assert not (tmp_path / "r" / "run01").exists()


# --- R143: read_results refuses unknown labels and schema versions ----------------------------

def _rewrite(path, **changes):
    m = json.loads((path / "manifest.json").read_text())
    for k, v in changes.items():
        if v is None:
            m.pop(k, None)
        else:
            m[k] = v
    (path / "manifest.json").write_text(json.dumps(m, indent=2))
    return m


def test_unknown_analysis_label_is_refused(tmp_path):
    path = write_results(tmp_path / "r", "run01", {"analysis": "mass_univariate_2group"}, _blocks())
    _rewrite(path, analysis="mass_univariate_3group")
    with pytest.raises(ResultsError, match="unknown analysis 'mass_univariate_3group'"):
        read_results(path)


def test_schema_version_other_than_1_is_refused(tmp_path):
    path = write_results(tmp_path / "r", "run01", {"analysis": "mass_univariate_2group"}, _blocks())
    _rewrite(path, schema_version="2")
    with pytest.raises(ResultsError, match="schema_version '2'"):
        read_results(path)


def test_manifest_without_analysis_or_schema_version_still_reads(tmp_path):
    path = write_results(tmp_path / "r", "run01", {"analysis": "mass_univariate_2group"}, _blocks())
    _rewrite(path, analysis=None, schema_version=None)          # as early builds wrote them
    res = read_results(path)
    assert "analysis" not in res.manifest and "schema_version" not in res.manifest
    assert set(res.blocks) == {"ec_offdiag", "fc"}
    assert isinstance(res.blocks["fc"], BlockResults)


def test_every_runner_label_is_known():
    assert set(KNOWN_ANALYSES) == {
        "mass_univariate_2group", "classification_2group", "nbs_2group", "classification_tuning",
        "clustering", "plsc", "regression_continuous", "regression_cv"}


# --- R145: a failed write leaves no run folder ------------------------------------------------

def test_valid_block_then_invalid_block_leaves_no_run_folder(tmp_path):
    bad = _features(["R0->R1"]).drop(columns=["p_perm_fwer"])
    blocks = {"ec_offdiag": BlockResults(_features(["R0->R1", "R1->R2"]), _permnull(10)),
              "fc": BlockResults(bad, _permnull(10))}
    with pytest.raises(ResultsError, match="missing pinned columns"):
        write_results(tmp_path / "r", "run01", {}, blocks)
    assert (tmp_path / "r").is_dir() and not (tmp_path / "r" / "run01").exists()
    assert list((tmp_path / "r").iterdir()) == []


# --- R142 readers: a null where NaN was ------------------------------------------------------

def test_figures_read_a_null_manifest_number_as_nan(tmp_path):
    lo, hi = _paired_bundles(tmp_path / "clf", n_subj=12, effect_conn="R1->R2", effect=2.0, seed=3)
    res = run_classification(lo, hi, LABEL, settings=ClassificationSettings(top_k=4, n_permutations=6, seed=0),
                             results_root=tmp_path / "r", run_id="clf")
    block = res.manifest["blocks"][0]
    m = json.loads((res.path / "manifest.json").read_text())
    m["pooled_metrics"][block]["auc"] = None                    # as a NaN AUC is now written
    m["p_perm"][block]["auc"] = None
    (res.path / "manifest.json").write_text(json.dumps(m, indent=2))
    names = {p.name for p in render_run(res.path, out_dir=tmp_path / "f")}
    assert f"classification_2group__{block}__cv_folds.png" in names
    assert f"classification_2group__{block}__null_bac_auc.png" in names

    lo, hi = _graph_bundles(tmp_path / "tune", n_subj=12, seed=1)
    res = run_classification_tuning(lo, hi, LABEL, settings=TuningSettings(top_k_grid=(5, None), C_grid=(1.0,),
                                                                           n_splits_inner=3),
                                    results_root=tmp_path / "r", run_id="tune")
    block = res.manifest["blocks"][0]
    m = json.loads((res.path / "manifest.json").read_text())
    m["nested_pooled"][block]["bac"] = None
    (res.path / "manifest.json").write_text(json.dumps(m, indent=2))
    assert render_run(res.path, out_dir=tmp_path / "g")


def test_core_plots_take_none_metrics():
    folds = pd.DataFrame({"bac": [0.6, 0.7], "auc": [0.5, np.nan]})
    assert plot_cv_folds(folds, {"bac": 0.65, "auc": None}) is not None
    sweep = pd.DataFrame({"top_k": [5, 10], "C": [1.0, 1.0], "bac": [0.6, 0.62], "auc": [0.6, 0.6]})
    assert plot_tuning_curve(sweep, None, {"bac": None}) is not None


# --- R146 / R147: design scores ---------------------------------------------------------------

def _design(vals, mode="task"):
    if mode == "task":
        design = pd.DataFrame({"lv": 1, "condition": ["0", "1"], "design_score": vals,
                               "ci_lo": [v - 0.1 for v in vals], "ci_hi": [v + 0.1 for v in vals]})
    else:
        design = pd.DataFrame({"lv": 1, "stratum": "all", "y_column": ["y1", "y2"], "lv_corr": vals,
                               "ci_lo": [v - 0.1 for v in vals], "ci_hi": [v + 0.1 for v in vals]})
    lvs = pd.DataFrame({"lv": [1], "singular_value": [2.0], "pct_covariance": [100.0], "p_perm": [0.04]})
    return design, lvs


def test_design_scores_say_the_ci_is_not_a_test():
    assert "**not** a significance test" in " ".join(plot_design_scores.__doc__.split())
    assert "usual \"not reliable\" read" not in plot_design_scores.__doc__
    fig = plot_design_scores(*_design([-0.3, 0.3]), mode="task")
    title = fig.axes[0].get_title()
    assert "the CI is not a test" in title and "the test is p_perm" in title


@pytest.mark.parametrize("mode", ["task", "behavioural"])
def test_nan_design_score_is_labelled_not_a_zero_bar(mode):
    fig = plot_design_scores(*_design([np.nan, 0.3], mode=mode), mode=mode)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.texts if t.get_text() == "NaN"] == ["NaN"]
    labelled_x = [t.get_position()[0] for t in ax.texts if t.get_text() == "NaN"]
    assert labelled_x == [0]
    # the whisker is drawn only for the finite value
    segs = [s for c in ax.collections for s in c.get_segments()]
    assert segs and all(np.isclose(seg[0][0], 1.0) for seg in segs)


# --- R148: a NaN BSR is grey in bsr_matrix, marked in bsr_bars ---------------------------------

def _bsr_features(bsr, rois=("R1", "R2", "R3")):
    ids = [f"{s}->{t}" for s in rois for t in rois if s != t]
    return pd.DataFrame({"roi_source": [i.split("->")[0] for i in ids],
                         "roi_target": [i.split("->")[1] for i in ids],
                         "is_diagonal": False, "bsr": bsr},
                        index=pd.Index(ids, name="feature_id"))


def _is_grey(rgba):
    return np.all(np.isclose(rgba[..., :3], GREY, atol=1e-6), axis=-1) & (rgba[..., 3] > 0)


def test_nan_bsr_cell_is_grey_not_transparent():
    df = _bsr_features([4.0, np.nan, -3.5, 1.0, np.nan, 2.0])
    rois = ["R1", "R2", "R3"]
    shown = df["bsr"].abs() >= 2.58
    fig = plot_matrix(df, rois, value="bsr", shown=shown, shown_label="|BSR| ≥ 2.58", grey_nan=True)
    rgba = fig.axes[0].images[0].get_array()
    # R1->R3 (NaN) sits at [row R3, col R1] = [2, 0]; R2->R3 (NaN) at [2, 1]
    assert _is_grey(rgba)[2, 0] and _is_grey(rgba)[2, 1]
    assert (rgba[np.eye(3, dtype=bool), 3] == 0).all()         # no feature → still transparent (D30)
    assert _is_grey(rgba).sum() == 4                           # two NaN + two below threshold
    assert "2 NaN (grey)" in fig.axes[0].get_title()
    # without grey_nan (every other matrix figure) the NaN cell stays transparent, as before
    rgba0 = plot_matrix(df, rois, value="bsr", shown=shown).axes[0].images[0].get_array()
    assert rgba0[2, 0, 3] == 0


def test_bsr_matrix_of_a_run_without_bootstraps_is_all_grey(tmp_path):
    lo, hi = _bundles(tmp_path, n=16)
    res = run_plsc(lo, hi, "toy", settings=PlscSettings(n_permutations=19, n_bootstraps=0),
                   results_root=tmp_path / "r", run_id="nb")
    fig = cviz._draw_bsr_matrix(res, "ec_offdiag", None, "file")
    rgba = fig.axes[0].images[0].get_array()
    n_feat = len(res.blocks["ec_offdiag"].saliences.query("lv == 1"))
    assert _is_grey(rgba).sum() == n_feat                      # every feature grey, none white
    assert render_run(res.path, out_dir=tmp_path / "f")


def test_nan_bsr_bar_is_marked():
    rois = ["R1", "R2", "R3", "R4"]
    df = pd.DataFrame({"roi_source": rois, "roi_target": rois, "is_diagonal": True,
                       "bsr": [3.0, np.nan, -1.0, np.nan]},
                      index=pd.Index([f"{r}->{r}" for r in rois], name="feature_id"))
    fig = plot_bsr_bars(df, rois)
    ax = fig.axes[0]
    marks = [c for c in ax.collections if len(c.get_offsets()) == 2]
    assert len(marks) == 1
    np.testing.assert_allclose(np.asarray(marks[0].get_offsets()), [[1, 0], [3, 0]])
    title = ax.get_title()
    assert "2 NaN (× on the zero line)" in title
    # R149: the sign line names the second folder, not "the high condition"
    assert "task: in the second folder" in title and "high condition" not in title


# --- R150: direction-pairs and within-bars x labels -------------------------------------------

def test_x_labels_say_second_minus_first_folder(tmp_path):
    lo, hi = _paired_bundles(tmp_path / "mu", n_subj=16, effect_conn="R3->R1", effect=2.0, seed=1)
    res = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(
        n_permutations=20, seed=0, blocks=("ec_offdiag", "ec_asym", "ec_self")),
        results_root=tmp_path / "r", run_id="mu")
    fig = plot_direction_pairs(res.blocks["ec_asym"].features, res.blocks["ec_offdiag"].features)
    assert fig.axes[0].get_xlabel() == "directed mean_diff (second − first folder)"
    feats = res.blocks["ec_self"].features
    fig = plot_within_bars(feats, value="mean_diff", roi_names=cviz.roi_names_of(res))
    labels = {ax.get_xlabel() for ax in fig.axes} | {ax.get_ylabel() for ax in fig.axes}
    assert "mean_diff (second − first folder)" in labels
    assert not any("condition" in s for s in labels)


# --- D25 amendment: the paired caveat on reliability_effect ------------------------------------

def test_reliability_effect_title_carries_the_paired_caveat(tmp_path):
    lo, hi = _paired_bundles(tmp_path / "mu", n_subj=16, effect_conn="R3->R1", effect=2.0, seed=1)
    res = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(n_permutations=20, blocks=("ec_offdiag",)),
                              results_root=tmp_path / "r", run_id="mu")
    assert res.manifest["design"] == "paired"
    title = cviz._draw_reliability(res, "ec_offdiag", None, "file").axes[0].get_title()
    assert PAIRED_CEILING_NOTE in title and "descriptive" in title
    res.manifest["design"] = "unpaired"                          # the same call on an unpaired run: no caveat
    title = cviz._draw_reliability(res, "ec_offdiag", None, "file").axes[0].get_title()
    assert PAIRED_CEILING_NOTE not in title
