"""End-to-end tests for the PLSC connectivity runner (interface ③ ``analysis="plsc"``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bcx_analyze.connectivity.covariates as covariates_mod
from bcx_analyze.connectivity import (
    CovariateError,
    MassUnivSettings,
    PlscSettings,
    group_bundle,
    load_roi_groups,
    load_roi_set,
    plsc_dataset,
    run_mass_univariate,
    run_plsc,
)
from bcx_analyze.connectivity.viz import plot_matrix, plsc_lv_table, render_run
from bcx_analyze.core.confounds import residualize
from bcx_analyze.core.plsc import task_pls
from bcx_analyze.core.results import (
    PLSC_DESIGN_COLUMNS,
    PLSC_LV_COLUMNS,
    PLSC_PERMNULL_COLUMNS,
    PLSC_SALIENCE_COLUMNS,
    PLSC_SCORE_COLUMNS,
    PlscBlockResults,
    ResultsError,
    read_results,
    write_results,
)

LABEL = "toy"
ROIS = ["R1", "R2", "R3", "R4"]
N = len(ROIS)
MATS = ("ec", "fc", "fc1", "fc2", "a1", "a2")
FAST = dict(n_permutations=49, n_bootstraps=49)


def _flat(A):
    """[n, N, N] matrices (A[:, target, source]) → [n, N²] in column-major label order (source outer)."""
    return A.transpose(0, 2, 1).reshape(A.shape[0], -1)


def _sym(A):
    return (A + A.transpose(0, 2, 1)) / 2


def _write_bundle(folder: Path, subs, mats: dict[str, np.ndarray], rois=ROIS):
    export = folder / "export"
    export.mkdir(parents=True, exist_ok=True)
    conn = [f"{s}->{t}" for s in rois for t in rois]
    for key in MATS:
        df = pd.DataFrame(_flat(mats[key]), columns=conn)
        df.insert(0, "subject_id", subs)
        df.to_parquet(export / f"{key}_{LABEL}.parquet", index=False)
    n = len(subs)
    pd.DataFrame({"subject_id": subs, "subject_id_raw": subs, "sh_available": True,
                  "include_group_offdiag": [True] * n, "include_group_diag": [True] * n}
                 ).to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)
    meta = {"format_version": "1", "roi_set_label": LABEL, "N_ROIs": len(rois),
            "N_connections": len(conn), "roi_names": list(rois),
            "available_matrices": list(MATS), "run_id": f"synthetic_{folder.name}"}
    (export / f"{LABEL}_meta.json").write_text(json.dumps(meta))


def _mats(rng, base_ec, base_fc, fc_asym=False):
    fc = base_fc.copy()
    if fc_asym:
        fc[:, 0, 1] += 0.5                                  # breaks FC symmetry
    return {
        "ec": base_ec,
        "a1": base_ec + 0.2 * rng.standard_normal(base_ec.shape),
        "a2": base_ec + 0.2 * rng.standard_normal(base_ec.shape),
        "fc": fc,
        "fc1": _sym(base_fc + 0.2 * rng.standard_normal(base_fc.shape)),
        "fc2": _sym(base_fc + 0.2 * rng.standard_normal(base_fc.shape)),
    }


def _bundles(tmp_path, n=16, effect=1.5, seed=0, unpaired=False, fc_asym=False):
    """low/high bundles; high adds ``effect`` to EC R1->R2 (A[1, 0]), to FC R1<>R2 and to R3's self."""
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n)]
    ec = rng.standard_normal((n, N, N))
    fc = _sym(rng.standard_normal((n, N, N)))
    ec_hi = ec + 0.3 * rng.standard_normal((n, N, N))
    fc_hi = _sym(fc + 0.3 * rng.standard_normal((n, N, N)))
    ec_hi[:, 1, 0] += effect
    ec_hi[:, 2, 2] += effect
    fc_hi[:, 0, 1] += effect
    fc_hi[:, 1, 0] += effect
    if unpaired:
        ec_hi = rng.standard_normal((n, N, N))
        ec_hi[:, 1, 0] += effect
    hi_subs = [f"Subject{i + 100:03d}" for i in range(n)] if unpaired else subs
    _write_bundle(tmp_path / "low", subs, _mats(rng, ec, fc))
    _write_bundle(tmp_path / "high", hi_subs, _mats(rng, ec_hi, fc_hi, fc_asym=fc_asym))
    return load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)


def _table(lo, labels=("placebo", "Drug"), seed=0):
    """Long subject table: per-session score (the drug session's tracks EC R1->R2) + heart rate."""
    rng = np.random.default_rng(seed)
    rows = []
    for sid in lo.subject_ids:
        for cond in labels:
            rows.append({"subject_id": sid, "condition": cond,
                         "score": float(rng.standard_normal()), "hr": float(60 + 5 * rng.standard_normal())})
    return pd.DataFrame(rows)


# --- task mode ----------------------------------------------------------------------------

def test_task_end_to_end_tables_and_manifest(tmp_path):
    lo, hi = _bundles(tmp_path)
    res = run_plsc(lo, hi, LABEL, settings=PlscSettings(**FAST), results_root=tmp_path / "r",
                   run_id="plsc_t", folder_labels=("placebo", "Drug"))
    d = tmp_path / "r" / "plsc_t"
    for block in ("ec_offdiag", "ec_self", "fc"):
        for table in ("lvs", "saliences", "scores", "design", "permnull"):
            assert (d / f"{table}_{block}.parquet").is_file()
    m = res.manifest
    assert m["analysis"] == "plsc" and m["mode"] == "task" and m["design"] == "paired"
    assert m["blocks"] == ["ec_offdiag", "ec_self", "fc"]
    assert m["n_permutations"] == 49 and m["n_bootstraps"] == 49 and m["ci"] == 0.95
    assert m["covariates"] == [] and m["confound_adjustment"] is None
    assert set(m["source_bundles"]) == {"placebo", "Drug"} and set(m["ec_symmetry"]) == {"placebo", "Drug"}
    pb = m["per_block"]
    assert pb["ec_offdiag"]["n_features"] == N * (N - 1)
    assert pb["ec_self"]["n_features"] == N
    assert pb["fc"]["n_features"] == N * (N - 1) // 2 and pb["fc"]["fc_deduplicated"] is True
    assert pb["ec_offdiag"]["n_rows"] == 32 and pb["ec_offdiag"]["n_subjects"] == 16
    assert all(pb[b]["n_lvs"] == 1 for b in pb)
    assert "runtime_s" in pb["fc"] and "tol" in pb["fc"]
    assert m["settings_echo"]["blocks"] == ["ec_offdiag", "ec_self", "fc"]

    blk = res.blocks["ec_offdiag"]
    assert isinstance(blk, PlscBlockResults) and blk.mode == "task"
    for table, cols in (("lvs", PLSC_LV_COLUMNS), ("saliences", PLSC_SALIENCE_COLUMNS),
                        ("scores", PLSC_SCORE_COLUMNS), ("design", PLSC_DESIGN_COLUMNS["task"]),
                        ("permnull", PLSC_PERMNULL_COLUMNS)):
        assert set(cols) <= set(getattr(blk, table).columns), table
    sal = plsc_lv_table(blk.saliences)
    assert sal["bsr"].abs().idxmax() == "R1->R2" and sal.loc["R1->R2", "bsr"] > 0
    assert plsc_lv_table(res.blocks["ec_self"].saliences)["bsr"].abs().idxmax() == "R3->R3"
    design = blk.design.set_index("condition")
    assert list(blk.design["condition"]) == ["placebo", "Drug"]
    assert design.loc["Drug", "design_score"] > 0 > design.loc["placebo", "design_score"]
    assert blk.lvs["p_perm"].iloc[0] == pytest.approx(1 / 50)
    assert len(blk.permnull) == 49 and len(blk.scores) == 32
    assert set(blk.scores["condition"]) == {"placebo", "Drug"}


def test_unpaired_task(tmp_path):
    lo, hi = _bundles(tmp_path, unpaired=True)
    res = run_plsc(lo, hi, LABEL, settings=PlscSettings(blocks=("ec_offdiag",), **FAST),
                   results_root=tmp_path / "r", run_id="u")
    assert res.manifest["design"] == "unpaired"
    assert plsc_lv_table(res.blocks["ec_offdiag"].saliences)["bsr"].abs().idxmax() == "R1->R2"


def test_artifact_round_trip_and_validators(tmp_path):
    lo, hi = _bundles(tmp_path)
    res = run_plsc(lo, hi, LABEL, settings=PlscSettings(blocks=("ec_offdiag", "fc"), **FAST),
                   results_root=tmp_path / "r", run_id="a")
    manifest = {k: v for k, v in res.manifest.items() if k not in ("schema_version", "code")}  # both stamped
    write_results(tmp_path / "r2", "b", manifest, res.blocks)
    back = read_results(tmp_path / "r2" / "b")
    for block in ("ec_offdiag", "fc"):
        for table in ("lvs", "saliences", "scores", "design", "permnull"):
            pd.testing.assert_frame_equal(getattr(back.blocks[block], table), getattr(res.blocks[block], table))
    blk = res.blocks["fc"]
    with pytest.raises(ResultsError, match="missing pinned columns"):
        write_results(tmp_path / "r3", "c", manifest,
                      {"fc": PlscBlockResults(mode="task", lvs=blk.lvs, saliences=blk.saliences.drop(columns="bsr"),
                                              scores=blk.scores, design=blk.design, permnull=blk.permnull)})
    with pytest.raises(ResultsError, match="mode"):
        write_results(tmp_path / "r3", "d", manifest,
                      {"fc": PlscBlockResults(mode="nope", lvs=blk.lvs, saliences=blk.saliences,
                                              scores=blk.scores, design=blk.design, permnull=blk.permnull)})


def test_reliability_matches_mass_univariate(tmp_path):
    lo, hi = _bundles(tmp_path)
    pl = run_plsc(lo, hi, LABEL, settings=PlscSettings(blocks=("ec_offdiag",), **FAST),
                  results_root=tmp_path / "r", run_id="p")
    mu = run_mass_univariate(lo, hi, LABEL, settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=10),
                             results_root=tmp_path / "r", run_id="m")
    rel = plsc_lv_table(pl.blocks["ec_offdiag"].saliences)["reliability_icc_c"]
    pd.testing.assert_series_equal(rel, mu.blocks["ec_offdiag"].features["reliability_icc_c"].reindex(rel.index),
                                   check_names=False, check_index_type=False)
    assert rel.notna().all()


# --- FC dedupe --------------------------------------------------------------------------------

def test_fc_dedupe_ids_and_asymmetric_refused(tmp_path):
    lo, hi = _bundles(tmp_path)
    data = plsc_dataset(lo, hi, "fc", settings=PlscSettings())
    assert data.dataset.feature_ids == ["R1<>R2", "R1<>R3", "R1<>R4", "R2<>R3", "R2<>R4", "R3<>R4"]
    assert data.dataset.feature_meta["roi_source"].tolist() == ["R1", "R1", "R1", "R2", "R2", "R3"]
    assert set(data.dataset.aux) == {"half1", "half2"} and data.dataset.aux["half1"].shape == data.dataset.X.shape
    lo2, hi2 = _bundles(tmp_path / "asym", fc_asym=True)
    with pytest.raises(ValueError, match="not symmetric"):
        plsc_dataset(lo2, hi2, "fc", settings=PlscSettings())


def test_duplicated_columns_scale_scores_not_inference(tmp_path):
    lo, hi = _bundles(tmp_path)
    ds = plsc_dataset(lo, hi, "fc", settings=PlscSettings()).dataset
    X_dup = np.hstack([ds.X, ds.X])                       # every pair twice, as the raw fc block carries it
    a = task_pls(ds.X, ds.y, ds.groups, n_perm=99, n_boot=99, seed=0)
    b = task_pls(X_dup, ds.y, ds.groups, n_perm=99, n_boot=99, seed=0)
    np.testing.assert_allclose(b.p_perm, a.p_perm)
    np.testing.assert_allclose(b.pct_covariance, a.pct_covariance)
    P = ds.n_features
    np.testing.assert_allclose(b.bsr[:P], a.bsr, rtol=1e-8)
    np.testing.assert_allclose(b.bsr[P:], a.bsr, rtol=1e-8)
    r2 = np.sqrt(2.0)
    np.testing.assert_allclose(b.singular_values, r2 * a.singular_values)
    np.testing.assert_allclose(b.brain_scores, r2 * a.brain_scores)
    np.testing.assert_allclose(b.design_scores, r2 * a.design_scores)


# --- covariates ---------------------------------------------------------------------------------

def test_covariates_residualised_once_per_block(tmp_path, monkeypatch):
    lo, hi = _bundles(tmp_path)
    table = _table(lo)
    calls = []
    real = covariates_mod.residualize

    def counting(X, C, *a, **k):
        calls.append(X.shape)
        return real(X, C, *a, **k)

    monkeypatch.setattr(covariates_mod, "residualize", counting)
    settings = PlscSettings(blocks=("ec_offdiag", "fc"), covariates=("hr",), **FAST)
    res = run_plsc(lo, hi, LABEL, settings=settings, results_root=tmp_path / "r", run_id="c",
                   folder_labels=("placebo", "Drug"), covariates_table=table)
    assert len(calls) == 2                                  # once per block, never per resample
    assert res.manifest["covariates"] == ["hr"]
    assert res.manifest["confound_adjustment"] == "ols_residualization_pre_test"
    raw = plsc_dataset(lo, hi, "ec_offdiag", settings=PlscSettings(), folder_labels=("placebo", "Drug"))
    adj = plsc_dataset(lo, hi, "ec_offdiag", settings=settings, folder_labels=("placebo", "Drug"),
                       covariates_table=table)
    np.testing.assert_allclose(adj.dataset.X, residualize(raw.dataset.X, adj.dataset.confounds))


# --- behavioural mode ------------------------------------------------------------------------------

def _behav_settings(**kw):
    return PlscSettings(mode="behavioural", blocks=("ec_offdiag",), y_columns=("score",), **FAST, **kw)


def test_behavioural_single_session_listwise_drop_echo(tmp_path):
    lo, hi = _bundles(tmp_path, n=20)
    table = _table(lo)
    ids = lo.subject_ids
    table = table[~((table.subject_id == ids[0]) & (table.condition == "Drug"))]     # no Drug row
    table.loc[(table.subject_id == ids[1]) & (table.condition == "Drug"), "score"] = np.nan
    table.loc[(table.subject_id == ids[2]) & (table.condition == "Drug"), "hr"] = np.nan
    table.loc[(table.subject_id == ids[3]) & (table.condition == "placebo"), "score"] = np.nan  # not the X session
    res = run_plsc(lo, hi, LABEL, settings=_behav_settings(behav_x="Drug", covariates=("hr",)),
                   results_root=tmp_path / "r", run_id="b", folder_labels=("placebo", "Drug"),
                   subject_table=table, covariates_table=table)
    m = res.manifest
    assert m["mode"] == "behavioural" and m["design"] == "single" and m["behav_x"] == "Drug"
    dropped = m["per_block"]["ec_offdiag"]["dropped"]
    assert dropped["not_in_table"] == [ids[0]]
    assert dropped["missing_y"] == {"score": [ids[1]]}
    assert dropped["missing_covariate"] == {"hr": [ids[2]]}
    assert dropped["n_dropped"] == 3 and m["per_block"]["ec_offdiag"]["n_rows"] == 17
    blk = res.blocks["ec_offdiag"]
    assert set(PLSC_DESIGN_COLUMNS["behavioural"]) <= set(blk.design.columns)
    assert blk.design["stratum"].tolist() == ["Drug"] and blk.design["y_column"].tolist() == ["score"]
    assert set(blk.scores["condition"]) == {"Drug"}
    assert set(m["source_bundles"]) == {"placebo", "Drug"}


def test_behavioural_y_from_the_x_session_and_lv_corr(tmp_path):
    lo, hi = _bundles(tmp_path, n=20)
    table = _table(lo)
    settings = _behav_settings(behav_x="Drug")
    data = plsc_dataset(lo, hi, "ec_offdiag", settings=settings, folder_labels=("placebo", "Drug"),
                        subject_table=table)
    drug = table[table.condition == "Drug"].set_index("subject_id")["score"]
    np.testing.assert_allclose(data.Y[:, 0], drug.loc[data.dataset.sample_meta["subject_id"]].to_numpy())
    np.testing.assert_allclose(data.dataset.X, hi.matrices["ec"].loc[data.dataset.groups, data.dataset.feature_ids])
    res = run_plsc(lo, hi, LABEL, settings=settings, results_root=tmp_path / "r", run_id="y",
                   folder_labels=("placebo", "Drug"), subject_table=table)
    blk = res.blocks["ec_offdiag"]
    bs = blk.scores[blk.scores.lv == 1]["brain_score"].to_numpy()
    y = drug.loc[blk.scores[blk.scores.lv == 1]["subject_id"]].to_numpy()
    assert blk.design["lv_corr"].iloc[0] == pytest.approx(np.corrcoef(bs, y)[0, 1])


def test_behavioural_difference(tmp_path):
    lo, hi = _bundles(tmp_path, n=20)
    table = _table(lo)
    settings = _behav_settings(behav_x="difference")
    data = plsc_dataset(lo, hi, "ec_offdiag", settings=settings, folder_labels=("placebo", "Drug"),
                        subject_table=table)
    sids = list(data.dataset.groups)
    cols = data.dataset.feature_ids
    np.testing.assert_allclose(data.dataset.X, hi.matrices["ec"].loc[sids, cols].to_numpy()
                               - lo.matrices["ec"].loc[sids, cols].to_numpy())
    drug = table[table.condition == "Drug"].set_index("subject_id")["score"]
    np.testing.assert_allclose(data.Y[:, 0], drug.loc[sids].to_numpy())      # Y from the high folder
    assert data.design == "difference" and data.reliability.notna().all()
    res = run_plsc(lo, hi, LABEL, settings=settings, results_root=tmp_path / "r", run_id="d",
                   folder_labels=("placebo", "Drug"), subject_table=table)
    assert res.manifest["design"] == "difference"
    assert res.blocks["ec_offdiag"].design["stratum"].tolist() == ["difference"]
    lo2, hi2 = _bundles(tmp_path / "u", unpaired=True)
    with pytest.raises(ValueError, match="paired"):
        plsc_dataset(lo2, hi2, "ec_offdiag", settings=settings, subject_table=table)


def test_single_cohort_integer_ids(tmp_path):
    lo, _ = _bundles(tmp_path, n=20)
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"subject_id": range(20), "score": rng.standard_normal(20)})   # 7 ↔ Subject007
    res = run_plsc(lo, None, LABEL, settings=_behav_settings(), results_root=tmp_path / "r",
                   run_id="s", subject_table=table)
    assert res.manifest["design"] == "single" and list(res.manifest["source_bundles"]) == ["0"]
    assert res.manifest["per_block"]["ec_offdiag"]["n_rows"] == 20


def test_d3_barred_column_refused_as_y(tmp_path):
    lo, hi = _bundles(tmp_path)
    path = tmp_path / "clustered.csv"
    _table(lo).to_csv(path, index=False)
    Path(str(path) + ".clustering.json").write_text(json.dumps({"run_id": "k", "barred": ["score"]}))
    with pytest.raises(CovariateError, match="barred"):
        run_plsc(lo, hi, LABEL, settings=_behav_settings(behav_x="Drug"), results_root=tmp_path / "r",
                 folder_labels=("placebo", "Drug"), subject_table=path)


def test_settings_validation(tmp_path):
    lo, hi = _bundles(tmp_path)
    kw = dict(results_root=tmp_path / "r")
    with pytest.raises(ValueError, match="behavioural-mode"):
        run_plsc(lo, hi, LABEL, settings=PlscSettings(y_columns=("score",)), **kw)
    with pytest.raises(ValueError, match="two bundles"):
        run_plsc(lo, None, LABEL, settings=PlscSettings(), **kw)
    with pytest.raises(ValueError, match="subject_table"):
        run_plsc(lo, hi, LABEL, settings=_behav_settings(behav_x="high"), **kw)
    with pytest.raises(ValueError, match="behav_x"):
        run_plsc(lo, hi, LABEL, settings=_behav_settings(), subject_table=_table(lo), **kw)
    with pytest.raises(ValueError, match="both Y and a covariate"):
        run_plsc(lo, hi, LABEL, settings=_behav_settings(behav_x="high", covariates=("score",)),
                 subject_table=_table(lo), covariates_table=_table(lo), **kw)
    with pytest.raises(ValueError, match="mode"):
        run_plsc(lo, hi, LABEL, settings=PlscSettings(mode="predictive"), **kw)


# --- grouped bundles + figures -----------------------------------------------------------------------

def test_grouped_bundles_with_within_and_pair_blocks(tmp_path):
    lo, hi = _bundles(tmp_path)
    gfile = tmp_path / "groups.csv"
    gfile.write_text("A\nA\nB\nB\n")
    grouping = load_roi_groups(gfile, ROIS)
    glo, ghi = group_bundle(lo, grouping), group_bundle(hi, grouping)
    blocks = ("ec_offdiag", "ec_within", "fc", "fc_within", "ec_asym", "ec_sym")
    res = run_plsc(glo, ghi, LABEL, settings=PlscSettings(blocks=blocks, **FAST),
                   results_root=tmp_path / "r", run_id="g")
    pb = res.manifest["per_block"]
    assert [pb[b]["n_features"] for b in blocks] == [2, 2, 1, 2, 1, 1]
    paths = render_run(tmp_path / "r" / "g")
    names = {p.name for p in paths}
    assert "plsc__ec_within__bsr_bars.png" in names and "plsc__fc__bsr_matrix.png" in names
    assert "plsc__ec_asym__bsr_matrix.png" in names


def test_figures_render_task_and_behavioural(tmp_path):
    lo, hi = _bundles(tmp_path, n=20)
    run_plsc(lo, hi, LABEL, settings=PlscSettings(**FAST), results_root=tmp_path / "r", run_id="t")
    names = {p.name for p in render_run(tmp_path / "r" / "t", bsr_threshold=6.3)}
    assert names == {f"plsc__{b}__{f}.png" for b in ("ec_offdiag", "fc") for f in
                     ("bsr_matrix", "design_scores", "null_singular_value")} | {
                     f"plsc__ec_self__{f}.png" for f in ("bsr_bars", "design_scores", "null_singular_value")}
    run_plsc(lo, hi, LABEL, settings=_behav_settings(behav_x="Drug", ), results_root=tmp_path / "r", run_id="b",
             folder_labels=("placebo", "Drug"), subject_table=_table(lo))
    names = {p.name for p in render_run(tmp_path / "r" / "b")}
    assert "plsc__ec_offdiag__design_scores.png" in names and "plsc__ec_offdiag__bsr_matrix.png" in names


def test_bsr_threshold_greys_cells(tmp_path):
    lo, hi = _bundles(tmp_path)
    res = run_plsc(lo, hi, LABEL, settings=PlscSettings(blocks=("ec_offdiag",), **FAST),
                   results_root=tmp_path / "r", run_id="t")
    feats = plsc_lv_table(res.blocks["ec_offdiag"].saliences)
    n_big = int((feats["bsr"].abs() >= 2.58).sum())
    fig = plot_matrix(feats, ROIS, value="bsr", shown=feats["bsr"].abs() >= 2.58, shown_label="|BSR| ≥ 2.58")
    assert f"|BSR| ≥ 2.58: {n_big} of {len(feats)} shown" in fig.axes[0].get_title()
