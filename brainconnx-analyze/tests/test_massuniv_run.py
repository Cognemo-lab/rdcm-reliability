"""End-to-end test for the mass-univariate connectivity runner (interface ③)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import load_roi_set, run_mass_univariate
from bcx_analyze.connectivity.massuniv_run import MassUnivSettings
from bcx_analyze.core.massuniv import MassUnivariateError, benjamini_hochberg
from bcx_analyze.core.results import FEATURE_COLUMNS

LABEL = "toy"
ROIS = ["R1", "R2", "R3"]
CONN = [f"{s}->{t}" for s in ROIS for t in ROIS]          # 9 connections, column-major-ish
OFFDIAG = [c for c in CONN if c.split("->")[0] != c.split("->")[1]]
ALL_MATRICES = ("ec", "fc", "fc1", "fc2", "a1", "a2")


def conn_labels(rois) -> list[str]:
    """Column-major connection labels (source outer, target inner) for a ROI list."""
    return [f"{s}->{t}" for s in rois for t in rois]


def _write_bundle(export: Path, subs, base: dict[str, np.ndarray], rois=ROIS):
    """Write a bundle from pre-built [n_subj, n_conn] matrices, all subjects usable.

    ``rois`` defaults to the 3-ROI toy; pass a longer list (with matrices sized
    to ``len(rois) ** 2`` columns) for graph-shaped tests such as NBS.
    """
    conn = conn_labels(rois)
    export.mkdir(parents=True, exist_ok=True)
    n = len(subs)
    for key in ALL_MATRICES:
        df = pd.DataFrame(base[key], columns=conn)
        df.insert(0, "subject_id", subs)
        df.to_parquet(export / f"{key}_{LABEL}.parquet", index=False)

    # Labels sidecar: human-facing only (the loader rebuilds labels from roi_names).
    pd.DataFrame({
        "index": range(1, len(conn) + 1), "label": conn,
        "source_roi": [c.split("->")[0] for c in conn],
        "target_roi": [c.split("->")[1] for c in conn],
    }).to_csv(export / f"ec_{LABEL}_labels.csv", index=False)

    qc = pd.DataFrame({
        "subject_id": subs, "subject_id_raw": subs, "sh_available": [True] * n,
        "include_group_offdiag": [True] * n, "include_group_diag": [True] * n,
    })
    qc.to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)

    meta = {"format_version": "1", "roi_set_label": LABEL, "N_ROIs": len(rois),
            "N_connections": len(conn), "roi_names": list(rois),
            "available_matrices": list(ALL_MATRICES),
            "run_id": f"synthetic_{export.parent.name}"}
    (export / f"{LABEL}_meta.json").write_text(json.dumps(meta))


def _paired_bundles(tmp_path, n_subj=20, effect_conn="R1->R2", effect=1.5, seed=0):
    """Paired low/high bundles with a planted EC-offdiag effect in HIGH."""
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    conn_idx = CONN.index(effect_conn)

    # paired: same subjects, high = low baseline + effect on one connection
    low_base = rng.standard_normal((n_subj, len(CONN)))
    high_base = low_base + rng.standard_normal((n_subj, len(CONN))) * 0.1
    high_base[:, conn_idx] += effect

    def _bundle_matrices(base):
        return {
            "ec": base,
            "a1": base + rng.standard_normal((n_subj, len(CONN))) * 0.2,
            "a2": base + rng.standard_normal((n_subj, len(CONN))) * 0.2,
            "fc": rng.standard_normal((n_subj, len(CONN))),
            "fc1": rng.standard_normal((n_subj, len(CONN))),
            "fc2": rng.standard_normal((n_subj, len(CONN))),
        }

    _write_bundle(tmp_path / "low" / "export", subs, _bundle_matrices(low_base))
    _write_bundle(tmp_path / "high" / "export", subs, _bundle_matrices(high_base))
    return load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)


def test_end_to_end_writes_full_results_dir(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=24, effect=1.5, seed=1)
    settings = MassUnivSettings(n_permutations=200, seed=0)
    res = run_mass_univariate(
        lo, hi, LABEL, settings=settings, results_root=tmp_path / "results", run_id="run_test",
    )

    # directory shape
    d = Path(tmp_path / "results" / "run_test")
    assert (d / "manifest.json").is_file()
    for block in ("ec_offdiag", "fc"):
        assert (d / f"features_{block}.parquet").is_file()
        assert (d / f"permnull_{block}.parquet").is_file()

    # manifest fields
    m = res.manifest
    assert m["schema_version"] == "1"
    assert m["analysis"] == "mass_univariate_2group"
    assert m["design"] == "paired" and m["test"] == "paired_t"
    assert m["primary_block"] == "ec_offdiag" and m["comparison_block"] == "fc"
    assert m["blocks"] == ["ec_offdiag", "fc"]
    assert m["n_permutations"] == 200
    assert m["mcc"] == {"fdr": "benjamini_hochberg", "fwer": "permutation_max_t"}
    assert m["reliability_criterion"] == "icc_c"
    assert set(m["per_block"]) == {"ec_offdiag", "fc"}
    assert m["per_block"]["ec_offdiag"]["n_subjects"] == 24
    assert m["per_block"]["ec_offdiag"]["n_features"] == len(OFFDIAG)
    assert set(m["exclusion_report"]) == {"ec_offdiag", "fc"}
    assert set(m["source_bundles"]) == {"0", "1"}
    assert m["settings_echo"]["seed"] == 0 and m["settings_echo"]["fdr_alpha"] == 0.05


def test_end_to_end_effect_surfaces_and_columns(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=24, effect_conn="R1->R2", effect=1.5, seed=2)
    res = run_mass_univariate(
        lo, hi, LABEL, settings=MassUnivSettings(n_permutations=300, seed=0),
        results_root=tmp_path / "results", run_id="run_test",
    )
    ec = res.blocks["ec_offdiag"].features
    assert list(ec.columns) == list(FEATURE_COLUMNS)

    # planted connection is significant on every correction; reliability finite
    row = ec.loc["R1->R2"]
    assert row["p_unc"] < 1e-3
    assert row["p_fdr"] < 0.05
    assert row["p_perm"] < 0.05
    assert row["p_perm_fwer"] < 0.05
    assert np.isfinite(ec["reliability_icc_c"]).all()

    # permnull length matches n_permutations
    assert len(res.blocks["ec_offdiag"].permnull) == 300
    # FC comparison track present and not carrying the (EC-only) planted effect
    fc = res.blocks["fc"].features
    assert (fc["p_fdr"] < 0.05).sum() == 0


def test_determinism_same_seed(tmp_path):
    lo, hi = _paired_bundles(tmp_path, n_subj=18, effect=1.2, seed=3)
    kw = dict(results_root=tmp_path / "out", settings=MassUnivSettings(n_permutations=150, seed=7))
    a = run_mass_univariate(lo, hi, LABEL, run_id="a", **kw)
    b = run_mass_univariate(lo, hi, LABEL, run_id="b", **kw)
    pd.testing.assert_series_equal(
        a.blocks["ec_offdiag"].features["p_perm"],
        b.blocks["ec_offdiag"].features["p_perm"],
        check_names=False,
    )


def _identical_bundles(tmp_path, n_subj=12, seed=0):
    """Low and high bundles written from the *same* matrices (the same-folder-twice bug)."""
    rng = np.random.default_rng(seed)
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    mats = {key: rng.standard_normal((n_subj, len(CONN))) for key in ALL_MATRICES}
    _write_bundle(tmp_path / "low" / "export", subs, mats)
    _write_bundle(tmp_path / "high" / "export", subs, mats)
    return load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)


def test_identical_bundles_fail_loudly_naming_the_block(tmp_path):
    lo, hi = _identical_bundles(tmp_path)
    with pytest.raises(MassUnivariateError, match=r"block 'ec_offdiag': .*non-finite"):
        run_mass_univariate(
            lo, hi, LABEL, settings=MassUnivSettings(n_permutations=50, seed=0),
            results_root=tmp_path / "results", run_id="run_identical",
        )
    # nothing was persisted for the failed run
    assert not (tmp_path / "results" / "run_identical").exists()


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")   # its reliability is NaN
def test_constant_connection_nan_p_round_trips_and_spares_the_block(tmp_path):
    # A connection that is exactly 0 for every subject in both conditions (as sparse rDCM can
    # leave one) has a NaN t. End to end it must carry NaN in every p column through the
    # results folder, and must not poison the block's max-|t| null: the planted effect stays
    # FWER-significant and the persisted null is finite.
    rng = np.random.default_rng(3)
    n_subj = 20
    subs = [f"Subject{i:03d}" for i in range(n_subj)]
    const, effect = CONN.index("R2->R3"), CONN.index("R1->R2")
    low = rng.standard_normal((n_subj, len(CONN)))
    high = low + rng.standard_normal((n_subj, len(CONN))) * 0.1
    high[:, effect] += 1.5

    def matrices(base):
        out = {"ec": base.copy(),
               "a1": base + rng.standard_normal(base.shape) * 0.2,
               "a2": base + rng.standard_normal(base.shape) * 0.2,
               "fc": rng.standard_normal(base.shape),
               "fc1": rng.standard_normal(base.shape),
               "fc2": rng.standard_normal(base.shape)}
        for key in ("ec", "a1", "a2"):
            out[key][:, const] = 0.0
        return out

    _write_bundle(tmp_path / "low" / "export", subs, matrices(low))
    _write_bundle(tmp_path / "high" / "export", subs, matrices(high))
    lo, hi = load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)
    res = run_mass_univariate(lo, hi, LABEL,
                              settings=MassUnivSettings(blocks=("ec_offdiag",), n_permutations=500, seed=0),
                              results_root=tmp_path / "results", run_id="run_const")

    feats = res.blocks["ec_offdiag"].features                  # read back from the folder
    for col in ("t", "p_unc", "p_fdr", "p_perm", "p_perm_fwer"):
        assert np.isnan(feats.loc["R2->R3", col]), col
    others = feats.drop(index="R2->R3")
    for col in ("p_unc", "p_fdr", "p_perm", "p_perm_fwer"):
        assert np.isfinite(others[col]).all(), col
    assert feats.loc["R1->R2", "p_perm_fwer"] < 0.01
    assert np.isfinite(res.blocks["ec_offdiag"].permnull["max_abs_t"]).all()
    # BH counted only the finite p_unc
    np.testing.assert_allclose(others["p_fdr"], benjamini_hochberg(others["p_unc"].to_numpy()))
