"""Subject-table alignment (adapter side of D6, interface ① §1.8)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity.covariates import (
    CovariateError,
    attach_covariates,
    load_covariates,
)


def _sample_meta(subs=("S1", "S2", "S3"), labels=("0", "1")):
    """Paired sample_meta as assemble_two_group builds it: all low rows, then all high.

    sample_meta keeps its ``source_folder`` column; the *table* side is ``condition``.
    """
    return pd.DataFrame({
        "subject_id": list(subs) * 2,
        "source_folder": [labels[0]] * len(subs) + [labels[1]] * len(subs),
        "group": [0] * len(subs) + [1] * len(subs),
    })


def _subject_table():
    return pd.DataFrame({"subject_id": ["S3", "S1", "S2"], "age": [30.0, 20.0, 25.0],
                         "sex": [1, 0, 1]})


def _session_table():
    return pd.DataFrame({
        "subject_id": ["S1", "S1", "S2", "S2", "S3", "S3"],
        "condition":  ["0", "1"] * 3,
        "hr":         [60.0, 70.0, 61.0, 71.0, 62.0, 72.0],
        "temp":       [36.5, 37.0, 36.6, 37.1, 36.7, 37.2],
    })


def test_subject_level_table_repeats_value_on_both_rows():
    out = load_covariates(_subject_table(), _sample_meta(), ("age", "sex"))
    assert out.shape == (6, 2) and out.dtype == float
    np.testing.assert_array_equal(out[:, 0], [20, 25, 30, 20, 25, 30])
    np.testing.assert_array_equal(out[:, 1], [0, 1, 1, 0, 1, 1])


def test_per_session_table_aligns_per_row():
    out = load_covariates(_session_table(), _sample_meta(), ("hr", "temp"))
    np.testing.assert_array_equal(out[:, 0], [60, 61, 62, 70, 71, 72])
    np.testing.assert_allclose(out[:, 1], [36.5, 36.6, 36.7, 37.0, 37.1, 37.2])


def test_column_order_follows_covariates_argument():
    a = load_covariates(_session_table(), _sample_meta(), ("hr", "temp"))
    b = load_covariates(_session_table(), _sample_meta(), ("temp", "hr"))
    np.testing.assert_array_equal(a[:, ::-1], b)


def test_csv_path_and_dataframe_identical(tmp_path):
    path = tmp_path / "cov.csv"
    _session_table().to_csv(path, index=False)
    a = load_covariates(_session_table(), _sample_meta(), ("hr",))
    b = load_covariates(path, _sample_meta(), ("hr",))
    c = load_covariates(str(path), _sample_meta(), ("hr",))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


def test_missing_subject_names_it():
    with pytest.raises(CovariateError, match=r"no matching subject-table row.*'S3'"):
        load_covariates(_subject_table().iloc[1:], _sample_meta(), ("age",))


def test_missing_session_row_names_the_key():
    with pytest.raises(CovariateError, match=r"\('S2', '1'\)"):
        load_covariates(_session_table().drop(index=3), _sample_meta(), ("hr",))


def test_missing_column_names_it():
    with pytest.raises(CovariateError, match=r"missing from the subject table: 'bmi'"):
        load_covariates(_subject_table(), _sample_meta(), ("age", "bmi"))


def test_repeated_ids_without_condition_column_raise_naming_them():
    rep = pd.concat([_subject_table(), _subject_table().iloc[[1, 2]]])
    with pytest.raises(CovariateError, match=r"repeat.*no 'condition' column: 'S1', 'S2'"):
        load_covariates(rep, _sample_meta(), ("age",))


def test_duplicate_session_key_names_it():
    dup = pd.concat([_session_table(), _session_table().iloc[[1]]])
    with pytest.raises(CovariateError, match=r"duplicate keys.*\('S1', '1'\)"):
        load_covariates(dup, _sample_meta(), ("hr",))


def test_legacy_source_folder_column_rejected():
    t = _session_table().rename(columns={"condition": "source_folder"})
    with pytest.raises(CovariateError, match=r"'source_folder'.*named 'condition'"):
        load_covariates(t, _sample_meta(), ("hr",))


def test_non_numeric_column_names_it_and_points_upstream():
    t = _subject_table()
    t["sex"] = ["M", "F", "M"]
    with pytest.raises(CovariateError, match=r"non-numeric.*'sex'.*0/1 upstream"):
        load_covariates(t, _sample_meta(), ("age", "sex"))


def test_non_finite_value_names_column_and_subject():
    t = _subject_table()
    t.loc[t.subject_id == "S2", "age"] = np.nan
    with pytest.raises(CovariateError, match=r"non-finite.*'age'.*'S2'"):
        load_covariates(t, _sample_meta(), ("age",))


def test_unknown_condition_value_raises():
    t = _session_table()
    t.loc[0, "condition"] = "mid"
    with pytest.raises(CovariateError, match=r"'mid'.*not in folder_labels"):
        load_covariates(t, _sample_meta(), ("hr",))


def test_custom_folder_labels_accepted():
    t = _session_table().replace({"0": "placebo", "1": "drug"})
    out = load_covariates(t, _sample_meta(labels=("placebo", "drug")), ("hr",),
                          folder_labels=("placebo", "drug"))
    np.testing.assert_array_equal(out[:, 0], [60, 61, 62, 70, 71, 72])


def test_no_subject_id_column_raises():
    with pytest.raises(CovariateError, match="no 'subject_id' column"):
        load_covariates(pd.DataFrame({"id": ["S1"], "age": [1.0]}), _sample_meta(), ("age",))


# --- integer subject ids -----------------------------------------------------

BUNDLE_IDS = ("Subject007", "Subject012", "Subject103")


def _int_table(ids=(12, 103, 7)):
    return pd.DataFrame({"subject_id": list(ids), "age": [25.0, 30.0, 20.0]})


def test_integer_ids_match_embedded_bundle_integers():
    out = load_covariates(_int_table(), _sample_meta(subs=BUNDLE_IDS), ("age",))
    np.testing.assert_array_equal(out[:, 0], [20, 25, 30, 20, 25, 30])


def test_integer_ids_from_csv(tmp_path):
    path = tmp_path / "cov.csv"
    _int_table().to_csv(path, index=False)
    out = load_covariates(path, _sample_meta(subs=BUNDLE_IDS), ("age",))
    np.testing.assert_array_equal(out[:, 0], [20, 25, 30, 20, 25, 30])


def test_all_digit_string_ids_match_like_integers():
    t = _int_table(ids=("12", "103", "007"))
    out = load_covariates(t, _sample_meta(subs=BUNDLE_IDS), ("age",))
    np.testing.assert_array_equal(out[:, 0], [20, 25, 30, 20, 25, 30])


def test_integer_ids_per_session_table():
    t = pd.DataFrame({
        "subject_id": [7, 7, 12, 12, 103, 103],
        "condition": ["0", "1"] * 3,
        "hr": [60.0, 70.0, 61.0, 71.0, 62.0, 72.0],
    })
    out = load_covariates(t, _sample_meta(subs=BUNDLE_IDS), ("hr",))
    np.testing.assert_array_equal(out[:, 0], [60, 61, 62, 70, 71, 72])


def test_integer_ids_unmatched_bundle_row_names_it():
    with pytest.raises(CovariateError, match=r"no matching subject-table row.*'Subject103'"):
        load_covariates(_int_table(ids=(12, 7, 999)), _sample_meta(subs=BUNDLE_IDS), ("age",))


def test_integer_ids_with_ambiguous_bundle_integers_raise():
    subs = ("Subject007", "sub7_run2", "Subject012")
    with pytest.raises(CovariateError, match=r"ambiguous.*'Subject007', 'sub7_run2', 7"):
        load_covariates(_int_table(ids=(7, 12, 5)), _sample_meta(subs=subs), ("age",))


def test_integer_ids_with_digitless_bundle_id_raise():
    subs = ("Subject007", "control", "Subject012")
    with pytest.raises(CovariateError, match=r"embed no integer: 'control'"):
        load_covariates(_int_table(ids=(7, 12, 5)), _sample_meta(subs=subs), ("age",))


def test_string_ids_keep_exact_matching():
    # "7" is not tried against "Subject007" when the column is not all-digit
    t = pd.DataFrame({"subject_id": ["Subject007", "12", "Subject103"], "age": [1.0, 2.0, 3.0]})
    with pytest.raises(CovariateError, match=r"no matching subject-table row.*'Subject012'"):
        load_covariates(t, _sample_meta(subs=BUNDLE_IDS), ("age",))


def test_attach_covariates_replaces_confounds_and_empty_is_noop(dataset_factory):
    n_subj = 3
    X = np.zeros((2 * n_subj, 4))
    ds = dataset_factory(X, [0] * n_subj + [1] * n_subj, ["S1", "S2", "S3"] * 2)
    ds = dataclasses.replace(ds, sample_meta=_sample_meta())

    assert attach_covariates(ds, _subject_table(), ()) is ds
    out = attach_covariates(ds, _subject_table(), ("age",))
    assert out is not ds and out.confounds.shape == (6, 1)
    np.testing.assert_array_equal(out.X, ds.X)
    np.testing.assert_array_equal(out.confounds[:, 0], [20, 25, 30, 20, 25, 30])


def test_subject_tables_with_a_utf8_bom_keep_their_first_column_name(tmp_path):
    # Excel's "CSV UTF-8" byte-order mark: pandas' read_csv drops it, so the first column is
    # still "subject_id" in both subject-table readers (a regression guard, no code change).
    from bcx_analyze.connectivity.covariates import _read_table
    from bcx_analyze.connectivity.outcome import read_subject_table

    p = tmp_path / "subjects.csv"
    p.write_bytes(b"\xef\xbb\xbfsubject_id,age\r\nS1,20\r\nS2,25\r\n")
    assert list(_read_table(p).columns) == ["subject_id", "age"]
    table, name = read_subject_table(p)
    assert list(table.columns) == ["subject_id", "age"] and name == "subjects.csv"
