"""Tests for AnalysisDataset invariants (interface ②, core side)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.core import AnalysisDataset, DatasetError


def _ok(**over):
    n, p = 4, 3
    base = dict(
        X=np.zeros((n, p)),
        groups=np.array(["s1", "s1", "s2", "s2"], dtype=object),
        feature_meta=pd.DataFrame(index=pd.Index([f"f{i}" for i in range(p)], name="feature_id")),
        sample_meta=pd.DataFrame({"subject_id": ["s1", "s1", "s2", "s2"]}),
        task="classification",
        y=np.array([0, 1, 0, 1]),
    )
    base.update(over)
    return AnalysisDataset(**base)


def test_valid_dataset_constructs():
    ds = _ok(aux={"half1": np.zeros((4, 3)), "half2": np.ones((4, 3))})
    assert ds.n_samples == 4 and ds.n_features == 3
    assert ds.feature_ids == ["f0", "f1", "f2"]


def test_classification_requires_y():
    with pytest.raises(DatasetError, match="requires y"):
        _ok(y=None)


def test_groups_length_checked():
    with pytest.raises(DatasetError, match="groups"):
        _ok(groups=np.array(["s1", "s2"], dtype=object))


def test_aux_must_match_X_shape():
    with pytest.raises(DatasetError, match="aux"):
        _ok(aux={"half1": np.zeros((4, 2))})  # wrong n_features


def test_feature_meta_rows_checked():
    with pytest.raises(DatasetError, match="feature_meta"):
        _ok(feature_meta=pd.DataFrame(index=["f0", "f1"]))  # 2 != 3


def test_bad_task_rejected():
    with pytest.raises(DatasetError, match="task"):
        _ok(task="magic")


def test_clustering_allows_no_y():
    ds = _ok(task="clustering", y=None)
    assert ds.y is None


# --- subset_dataset (D27) -----------------------------------------------------

def _full():
    rng = np.random.default_rng(0)
    n, p = 6, 4
    groups = np.array(["s1", "s1", "s2", "s2", "s3", "s3"], dtype=object)
    return AnalysisDataset(
        X=rng.standard_normal((n, p)),
        y=np.array([0, 1, 0, 1, 0, 1]),
        groups=groups,
        confounds=rng.standard_normal((n, 2)),
        aux={"half1": rng.standard_normal((n, p)), "half2": rng.standard_normal((n, p)),
             "rowid": np.repeat(np.arange(n)[:, None], p, axis=1)},
        feature_meta=pd.DataFrame({"roi": list("abcd")},
                                  index=pd.Index([f"f{i}" for i in range(p)], name="feature_id")),
        sample_meta=pd.DataFrame({"subject_id": groups, "row": np.arange(n)}),
        task="classification",
    )


def test_subset_dataset_slices_every_row_field_consistently():
    from bcx_analyze.core import subset_dataset

    ds = _full()
    snapshot = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ds.__dict__.items()}
    idx = np.array([4, 5, 0, 1])                        # two subjects, reordered on purpose
    sub = subset_dataset(ds, idx)

    assert sub.n_samples == 4 and sub.n_features == ds.n_features
    np.testing.assert_array_equal(sub.X, ds.X[idx])
    np.testing.assert_array_equal(sub.y, ds.y[idx])
    np.testing.assert_array_equal(sub.groups, ds.groups[idx])
    np.testing.assert_array_equal(sub.confounds, ds.confounds[idx])
    assert set(sub.aux) == set(ds.aux)
    for k in ds.aux:
        np.testing.assert_array_equal(sub.aux[k], ds.aux[k][idx])
    # the rowid aux proves rows travelled together with their side data
    np.testing.assert_array_equal(sub.aux["rowid"][:, 0], idx)
    np.testing.assert_array_equal(sub.sample_meta["row"].to_numpy(), idx)
    assert list(sub.sample_meta.index) == [0, 1, 2, 3]  # positional, reset
    pd.testing.assert_frame_equal(sub.feature_meta, ds.feature_meta)   # feature axis untouched
    assert sub.task == ds.task

    # the original is untouched (values and shapes)
    for k, v in snapshot.items():
        cur = getattr(ds, k)
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(cur, v)
        elif isinstance(v, pd.DataFrame):
            pd.testing.assert_frame_equal(cur, v)
        elif isinstance(v, dict):
            for kk in v:
                np.testing.assert_array_equal(cur[kk], v[kk])
    # and writing into the subset does not write through
    sub.X[0, 0] = 999.0
    assert ds.X[4, 0] != 999.0


def test_subset_dataset_without_confounds_and_with_boolean_mask():
    from bcx_analyze.core import subset_dataset

    ds = _full()
    ds = AnalysisDataset(**{**ds.__dict__, "confounds": None})
    mask = np.array([True, True, False, False, True, True])
    sub = subset_dataset(ds, mask)
    assert sub.confounds is None
    np.testing.assert_array_equal(sub.groups, ds.groups[mask])
    np.testing.assert_array_equal(sub.aux["half1"], ds.aux["half1"][mask])


def test_subset_dataset_rejects_bad_index():
    from bcx_analyze.core import subset_dataset

    ds = _full()
    with pytest.raises(DatasetError, match="out of range"):
        subset_dataset(ds, np.array([0, 6]))
    with pytest.raises(DatasetError, match="boolean idx"):
        subset_dataset(ds, np.array([True, False]))
    with pytest.raises(DatasetError, match="1D"):
        subset_dataset(ds, np.array([[0, 1]]))
