"""Subject ids in the bundle loader (release-gate fixes of 0.1.0).

- a repeated ``subject_id`` is refused at load (interface ① §1.3): the 3-row case
  that used to load and then multiply rows on a subset;
- ``subject_id`` is read as text with NA parsing off: an id ``NA`` loads as ``"NA"``;
- ``subset_bundle`` updates pipeline 1's ``N_subs_total`` with the other counts;
- a NaN row for a malformed cell (sh_available kept) loads as a failed cell's.

Synthetic bundles written to tmp dirs; ids are made up.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity.bundle import BundleError, load_roi_set, subset_bundle
from bcx_analyze.core.reliability import reliability_per_feature

LABEL = "toy"
ROIS = ["R1", "R2"]


def _write(export: Path, ids: list[str], *, nan_row: int | None = None) -> None:
    """A minimal valid bundle with these subject ids (ec, a1, a2 + qc + meta)."""
    export.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    n_conn = len(ROIS) ** 2
    for key in ("ec", "a1", "a2"):
        vals = rng.standard_normal((len(ids), n_conn))
        if nan_row is not None:
            vals[nan_row, :] = np.nan
        df = pd.DataFrame(vals, columns=[f"c{k}" for k in range(1, n_conn + 1)])
        df.insert(0, "subject_id", ids)
        df.to_parquet(export / f"{key}_{LABEL}.parquet", index=False)
    pd.DataFrame({
        "subject_id": ids,
        "subject_id_raw": ids,
        "sh_available": [1] * len(ids),
        "cc_offdiag": [0.1 * (k + 1) for k in range(len(ids))],
    }).to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)
    meta = {
        "format_version": "1", "roi_set_label": LABEL, "N_ROIs": len(ROIS),
        "N_connections": n_conn, "N_subs_total": len(ids),
        "available_matrices": ["ec", "a1", "a2"], "roi_names": ROIS,
    }
    (export / f"{LABEL}_meta.json").write_text(json.dumps(meta))


def test_repeated_subject_id_is_refused(tmp_path):
    """R62: three rows, one id twice — refused at load, with counts only."""
    _write(tmp_path / "export", ["sub-A", "sub-B", "sub-A"])
    with pytest.raises(BundleError, match=r"subject_id is not unique \(1 repeated row\(s\) among 3\)") as e:
        load_roi_set(tmp_path, LABEL)
    assert "sub-A" not in str(e.value)


def test_unique_ids_still_load(tmp_path):
    _write(tmp_path / "export", ["sub-A", "sub-B", "sub-C"])
    b = load_roi_set(tmp_path, LABEL)
    assert b.subject_ids == ["sub-A", "sub-B", "sub-C"]


def test_id_na_is_text(tmp_path):
    """R63: an id 'NA' (and other pandas NA strings) stays a string, and loads."""
    ids = ["NA", "sub-B", "null", "nan"]
    _write(tmp_path / "export", ids)
    b = load_roi_set(tmp_path, LABEL)
    assert b.subject_ids == ids
    assert list(b.matrices["ec"].index) == ids
    assert b.qc["cc_offdiag"].notna().all()            # other columns unchanged
    sub = subset_bundle(b, ["NA"], record_key="subsample", record={"n": 1})
    assert sub.subject_ids == ["NA"]
    assert sub.matrices["ec"].shape == (1, 4)


def test_other_columns_keep_nan_parsing(tmp_path):
    """Only subject_id loses NA parsing: pipeline 1's 'NaN' in a QC column is still NaN."""
    export = tmp_path / "export"
    _write(export, ["sub-A", "sub-B"])
    qc = pd.read_csv(export / f"qc_metrics_{LABEL}.csv")
    qc["cc_offdiag"] = qc["cc_offdiag"].astype(object)
    qc.loc[1, "cc_offdiag"] = "NaN"
    qc.to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)
    b = load_roi_set(tmp_path, LABEL)
    assert np.isnan(b.qc.loc["sub-B", "cc_offdiag"])


def test_subset_updates_n_subs_total(tmp_path):
    """R64: N_subs_total (what pipeline 1 writes) follows the subset."""
    _write(tmp_path / "export", ["sub-A", "sub-B", "sub-C"])
    b = load_roi_set(tmp_path, LABEL)
    sub = subset_bundle(b, ["sub-B"], record_key="subsample", record={"n": 1})
    assert sub.meta["N_subs_total"] == 1
    assert b.meta["N_subs_total"] == 3                  # the input is untouched


def test_malformed_cell_nan_row_loads_like_failed_cell(tmp_path):
    """R55: a NaN ec / a1 / a2 row with sh_available kept at 1 loads, and the
    split-half reliability drops it by value, as for a failed cell."""
    ids = ["sub-A", "sub-B", "sub-C", "sub-D"]
    _write(tmp_path / "export", ids, nan_row=1)
    b = load_roi_set(tmp_path, LABEL)
    assert b.matrices["ec"].loc["sub-B"].isna().all()
    assert b.qc.loc["sub-B", "sh_available"] == 1
    h1, h2 = b.matrices["a1"].to_numpy(), b.matrices["a2"].to_numpy()
    full = reliability_per_feature(h1, h2, "sem")
    keep = [0, 2, 3]
    np.testing.assert_allclose(full, reliability_per_feature(h1[keep], h2[keep], "sem"))
