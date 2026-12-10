"""Helpers shared by the connectivity runners — one copy each, moved here unchanged.

- **Run ids and designs:** :func:`default_run_id` (``<prefix>_<UTC timestamp>_<µs>Z``, every
  runner) and :func:`single_design` (the blocks of one two-group run share one design).
- **Derived per-subject features** (the ``run_regression_features`` /
  ``run_cv_regression_features`` inputs): :func:`check_features`, :func:`derived_dataset`,
  :func:`check_derived_values`, :data:`DERIVED_QC_NOTE`.
- **The subject-table join and the Option B listwise drop** of the regression runners:
  :func:`folder_labels`, :func:`listwise`, :func:`outcome_stats`.
- **Manifest pieces:** :func:`reliability` (``reliability_icc_c`` from the split halves, or NaN),
  :func:`table_name`, :func:`jsonable`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from bcx_analyze.connectivity.covariates import CONDITION_COL, _read_table
from bcx_analyze.connectivity.features import strict_flags
from bcx_analyze.connectivity.outcome import OutcomeWarning
from bcx_analyze.core.dataset import AnalysisDataset
from bcx_analyze.core.reliability import per_condition_reliability

if TYPE_CHECKING:                     # annotations only: regress_run imports this module
    from bcx_analyze.connectivity.regress_run import RegressionData


# --- run ids and designs ---------------------------------------------------------------------------

_ISSUED_RUN_IDS: set[str] = set()


def default_run_id(prefix: str) -> str:
    """``<prefix>_<UTC date>T<time>_<microseconds>Z``, e.g. ``mu_20261204T091512_048213Z``.

    Microseconds make two runs started in the same second distinct (a script looping
    over blocks or ROI sets); an id this process already issued is never issued again
    (the clock is re-read until it differs). The fixed-width stamp keeps ids sorting by
    time, and the id has no ``.`` (it names a folder). Across processes, a collision is
    stopped by :func:`~bcx_analyze.core.results.write_results`, which refuses a run
    folder that already exists.
    """
    while True:
        run_id = prefix + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        if run_id not in _ISSUED_RUN_IDS:
            _ISSUED_RUN_IDS.add(run_id)
            return run_id


def single_design(designs: set[str]) -> str:
    if len(designs) != 1:
        raise ValueError(
            f"blocks disagree on design {sorted(designs)}; all blocks of one run "
            "must share a paired/unpaired structure"
        )
    return designs.pop()


# --- derived per-subject features ------------------------------------------------------------------

DERIVED_QC_NOTE = ("derived features: QC inclusion is the caller's — it chose the rows it derived the "
                   "features from; the runner applies only the subject-table join and the listwise drop")


def check_features(features, halves, definitions, feature_meta) -> tuple[str, ...]:
    """Validate the containers of :func:`run_regression_features` → the block names, in order."""
    if not isinstance(features, Mapping) or not features:
        raise ValueError("features must be a non-empty mapping {block: DataFrame indexed by subject id}")
    blocks = tuple(features)
    for b in blocks:
        if not isinstance(b, str) or not b or any(c in b for c in "/\\ ") or b.startswith("family_"):
            raise ValueError(f"block name {b!r} must be a non-empty string without '/', '\\' or spaces, not "
                             "starting with 'family_' (it names a file)")
        if not isinstance(features[b], pd.DataFrame):
            raise ValueError(f"features[{b!r}] must be a DataFrame indexed by subject id, got "
                             f"{type(features[b]).__name__}")
    for name, m, what in ((halves, "halves", "(h1, h2) or None"), (definitions, "definitions", "text")):
        if not isinstance(name, Mapping):
            raise ValueError(f"{m} must be a mapping {{block: {what}}}, got {type(name).__name__}")
    missing = [b for b in blocks if b not in halves]
    if missing:
        raise ValueError(f"no halves for block(s) {missing}: give (h1, h2) for the split-half icc_c, or None "
                         "explicitly for no reliability")
    extra = [b for b in halves if b not in features]
    if extra:
        raise ValueError(f"halves names block(s) {extra} that are not in features {list(blocks)}")
    undefined = [b for b in blocks if not definitions.get(b)]
    if undefined:
        raise ValueError(f"definitions has no text for block(s) {undefined} (say how each feature was derived)")
    if feature_meta is not None:
        if not isinstance(feature_meta, Mapping):
            raise ValueError(f"feature_meta must be a mapping {{block: DataFrame}}, got {type(feature_meta).__name__}")
        extra = [b for b in feature_meta if b not in features]
        if extra:
            raise ValueError(f"feature_meta names block(s) {extra} that are not in features {list(blocks)}")
    return blocks


def derived_dataset(block: str, frame: pd.DataFrame, pair, meta: pd.DataFrame | None, label: str) -> AnalysisDataset:
    """One derived block in the shape :func:`~bcx_analyze.connectivity.features.assemble_one_group`
    gives a bundle block (y = 0, one stratum; split halves as ``half1`` / ``half2`` aux)."""
    ids = [str(s) for s in frame.index]
    if not ids:
        raise ValueError(f"block {block!r}: features has no rows")
    if len(set(ids)) != len(ids):
        raise ValueError(f"block {block!r}: the features index repeats {len(ids) - len(set(ids))} subject id(s) "
                         "(one row per subject)")
    cols = [str(c) for c in frame.columns]
    if not cols:
        raise ValueError(f"block {block!r}: features has no columns")
    if len(set(cols)) != len(cols):
        raise ValueError(f"block {block!r}: feature columns repeat: {cols}")
    X = _numeric(frame, block, "features")
    aux: dict[str, np.ndarray] = {}
    if pair is not None:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"block {block!r}: halves must be a pair (h1, h2) of DataFrames, or None")
        for name, h in zip(("half1", "half2"), pair):
            if not isinstance(h, pd.DataFrame):
                raise ValueError(f"block {block!r}: {name} must be a DataFrame, got {type(h).__name__}")
            if [str(s) for s in h.index] != ids or [str(c) for c in h.columns] != cols:
                raise ValueError(f"block {block!r}: {name} is misaligned with features — it must hold the same "
                                 "subject ids and feature columns in the same order")
            aux[name] = _numeric(h, block, name)
    fm = pd.DataFrame({"roi_source": cols, "roi_target": cols, "is_diagonal": False},
                      index=pd.Index(cols, name="feature_id"))
    if meta is not None:
        if not isinstance(meta, pd.DataFrame) or [str(i) for i in meta.index] != cols:
            raise ValueError(f"block {block!r}: feature_meta must be a DataFrame indexed by the feature columns "
                             f"{cols}, in that order")
        absent = [c for c in ("roi_source", "roi_target") if c not in meta.columns]
        if absent:
            raise ValueError(f"block {block!r}: feature_meta lacks column(s) {absent}")
        for c in ("roi_source", "roi_target"):
            if c in meta.columns:
                fm[c] = meta[c].to_numpy(dtype=object)
        if "is_diagonal" in meta.columns:
            flags = strict_flags(meta["is_diagonal"])
            bad = int(flags.isna().sum())
            if bad:
                raise ValueError(f"block {block!r}: feature_meta column 'is_diagonal' has {bad} cell(s) that are "
                                 "blank or not 0/1/true/false")
            fm["is_diagonal"] = flags.to_numpy(dtype=bool)
    n = len(ids)
    return AnalysisDataset(
        X=X, y=np.zeros(n, dtype=int), groups=np.array(ids, dtype=object), aux=aux, feature_meta=fm,
        sample_meta=pd.DataFrame({"subject_id": ids, "source_folder": [label] * n, "group": 0}),
        task="regression",
    )


def _numeric(frame: pd.DataFrame, block: str, what: str) -> np.ndarray:
    try:
        return frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError(f"block {block!r}: {what} must be numeric ({err})") from err


def check_derived_values(d: RegressionData) -> None:
    X = d.dataset.X
    bad = [str(f) for f, ok in zip(d.dataset.feature_ids, np.isfinite(X).all(axis=0)) if not ok]
    if bad:
        raise ValueError(f"block {d.block!r}: derived feature(s) {bad} are not finite on every one of the "
                         f"{X.shape[0]} retained subjects")
    flat = [str(f) for f, r in zip(d.dataset.feature_ids, np.ptp(X, axis=0)) if r == 0]
    if flat:
        raise ValueError(f"block {d.block!r}: derived feature(s) {flat} do not vary over the {X.shape[0]} retained "
                         "subjects — check the derivation")


# --- the subject-table join and the listwise drop -------------------------------------------------

def folder_labels(source, label: str) -> tuple[str, ...]:
    """The condition values a condition-keyed table may hold (``label`` first); ``(label,)`` otherwise.

    ``align_table`` refuses table conditions outside ``folder_labels``; with one
    bundle only the rows of ``label`` match, so the table's other conditions are
    allowed and ignored. A ``label`` the table does not hold is a hard error
    (every subject would silently become "not in table").
    """
    if source is None:
        return (label,)
    table = _read_table(source)
    if CONDITION_COL not in table.columns:
        return (label,)
    values = list(dict.fromkeys(table[CONDITION_COL].astype(str)))
    if label not in values:
        raise ValueError(f"the subject table is condition-keyed (values {values}) but label={label!r} "
                         "is not one of them; pass label=<the folder label of this bundle>")
    return (label, *[v for v in values if v != label])


def listwise(ids, y, y_in, covariates, C, c_in) -> tuple[np.ndarray, dict]:
    """Option-B drop: no table row → a missing outcome → a missing covariate (first reason wins;
    a subject missing several covariates is listed under each)."""
    not_in = ~y_in if c_in is None else (~y_in | ~c_in)
    out = not_in.copy()
    miss_y = ~np.isfinite(y) & ~out
    dropped: dict = {"not_in_table": [i for i, m in zip(ids, not_in) if m],
                     "missing_outcome": [i for i, m in zip(ids, miss_y) if m],
                     "missing_covariate": {}}
    out |= miss_y
    if C is not None:
        miss_c = ~np.isfinite(C) & ~out[:, None]
        for j, col in enumerate(covariates):
            hit = [i for i, m in zip(ids, miss_c[:, j]) if m]
            if hit:
                dropped["missing_covariate"][col] = hit
        out |= miss_c.any(axis=1)
    dropped["n_dropped"] = int(out.sum())
    dropped["n_retained"] = int((~out).sum())
    return ~out, dropped


FEW_DISTINCT_OUTCOME_VALUES = 5     # R106: at or below this many distinct values, warn (ordinal outcome)


def outcome_stats(x: np.ndarray, outcome: str, block: str) -> dict:
    values = np.unique(x)
    if values.size < 2:
        raise ValueError(f"block {block!r}: outcome {outcome!r} is constant ({values.tolist()}) on the "
                         f"{x.size} retained subjects; nothing to regress on")
    if values.size == 2:
        raise ValueError(f"block {block!r}: outcome {outcome!r} takes only two values {values.tolist()} — "
                         "a binary outcome is a two-group contrast: use the 2-group battery "
                         "(split_by_outcome + run_mass_univariate / run_plsc / run_classification)")
    if values.size <= FEW_DISTINCT_OUTCOME_VALUES:
        warnings.warn(
            f"block {block!r}: outcome {outcome!r} takes only {values.size} distinct values on the "
            f"{x.size} retained subjects; it is fitted as a continuous outcome (one linear slope), "
            "so an ordinal scale is treated as equally spaced",
            OutcomeWarning, stacklevel=2,
        )
    return {"n": int(x.size), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "min": float(x.min()), "max": float(x.max()), "n_distinct": int(values.size)}


# --- manifest pieces ---------------------------------------------------------------------------------

def reliability(ds: AnalysisDataset) -> pd.Series:
    if "half1" in ds.aux and "half2" in ds.aux:
        table = per_condition_reliability(ds, "icc_c")
        out = table["reliability_icc_c"]
        out.attrs.update(table.attrs)                  # R113's reliability_note, if any
        return out
    return pd.Series(np.nan, index=pd.Index(ds.feature_ids, name="feature_id"), name="reliability_icc_c")


def table_name(source) -> str | None:
    if source is None:
        return None
    return "<DataFrame>" if isinstance(source, pd.DataFrame) else Path(source).name


def jsonable(obj):
    """Tuples → lists, numpy scalars → Python, NaN / inf → None (plain JSON)."""
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj
