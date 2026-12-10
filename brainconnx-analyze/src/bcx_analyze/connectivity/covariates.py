"""Subject table → ``AnalysisDataset.confounds`` (adapter side of D6).

Pipeline 1 exports no subject variables; the user supplies one small table (CSV
or DataFrame — interface ① §1.8) and this module aligns it to a dataset's
``sample_meta`` rows and attaches it as the ``confounds`` matrix the generic core
residualises on. It also hosts the two covariate helpers the pre-test runners
share (:func:`check_covariate_args`, :func:`adjust_for_covariates`) and the
D32 motion check every runner calls (:func:`check_motion`, :class:`MotionWarning`).

**Table contract (interface ① §1.8).** One row per subject (subject-level
measures such as age or sex) or per (subject, condition) — long format, the
per-session case (baseline heart rate, blood pressure taken before each scan):

- ``subject_id`` — the only enforced column. String ids must match the bundle's
  ids exactly (``Subject007``). **Integer ids** are accepted: when the column is
  integer-typed (or every value is an all-digit string) each row is matched to
  the bundle id that embeds that integer (``7`` ↔ ``Subject007``, via the first
  digit run in the bundle id). A bundle id with no digits, or two bundle ids
  sharing an integer, is a hard error.
- ``condition`` — required **only when a subject id repeats**; its values must
  equal the runner's ``folder_labels`` (``"0"`` / ``"1"`` by default: the first and
  second folder; a table keyed ``low`` / ``high``, the names before 0.1.0, works with
  ``folder_labels=("low", "high")``). It is
  the table-side name of ``sample_meta``'s ``source_folder`` column: the loader
  maps the two. With no repeats, rows match on ``subject_id`` alone and a
  subject-level value applies to both of a paired subject's rows. The old column
  name ``source_folder`` is **not** accepted on the table side.
- every other column is a variable, any name. v1 is numeric-only: encode
  categoricals such as sex as 0/1 upstream. Unselected columns are ignored.

Every misalignment is a hard error naming the offenders: a requested covariate
column missing from the table, a sample row with no matching table row,
repeated ids without a ``condition`` column, duplicate keys, a non-numeric
covariate column, or non-finite values.

**D3 gate (clustering sidecar).** A table written by
:func:`~bcx_analyze.connectivity.cluster_run.run_clustering` has a sidecar
``<table path>.clustering.json`` beside it listing the columns the ``cluster``
label was derived from (``barred``). When the table is given as a **path** and
that sidecar exists, naming a barred column as a covariate is a hard error —
the same rule :func:`~bcx_analyze.connectivity.outcome.split_by_outcome`
applies to its confounds, so a runner cannot adjust for a clustering input the
split never saw. A DataFrame has no sidecar and is not checked.
"""

from __future__ import annotations

import dataclasses
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity.features import DEFAULT_FOLDER_LABELS
from bcx_analyze.core.confounds import residualize
from bcx_analyze.core.dataset import AnalysisDataset

SUBJECT_COL = "subject_id"
CONDITION_COL = "condition"           # table side
SAMPLE_SESSION_COL = "source_folder"  # sample_meta side (features.assemble_two_group)
_LEGACY_CONDITION_COL = "source_folder"
_DIGITS = re.compile(r"\d+")
CLUSTERING_SIDECAR_SUFFIX = ".clustering.json"


class CovariateError(ValueError):
    """The subject table cannot be aligned to the dataset."""


def _read_table(source) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return check_not_empty(source.copy(), CovariateError)
    path = Path(source)
    if not path.is_file():
        raise CovariateError(f"subject table not found: {path}")
    return check_not_empty(pd.read_csv(path), CovariateError)


def check_not_empty(table: pd.DataFrame, error: type[Exception] = ValueError) -> pd.DataFrame:
    """Refuse a subject table with no data rows (a header-only CSV), as empty (R107)."""
    if len(table) == 0:
        raise error(f"the subject table is empty: it has no rows (columns: {list(table.columns)})")
    return table


def clustering_sidecar_path(table_path) -> Path:
    """``<table path>.clustering.json`` — where a clustered table's D3 sidecar lives."""
    return Path(str(table_path) + CLUSTERING_SIDECAR_SUFFIX)


def read_clustering_sidecar(source) -> dict | None:
    """The D3 sidecar beside a table path, or ``None`` (DataFrame, or no sidecar).

    Returns ``{"file": <sidecar basename>, "run_id": ..., "columns": [barred]}``.
    A sidecar without a list-of-strings ``barred`` is a hard error (it exists to
    enforce a bar, so an unreadable one must not silently lift it).
    """
    if isinstance(source, pd.DataFrame):
        return None
    path = clustering_sidecar_path(source)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise CovariateError(f"clustering sidecar {path} is not valid JSON: {err}") from err
    barred = data.get("barred") if isinstance(data, dict) else None
    if not isinstance(barred, list) or not all(isinstance(c, str) for c in barred):
        raise CovariateError(
            f"clustering sidecar {path} has no list of column names under 'barred'"
        )
    return {"file": path.name, "run_id": data.get("run_id"), "columns": list(barred)}


def _preview(items, limit: int = 10) -> str:
    items = list(items)
    shown = ", ".join(repr(i) for i in items[:limit])
    return shown + (f", … (+{len(items) - limit} more)" if len(items) > limit else "")


def _keys_list(frame: pd.DataFrame, key_cols) -> list:
    keys = frame[key_cols].drop_duplicates().itertuples(index=False, name=None)
    return [k[0] if len(k) == 1 else tuple(k) for k in keys]


# --- integer subject ids -----------------------------------------------------

def _is_integer_ids(col: pd.Series) -> bool:
    """True when the table's ids are integers (int dtype, integral floats, or all-digit strings)."""
    if pd.api.types.is_bool_dtype(col):
        return False
    if pd.api.types.is_integer_dtype(col):
        return True
    if pd.api.types.is_float_dtype(col):
        vals = col.to_numpy(dtype=float)
        return bool(np.isfinite(vals).all() and (vals == np.round(vals)).all())
    return bool(col.astype(str).str.strip().str.fullmatch(r"\d+").all())


def integer_id_note(table_ids) -> str:
    """Why near-integer ids were matched as strings, or ``""`` (R107).

    When some ``subject_id`` cells are integers and others are blank or not all digits
    (a typo such as ``4a``), the whole column is matched as exact strings, so the integer
    rows match no bundle id. The note says so and names the offending cells: their data
    row numbers (1 = the first row under the header) and values, at most five, with the count.
    """
    col = pd.Series(table_ids).reset_index(drop=True)
    if len(col) == 0 or _is_integer_ids(col) or pd.api.types.is_bool_dtype(col):
        return ""
    if pd.api.types.is_numeric_dtype(col):
        vals = col.to_numpy(dtype=float)
        ok = np.isfinite(vals) & (vals == np.round(vals))
    else:
        ok = col.notna().to_numpy() & col.astype(str).str.strip().str.fullmatch(r"\d+").to_numpy(dtype=bool)
    if not ok.any():
        return ""
    bad = np.flatnonzero(~ok)
    cells = ", ".join(f"row {i + 1}: {'blank' if pd.isna(col[i]) else repr(col[i])}" for i in bad[:5])
    more = f", … (+{bad.size - 5} more)" if bad.size > 5 else ""
    return (f"; the table's {SUBJECT_COL!r} values were not recognised as integer ids, because "
            f"{bad.size} of {len(col)} cell(s) are blank or not all digits ({cells}{more}), so every id "
            "was matched as an exact string — fix those cells to match on integers")


def _bundle_id_by_integer(bundle_ids) -> dict[int, str]:
    """``{embedded integer: bundle id}`` from the first digit run of each id; hard errors."""
    mapping: dict[int, str] = {}
    no_digits: list[str] = []
    clashes: list[tuple[str, str, int]] = []
    for sid in bundle_ids:
        m = _DIGITS.search(str(sid))
        if m is None:
            no_digits.append(str(sid))
            continue
        k = int(m.group())
        if k in mapping and mapping[k] != sid:
            clashes.append((mapping[k], str(sid), k))
        else:
            mapping[k] = sid
    if no_digits:
        raise CovariateError(
            f"subject table uses integer ids but {len(no_digits)} bundle id(s) embed no "
            f"integer: {_preview(no_digits)}; use the bundle's string ids instead"
        )
    if clashes:
        raise CovariateError(
            "subject table uses integer ids but bundle ids are ambiguous — these pairs "
            f"embed the same integer: {_preview(clashes)}; use the bundle's string ids instead"
        )
    return mapping


def match_subject_ids(table_ids, bundle_ids) -> list[str]:
    """Map a subject table's ``subject_id`` values to bundle-id strings (interface ① §1.8).

    The one id matcher shared by the covariate loader and
    :func:`~bcx_analyze.connectivity.outcome.split_by_outcome`. **Integer ids**
    (int dtype, integral floats, or all-digit strings) match the bundle id that
    embeds that integer as its first digit run (``7`` ↔ ``Subject007``,
    ``101`` ↔ ``sub-00000101``); a bundle id with no digits, or two bundle ids
    sharing an integer, raises :class:`CovariateError`. **String ids** match
    exactly. A table id with no bundle match keeps a string form (``str(k)`` for
    integers) so callers can still count it and detect duplicates.
    """
    col = pd.Series(table_ids).reset_index(drop=True)
    if _is_integer_ids(col):
        by_int = _bundle_id_by_integer(pd.unique(pd.Series(list(bundle_ids), dtype=object)))
        ints = col.astype(str).str.strip().astype(int) if not pd.api.types.is_numeric_dtype(col) \
            else col.astype(int)
        return [by_int.get(k, str(k)) for k in ints]
    return col.astype(str).tolist()


def _normalise_subject_ids(table: pd.DataFrame, sample_meta: pd.DataFrame) -> pd.DataFrame:
    """Rewrite the table's ``subject_id`` to bundle-id strings (integer or exact matching)."""
    table = table.copy()
    table[SUBJECT_COL] = match_subject_ids(table[SUBJECT_COL], sample_meta[SUBJECT_COL])
    return table


# --- alignment ---------------------------------------------------------------

def load_covariates(
    source,
    sample_meta: pd.DataFrame,
    covariates,
    *,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
) -> np.ndarray:
    """Align a subject table to ``sample_meta`` rows → ``[n_samples, len(covariates)]`` float.

    ``source`` is a DataFrame or a CSV path. Alignment is on
    ``(subject_id, condition)`` when the table has a ``condition`` column — the
    table's ``condition`` is matched to ``sample_meta``'s ``source_folder`` —
    else on ``subject_id`` alone (see the module docstring). Columns are returned
    in ``covariates`` order. Every sample row must match a table row and every
    value must be finite (hard errors); :func:`align_table` is the NaN-tolerant
    variant for listwise-drop callers.
    """
    out, unmatched, sample_keys, key_cols, id_note = _align(
        source, sample_meta, covariates, folder_labels=folder_labels, role="covariate",
    )
    if unmatched.any():
        raise CovariateError(
            f"{int(unmatched.sum())} sample row(s) have no matching subject-table row "
            f"(keyed on {key_cols}): {_preview(_keys_list(sample_keys.loc[unmatched], key_cols))}"
            + id_note
        )
    if not np.isfinite(out).all():
        covariates = tuple(covariates)
        bad_cols = [c for j, c in enumerate(covariates) if not np.isfinite(out[:, j]).all()]
        bad_rows = np.where(~np.isfinite(out).all(axis=1))[0]
        raise CovariateError(
            f"non-finite covariate values in column(s) {_preview(bad_cols)} for sample(s) "
            f"{_preview(_keys_list(sample_keys.iloc[bad_rows], key_cols))}; covariates must "
            "be complete — impute or drop upstream"
        )
    return out


def align_table(
    source,
    sample_meta: pd.DataFrame,
    columns,
    *,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
    role: str = "covariate",
) -> tuple[np.ndarray, np.ndarray]:
    """NaN-tolerant twin of :func:`load_covariates`: ``(values, in_table)``.

    Same keys, id matching, D3 sidecar bar, and column / type / duplicate checks,
    but a sample row with **no table row** comes back as a NaN row with
    ``in_table`` False, and missing values stay NaN — for callers that drop rows
    listwise and echo the drops (Option B, interface ① §1.8 / §1.10), e.g. the
    behavioural-PLSC runner reading ``Y`` and its covariates. ``role`` (``"covariate"``
    or ``"Y"``) only words the errors: under the D3 bar a clustering input may be
    neither a confound nor a variable of interest.
    """
    out, unmatched, _, _, _ = _align(source, sample_meta, columns, folder_labels=folder_labels, role=role)
    return out, ~unmatched


def _align(source, sample_meta, columns, *, folder_labels, role):
    """Shared alignment → ``(values [n, k] with NaN, unmatched [n] bool, sample_keys, key_cols, id_note)``.

    ``id_note`` is :func:`integer_id_note` of the table's ids (``""`` when it does not apply).
    """
    covariates = tuple(columns)
    noun = "covariates" if role == "covariate" else f"{role} columns"
    if not covariates:
        raise CovariateError(f"no {noun} requested")
    if len(set(covariates)) != len(covariates):
        raise CovariateError(f"{noun} contain duplicates: {_preview(covariates)}")

    sidecar = read_clustering_sidecar(source)
    if sidecar:
        hit = [c for c in covariates if c in set(sidecar["columns"])]
        if hit:
            use = "confounds" if role == "covariate" else "variables of interest"
            raise CovariateError(
                f"{role} column(s) {_preview(hit)} are barred (D3: variables used to "
                f"derive cluster labels may not be {use}; barred by the clustering "
                f"sidecar {sidecar['file']})"
            )

    table = _read_table(source)
    if SUBJECT_COL not in table.columns:
        raise CovariateError(
            f"subject table has no {SUBJECT_COL!r} column (columns: {list(table.columns)})"
        )
    if _LEGACY_CONDITION_COL in table.columns:
        raise CovariateError(
            f"subject table has a {_LEGACY_CONDITION_COL!r} column; the session key "
            f"column is named {CONDITION_COL!r} (interface ① §1.8) — rename it"
        )
    missing = [c for c in covariates if c not in table.columns]
    if missing:
        raise CovariateError(
            f"{role} column(s) missing from the subject table: {_preview(missing)} "
            f"(table columns: {list(table.columns)})"
        )
    if SUBJECT_COL not in sample_meta.columns:
        raise CovariateError(f"sample_meta has no {SUBJECT_COL!r} column")

    per_session = CONDITION_COL in table.columns
    key_cols = [SUBJECT_COL, CONDITION_COL] if per_session else [SUBJECT_COL]

    id_note = integer_id_note(table[SUBJECT_COL])
    table = _normalise_subject_ids(table, sample_meta)
    if per_session:
        table[CONDITION_COL] = table[CONDITION_COL].astype(str)
        unknown = sorted(set(table[CONDITION_COL]) - set(map(str, folder_labels)))
        if unknown:
            raise CovariateError(
                f"subject table {CONDITION_COL!r} has values {_preview(unknown)} not in "
                f"folder_labels {tuple(folder_labels)}"
            )
        if SAMPLE_SESSION_COL not in sample_meta.columns:
            raise CovariateError(
                f"subject table is per-session (has {CONDITION_COL!r}) but sample_meta "
                f"has no {SAMPLE_SESSION_COL!r} column to match it against"
            )
    else:
        rep = table.duplicated(subset=[SUBJECT_COL], keep=False)
        if rep.any():
            raise CovariateError(
                f"subject ids repeat but the subject table has no {CONDITION_COL!r} column: "
                f"{_preview(sorted(set(table.loc[rep, SUBJECT_COL])))}; a long-format "
                f"(per-session) table needs a {CONDITION_COL!r} column"
            )

    dup = table.duplicated(subset=key_cols, keep=False)
    if dup.any():
        raise CovariateError(
            f"duplicate keys in subject table on {key_cols}: "
            f"{_preview(_keys_list(table.loc[dup], key_cols))}"
        )

    # Type check BEFORE alignment so a categorical column is reported as such
    # rather than as a NaN after coercion.
    non_numeric = [c for c in covariates if not pd.api.types.is_numeric_dtype(table[c])]
    if non_numeric:
        raise CovariateError(
            f"non-numeric {role} column(s): {_preview(non_numeric)}; v1 is numeric-only — "
            "encode categoricals such as sex as 0/1 upstream"
        )

    sample_keys = pd.DataFrame({SUBJECT_COL: sample_meta[SUBJECT_COL].astype(str).to_numpy()})
    if per_session:
        sample_keys[CONDITION_COL] = sample_meta[SAMPLE_SESSION_COL].astype(str).to_numpy()

    aligned = sample_keys.merge(
        table[key_cols + list(covariates)], on=key_cols, how="left", indicator=True
    )
    assert len(aligned) == len(sample_meta)          # left merge on unique keys
    unmatched = (aligned["_merge"] == "left_only").to_numpy()
    return aligned[list(covariates)].to_numpy(dtype=float), unmatched, sample_keys, key_cols, id_note


def attach_covariates(
    dataset: AnalysisDataset,
    source,
    covariates,
    *,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
) -> AnalysisDataset:
    """Return ``dataset`` with ``confounds`` set from the subject table.

    An empty ``covariates`` tuple returns the dataset unchanged (no confounds
    attached). ``AnalysisDataset`` is frozen, so this is a ``dataclasses.replace``;
    the replaced object re-validates row alignment on construction.
    """
    covariates = tuple(covariates)
    if not covariates:
        return dataset
    confounds = load_covariates(
        source, dataset.sample_meta, covariates, folder_labels=folder_labels
    )
    return dataclasses.replace(dataset, confounds=confounds)


# --- motion (D32): a warning, never a gate --------------------------------------

class MotionWarning(UserWarning):
    """A run was not adjusted for head motion (D32).

    A subclass of :class:`UserWarning` so it can be filtered on its own
    (``warnings.filterwarnings("ignore", category=MotionWarning)``) without
    silencing anything else. Emitted once per run by every connectivity runner
    whose ``settings.motion_covariate`` is unset; nothing refuses to run.
    """


MOTION_FIX = ("set settings.motion_covariate to the subject-table motion column (e.g. 'fd_mean') "
              "and add it to settings.covariates")


def check_motion(motion_covariate, covariates, *, analysis: str, run_id: str) -> dict:
    """D32 motion check for one run; returns the manifest fields.

    ``motion_covariate`` set → it must also be in ``covariates`` (hard error
    otherwise; naming a motion column the run does not adjust for would claim an
    adjustment that never happened). Unset → one :class:`MotionWarning` naming
    the fix. The message carries ``analysis`` and ``run_id`` so Python's
    once-per-(message, line) warning registry never hides the warning of a
    later run issued from the same line (a loop). Returns
    ``{"motion_covariate": name | None, "motion_adjusted": bool}``.
    """
    covariates = tuple(covariates)
    if motion_covariate is not None:
        if motion_covariate not in covariates:
            raise ValueError(
                f"settings.motion_covariate={motion_covariate!r} is not in settings.covariates "
                f"{covariates}; the motion column must also be a covariate (D32) — add it there"
            )
        return {"motion_covariate": motion_covariate, "motion_adjusted": True}
    warnings.warn(
        f"{analysis} run {run_id!r} is not adjusted for head motion (D32: motion_covariate is "
        f"unset; the manifest records motion_adjusted: false). To adjust, {MOTION_FIX}.",
        MotionWarning,
        stacklevel=3,
    )
    return {"motion_covariate": None, "motion_adjusted": False}


# --- shared runner helpers (pre-test residualisation, D6) ---------------------

def check_covariate_args(covariates, covariates_table) -> None:
    """A runner's ``settings.covariates`` and ``covariates_table`` must be given together."""
    covariates = tuple(covariates)
    if covariates and covariates_table is None:
        raise ValueError(
            f"settings.covariates={covariates} but no covariates_table was given"
        )
    if covariates_table is not None and not covariates:
        raise ValueError(
            "covariates_table was given but settings.covariates is empty; name the "
            "columns to residualise on"
        )


def adjust_for_covariates(
    dataset: AnalysisDataset,
    covariates,
    covariates_table,
    *,
    folder_labels: tuple[str, str] = DEFAULT_FOLDER_LABELS,
) -> AnalysisDataset:
    """Attach covariates and residualise ``X`` on them pre-test (D6, full sample).

    No-op when ``covariates`` is empty. Used by the mass-univariate and NBS
    runners, where the test is label-blind and has no CV, so a single fit on all
    rows carries no leakage concern (classification instead residualises
    in-fold). The residualised ``X`` replaces the block's features; the aux split
    halves are left untouched (reliability is a property of the measurement,
    not of the adjusted contrast).
    """
    covariates = tuple(covariates)
    if not covariates:
        return dataset
    dataset = attach_covariates(
        dataset, covariates_table, covariates, folder_labels=folder_labels
    )
    X_adj = residualize(dataset.X, dataset.confounds)       # fit on all rows
    return dataclasses.replace(dataset, X=X_adj)
