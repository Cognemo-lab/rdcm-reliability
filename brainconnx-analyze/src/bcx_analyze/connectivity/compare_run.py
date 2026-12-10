"""FC–EC comparison — a replay over interface ③ (D12, D25, D32's fourth check-box).

:func:`compare_fc_ec` reads ONE results artifact with
:func:`~bcx_analyze.core.results.read_results` and puts its EC and FC blocks side
by side: per-feature effect agreement, overlap of the significant sets, and the
D25 reliability ceilings — the confound behind every "FC ≥ EC" read (FC is
usually the more reliable measure, so its effects are less attenuated). Like
:func:`~bcx_analyze.connectivity.viz.render_run` it **never recomputes a
statistic and never opens the bundle**: every number is a persisted ③ column fed
to the generic :mod:`bcx_analyze.core.compare`.

**Pairings** (each run when both blocks are in the artifact):

- ``ec_offdiag ↔ fc``, **directed** join — ``a->b`` against ``a->b``. The
  mass-univariate / classification ``fc`` block carries both directions of each
  pair with identical values, so every FC value appears twice: ``n`` = 2 × pairs
  and the overlap p is optimistic on top of the usual feature correlation.
- ``ec_offdiag ↔ fc``, **unique pairs** — one row per ``a<>b`` (``a`` before
  ``b`` in ``roi_names``): overlap counts EC as significant when *either*
  direction is; agreement is reported for the forward (``a->b``) and reverse
  (``b->a``) EC direction separately, each against the one FC value, with an
  honest ``n``. The two EC t's are never averaged (that would be a new statistic).
- ``ec_sym ↔ fc`` — per unordered pair (``ec_sym`` ``a<>b`` against FC ``a->b``).
- ``ec_within ↔ fc_within`` — per group (D13 grouped runs).
- ``ec_asym`` has no FC counterpart (FC is symmetric): listed as **EC-only**.

For PLSC the ``fc`` block is already deduplicated to ``a<>b`` (③ §3.10), so the
directed join maps each pair to both directed ``ec_offdiag`` edges.

**What is compared, per analysis:**

- ``mass_univariate_2group`` — agreement of ``t`` and ``cohens_d``; overlap of
  the FDR set (``p_fdr < .05``) and the FWER set (``p_perm_fwer < .05``); the
  reliability contrast (median ICC / ceiling / ``|d|`` / disattenuated ``|d|``,
  observed vs predicted median-``|d|`` ratio). The predicted ratio assumes effects
  standardised by the between-subject SD (unpaired ``cohens_d``); a paired
  ``cohens_d`` (mean difference / SD of the differences) is not attenuated by the
  ICC that way, so a paired run's ratio is descriptive (R136;
  :mod:`bcx_analyze.core.compare`).
- ``classification_2group`` — pooled BAC / AUC / ``p_perm`` side by side;
  agreement of ``mean_coef`` (features selected on both sides) and of
  ``selection_frequency``; overlap of the majority-selected sets
  (``selection_frequency ≥ 0.5``). No reliability contrast: the classification
  ``features_`` table persists neither an ICC nor an effect size.
- ``plsc`` — LV1 ``p_perm`` / ``% covariance`` side by side; LV1 BSR agreement;
  overlap of ``|BSR| >= 2.58`` (as the PLSC figures count it); median ICC per side
  and the predicted ratio (no effect size, so no observed ratio). Each block's LV1
  comes from its own SVD: in task mode (one LV) and with one ``y_column`` the two
  LV1s answer the same contrast, but in behavioural mode with several
  ``y_columns`` they may weight the Y columns differently (or one block's LV1 may
  match the other's LV2), and the BSR agreement / overlap then compares different
  latent variables: check the ``design_<block>`` behaviour saliences first (R137).
- ``regression_continuous`` — agreement of ``t`` and ``partial_r``; overlap
  of the FDR-on-permutation-p set (``p_perm_fdr < .05``) and the FWER set
  (``p_perm_fwer < .05``); the reliability contrast with ``|partial_r|`` as the
  effect (the summary's ``*_abs_d`` fields then hold ``|partial r|``; the
  ``effect`` key says which). The ``fc`` block is already folded to ``a<>b``
  pairs, as for PLSC.

Output: ``<results_dir>/fc_ec_comparison/`` (or ``out_dir``) — ``summary.json``,
one aligned ``aligned__<ec>__<fc>__<join>.parquet`` per pairing, and figures
(headless, D30 style). Interface ③ §3.11.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from bcx_analyze.connectivity._common import jsonable
from bcx_analyze.connectivity.features import PAIR_SEP, SEP, pair_id
from bcx_analyze.connectivity.viz import plsc_lv_table, roi_names_of
from bcx_analyze.core.compare import (
    ICC_FLOOR,
    CompareError,
    effect_agreement,
    reliability_contrast,
    reliability_side,
    set_overlap,
)
from bcx_analyze.core.provenance import code_provenance
from bcx_analyze.core.results import (
    CLASSIFICATION_ANALYSIS,
    PLSC_ANALYSIS,
    REGRESSION_ANALYSIS,
    Results,
    read_results,
)
from bcx_analyze.core.viz import SIGNIFICANCE_ALPHA, significance_tier

MASSUNIV_ANALYSIS = "mass_univariate_2group"
OUT_DIRNAME = "fc_ec_comparison"
SUMMARY_SCHEMA = "1"
SELECTION_THRESHOLD = 0.5          # classification: "selected" = chosen in ≥ half the folds
BSR_THRESHOLD = 2.58               # PLSC: |BSR| ≈ z for p < .01 (render_run's default)

# (EC block, FC block) — the comparable pairs, in report order.
PAIRINGS: tuple[tuple[str, str], ...] = (("ec_offdiag", "fc"), ("ec_sym", "fc"),
                                         ("ec_within", "fc_within"))
EC_ONLY_BLOCKS: tuple[str, ...] = ("ec_asym",)
EC_PAIRABLE = tuple(ec for ec, _ in PAIRINGS)
FC_PAIRABLE = tuple(dict.fromkeys(fc for _, fc in PAIRINGS))

JOINT_COLOURS = {"both": "#D55E00", "ec_only": "#0072B2", "fc_only": "#E69F00", "neither": "#bdbdbd"}
BLOCK_COLOURS = ("#0072B2", "#E69F00")    # EC, FC


@dataclass(frozen=True)
class _Spec:
    """What one analysis contributes: agreement measures, significance sets, reliability."""

    measures: tuple[str, ...]          # ③ columns compared; the first is the scatter's
    p_columns: tuple[str, ...]         # carried into the aligned table
    sets: tuple[str, ...]              # sig_<name> masks; the first is the primary (joint colour)
    effect: str | None                 # the effect-size column of the reliability contrast (None: ICC only)
    has_icc: bool

    @property
    def has_d(self) -> bool:
        return self.effect is not None


SPECS = {
    MASSUNIV_ANALYSIS: _Spec(("t", "cohens_d"), ("p_fdr", "p_perm_fwer"), ("fdr", "fwer"), "cohens_d", True),
    CLASSIFICATION_ANALYSIS: _Spec(("mean_coef", "selection_frequency"), (), ("selected",), None, False),
    PLSC_ANALYSIS: _Spec(("bsr",), (), ("bsr",), None, True),
    REGRESSION_ANALYSIS: _Spec(("t", "partial_r"), ("p_perm_fdr", "p_perm_fwer"), ("perm_fdr", "fwer"),
                               "partial_r", True),
}
# set name → (③ column, comparison, threshold); a NaN never counts as significant.
_SET_RULES = {
    "fdr": ("p_fdr", "lt", SIGNIFICANCE_ALPHA),
    "fwer": ("p_perm_fwer", "lt", SIGNIFICANCE_ALPHA),
    "perm_fdr": ("p_perm_fdr", "lt", SIGNIFICANCE_ALPHA),
    "selected": ("selection_frequency", "ge", SELECTION_THRESHOLD),
    "bsr": ("bsr", "abs_ge", BSR_THRESHOLD),          # >=, as the PLSC figures (viz.py) count it (R138)
}


@dataclass
class ComparisonSummary:
    """What :func:`compare_fc_ec` wrote: the folder, the summary dict, the file paths."""

    path: Path
    summary: dict
    files: list[Path] = field(default_factory=list)


# --- runner hook (D32 fourth check-box) ------------------------------------------------

def available_pairings(blocks) -> list[tuple[str, str]]:
    """The :data:`PAIRINGS` whose two blocks are both in ``blocks``."""
    have = set(blocks)
    return [(ec, fc) for ec, fc in PAIRINGS if ec in have and fc in have]


def require_fc_ec_blocks(blocks, components=None) -> None:
    """Hard error unless a run with ``fc_ec_comparison=True`` has something to compare.

    With ``components`` set, both the ``ec_offdiag`` and ``fc`` components must be
    ticked; in every case at least one :data:`PAIRINGS` pair must be among the
    resolved ``blocks``.
    """
    if components is not None:
        missing = [c for c in ("ec_offdiag", "fc") if c not in components]
        if missing:
            raise ValueError(
                f"fc_ec_comparison needs both the 'ec_offdiag' (EC off-diagonal) and 'fc' (FC) "
                f"components ticked; not ticked: {missing} (components={list(components)})")
    if not available_pairings(blocks):
        blocks = list(blocks)
        ec = [b for b in blocks if b in EC_PAIRABLE]
        fc = [b for b in blocks if b in FC_PAIRABLE]
        need = []
        if not ec:
            need.append(f"an EC off-diagonal block ({' / '.join(EC_PAIRABLE)})")
        if not fc:
            need.append(f"an FC block ({' / '.join(FC_PAIRABLE)})")
        if not need:
            need.append("a matching pair (ec_offdiag or ec_sym with fc; ec_within with fc_within)")
        raise ValueError(f"fc_ec_comparison needs {' and '.join(need)} among the analysed "
                         f"blocks; got {blocks}")


# --- the replay ------------------------------------------------------------------------

def compare_fc_ec(results_dir: str | Path, out_dir: str | Path | None = None,
                  fmt: str = "png", dpi: int = 150) -> ComparisonSummary:
    """Replay one ③ artifact into the FC–EC comparison folder (module docstring)."""
    res = read_results(results_dir)
    analysis = res.manifest.get("analysis")
    if analysis not in SPECS:
        raise CompareError(f"{res.run_id}: fc_ec_comparison supports {list(SPECS)}; "
                           f"this artifact is {analysis!r}")
    spec = SPECS[analysis]
    pairings = available_pairings(res.blocks)
    if not pairings:
        raise CompareError(f"{res.run_id}: no EC–FC pairing in the artifact (blocks {list(res.blocks)}); "
                           "need ec_offdiag or ec_sym with fc, or ec_within with fc_within")

    out = Path(out_dir) if out_dir is not None else res.path / OUT_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    pos = {r: k for k, r in enumerate(roi_names_of(res))}
    tables = {b: _block_table(res, b, analysis) for b in res.blocks}
    files: list[Path] = []

    pairing_out = []
    for ec_block, fc_block in pairings:
        joins = [("directed" if ec_block == "ec_offdiag" else
                  "pair" if ec_block == "ec_sym" else "within")]
        if ec_block == "ec_offdiag":
            joins.append("unique_pair")
        for join in joins:
            if join == "unique_pair":
                aligned = _unique_pair_join(tables[ec_block], tables[fc_block], pos, spec)
                entry = _unique_summary(aligned, spec)
            else:
                aligned = _join(tables[ec_block], tables[fc_block], pos, ec_block, join, spec)
                entry = _pairing_summary(aligned, spec)
            stem = f"{ec_block}__{fc_block}__{join}"
            entry = {"name": stem, "ec_block": ec_block, "fc_block": fc_block, "join": join,
                     "note": _JOIN_NOTES[join] if not (join == "directed" and _is_pair_block(tables[fc_block]))
                     else _JOIN_NOTES["directed_from_pairs"],
                     "n_ec_features": int(len(tables[ec_block])), "n_fc_features": int(len(tables[fc_block])),
                     **entry}
            table_path = out / f"aligned__{stem}.parquet"
            aligned.reset_index().to_parquet(table_path, index=False)
            files.append(table_path)
            entry["table"] = table_path.name
            entry["figures"] = []
            if join != "unique_pair":
                for name, fig in _figures(aligned, entry, spec, ec_block, fc_block):
                    path = out / f"{name}__{stem}.{fmt}"
                    fig.savefig(path, dpi=dpi)
                    files.append(path)
                    entry["figures"].append(path.name)
            pairing_out.append(entry)

    summary = {
        "schema": SUMMARY_SCHEMA,
        "created": datetime.now(timezone.utc).isoformat(),
        "source_run_id": res.run_id,
        "analysis": analysis,
        "roi_set_label": res.manifest.get("roi_set_label"),
        "grouped": any("grouping" in (b or {}) for b in (res.manifest.get("source_bundles") or {}).values()),
        "constants": {"alpha": SIGNIFICANCE_ALPHA, "icc_floor": ICC_FLOOR,
                      "selection_threshold": SELECTION_THRESHOLD, "bsr_threshold": BSR_THRESHOLD},
        "sets": {s: _SET_DEFS[s] for s in spec.sets},
        "primary_set": spec.sets[0],
        "blocks": {b: _block_summary(res, b, tables[b], analysis, spec) for b in res.blocks},
        "pairings": pairing_out,
        "ec_only": {b: {**_block_summary(res, b, tables[b], analysis, spec),
                        "note": "antisymmetric EC (a->b − b->a); FC is symmetric, so there is no FC counterpart"}
                    for b in EC_ONLY_BLOCKS if b in tables},
        "code": code_provenance(),         # the code that wrote this summary (the source run's is in its manifest)
    }
    summary_path = out / "summary.json"
    summary["files"] = [p.name for p in files] + [summary_path.name]
    summary_path.write_text(json.dumps(jsonable(summary), indent=2))
    files.append(summary_path)
    return ComparisonSummary(path=out, summary=jsonable(summary), files=files)


_SET_DEFS = {
    "fdr": f"p_fdr < {SIGNIFICANCE_ALPHA}",
    "perm_fdr": f"p_perm_fdr < {SIGNIFICANCE_ALPHA} (BH on the permutation p)",
    "fwer": f"p_perm_fwer < {SIGNIFICANCE_ALPHA}",
    "selected": f"selection_frequency >= {SELECTION_THRESHOLD}",
    "bsr": f"|LV1 bsr| >= {BSR_THRESHOLD}",
}

_JOIN_NOTES = {
    "directed": "a->b against a->b; FC carries both directions with identical values, so each FC "
                "value appears twice (n = 2 x pairs) and the overlap p is optimistic",
    "directed_from_pairs": "each deduplicated FC pair a<>b against both directed EC edges a->b and "
                           "b->a; each FC value appears twice (n = 2 x pairs)",
    "unique_pair": "one row per a<>b; EC significant if either direction is; agreement per EC "
                   "direction (fwd = a->b, a before b in roi_names; rev = b->a) against the one FC value",
    "pair": "ec_sym a<>b against FC a<>b (one row per unordered pair)",
    "within": "per group: within-group mean of between-ROI edges (D13)",
}


# --- per-block standardised table ------------------------------------------------------------

def _block_table(res: Results, block: str, analysis: str) -> pd.DataFrame:
    """One block as ``roi_source, roi_target, <measures>, <p cols>, sig_<set>, tier, icc``."""
    spec = SPECS[analysis]
    blk = res.blocks[block]
    if analysis == PLSC_ANALYSIS:
        # LV1 of this block's own SVD: with several y_columns the EC and FC LV1s may weight
        # Y differently (module docstring, R137).
        feats = plsc_lv_table(blk.saliences, 1)
    else:
        feats = blk.features
    missing = [c for c in ("roi_source", "roi_target", *spec.measures, *spec.p_columns) if c not in feats.columns]
    if missing:
        raise CompareError(f"{res.run_id} block {block!r}: ③ table lacks {missing}")
    out = feats[["roi_source", "roi_target", *spec.measures, *spec.p_columns]].copy()
    for name in spec.sets:
        out[f"sig_{name}"] = _set_mask(feats, name)
    if analysis == MASSUNIV_ANALYSIS:
        out["tier"] = significance_tier(feats, SIGNIFICANCE_ALPHA)
    elif analysis == REGRESSION_ANALYSIS:
        out["tier"] = significance_tier(feats, SIGNIFICANCE_ALPHA, fdr_column="p_perm_fdr")
    else:
        out["tier"] = np.where(out[f"sig_{spec.sets[0]}"], spec.sets[0], "none")
    out["icc"] = (feats["reliability_icc_c"].to_numpy(dtype=float)
                  if "reliability_icc_c" in feats.columns else np.nan)
    out.index = out.index.astype(str).rename("feature_id")
    return out


def _set_mask(feats: pd.DataFrame, name: str) -> np.ndarray:
    col, op, thr = _SET_RULES[name]
    v = feats[col].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        if op == "lt":
            return v < thr
        if op == "ge":
            return v >= thr
        return np.abs(v) >= thr                                   # "abs_ge"


def _is_pair_block(table: pd.DataFrame) -> bool:
    return len(table) > 0 and PAIR_SEP in str(table.index[0])


def _side_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in ("roi_source", "roi_target")]


def _canonical(src: str, tgt: str, pos: dict) -> tuple[str, str]:
    if src not in pos or tgt not in pos:
        raise CompareError(f"ROI {src if src not in pos else tgt!r} is not in the manifest roi_names")
    return (src, tgt) if pos[src] < pos[tgt] else (tgt, src)


def _fc_key(src: str, tgt: str, fc: pd.DataFrame, pos: dict) -> str:
    """The FC row for the connection ``src``–``tgt`` (directed id, or the pair id for PLSC's fc)."""
    if _is_pair_block(fc):
        return pair_id(*_canonical(src, tgt, pos))
    return f"{src}{SEP}{tgt}"


def _join(ec: pd.DataFrame, fc: pd.DataFrame, pos: dict, ec_block: str, join: str,
          spec: _Spec) -> pd.DataFrame:
    """Directed / pair / within join: one row per EC feature that has an FC partner."""
    if join == "within":
        keys = list(ec.index)
    else:
        keys = [_fc_key(s, t, fc, pos) for s, t in zip(ec["roi_source"], ec["roi_target"])]
    left = ec[["roi_source", "roi_target"]].copy()
    left["fc_feature_id"] = keys
    left = left.join(ec[_side_columns(ec)].add_prefix("ec_"))
    right = fc[_side_columns(fc)].add_prefix("fc_")
    aligned = left.join(right, on="fc_feature_id", how="inner")
    if aligned.empty:
        raise CompareError(f"{ec_block} ↔ FC ({join}): no aligned features — the two blocks share no "
                           "connection (misaligned artifact?)")
    aligned["joint"] = _joint(aligned, spec.sets[0])
    return aligned


def _unique_pair_join(ec: pd.DataFrame, fc: pd.DataFrame, pos: dict, spec: _Spec) -> pd.DataFrame:
    """One row per unordered pair a<>b: EC a->b (fwd), EC b->a (rev), the one FC value."""
    if _is_pair_block(fc):
        pairs = list(zip(fc["roi_source"], fc["roi_target"]))
        fc_ids = list(fc.index)
    else:
        pairs, fc_ids = [], []
        for fid, s, t in zip(fc.index, fc["roi_source"], fc["roi_target"]):
            if s != t and _canonical(s, t, pos) == (s, t):
                pairs.append((s, t))
                fc_ids.append(fid)
    idx = pd.Index([pair_id(a, b) for a, b in pairs], name="feature_id")
    out = pd.DataFrame({"roi_source": [a for a, _ in pairs], "roi_target": [b for _, b in pairs],
                        "ec_fwd_feature_id": [f"{a}{SEP}{b}" for a, b in pairs],
                        "ec_rev_feature_id": [f"{b}{SEP}{a}" for a, b in pairs],
                        "fc_feature_id": fc_ids}, index=idx)
    cols = _side_columns(ec)
    out = out.join(ec[cols].add_prefix("ec_fwd_"), on="ec_fwd_feature_id", how="inner")
    out = out.join(ec[cols].add_prefix("ec_rev_"), on="ec_rev_feature_id", how="inner")
    out = out.join(fc[_side_columns(fc)].add_prefix("fc_"), on="fc_feature_id", how="inner")
    if out.empty:
        raise CompareError("ec_offdiag ↔ FC (unique_pair): no pair has both EC directions and an FC value")
    for s in spec.sets:
        out[f"ec_sig_{s}"] = out[f"ec_fwd_sig_{s}"].to_numpy(bool) | out[f"ec_rev_sig_{s}"].to_numpy(bool)
    out["joint"] = _joint(out, spec.sets[0])
    return out


def _joint(aligned: pd.DataFrame, s: str) -> np.ndarray:
    e = aligned[f"ec_sig_{s}"].to_numpy(bool)
    f = aligned[f"fc_sig_{s}"].to_numpy(bool)
    return np.select([e & f, e & ~f, ~e & f], ["both", "ec_only", "fc_only"], default="neither")


# --- summaries --------------------------------------------------------------------------------

def _pairing_summary(aligned: pd.DataFrame, spec: _Spec) -> dict:
    entry = {
        "n_rows": int(len(aligned)),
        "n_unique_pairs": int(len({frozenset(p) for p in zip(aligned["roi_source"], aligned["roi_target"])})),
        "agreement": {m: effect_agreement(aligned[f"ec_{m}"], aligned[f"fc_{m}"]).to_dict()
                      for m in spec.measures},
        "overlap": {s: set_overlap(aligned[f"ec_sig_{s}"].to_numpy(bool),
                                   aligned[f"fc_sig_{s}"].to_numpy(bool)).to_dict() for s in spec.sets},
        "reliability": None,
        "reliability_note": None,
    }
    if not spec.has_icc:
        entry["reliability_note"] = "the ③ table persists no reliability for this analysis"
    else:
        try:
            d = ((aligned[f"ec_{spec.effect}"], aligned[f"fc_{spec.effect}"]) if spec.has_d
                 else (None, None))
            entry["reliability"] = {**reliability_contrast(aligned["ec_icc"], aligned["fc_icc"],
                                                           d[0], d[1]).to_dict(), "effect": spec.effect}
            if not spec.has_d:
                entry["reliability_note"] = "no effect size in this analysis: medians of ICC only"
        except CompareError as err:
            entry["reliability_note"] = f"not computed: {err}"
    return entry


def _unique_summary(aligned: pd.DataFrame, spec: _Spec) -> dict:
    return {
        "n_rows": int(len(aligned)),
        "n_unique_pairs": int(len(aligned)),
        "agreement": {direction: {m: effect_agreement(aligned[f"ec_{direction}_{m}"],
                                                      aligned[f"fc_{m}"]).to_dict()
                                  for m in spec.measures}
                      for direction in ("fwd", "rev")},
        "overlap": {s: set_overlap(aligned[f"ec_sig_{s}"].to_numpy(bool),
                                   aligned[f"fc_sig_{s}"].to_numpy(bool)).to_dict() for s in spec.sets},
        "reliability": None,
        "reliability_note": "see the directed join (same features; FC duplicates leave medians unchanged)",
    }


def _block_summary(res: Results, block: str, table: pd.DataFrame, analysis: str, spec: _Spec) -> dict:
    icc = table["icc"].to_numpy(dtype=float)
    out = {
        "n_features": int(len(table)),
        "n_significant": {s: int(table[f"sig_{s}"].sum()) for s in spec.sets},
        "median_icc": float(np.median(icc[np.isfinite(icc)])) if np.isfinite(icc).any() else None,
    }
    if spec.has_d:
        out["effect"] = spec.effect
        d = np.abs(table[spec.effect].to_numpy(dtype=float))
        out["median_abs_d"] = float(np.median(d[np.isfinite(d)])) if np.isfinite(d).any() else None
        if np.isfinite(icc).any():
            try:
                out["median_disattenuated_abs_d"] = reliability_side(icc, table[spec.effect]) \
                    .median_disattenuated_abs_d
            except CompareError:
                out["median_disattenuated_abs_d"] = None
    m = res.manifest
    if analysis == CLASSIFICATION_ANALYSIS:
        pooled = (m.get("pooled_metrics") or {}).get(block, {})
        p = (m.get("p_perm") or {}).get(block, {})
        out.update({"bac": pooled.get("bac"), "auc": pooled.get("auc"),
                    "p_perm_bac": p.get("bac"), "p_perm_auc": p.get("auc"),
                    "top_k": (m.get("settings_echo") or {}).get("top_k")})
    elif analysis == PLSC_ANALYSIS:
        lvs = res.blocks[block].lvs
        lv1 = lvs[lvs["lv"].astype(int) == 1]
        if not lv1.empty:
            r = lv1.iloc[0]
            out.update({"lv1_p_perm": float(r["p_perm"]), "lv1_pct_covariance": float(r["pct_covariance"]),
                        "lv1_singular_value": float(r["singular_value"])})
        out["n_lvs"] = int(len(lvs))
    return out


# --- figures (headless, D30) ---------------------------------------------------------------

def _figures(aligned: pd.DataFrame, entry: dict, spec: _Spec, ec_block: str, fc_block: str):
    yield "scatter", plot_effect_scatter(aligned, spec.measures[0], spec.sets[0], entry, ec_block, fc_block)
    if spec.has_d and entry.get("reliability"):
        yield "ceiling", plot_ceiling(aligned, entry, ec_block, fc_block, effect=spec.effect)
    if entry.get("reliability"):
        yield "reliability_bars", plot_reliability_bars(entry["reliability"], ec_block, fc_block,
                                                        effect=spec.effect)


def plot_effect_scatter(aligned: pd.DataFrame, measure: str, primary_set: str, entry: dict,
                        ec_block: str, fc_block: str) -> Figure:
    """EC against FC per feature, coloured by joint significance, with the identity line."""
    fig = Figure(figsize=(6.0, 5.5), constrained_layout=True)
    ax = fig.add_subplot()
    x = aligned[f"fc_{measure}"].to_numpy(dtype=float)
    y = aligned[f"ec_{measure}"].to_numpy(dtype=float)
    joint = aligned["joint"].to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    for name in ("neither", "fc_only", "ec_only", "both"):
        sel = ok & (joint == name)
        if sel.any():
            ax.scatter(x[sel], y[sel], s=10, alpha=0.6 if name == "neither" else 0.8,
                       color=JOINT_COLOURS[name], edgecolors="none",
                       label=f"{name.replace('_', ' ')} (n = {int(sel.sum())})")
    if ok.any():
        lim = float(np.nanmax(np.abs(np.concatenate([x[ok], y[ok]])))) * 1.05 or 1.0
        ax.plot([-lim, lim], [-lim, lim], linestyle="--", color="#000000", linewidth=0.9,
                label="identity")
        ax.axhline(0, color="#cccccc", linewidth=0.7)
        ax.axvline(0, color="#cccccc", linewidth=0.7)
    ag = entry["agreement"][measure]
    ov = entry["overlap"][primary_set]
    ax.set_xlabel(f"{fc_block} {measure}")
    ax.set_ylabel(f"{ec_block} {measure}")
    ax.set_title(f"{ec_block} vs {fc_block} ({entry['join']}): {measure}\n"
                 f"r = {_fmt(ag['pearson_r'])}, ρ = {_fmt(ag['spearman_rho'])}, "
                 f"sign agree {_fmt(100 * ag['sign_agreement'] if ag['sign_agreement'] is not None else None, 0)}%; "
                 f"{primary_set} Jaccard {_fmt(ov['jaccard'])}", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    return fig


_EFFECT_SYMBOL = {"cohens_d": ("|d|", "|Cohen's d| (observed)"),
                  "partial_r": ("|r|", "|partial r| (observed)")}


def plot_ceiling(aligned: pd.DataFrame, entry: dict, ec_block: str, fc_block: str,
                 effect: str = "cohens_d") -> Figure:
    """D25 ceiling plot: |effect| against sqrt(ICC) for both blocks on one axes.

    Under a common true effect, ``|d_obs| ≈ d_true · sqrt(ICC)`` — a line through
    the origin; each block's through-origin least-squares slope is drawn as that
    block's implied true |d|, and its median point is marked. ``effect`` names
    the aligned column (``cohens_d``; ``partial_r`` for a continuous-regression artifact).
    """
    sym, ylabel = _EFFECT_SYMBOL.get(effect, (f"|{effect}|", f"|{effect}| (observed)"))
    fig = Figure(figsize=(6.5, 4.8), constrained_layout=True)
    ax = fig.add_subplot()
    rel = entry["reliability"]
    for side, block, colour, med in (("ec", ec_block, BLOCK_COLOURS[0], rel["a"]),
                                     ("fc", fc_block, BLOCK_COLOURS[1], rel["b"])):
        ids = aligned[f"{side}_feature_id"] if side == "fc" else aligned.index
        frame = pd.DataFrame({"icc": aligned[f"{side}_icc"].to_numpy(float),
                              "d": aligned[f"{side}_{effect}"].to_numpy(float)}, index=np.asarray(ids))
        frame = frame[~frame.index.duplicated()]
        x = np.sqrt(np.clip(frame["icc"].to_numpy(), 0, None))
        y = np.abs(frame["d"].to_numpy())
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=8, alpha=0.35, color=colour, edgecolors="none",
                   label=f"{block} (n = {int(ok.sum())})")
        if ok.any() and np.sum(x[ok] ** 2) > 0:
            slope = float(np.sum(x[ok] * y[ok]) / np.sum(x[ok] ** 2))
            xs = np.linspace(0, 1, 50)
            ax.plot(xs, slope * xs, color=colour, linewidth=1.4,
                    label=f"{block}: {sym} ≈ {slope:.2f} · sqrt(ICC)")
        if _finite(med["median_ceiling"]) and _finite(med["median_abs_d"]):
            ax.scatter([med["median_ceiling"]], [med["median_abs_d"]], s=90, marker="D",
                       color=colour, edgecolors="#000000", zorder=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("sqrt(reliability_icc_c)  — the D25 attenuation factor")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Reliability ceiling: {ec_block} vs {fc_block}\n"
                 f"observed EC/FC median-{sym} ratio {_fmt(rel['observed_ratio'])} vs "
                 f"predicted by reliability {_fmt(rel['predicted_ratio'])} (◆ = medians)", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    return fig


def plot_reliability_bars(rel: dict, ec_block: str, fc_block: str, effect: str | None = "cohens_d") -> Figure:
    """Median ICC / ceiling / |effect| / disattenuated |effect| per block (effect bars only when present)."""
    sym = _EFFECT_SYMBOL.get(effect, (f"|{effect}|",))[0] if effect else "|d|"
    metrics = [("median_icc", "ICC"), ("median_ceiling", "sqrt(ICC)"),
               ("median_abs_d", sym), ("median_disattenuated_abs_d", f"disattenuated {sym}")]
    metrics = [(k, lab) for k, lab in metrics if _finite(rel["a"].get(k)) or _finite(rel["b"].get(k))]
    fig = Figure(figsize=(1.6 * len(metrics) + 2.0, 4.0), constrained_layout=True)
    ax = fig.add_subplot()
    xs = np.arange(len(metrics))
    w = 0.38
    for k, (side, block) in enumerate((("a", ec_block), ("b", fc_block))):
        vals = [rel[side].get(m) for m, _ in metrics]
        vals = [np.nan if v is None else v for v in vals]
        bars = ax.bar(xs + (k - 0.5) * w, vals, w, color=BLOCK_COLOURS[k], label=block)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xs, [lab for _, lab in metrics])
    ax.set_ylabel("median over aligned features")
    ax.set_title(f"{ec_block} vs {fc_block}: predicted ratio {_fmt(rel['predicted_ratio'])}, "
                 f"observed {_fmt(rel['observed_ratio'])}", fontsize=9)
    ax.legend(handles=[Line2D([], [], color=c, linewidth=6) for c in BLOCK_COLOURS],
              labels=[ec_block, fc_block], fontsize=8, frameon=False)
    return fig


# --- helpers -------------------------------------------------------------------------------

def _finite(v) -> bool:
    return v is not None and math.isfinite(v)


def _fmt(v, nd: int = 2) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


__all__ = [
    "BSR_THRESHOLD",
    "EC_ONLY_BLOCKS",
    "OUT_DIRNAME",
    "PAIRINGS",
    "SELECTION_THRESHOLD",
    "ComparisonSummary",
    "available_pairings",
    "compare_fc_ec",
    "plot_ceiling",
    "plot_effect_scatter",
    "plot_reliability_bars",
    "require_fc_ec_blocks",
]
