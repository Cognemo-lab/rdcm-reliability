"""Network-Based Statistic (D17) — component-level FWER over the connectivity graph.

Adapter-side by design (it needs the N×N graph, not just a feature table): the generic core
supplies the observed t-map and the permuted t-maps
(:func:`~bcx_analyze.core.permutation.observed_t`,
:func:`~bcx_analyze.core.permutation.permuted_t_maps`); this module is where
edges become an N×N graph and connected components are found.

The recipe (Zalesky, Fornito & Bullmore 2010), per block:

1. **Threshold** the observed t-map: an edge is *suprathreshold* if it passes
   ``threshold_t`` under the chosen ``tail``.
2. **Components** of the suprathreshold graph. EC is directed and NBS is defined
   for undirected graphs, so the handling is a setting (D17, ``rule``):
   ``"symmetrise"`` — undirected graph where an undirected edge exists if
   *either* direction is suprathreshold (classical NBS on the OR-symmetrised
   mask); ``"weak"`` / ``"strong"`` — weakly / strongly connected components of
   the directed graph. Under ``"strong"`` a suprathreshold edge whose endpoints
   fall in different strongly connected components belongs to no component.
   Membership under ``"symmetrise"`` and ``"weak"`` is necessarily the same (a
   weak component *is* a component of the symmetrised graph); the two differ in
   what an edge *is* — see ``extent``. For FC (symmetric input) all three rules
   give the same components and p-values; nothing special-cases it.
3. **Statistic** per component: ``"extent"`` (the default) or ``"intensity"``
   (sum of |t| over the component's suprathreshold directed edges). ``extent``
   counts edges in the rule's unit: **undirected pairs** under ``"symmetrise"``
   (a reciprocal pair counts once), **directed edges** under ``"weak"`` /
   ``"strong"``. The rule-independent ``n_edges`` (suprathreshold directed edges
   in the component) is always reported next to it; for a symmetric FC block
   ``extent`` under ``"symmetrise"`` is therefore exactly half of ``n_edges``.
   For a D15 **pair block** (``ec_asym`` / ``ec_sym``) each feature already *is*
   one unordered pair, so the graph holds one edge per pair and ``extent`` under
   ``"symmetrise"`` equals ``n_edges`` (counted in pairs, no halving); the
   directed rules do not apply to pair blocks and the runner refuses them.
4. **Null**: for every permuted t-map, the *largest* component statistic (0 when
   no edge is suprathreshold). Each observed component's
   ``p_fwer = (1 + #{null ≥ stat}) / (n_perm + 1)`` — the add-one convention of
   :mod:`bcx_analyze.core.permutation`, so p is never 0.

**Sign note.** With ``tail="both"`` a component may mix positive and negative
edges (a decrease and an increase that share a node are one connected
subnetwork). The per-edge ``t`` is persisted alongside the component labels so a
reader can split a component by sign; the engine does not.

**Threshold resolution.** At most one of ``threshold_t`` / ``threshold_p`` is
given: an explicit ``threshold_t`` is used as it is, and with neither the default
``threshold_p = 0.001`` applies (both given is an error). ``threshold_p`` is a two-sided uncorrected per-edge p, converted to a
*single* t threshold via ``scipy.stats.t.isf(p/2, df)`` so that the equivalent
``threshold_t`` reproduces the run exactly. The paired df (``n_subj − 1``) is
constant across edges. The Welch df varies per edge; the resolution then uses the
smallest finite Welch df, i.e. the most conservative single threshold, so no
edge enters with a per-edge uncorrected p above ``threshold_p``. The resolved
``threshold_t`` and the ``df`` it came from are recorded on the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from bcx_analyze.connectivity.features import strict_flags
from bcx_analyze.core.permutation import add_one_p, observed_t, permuted_t_maps

TAILS = ("both", "pos", "neg")
RULES = ("symmetrise", "weak", "strong")
STATISTICS = ("extent", "intensity")
NO_COMPONENT = -1

COMPONENT_COLUMNS: tuple[str, ...] = (
    "component_id", "n_edges", "n_nodes", "extent", "intensity", "statistic", "p_fwer",
)


class NbsError(ValueError):
    """The NBS settings or inputs are inconsistent."""


class NbsWarning(UserWarning):
    """An NBS setting is allowed but easy to misread (e.g. a one-sided tail on ``ec_asym``)."""


DEFAULT_THRESHOLD_P = 0.001     # two-sided per-edge p when neither threshold is given (R117)


@dataclass
class NbsResult:
    """One block's NBS outcome (everything the ③ writer persists)."""

    design: str
    df: float                    # df the threshold was resolved from
    threshold_t: float           # resolved t threshold
    threshold_p: float | None    # as requested (None when threshold_t was given)
    tail: str
    rule: str
    statistic: str
    n_permutations: int
    seed: int
    feature_ids: list
    t: np.ndarray                # [n_edges] observed t
    suprathreshold: np.ndarray   # [n_edges] bool
    component_id: np.ndarray     # [n_edges] int; NO_COMPONENT for edges in none
    components: pd.DataFrame     # COMPONENT_COLUMNS, one row per observed component
    null_max_stat: np.ndarray    # [n_perm] max component statistic per permutation

    @property
    def n_components(self) -> int:
        return int(len(self.components))


# --- graph construction ------------------------------------------------------

def _is_diagonal_flags(feature_meta: pd.DataFrame) -> np.ndarray:
    """``is_diagonal`` read strictly (0 / 1 / true / false; ``"False"`` is False); all False if absent."""
    if "is_diagonal" not in feature_meta.columns:
        return np.zeros(len(feature_meta), dtype=bool)
    flags = strict_flags(feature_meta["is_diagonal"])
    bad = int(flags.isna().sum())
    if bad:
        raise NbsError(f"feature_meta column 'is_diagonal' has {bad} cell(s) that are blank or not "
                       "0/1/true/false")
    return flags.to_numpy(dtype=bool)


def edge_index(feature_meta: pd.DataFrame, roi_names) -> tuple[np.ndarray, np.ndarray]:
    """Map each feature's ``roi_source`` / ``roi_target`` to node indices.

    Node order is ``roi_names`` (``meta.roi_names``, interface ① §1.3). Only
    off-diagonal edges are admissible: a feature with ``is_diagonal`` True, or a
    ROI name absent from ``roi_names``, raises :class:`NbsError`. Works unchanged
    for a D15 pair block, whose ``roi_source`` / ``roi_target`` are the pair's two
    ROIs (earlier one first), giving one edge per pair.
    """
    roi_names = list(roi_names)
    if len(set(roi_names)) != len(roi_names):
        raise NbsError("roi_names has duplicates; node identity would be ambiguous")
    pos = {name: i for i, name in enumerate(roi_names)}
    for col in ("roi_source", "roi_target"):
        if col not in feature_meta.columns:
            raise NbsError(f"feature_meta has no {col!r} column")
    is_diag = _is_diagonal_flags(feature_meta)
    if is_diag.any():
        diag = list(feature_meta.index[is_diag])
        raise NbsError(
            f"NBS runs on off-diagonal edges only; {len(diag)} self-connection(s) "
            f"present, e.g. {diag[:5]}"
        )
    src = feature_meta["roi_source"].to_numpy()
    tgt = feature_meta["roi_target"].to_numpy()
    unknown = sorted({*src, *tgt} - set(pos))
    if unknown:
        raise NbsError(f"ROI name(s) not in roi_names: {unknown[:10]}")
    src_idx = np.fromiter((pos[s] for s in src), dtype=np.int64, count=len(src))
    tgt_idx = np.fromiter((pos[t] for t in tgt), dtype=np.int64, count=len(tgt))
    if (src_idx == tgt_idx).any():
        raise NbsError("self-connection (roi_source == roi_target) among the edges")
    return src_idx, tgt_idx


def suprathreshold(t: np.ndarray, threshold: float, tail: str) -> np.ndarray:
    """Boolean mask over edges; NaN t never passes."""
    if tail not in TAILS:
        raise NbsError(f"tail must be one of {TAILS}, got {tail!r}")
    t = np.asarray(t, dtype=float)
    with np.errstate(invalid="ignore"):
        if tail == "both":
            return np.abs(t) > threshold
        if tail == "pos":
            return t > threshold
        return -t > threshold


def components(
    mask: np.ndarray,
    src_idx: np.ndarray,
    tgt_idx: np.ndarray,
    n_nodes: int,
    rule: str,
    *,
    t: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Connected components of the suprathreshold graph.

    Returns ``(edge_labels, summaries)``: ``edge_labels`` is ``[n_edges]`` int
    with ``NO_COMPONENT`` (−1) for edges outside every component (subthreshold,
    or inter-component under ``"strong"``); ``summaries`` has one row per
    component — ``component_id, n_edges, n_nodes, extent, intensity`` — where
    ``n_edges`` counts the component's suprathreshold directed edges, ``extent``
    counts them in the rule's unit (undirected pairs under ``"symmetrise"``,
    else directed edges) and ``intensity = Σ|t|`` over the directed edges.
    Components are numbered by decreasing ``extent``, then ``intensity``, then
    first edge, so ids are deterministic. No suprathreshold edge → empty
    ``summaries``.
    """
    if rule not in RULES:
        raise NbsError(f"rule must be one of {RULES}, got {rule!r}")
    mask = np.asarray(mask, dtype=bool)
    edge_labels = np.full(mask.size, NO_COMPONENT, dtype=np.int64)
    empty = pd.DataFrame(
        {"component_id": pd.Series(dtype=np.int64), "n_edges": pd.Series(dtype=np.int64),
         "n_nodes": pd.Series(dtype=np.int64), "extent": pd.Series(dtype=np.int64),
         "intensity": pd.Series(dtype=float)}
    )
    if not mask.any():
        return edge_labels, empty

    e = np.flatnonzero(mask)
    s, g = src_idx[e], tgt_idx[e]
    adj = coo_matrix((np.ones(e.size), (s, g)), shape=(n_nodes, n_nodes)).tocsr()
    if rule == "symmetrise":
        _, node_lab = connected_components(adj, directed=False)
        keep = np.ones(e.size, dtype=bool)
    else:
        _, node_lab = connected_components(adj, directed=True, connection=rule)
        # weak: endpoints always share a label; strong: only intra-SCC edges count
        keep = node_lab[s] == node_lab[g]

    lab = np.where(keep, node_lab[s], NO_COMPONENT)
    used = np.unique(lab[keep])
    if used.size == 0:
        return edge_labels, empty

    abs_t = np.abs(np.asarray(t, dtype=float))[e]
    lo, hi = np.minimum(s, g), np.maximum(s, g)          # unordered pair key
    rows = []
    for c in used:
        sel = lab == c
        n_edges = int(sel.sum())
        if rule == "symmetrise":
            extent = int(np.unique(lo[sel] * n_nodes + hi[sel]).size)
        else:
            extent = n_edges
        rows.append({
            "raw": int(c),
            "n_edges": n_edges,
            "n_nodes": int(np.unique(np.concatenate([s[sel], g[sel]])).size),
            "extent": extent,
            "intensity": float(abs_t[sel].sum()),
            "first_edge": int(e[sel][0]),
        })
    summ = pd.DataFrame(rows).sort_values(
        ["extent", "intensity", "first_edge"], ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    remap = {raw: new for new, raw in enumerate(summ["raw"])}
    edge_labels[e[keep]] = [remap[c] for c in lab[keep]]
    summ.insert(0, "component_id", np.arange(len(summ), dtype=np.int64))
    return edge_labels, summ[["component_id", "n_edges", "n_nodes", "extent", "intensity"]]


def component_statistic(summaries: pd.DataFrame, statistic: str = "extent") -> np.ndarray:
    """Per-component statistic: the ``extent`` or ``intensity`` column of ``summaries``."""
    if statistic not in STATISTICS:
        raise NbsError(f"statistic must be one of {STATISTICS}, got {statistic!r}")
    return summaries[statistic].to_numpy(dtype=float)


def max_component_statistic(
    t_map, threshold, tail, src_idx, tgt_idx, n_nodes, rule, statistic,
) -> float:
    """Largest component statistic of one t-map; 0.0 when nothing is suprathreshold."""
    mask = suprathreshold(t_map, threshold, tail)
    if not mask.any():
        return 0.0
    _, summ = components(mask, src_idx, tgt_idx, n_nodes, rule, t=t_map)
    if len(summ) == 0:
        return 0.0
    return float(component_statistic(summ, statistic).max())


# --- the test ----------------------------------------------------------------

def effective_thresholds(threshold_t: float | None, threshold_p: float | None
                         ) -> tuple[float | None, float | None]:
    """The ``(threshold_t, threshold_p)`` pair a run uses: an explicit ``threshold_t`` wins,
    ``threshold_p`` = :data:`DEFAULT_THRESHOLD_P` only when neither is given; both given raises."""
    if threshold_t is not None and threshold_p is not None:
        raise NbsError("give exactly one of threshold_t / threshold_p, not both (with neither, "
                       f"threshold_p = {DEFAULT_THRESHOLD_P})")
    if threshold_t is None and threshold_p is None:
        return None, DEFAULT_THRESHOLD_P
    return threshold_t, threshold_p


def resolve_threshold(
    threshold_t: float | None, threshold_p: float | None, df: np.ndarray
) -> tuple[float, float]:
    """``(threshold_t, df_used)`` from exactly one of the two threshold settings.

    ``threshold_p`` → ``t.isf(p/2, df)`` with ``df`` = the smallest finite
    per-feature df (constant for paired; the conservative choice for Welch).
    With ``threshold_t`` given, ``df_used`` is still reported for provenance.
    """
    if (threshold_t is None) == (threshold_p is None):
        raise NbsError("give exactly one of threshold_t / threshold_p")
    df = np.asarray(df, dtype=float)
    finite = df[np.isfinite(df)]
    if finite.size == 0:
        raise NbsError("no feature has a finite df; cannot resolve a threshold")
    df_used = float(finite.min())
    if threshold_t is not None:
        thr = float(threshold_t)
        if not np.isfinite(thr) or thr <= 0:
            raise NbsError(f"threshold_t must be a positive finite number, got {threshold_t!r}")
        return thr, df_used
    p = float(threshold_p)
    if not (0.0 < p < 1.0):
        raise NbsError(f"threshold_p must lie in (0, 1), got {threshold_p!r}")
    return float(stats.t.isf(p / 2.0, df_used)), df_used


def nbs_test(
    dataset,
    roi_names,
    *,
    threshold_t: float | None = None,
    threshold_p: float | None = None,
    tail: str = "both",
    rule: str = "symmetrise",
    statistic: str = "extent",
    n_permutations: int,
    seed: int,
) -> NbsResult:
    """Run the NBS over one off-diagonal block (see the module docstring).

    ``dataset`` is a two-group :class:`~bcx_analyze.core.dataset.AnalysisDataset`
    whose ``feature_meta`` carries ``roi_source`` / ``roi_target`` /
    ``is_diagonal``; ``roi_names`` fixes node order. At most one of
    ``threshold_t`` / ``threshold_p``; with neither, ``threshold_p`` =
    :data:`DEFAULT_THRESHOLD_P` (0.001, two-sided). Identical inputs run clean: an all-NaN
    t-map has no suprathreshold edge, hence no component and an all-zero null.
    """
    if tail not in TAILS:
        raise NbsError(f"tail must be one of {TAILS}, got {tail!r}")
    if rule not in RULES:
        raise NbsError(f"rule must be one of {RULES}, got {rule!r}")
    if statistic not in STATISTICS:
        raise NbsError(f"statistic must be one of {STATISTICS}, got {statistic!r}")
    if n_permutations < 1:
        raise NbsError(f"n_permutations must be >= 1, got {n_permutations}")

    roi_names = list(roi_names)
    n_nodes = len(roi_names)
    src_idx, tgt_idx = edge_index(dataset.feature_meta, roi_names)

    threshold_t, threshold_p = effective_thresholds(threshold_t, threshold_p)
    t_obs, df, design = observed_t(dataset)
    thr, df_used = resolve_threshold(threshold_t, threshold_p, df)

    mask = suprathreshold(t_obs, thr, tail)
    edge_labels, summ = components(mask, src_idx, tgt_idx, n_nodes, rule, t=t_obs)
    obs_stat = component_statistic(summ, statistic)

    null = np.empty(n_permutations, dtype=float)
    k = 0
    for t_perm in permuted_t_maps(dataset, n_permutations=n_permutations, seed=seed):
        for row in t_perm:
            null[k] = max_component_statistic(
                row, thr, tail, src_idx, tgt_idx, n_nodes, rule, statistic
            )
            k += 1
    assert k == n_permutations

    sorted_null = np.sort(null)
    ge = n_permutations - np.searchsorted(sorted_null, obs_stat, side="left")
    p_fwer = add_one_p(ge, n_permutations)

    comp = pd.DataFrame({
        "component_id": summ["component_id"].to_numpy(dtype=np.int64),
        "n_edges": summ["n_edges"].to_numpy(dtype=np.int64),
        "n_nodes": summ["n_nodes"].to_numpy(dtype=np.int64),
        "extent": summ["extent"].to_numpy(dtype=float),
        "intensity": summ["intensity"].to_numpy(dtype=float),
        "statistic": np.asarray(obs_stat, dtype=float),
        "p_fwer": np.asarray(p_fwer, dtype=float),
    }, columns=list(COMPONENT_COLUMNS))

    return NbsResult(
        design=design,
        df=df_used,
        threshold_t=thr,
        threshold_p=None if threshold_p is None else float(threshold_p),
        tail=tail,
        rule=rule,
        statistic=statistic,
        n_permutations=int(n_permutations),
        seed=int(seed),
        feature_ids=list(dataset.feature_ids),
        t=np.asarray(t_obs, dtype=float),
        suprathreshold=mask,
        component_id=edge_labels,
        components=comp,
        null_max_stat=null,
    )
