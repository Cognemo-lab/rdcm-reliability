"""brainconnx-analyze quick start — a worked example on a synthetic bundle.

Runs end to end with no data of your own:

1. writes a SYNTHETIC pipeline-1 bundle (``bundle_format.md``) for a paired
   two-condition study — 20 subjects scanned twice ("low" and "high"), 12 ROIs,
   full-session EC and FC plus their split halves — into a temporary folder,
   with a known effect planted on 9 EC connections in the "high" condition;
2. loads the two folders and runs a **mass-univariate** comparison (paired t per
   connection, FDR and permutation FWER) on EC between-ROI connections and FC;
3. runs a **classification** of the two conditions (leave-one-subject-out CV, an
   in-fold reliability filter, a permutation p);
4. renders the mass-univariate run's figures and prints the path of one: the
   EC t-matrix masked at FDR 0.05, where the planted block should stand out.

Run it from the package folder::

    uv run python docs/quickstart.py
    uv run python docs/quickstart.py --workdir <folder> --n-permutations 5000

``--workdir`` builds the example in that folder (default: a new temporary folder, which is
kept; a folder that already holds a quick-start run is refused, because a run never writes
into an existing run folder — pick a new one); ``--n-permutations`` sets the mass-univariate permutation count (default 1000; the
classification keeps its own 200). There are no other options.

Every result lands under one results root (``results_format.md``); nothing is
written inside the repository. The example is also run by the test suite
(``tests/test_quickstart.py``, with fewer permutations), so it cannot rot.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bcx_analyze.connectivity import (
    ClassificationSettings,
    MassUnivSettings,
    MotionWarning,
    load_roi_set,
    render_run,
    run_classification,
    run_mass_univariate,
)

LABEL = "toy12"                                  # the ROI-set label (file names carry it)
ROIS = [f"R{i:02d}" for i in range(1, 13)]       # 12 ROIs → 144 connections, 132 between-ROI
MATRICES = ("ec", "fc", "fc1", "fc2", "a1", "a2")
EFFECT_SOURCES, EFFECT_TARGETS = ROIS[0:3], ROIS[3:6]   # R01..R03 → R04..R06: 9 directed edges


def connection_labels(roi_names: list[str]) -> list[str]:
    """Column-major ``A(:)`` labels: source outer, target inner — ``"src->tgt"``."""
    return [f"{src}->{tgt}" for src in roi_names for tgt in roi_names]


# --- 1. a synthetic bundle ------------------------------------------------------------------

def write_bundle(export: Path, roi_names: list[str], subject_ids: list[str],
                 matrices: dict[str, np.ndarray]) -> None:
    """Write one ROI set's bundle into ``export/`` in pipeline 1's format.

    ``matrices`` maps each of ``ec, fc, fc1, fc2, a1, a2`` to a
    ``[n_subjects, n_rois, n_rois]`` array with ``A[s, i, j]`` = source ``j`` → target ``i``.
    """
    export.mkdir(parents=True, exist_ok=True)
    n, n_rois = len(subject_ids), len(roi_names)
    labels = connection_labels(roi_names)
    for key, stack in matrices.items():
        # column-major A(:): for each source j, every target i → transpose before a C-order reshape
        flat = stack.transpose(0, 2, 1).reshape(n, n_rois * n_rois)
        df = pd.DataFrame(flat, columns=[f"c{k}" for k in range(1, len(labels) + 1)])
        df.insert(0, "subject_id", subject_ids)
        df.to_parquet(export / f"{key}_{LABEL}.parquet", index=False)

    pd.DataFrame({                                # human-facing sidecar; the loader does not read it
        "index": range(1, len(labels) + 1), "label": labels,
        "source_roi": [lab.split("->")[0] for lab in labels],
        "target_roi": [lab.split("->")[1] for lab in labels],
    }).to_csv(export / f"ec_{LABEL}_labels.csv", index=False)

    ones = [True] * n
    pd.DataFrame({                                # every subject usable in every partition
        "subject_id": subject_ids, "subject_id_raw": subject_ids,
        "include_all": ones,
        "include_group_offdiag": ones, "include_individual_offdiag": ones,
        "include_group_diag": ones, "include_individual_diag": ones,
        "qc_tier_offdiag": [3] * n, "qc_tier_diag": [3] * n,
        "cc_offdiag": [0.5] * n, "cc_diag": [0.5] * n,
        "cc_offdiag_rank": range(1, n + 1), "cc_diag_rank": range(1, n + 1),
        "sh_available": ones, "N_TRs_half": [200] * n,
    }).to_csv(export / f"qc_metrics_{LABEL}.csv", index=False)

    meta = {
        "format_version": "1", "roi_set_label": LABEL, "run_id": "synthetic",
        "N_ROIs": n_rois, "N_connections": n_rois * n_rois, "roi_names": list(roi_names),
        "vectorisation": "column-major A(:), source-grouped",
        "label_convention": "ROIj->ROIi = A(i,j) = source_j -> target_i",
        "label_file": f"ec_{LABEL}_labels.csv",
        "available_matrices": list(matrices),
        "diagonal": {"ec": "self-connection value", "fc": "1.0, ignore"},
        "measure": {"ec": "rDCM A-matrix", "fc": "Pearson r, raw (not Fisher-z)"},
        "subject_id_pattern": "Subject[0-9]+", "condition_pattern": "Condition[0-9]+",
        "exported": "2000-01-01 00:00:00",
    }
    (export / f"{LABEL}_meta.json").write_text(json.dumps(meta, indent=2))


def make_synthetic_study(root: Path, *, n_subjects: int = 20, effect: float = 0.1,
                         seed: int = 0) -> tuple[Path, Path]:
    """Two pipeline-1 output folders, ``root/low`` and ``root/high``, for the same subjects.

    Each subject has a stable connectivity "trait" (between-subject SD 0.1) plus
    session noise (SD 0.05); the split halves are the session value plus more noise
    (SD 0.07), so the halves agree well but not perfectly. Self-connections sit
    near −0.5, as rDCM's prior puts them. In the "high" session ``effect`` is added
    to the 9 connections R01..R03 → R04..R06. FC is a symmetric function of EC with
    a unit diagonal. Returns the two folder paths.
    """
    rng = np.random.default_rng(seed)
    n_rois = len(ROIS)
    subjects = [f"Subject{s:03d}" for s in range(1, n_subjects + 1)]
    trait = rng.normal(0.0, 0.1, (n_subjects, n_rois, n_rois))
    planted = np.zeros((n_rois, n_rois))
    for src in EFFECT_SOURCES:
        for tgt in EFFECT_TARGETS:
            planted[ROIS.index(tgt), ROIS.index(src)] = effect     # A[target, source]
    eye = np.eye(n_rois, dtype=bool)

    def ec_session(shift: np.ndarray) -> np.ndarray:
        ec = trait + shift + rng.normal(0.0, 0.05, trait.shape)
        ec[:, eye] = -0.5 + rng.normal(0.0, 0.002, (n_subjects, n_rois))
        return ec

    def fc_from(ec: np.ndarray) -> np.ndarray:
        sym = (ec + ec.transpose(0, 2, 1)) / 2
        fc = np.tanh(3.0 * sym + rng.normal(0.0, 0.05, sym.shape))
        fc = (fc + fc.transpose(0, 2, 1)) / 2                     # exactly symmetric
        fc[:, eye] = 1.0
        return fc

    folders = []
    for name, shift in (("low", 0.0), ("high", planted)):
        ec = ec_session(shift)
        a1, a2 = (ec + rng.normal(0.0, 0.07, ec.shape) for _ in range(2))
        a1[:, eye] = ec[:, eye] + rng.normal(0.0, 0.001, (n_subjects, n_rois))
        a2[:, eye] = ec[:, eye] + rng.normal(0.0, 0.001, (n_subjects, n_rois))
        mats = {"ec": ec, "fc": fc_from(ec), "fc1": fc_from(a1), "fc2": fc_from(a2), "a1": a1, "a2": a2}
        folder = root / name
        write_bundle(folder / "export", ROIS, subjects, mats)
        folders.append(folder)
    return folders[0], folders[1]


# --- 2–4. analyse ----------------------------------------------------------------------------

def main(workdir: str | Path | None = None, *, n_subjects: int = 20, n_permutations: int = 1000,
         n_class_permutations: int = 200, verbose: bool = True) -> dict:
    """Build the synthetic study under ``workdir`` (a new temporary folder when None) and
    run the three steps. Returns the paths and headline numbers (also printed)."""
    root = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="bcx_quickstart_"))
    low_dir, high_dir = make_synthetic_study(root / "data", n_subjects=n_subjects)
    results_root = root / "results"

    # Load one ROI set from each folder (interface ①). Same subjects in both → a paired design.
    # The first folder is condition 0, the second condition 1; effects are second − first, and
    # folder_labels below only names them ("low" / "high" here, "0" / "1" by default).
    low = load_roi_set(low_dir, LABEL)
    high = load_roi_set(high_dir, LABEL)

    # The synthetic table has no head-motion column; real runs should set
    # settings.motion_covariate (a warning, never a gate — design note D32).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MotionWarning)

        # Mass-univariate: one paired t per connection; BH-FDR and max-|t| permutation FWER per block.
        mu = run_mass_univariate(
            low, high, LABEL,
            settings=MassUnivSettings(blocks=("ec_offdiag", "fc"), n_permutations=n_permutations),
            results_root=results_root, run_id="quickstart_mu", folder_labels=("low", "high"),
        )
        # Classification: first vs second folder, leave-one-subject-out, reliability filter fitted in fold.
        clf = run_classification(
            low, high, LABEL,
            settings=ClassificationSettings(blocks=("ec_offdiag",), n_permutations=n_class_permutations),
            results_root=results_root, run_id="quickstart_clf", folder_labels=("low", "high"),
        )

    # Figures are a replay of the results folder — no statistic is recomputed.
    figures = render_run(mu.path)
    figure = next(p for p in figures if p.name.endswith("__ec_offdiag__matrix_t_fdr.png"))

    feats = mu.blocks["ec_offdiag"].features
    planted = {f"{s}->{t}" for s in EFFECT_SOURCES for t in EFFECT_TARGETS}
    significant = set(feats.index[feats["p_fdr"] < 0.05])
    summary = {
        "results_root": str(results_root),
        "mass_univariate_run": str(mu.path),
        "classification_run": str(clf.path),
        "figure": str(figure),
        "n_fdr_significant": len(significant),
        "n_planted_found": len(significant & planted),
        "n_planted": len(planted),
        "bac": clf.manifest["pooled_metrics"]["ec_offdiag"]["bac"],
        "p_perm_bac": clf.manifest["p_perm"]["ec_offdiag"]["bac"],
    }
    if verbose:
        print(f"results under       {results_root}")
        print(f"mass-univariate     {summary['n_planted_found']} of {summary['n_planted']} planted "
              f"connections at FDR < .05 ({summary['n_fdr_significant']} significant in all)")
        print(f"classification      balanced accuracy {summary['bac']:.2f}, "
              f"permutation p {summary['p_perm_bac']:.3f}")
        print(f"one figure          {figure}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workdir", help="folder to build the example in (default: a new temp folder)")
    ap.add_argument("--n-permutations", type=int, default=1000)
    args = ap.parse_args()
    main(args.workdir, n_permutations=args.n_permutations)
