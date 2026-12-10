"""Tests for the FC–EC comparison replay (``connectivity.compare_run``) and the runner flag."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bcx_analyze.connectivity import load_roi_set, run_classification, run_mass_univariate, run_plsc
from bcx_analyze.connectivity.classify_run import ClassificationSettings
from bcx_analyze.connectivity.compare_run import OUT_DIRNAME, compare_fc_ec, require_fc_ec_blocks
from bcx_analyze.connectivity.features import roi_pairs
from bcx_analyze.connectivity.massuniv_run import MassUnivSettings
from bcx_analyze.connectivity.plsc_run import PlscSettings
from bcx_analyze.core.compare import CompareError
from bcx_analyze.core.provenance import code_provenance
from bcx_analyze.core.results import FEATURE_COLUMNS, BlockResults, write_results

from test_massuniv_run import LABEL, _write_bundle

PAIR_BLOCKS4 = ("ec_offdiag", "ec_asym", "ec_sym", "fc")


# --- synthetic mass-univariate artifacts -------------------------------------------------

def _features(ids, src, tgt, t, icc=None, n=40) -> pd.DataFrame:
    t = np.asarray(t, float)
    icc = np.full(t.size, 0.5) if icc is None else np.asarray(icc, float)
    p = np.where(np.abs(t) > 2.5, 0.01, 0.5)
    return pd.DataFrame({
        "roi_source": src, "roi_target": tgt, "is_diagonal": [s == g for s, g in zip(src, tgt)],
        "n_used": n, "mean_diff": t / 10, "mean_diff_ci_low": t / 10 - 0.1,
        "mean_diff_ci_high": t / 10 + 0.1, "t": t, "df": n - 1, "cohens_d": t / np.sqrt(n),
        "p_unc": p, "p_fdr": p, "p_perm": p, "p_perm_fwer": np.where(np.abs(t) > 3.5, 0.01, 0.5),
        "reliability_icc_c": icc, "disattenuation_ceiling": np.sqrt(np.clip(icc, 0, None)),
    }, index=pd.Index(ids, name="feature_id"))[list(FEATURE_COLUMNS)]


def _null() -> pd.DataFrame:
    return pd.DataFrame({"perm": np.arange(5), "max_abs_t": np.linspace(1, 3, 5)})


def _mu_artifact(root: Path, *, rois, mode: str, seed=0, blocks=PAIR_BLOCKS4, within=False,
                 run_id="mu_syn") -> Path:
    """EC / FC t-maps that are identical (``mode='identical'``) or independent."""
    rng = np.random.default_rng(seed)
    pairs = roi_pairs(rois)
    z = rng.standard_normal(len(pairs)) * 2.5
    fc_t = {}
    for (a, b), v in zip(pairs, z):
        fc_t[f"{a}->{b}"] = fc_t[f"{b}->{a}"] = v
    directed = list(fc_t)
    src = [d.split("->")[0] for d in directed]
    tgt = [d.split("->")[1] for d in directed]

    def ec_t(keys, ref):
        return np.array([ref[k] for k in keys]) if mode == "identical" else rng.standard_normal(len(keys)) * 2.5

    pid = [f"{a}<>{b}" for a, b in pairs]
    pa, pb = [a for a, _ in pairs], [b for _, b in pairs]
    tables = {
        "ec_offdiag": _features(directed, src, tgt, ec_t(directed, fc_t)),
        "fc": _features(directed, src, tgt, [fc_t[k] for k in directed]),
        "ec_sym": _features(pid, pa, pb, ec_t(pid, dict(zip(pid, z)))),
        "ec_asym": _features(pid, pa, pb, rng.standard_normal(len(pid)) * 2.5, icc=np.full(len(pid), 0.12)),
    }
    if within:
        wid = [f"{g}->{g}" for g in rois]
        w = rng.standard_normal(len(rois)) * 3
        tables["ec_within"] = _features(wid, list(rois), list(rois), w)
        tables["fc_within"] = _features(wid, list(rois), list(rois), w if mode == "identical" else -w)
        blocks = (*blocks, "ec_within", "fc_within")
    manifest = {"analysis": "mass_univariate_2group", "run_id": run_id, "roi_set_label": "toy",
                "source_bundles": {"low": {"roi_names": list(rois)}}}
    return write_results(root, run_id, manifest,
                         {b: BlockResults(features=tables[b], permnull=_null()) for b in blocks})


def _pairing(summary: dict, name: str) -> dict:
    return next(p for p in summary["pairings"] if p["name"] == name)


ROIS12 = [f"R{i}" for i in range(1, 13)]


def test_identical_effects_agree_and_overlap_fully(tmp_path):
    run = _mu_artifact(tmp_path, rois=ROIS12, mode="identical", within=True)
    s = compare_fc_ec(run).summary
    for name in ("ec_offdiag__fc__directed", "ec_sym__fc__pair", "ec_within__fc_within__within"):
        p = _pairing(s, name)
        assert p["agreement"]["t"]["pearson_r"] == pytest.approx(1.0)
        assert p["agreement"]["t"]["sign_agreement"] == 1.0
        assert p["overlap"]["fdr"]["jaccard"] == 1.0
    u = _pairing(s, "ec_offdiag__fc__unique_pair")
    assert u["agreement"]["fwd"]["t"]["pearson_r"] == pytest.approx(1.0)
    assert u["agreement"]["rev"]["t"]["pearson_r"] == pytest.approx(1.0)
    assert u["overlap"]["fdr"]["jaccard"] == 1.0


def test_independent_effects_agree_near_zero_overlap_near_expected(tmp_path):
    rois = [f"R{i}" for i in range(1, 41)]                      # 780 pairs, 1560 directed edges
    s = compare_fc_ec(_mu_artifact(tmp_path, rois=rois, mode="independent", seed=3)).summary
    for name in ("ec_offdiag__fc__directed", "ec_sym__fc__pair"):
        p = _pairing(s, name)
        assert abs(p["agreement"]["t"]["pearson_r"]) < 0.1
        ov = p["overlap"]["fdr"]
        assert abs(ov["n_both"] - ov["expected_both"]) < 4 * np.sqrt(ov["expected_both"]) + 1


def test_directed_and_unique_pair_row_counts(tmp_path):
    K = len(ROIS12)
    s = compare_fc_ec(_mu_artifact(tmp_path, rois=ROIS12, mode="identical")).summary
    d = _pairing(s, "ec_offdiag__fc__directed")
    u = _pairing(s, "ec_offdiag__fc__unique_pair")
    assert d["n_rows"] == K * (K - 1) and d["n_unique_pairs"] == K * (K - 1) // 2
    assert u["n_rows"] == u["n_unique_pairs"] == K * (K - 1) // 2
    assert _pairing(s, "ec_sym__fc__pair")["n_rows"] == K * (K - 1) // 2
    # FC counted twice on the directed join, once per pair on the unique one
    assert d["overlap"]["fdr"]["n_b"] == 2 * u["overlap"]["fdr"]["n_b"]
    aligned = pd.read_parquet(tmp_path / "mu_syn" / OUT_DIRNAME / "aligned__ec_offdiag__fc__unique_pair.parquet")
    assert {"ec_fwd_t", "ec_rev_t", "fc_t", "ec_sig_fdr", "joint"} <= set(aligned.columns)
    assert all(f == f"{a}->{b}" for f, a, b in zip(aligned["ec_fwd_feature_id"], aligned["roi_source"],
                                                    aligned["roi_target"]))


def test_unique_pair_ec_counts_either_direction(tmp_path):
    run = _mu_artifact(tmp_path, rois=["A", "B", "C"], mode="identical", blocks=("ec_offdiag", "fc"))
    feats = pd.read_parquet(run / "features_ec_offdiag.parquet").set_index("feature_id")
    feats["p_fdr"] = 0.5
    feats.loc["B->A", "p_fdr"] = 0.01                         # only the reverse direction of A<>B
    feats.reset_index().to_parquet(run / "features_ec_offdiag.parquet", index=False)
    u = _pairing(compare_fc_ec(run).summary, "ec_offdiag__fc__unique_pair")
    assert u["overlap"]["fdr"]["n_a"] == 1


def test_ec_asym_listed_ec_only_with_counts_and_icc(tmp_path):
    s = compare_fc_ec(_mu_artifact(tmp_path, rois=ROIS12, mode="identical")).summary
    asym = s["ec_only"]["ec_asym"]
    assert asym["n_features"] == 66
    assert asym["median_icc"] == pytest.approx(0.12)
    assert set(asym["n_significant"]) == {"fdr", "fwer"}
    assert all(p["ec_block"] != "ec_asym" for p in s["pairings"])


def test_writes_tables_summary_and_figures(tmp_path):
    out = compare_fc_ec(_mu_artifact(tmp_path, rois=ROIS12, mode="independent", within=True),
                        out_dir=tmp_path / "elsewhere")
    names = {p.name for p in out.files}
    for stem in ("ec_offdiag__fc__directed", "ec_sym__fc__pair", "ec_within__fc_within__within"):
        assert {f"aligned__{stem}.parquet", f"scatter__{stem}.png", f"ceiling__{stem}.png",
                f"reliability_bars__{stem}.png"} <= names
    assert "aligned__ec_offdiag__fc__unique_pair.parquet" in names
    assert all(p.stat().st_size > 0 for p in out.files)
    text = (tmp_path / "elsewhere" / "summary.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    s = json.loads(text)
    assert s["primary_set"] == "fdr" and s["analysis"] == "mass_univariate_2group"
    assert set(s["files"]) == names
    assert s["code"] == code_provenance()                             # the code that wrote it


def test_no_pairing_or_unsupported_analysis_is_a_clear_error(tmp_path):
    run = _mu_artifact(tmp_path, rois=ROIS12, mode="identical", blocks=("ec_offdiag", "ec_asym"))
    with pytest.raises(CompareError, match="no EC–FC pairing"):
        compare_fc_ec(run)
    other = tmp_path / "tune_x"
    other.mkdir()
    (other / "manifest.json").write_text(json.dumps({"analysis": "classification_tuning", "run_id": "t"}))
    with pytest.raises(CompareError, match="supports"):
        compare_fc_ec(other)


# --- runner-level (real runners on toy bundles) ---------------------------------------------

def _sym_bundles(tmp_path, *, rois, n_subj=16, effect=1.0, seed=0, paired=True,
                 ec_noise=0.3, fc_noise=0.3, delta_all=None):
    """Low/high bundles with SYMMETRIC FC (so PLSC can dedupe it) and split halves.

    Each half is the true value plus noise (``ec_noise`` / ``fc_noise``) and the
    full estimate is their mean, so ICC_c falls as the noise rises. ``paired``
    reuses the subject ids across folders; otherwise they are disjoint.
    ``delta_all`` adds the same shift to every EC and FC connection in HIGH.
    """
    rng = np.random.default_rng(seed)
    K = len(rois)
    subs_lo = [f"Subject{i:03d}" for i in range(n_subj)]
    subs_hi = subs_lo if paired else [f"Subject{i + 500:03d}" for i in range(n_subj)]

    def folder(subs, high: bool):
        n = len(subs)
        T_ec = rng.standard_normal((n, K, K))
        T_fc = rng.standard_normal((n, K, K))
        T_fc = (T_fc + T_fc.transpose(0, 2, 1)) / np.sqrt(2)
        if high:
            T_ec[:, 0, 1] += effect
            T_fc[:, 0, 1] += effect
            T_fc[:, 1, 0] += effect
            if delta_all is not None:
                T_ec += delta_all
                T_fc += delta_all
        mats = {}
        for key, T, sd in (("a", T_ec, ec_noise), ("fc", T_fc, fc_noise)):
            h1 = T + rng.standard_normal(T.shape) * sd
            h2 = T + rng.standard_normal(T.shape) * sd
            if key == "fc":
                h1 = (h1 + h1.transpose(0, 2, 1)) / 2
                h2 = (h2 + h2.transpose(0, 2, 1)) / 2
            full = (h1 + h2) / 2
            # column order: source outer, target inner — label "s->t" = value at [s, t]
            def flat(M):
                return M.reshape(n, K * K)

            if key == "a":
                mats.update({"ec": flat(full), "a1": flat(h1), "a2": flat(h2)})
            else:
                mats.update({"fc": flat(full), "fc1": flat(h1), "fc2": flat(h2)})
        return mats

    _write_bundle(tmp_path / "low" / "export", subs_lo, folder(subs_lo, False), rois=rois)
    _write_bundle(tmp_path / "high" / "export", subs_hi, folder(subs_hi, True), rois=rois)
    return load_roi_set(tmp_path / "low", LABEL), load_roi_set(tmp_path / "high", LABEL)


ROIS4 = ["R1", "R2", "R3", "R4"]


def test_runner_flag_writes_folder_and_manifest_mass_univariate(tmp_path):
    lo, hi = _sym_bundles(tmp_path, rois=ROIS4)
    res = run_mass_univariate(lo, hi, LABEL, results_root=tmp_path / "res", run_id="mu",
                              settings=MassUnivSettings(n_permutations=50, blocks=PAIR_BLOCKS4,
                                                        fc_ec_comparison=True))
    assert res.manifest["fc_ec_comparison"] is True
    assert res.manifest["settings_echo"]["fc_ec_comparison"] is True
    s = json.loads((res.path / OUT_DIRNAME / "summary.json").read_text())
    assert [p["name"] for p in s["pairings"]] == [
        "ec_offdiag__fc__directed", "ec_offdiag__fc__unique_pair", "ec_sym__fc__pair"]
    assert "ec_asym" in s["ec_only"]
    assert set(res.blocks) == set(PAIR_BLOCKS4)                 # the subfolder is not read as a block


def test_runner_flag_default_off_writes_nothing(tmp_path):
    lo, hi = _sym_bundles(tmp_path, rois=ROIS4)
    res = run_mass_univariate(lo, hi, LABEL, results_root=tmp_path / "res", run_id="mu",
                              settings=MassUnivSettings(n_permutations=20))
    assert res.manifest["fc_ec_comparison"] is False
    assert not (res.path / OUT_DIRNAME).exists()


def test_runner_flag_classification(tmp_path):
    lo, hi = _sym_bundles(tmp_path, rois=ROIS4, effect=2.0)
    res = run_classification(lo, hi, LABEL, results_root=tmp_path / "res", run_id="clf",
                             settings=ClassificationSettings(n_permutations=5, n_splits=4,
                                                             fc_ec_comparison=True))
    assert res.manifest["fc_ec_comparison"] is True
    s = json.loads((res.path / OUT_DIRNAME / "summary.json").read_text())
    d = _pairing(s, "ec_offdiag__fc__directed")
    assert set(d["agreement"]) == {"mean_coef", "selection_frequency"}
    assert set(d["overlap"]) == {"selected"}
    assert d["reliability"] is None and "persists no reliability" in d["reliability_note"]
    assert s["blocks"]["fc"]["bac"] == res.manifest["pooled_metrics"]["fc"]["bac"]
    assert (res.path / OUT_DIRNAME / "scatter__ec_offdiag__fc__directed.png").is_file()


def test_runner_flag_plsc_maps_each_fc_pair_to_both_directed_edges(tmp_path):
    lo, hi = _sym_bundles(tmp_path, rois=ROIS4, effect=1.5)
    res = run_plsc(lo, hi, LABEL, results_root=tmp_path / "res", run_id="plsc",
                   settings=PlscSettings(n_permutations=20, n_bootstraps=20,
                                         blocks=("ec_offdiag", "ec_sym", "fc"), fc_ec_comparison=True))
    assert res.manifest["fc_ec_comparison"] is True
    assert res.manifest["per_block"]["fc"]["fc_deduplicated"] is True
    out = res.path / OUT_DIRNAME
    s = json.loads((out / "summary.json").read_text())
    d = _pairing(s, "ec_offdiag__fc__directed")
    assert d["n_rows"] == 12 and d["n_unique_pairs"] == 6
    assert set(d["agreement"]) == {"bsr"}
    assert d["reliability"]["observed_ratio"] is None               # PLSC: ICC only, no effect size
    assert d["reliability"]["predicted_ratio"] is not None
    assert s["blocks"]["fc"]["lv1_p_perm"] is not None
    al = pd.read_parquet(out / "aligned__ec_offdiag__fc__directed.parquet").set_index("feature_id")
    assert al.loc["R1->R2", "fc_feature_id"] == al.loc["R2->R1", "fc_feature_id"] == "R1<>R2"
    assert al.loc["R1->R2", "fc_bsr"] == al.loc["R2->R1", "fc_bsr"]
    u = _pairing(s, "ec_offdiag__fc__unique_pair")
    assert u["n_rows"] == 6
    assert _pairing(s, "ec_sym__fc__pair")["n_rows"] == 6


@pytest.mark.parametrize("kw, msg", [
    ({"components": ("ec_offdiag",)}, "not ticked: \\['fc'\\]"),
    ({"components": ("fc",)}, "not ticked: \\['ec_offdiag'\\]"),
    ({"blocks": ("ec_offdiag", "ec_asym")}, "an FC block"),
    ({"blocks": ("ec_asym", "fc")}, "an EC off-diagonal block"),
])
def test_runner_flag_refuses_without_both_components(tmp_path, kw, msg):
    lo, hi = _sym_bundles(tmp_path, rois=ROIS4)
    with pytest.raises(ValueError, match=msg):
        run_mass_univariate(lo, hi, LABEL, results_root=tmp_path / "res", run_id="mu",
                            settings=MassUnivSettings(n_permutations=20, fc_ec_comparison=True, **kw))
    assert not (tmp_path / "res" / "mu").exists()                 # refused before running


def test_require_blocks_accepts_within_only_pairing():
    require_fc_ec_blocks(("ec_within", "fc_within"))
    with pytest.raises(ValueError, match="matching pair"):
        require_fc_ec_blocks(("ec_within", "fc"))


def test_planted_reliability_gap_observed_ratio_tracks_predicted(tmp_path):
    """Same true effect in EC and FC; EC halves noisier → lower ICC → smaller |d|, as sqrt(ICC) predicts.

    Unpaired (disjoint subjects), so Cohen's d is the pooled-SD d whose attenuation
    is exactly sqrt(ICC_c) when the noise is measurement noise.
    """
    rois = [f"R{i}" for i in range(1, 9)]
    lo, hi = _sym_bundles(tmp_path, rois=rois, n_subj=80, paired=False, effect=0.0,
                          delta_all=0.6, ec_noise=1.3, fc_noise=0.4, seed=5)
    res = run_mass_univariate(lo, hi, LABEL, results_root=tmp_path / "res", run_id="gap",
                              settings=MassUnivSettings(n_permutations=20, blocks=("ec_offdiag", "fc"),
                                                        fc_ec_comparison=True))
    assert res.manifest["design"] == "unpaired"
    s = json.loads((res.path / OUT_DIRNAME / "summary.json").read_text())
    rel = _pairing(s, "ec_offdiag__fc__directed")["reliability"]
    assert rel["a"]["median_icc"] < rel["b"]["median_icc"] - 0.2
    assert rel["observed_ratio"] < 0.9                                    # the gap is visible
    assert rel["observed_ratio"] == pytest.approx(rel["predicted_ratio"], abs=0.12)
    assert rel["disattenuated_ratio"] == pytest.approx(1.0, abs=0.15)
