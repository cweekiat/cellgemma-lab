"""Tests that run on a laptop, with no model and no network.

Run:  python -m pytest tests/ -q
  or: python tests/test_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cglab.baselines import (  # noqa: E402
    Baseline,
    align_to_decoder,
    from_counts,
    normalise,
    pseudobulk,
)
from cglab.celllines import (  # noqa: E402
    CHL_LINES,
    PANEL,
    PMBCL_LINES,
    SHARED_LESION_GENES,
    baseline_from_tpm,
    find_lines,
    group_baseline,
    group_tpm,
    lines_for,
    parse_gene_label,
    qc_shared_lesion,
    to_tpm,
)
from cglab.decoder import (  # noqa: E402
    DECODER_NOTES,
    DecoderChoice,
    ExpressionDecoder,
    LoadedDecoder,
    choose_decoder,
)
from cglab.experiment import mock_universe, run_condition  # noqa: E402
from cglab.genesets import GENE_SETS, KNOCKDOWN_PAIRS, coverage_report  # noqa: E402
from cglab.prompts import (  # noqa: E402
    PREAMBLE,
    Combination,
    Cytokine,
    Drug,
    Knockdown,
    build_prompt,
    top_genes,
    wrap_turns,
)
from cglab.reconstruct import (  # noqa: E402
    build_decoder_features,
    parse_genes,
    reconstruct,
    values_for,
)
from cglab.runner import MockRunner  # noqa: E402
from cglab.scoring import compare_populations, reproducibility, score_predictions  # noqa: E402


def _fixture(seed: int = 0, n_genes: int = 1200):
    genes, expr = mock_universe(n_genes=n_genes, seed=seed)
    torch.manual_seed(seed)
    module = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32]).eval()
    rng = np.random.default_rng(seed)
    mean_deltas = {g: float(v) for g, v in zip(genes, rng.normal(0, 0.05, len(genes)))}
    decoder = LoadedDecoder(name="tahoe", module=module, mean_deltas=mean_deltas)
    shift = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = Baseline(
        label=f"fixture-{seed}",
        genes=genes,
        ctrl_expr=expr.astype(np.float32),
        baseline=np.maximum(0.0, expr + shift).astype(np.float32),
        decoder_name="tahoe",
    )
    return genes, decoder, baseline


# --------------------------------------------------------------------------
# Prompt layout - the thing Google says must not change
# --------------------------------------------------------------------------


def test_preamble_is_verbatim():
    assert PREAMBLE.startswith("Examine how the single-cell sample, captured in 'Source:'")
    assert PREAMBLE.endswith("to the true final expression.")
    assert "\n" not in PREAMBLE


def test_prompt_sections_in_required_order():
    genes, _, baseline = _fixture()
    prompt = build_prompt("Drug name: X", genes, baseline.ctrl_expr, baseline.baseline)
    i_pre = prompt.index("Examine how")
    i_pert = prompt.index("Drug name: X")
    i_src = prompt.index("\nSource: ")
    i_mean = prompt.index("\nMean Global prediction: ")
    i_tgt = prompt.index("\nTarget: ")
    assert i_pre < i_pert < i_src < i_mean < i_tgt
    assert prompt.endswith("Target: ")


def test_turn_wrapper_shape():
    wrapped = wrap_turns("hello")
    assert wrapped == "<bos><|turn>user\nhello<turn|>\n<|turn>model\n"
    assert wrapped.count("<bos>") == 1


def test_top_genes_is_ranked_and_capped():
    genes = ["A", "B", "C", "D"]
    values = np.array([0.0, 5.0, 1.0, 3.0])
    assert top_genes(values, genes) == "B D C"  # zero dropped, highest first
    assert len(top_genes(np.arange(5000, dtype=float), [f"G{i}" for i in range(5000)]).split()) == 1000


def test_perturbation_wordings():
    d = Drug(name="etoposide", smiles="CCO", concentration_um=0.5)
    assert d.text() == "Drug name: etoposide\nDrug SMILES: CCO\nConcentration: 0.5 uM"
    assert Knockdown("MYC", "MYC is a ...").text().startswith("Gene knockdown: ")
    assert Cytokine("IFNG", "IFNG is a ...").text().startswith("IFNG ")
    combo = Combination(parts=(Knockdown("A", "sa"), Knockdown("B", "sb")))
    assert combo.text().count("Gene knockdown:") == 2


# --------------------------------------------------------------------------
# Parsing and decoding
# --------------------------------------------------------------------------


def test_parse_genes_keeps_order_and_drops_unknowns():
    idx = {"MYC": 0, "TP53": 1}
    up, down = parse_genes("+MYC +NOTAGENE -TP53", idx)
    assert up == ["MYC"] and down == ["TP53"]


def test_reconstruct_shapes_and_two_metrics():
    _, decoder, baseline = _fixture()
    pred = reconstruct("+MYC +CDKN1A -TP53I3", baseline, decoder)
    assert pred.predicted_expr.shape == baseline.ctrl_expr.shape
    assert pred.predicted_residual.shape == baseline.ctrl_expr.shape
    # residual is non-zero only where genes were actually called
    assert np.count_nonzero(pred.predicted_residual) == pred.n_called
    assert np.allclose(
        values_for(pred, "total_lfc"), pred.predicted_expr - baseline.ctrl_expr, atol=1e-6
    )


def test_reconstruct_refuses_mismatched_decoder():
    _, decoder, baseline = _fixture()
    wrong = LoadedDecoder(name="parse", module=decoder.module, mean_deltas=decoder.mean_deltas)
    try:
        reconstruct("+MYC", baseline, wrong)
    except ValueError as exc:
        assert "Decoder mismatch" in str(exc)
    else:
        raise AssertionError("mixing decoders must raise")


def test_empty_output_gives_no_residual():
    _, decoder, baseline = _fixture()
    pred = reconstruct("", baseline, decoder)
    assert pred.n_called == 0
    assert np.allclose(pred.predicted_residual, 0.0)


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------


def test_pseudobulk_and_normalise():
    counts = np.array([[1, 2, 0], [3, 0, 1]], dtype=float)
    pooled = pseudobulk(counts)
    assert pooled.tolist() == [4.0, 2.0, 1.0]
    expr = normalise(pooled)
    assert expr.shape == (3,) and np.all(expr >= 0)
    assert expr[0] > expr[1] > expr[2]  # order preserved


def test_align_to_decoder_fills_missing_with_zero():
    _, decoder, _ = _fixture()
    some = sorted(decoder.mean_deltas)[:5]
    aligned, decoder_genes = align_to_decoder(np.ones(5), some, decoder)
    assert len(aligned) == len(decoder_genes) == len(decoder.mean_deltas)
    assert aligned.sum() == 5.0  # only the five provided genes are non-zero


# --------------------------------------------------------------------------
# Scoring: the null must behave
# --------------------------------------------------------------------------


def test_random_model_yields_few_significant_themes():
    """A model answering at random must not produce 'findings'."""
    genes, decoder, baseline = _fixture(seed=3)
    runner = MockRunner(gene_universe=genes, seed=11)
    res = run_condition(
        runner, baseline, decoder,
        Drug("etoposide", "CCO", 0.5), "t", n_samples=10, n_perm=400, metric="residual",
    )
    n_sig = sum(1 for t in res.themes.values() if t.p_empirical <= 0.05)
    assert n_sig <= 1, f"random model produced {n_sig} significant themes"


def test_biased_model_is_detected():
    """If the model really does push a theme, scoring must notice."""
    genes, decoder, baseline = _fixture(seed=4)
    runner = MockRunner(
        gene_universe=genes, seed=5,
        bias_genes=tuple(GENE_SETS["death_stress"]), bias_strength=400.0,
    )
    res = run_condition(
        runner, baseline, decoder,
        Drug("x", "CCO", 0.5), "t", n_samples=10, n_perm=400, metric="residual",
    )
    assert res.themes["death_stress"].n_genes >= 15
    assert abs(res.themes["death_stress"].z) > abs(res.themes["proliferation"].z)


def test_reproducibility_metric_runs():
    genes, decoder, baseline = _fixture(seed=6)
    runner = MockRunner(gene_universe=genes, seed=6)
    preds = [reconstruct(t, baseline, decoder) for t in runner.generate("p", n_samples=4)]
    rep = reproducibility(preds)
    assert 0.0 <= rep["jaccard_up"] <= 1.0
    assert rep["n_replicates"] == 4.0


def test_compare_populations_uses_same_metric():
    genes, decoder, b1 = _fixture(seed=7)
    _, _, b2 = _fixture(seed=8)
    runner = MockRunner(gene_universe=genes, seed=9)
    out = []
    for b in (b1, b2):
        out.append(
            run_condition(runner, b, decoder, Drug("x", "CCO", 0.5), "t",
                          n_samples=6, n_perm=200, metric="residual")
        )
    div = compare_populations("t", b1.label, out[0].themes, out[0].predictions,
                              b2.label, out[1].themes, out[1].predictions)
    assert set(div.per_theme_difference) <= set(GENE_SETS)
    assert -1.0 <= div.spearman_lfc <= 1.0


def test_scoring_rejects_bad_metric():
    genes, decoder, baseline = _fixture(seed=10)
    runner = MockRunner(gene_universe=genes, seed=10)
    preds = [reconstruct(t, baseline, decoder) for t in runner.generate("p", n_samples=2)]
    try:
        score_predictions(preds, baseline.baseline, metric="nonsense", n_perm=50)
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown metric must raise")


# --------------------------------------------------------------------------
# Project bookkeeping
# --------------------------------------------------------------------------


def test_gene_sets_are_clean():
    for name, members in GENE_SETS.items():
        assert len(members) == len(set(members)), f"{name} has duplicates"
        assert all(g == g.upper() for g in members), f"{name} has lowercase symbols"
        assert len(members) >= 10, f"{name} is too small to score reliably"
    # CD274 belongs with the interferon circuit, not in a 'bad genes' bucket
    assert "CD274" in GENE_SETS["interferon_response"]


def test_knockdown_pairs_are_distinct():
    for a, b in KNOCKDOWN_PAIRS:
        assert a != b
    assert len(KNOCKDOWN_PAIRS) == len(set(KNOCKDOWN_PAIRS))


def test_every_decoder_has_a_note():
    for name in DECODER_NOTES:
        assert len(DECODER_NOTES[name]) > 20, f"{name} needs a usable description"


def test_coverage_report_counts_correctly():
    rep = coverage_report(["CD274", "JAK2", "NOTAGENE"])
    found, total = rep["interferon_response"]
    assert found == 2 and total == len(GENE_SETS["interferon_response"])


# --------------------------------------------------------------------------
# Phase 2: decoder retraining
# --------------------------------------------------------------------------


def _trained(rank_effect=0.9, noise=0.12, n_pert=40, seed=1):
    from cglab.train_decoder import (
        compute_mean_delta_global, evaluate_decoder, make_synthetic_dataset,
        make_training_tensors, split_samples, train_decoder,
    )
    samples, genes = make_synthetic_dataset(
        n_perturbations=n_pert, n_genes=500, n_called=100,
        rank_effect=rank_effect, noise=noise, seed=seed)
    tr, va, te = split_samples(samples, seed=seed)
    md = compute_mean_delta_global(tr, genes)
    model, hist = train_decoder(
        make_training_tensors(tr, genes, md),
        make_training_tensors(va, genes, md),
        epochs=120, patience=20, verbose=False)
    return model, hist, evaluate_decoder(te, model, genes, md), genes, md


def test_feature_builder_shape_and_order():
    """Rank must be preserved; up-genes come first and are flagged."""
    idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    base = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    feats, ctrl, idxs = build_decoder_features(["A", "B"], ["C"], idx, base)
    assert feats.shape == (3, 12), feats.shape
    assert list(idxs) == [0, 1, 2]
    assert feats[0][0] == 1.0 and feats[2][0] == 0.0      # is_up flag
    assert feats[0][1] == 0.0 and feats[1][1] == 1.0      # rank within list
    assert feats[0][2] == 2.0 and feats[0][3] == 1.0      # list lengths
    assert list(ctrl) == [1.0, 2.0, 3.0]


def test_feature_builder_handles_empty():
    feats, ctrl, idxs = build_decoder_features([], [], {"A": 0}, np.array([1.0]))
    assert feats.shape == (0, 12) and len(idxs) == 0


def test_decoder_learns_a_planted_rule():
    """With a known rank->change rule, the decoder must beat mean-shift."""
    _, hist, ev, _, _ = _trained(rank_effect=0.9)
    assert ev.worth_keeping, ev.summary()
    assert ev.win_rate > 0.8
    assert len(hist.train_loss) > 0


def test_decoder_rejected_when_there_is_nothing_to_learn():
    """No rank structure -> must NOT be declared worth keeping."""
    _, _, ev, _, _ = _trained(rank_effect=0.0, noise=0.3)
    assert not ev.worth_keeping, ev.summary()


def test_tiny_improvement_is_not_enough():
    """A rounding-error gain must fail the margin bar."""
    from cglab.train_decoder import DecoderEvaluation
    ev = DecoderEvaluation(
        per_perturbation={f"p{i}": {"retrained": 0.5004, "meanshift": 0.5000,
                                    "n_called": 10.0} for i in range(10)},
        retrained_mean=0.5004, meanshift_mean=0.5000, n_perturbations=10)
    assert ev.win_rate == 1.0           # wins every time ...
    assert not ev.worth_keeping         # ... but by nothing that matters


def test_inconsistent_improvement_is_not_enough():
    """One lucky perturbation must not carry the average."""
    from cglab.train_decoder import DecoderEvaluation
    per = {f"p{i}": {"retrained": 0.30, "meanshift": 0.32, "n_called": 10.0}
           for i in range(9)}
    per["lucky"] = {"retrained": 0.95, "meanshift": 0.30, "n_called": 10.0}
    vals = [v["retrained"] - v["meanshift"] for v in per.values()]
    ev = DecoderEvaluation(per_perturbation=per, retrained_mean=0.365,
                           meanshift_mean=0.318, n_perturbations=10)
    assert ev.improvement > 0.02        # margin bar passes ...
    assert ev.win_rate < 0.6            # ... consistency bar does not
    assert not ev.worth_keeping


def test_mean_delta_uses_training_data_only():
    from cglab.train_decoder import compute_mean_delta_global, make_synthetic_dataset
    samples, genes = make_synthetic_dataset(n_perturbations=10, n_genes=100, seed=0)
    md_all = compute_mean_delta_global(samples, genes)
    md_half = compute_mean_delta_global(samples[:5], genes)
    assert md_all != md_half, "splitting must change the average shift"
    assert set(md_all) == {g.upper() for g in genes}


def test_split_is_by_perturbation():
    from cglab.train_decoder import make_synthetic_dataset, split_samples
    samples, _ = make_synthetic_dataset(n_perturbations=20, n_genes=80, seed=0)
    tr, va, te = split_samples(samples, seed=0)
    names = lambda xs: {s.name for s in xs}  # noqa: E731
    assert len(tr) + len(va) + len(te) == 20
    assert not (names(tr) & names(va)) and not (names(tr) & names(te))
    assert not (names(va) & names(te))


def test_saved_decoder_round_trips_exactly():
    import tempfile
    from cglab.train_decoder import evaluate_decoder, load_decoder_dir, save_decoder
    model, _, ev, genes, md = _trained(rank_effect=0.9)
    from cglab.train_decoder import make_synthetic_dataset, split_samples
    samples, g2 = make_synthetic_dataset(n_perturbations=40, n_genes=500,
                                         n_called=100, rank_effect=.9, seed=1)
    _, _, te = split_samples(samples, seed=1)
    with tempfile.TemporaryDirectory() as d:
        out = save_decoder(Path(d) / "lymphnode", model, md)
        assert (out / "config.json").exists()
        assert (out / "mean_delta_global.json").exists()
        back = load_decoder_dir(out, name="lymphnode_test")
        ev2 = evaluate_decoder(te, back.module, genes, back.mean_deltas)
    assert abs(ev2.retrained_mean - ev.retrained_mean) < 1e-6


def test_retrained_decoder_works_in_the_inference_path():
    """A decoder you trained must drop into reconstruct() like a shipped one."""
    import tempfile
    from cglab.train_decoder import load_decoder_dir, save_decoder
    model, _, _, genes, md = _trained(rank_effect=0.9)
    with tempfile.TemporaryDirectory() as d:
        out = save_decoder(Path(d) / "lymphnode", model, md)
        dec = load_decoder_dir(out, name="lymphnode_infer")
    expr = np.abs(np.random.default_rng(0).lognormal(0, .9, len(genes))).astype(np.float32)
    shift = np.array([dec.mean_deltas[g.upper()] for g in genes], dtype=np.float32)
    base = Baseline(label="t", genes=genes, ctrl_expr=expr,
                    baseline=np.maximum(0, expr + shift).astype(np.float32),
                    decoder_name="lymphnode_infer")
    pred = reconstruct(f"+{genes[0]} +{genes[1]} -{genes[2]}", base, dec)
    assert pred.n_called == 3
    assert np.count_nonzero(pred.predicted_residual) == 3


# --------------------------------------------------------------------------
# Wiring Phase 2's decoder into the arms
# --------------------------------------------------------------------------


class _FakeEval:
    def __init__(self, worth, improvement=0.3, win=1.0, n=10):
        self.worth_keeping = worth
        self.improvement = improvement
        self.win_rate = win
        self.n_perturbations = n
        self.retrained_mean = 0.70
        self.meanshift_mean = 0.70 - improvement


def test_falls_back_when_no_retrained_decoder():
    _, dec, _ = _fixture()
    c = choose_decoder(dec)
    assert not c.is_retrained and c.decoder is dec
    assert "no retrained decoder" in c.reason


def test_falls_back_when_never_evaluated():
    genes, dec, _ = _fixture()
    other = LoadedDecoder("lymphnode", dec.module, dec.mean_deltas)
    c = choose_decoder(dec, retrained=other)   # no evaluation passed
    assert not c.is_retrained
    assert "never evaluated" in c.reason


def test_falls_back_when_bars_not_cleared():
    genes, dec, _ = _fixture()
    other = LoadedDecoder("lymphnode", dec.module, dec.mean_deltas)
    c = choose_decoder(dec, other, _FakeEval(worth=False, improvement=0.001),
                       required_genes=genes)
    assert not c.is_retrained
    assert "did not clear" in c.reason
    assert c.validation["improvement"] == 0.001   # numbers still recorded


def test_falls_back_on_mismatched_gene_universe():
    """A decoder trained on other genes must not be swapped in silently."""
    genes, dec, _ = _fixture()
    foreign = LoadedDecoder("lymphnode", dec.module,
                            {f"OTHER{i:05d}": 0.0 for i in range(500)})
    c = choose_decoder(dec, foreign, _FakeEval(worth=True), required_genes=genes)
    assert not c.is_retrained
    assert "gene universe" in c.reason and "0%" in c.reason


def test_uses_retrained_when_it_earns_it():
    genes, dec, _ = _fixture()
    good = LoadedDecoder("lymphnode", dec.module, dec.mean_deltas)
    c = choose_decoder(dec, good, _FakeEval(worth=True, improvement=0.3),
                       required_genes=genes)
    assert c.is_retrained and c.decoder is good
    assert "beat the trivial predictor" in c.reason
    assert "held-out Pearson" in c.note()


def test_partial_overlap_boundary():
    genes, dec, _ = _fixture()
    keep = set(list(dec.mean_deltas)[: int(len(dec.mean_deltas) * 0.5)])
    half = LoadedDecoder("lymphnode", dec.module,
                         {g: v for g, v in dec.mean_deltas.items() if g in keep})
    assert not choose_decoder(dec, half, _FakeEval(True), required_genes=genes).is_retrained
    assert choose_decoder(dec, half, _FakeEval(True), required_genes=genes,
                          min_gene_overlap=0.4).is_retrained


def test_provenance_note_is_csv_safe():
    genes, dec, _ = _fixture()
    good = LoadedDecoder("lymphnode", dec.module, dec.mean_deltas)
    for c in (choose_decoder(dec),
              choose_decoder(dec, good, _FakeEval(True), required_genes=genes)):
        assert "," not in c.note(), "a comma would break the results CSV"
        assert c.note()


def test_provenance_lands_on_every_result_row():
    genes, dec, baseline = _fixture()
    good = LoadedDecoder("tahoe", dec.module, dec.mean_deltas)
    c = choose_decoder(dec, good, _FakeEval(True), required_genes=genes)
    res = run_condition(MockRunner(gene_universe=genes, seed=2), baseline, dec,
                        Drug("x", "CCO", 0.5), "t", n_samples=4, n_perm=200,
                        decoder_choice=c)
    assert res.decoder_note == c.note()
    assert "decoder:" in res.summary()
    assert res.to_dict()["decoder_note"] == c.note()


def test_mismatched_choice_and_decoder_is_refused():
    """Passing a choice for one decoder and running another must fail loudly."""
    genes, dec, baseline = _fixture()
    wrong = DecoderChoice(LoadedDecoder("lymphnode", dec.module, dec.mean_deltas),
                          True, "test", {})
    try:
        run_condition(MockRunner(gene_universe=genes, seed=0), baseline, dec,
                      Drug("x", "CCO", 0.5), "t", n_samples=2, n_perm=50,
                      decoder_choice=wrong)
    except ValueError as exc:
        assert "decoder_choice names" in str(exc)
    else:
        raise AssertionError("a mismatched decoder_choice must raise")


# ==========================================================================
# Phase 1: cell-line baselines
# ==========================================================================


def _celllines_decoder(measured: list[str], known_fraction: float = 0.5):
    """A decoder that knows only some of the measured genes - the real case."""
    from cglab.experiment import synthetic_decoder

    cut = int(len(measured) * known_fraction)
    known = measured[:cut] + list(SHARED_LESION_GENES)
    return synthetic_decoder(sorted(set(known)), name="tahoe", seed=0)


def test_depmap_log2_transform_is_inverted_correctly():
    # DepMap ships log2(TPM + 1); 2**x - 1 must return the original TPM.
    tpm = np.array([0.0, 1.0, 9.0, 1023.0])
    assert np.allclose(to_tpm(np.log2(tpm + 1.0), "log2_tpm_plus1"), tpm)
    assert np.allclose(to_tpm(np.log1p(tpm), "log1p_tpm"), tpm)
    assert np.allclose(to_tpm(tpm, "tpm"), tpm)


def test_unknown_scale_is_refused():
    try:
        to_tpm(np.ones(3), "rpkm")
    except ValueError as exc:
        assert "Unknown scale" in str(exc)
    else:
        raise AssertionError("an unrecognised scale must raise, not guess")


def test_negative_values_cannot_survive_the_conversion():
    # A log-scale matrix with small negatives (quantile-normalised sources do
    # this) must not become negative expression.
    assert (to_tpm(np.array([-3.0, -0.1, 2.0]), "log2_tpm_plus1") >= 0).all()


def test_depmap_gene_labels_are_stripped():
    assert parse_gene_label("TSPAN6 (7105)") == "TSPAN6"
    assert parse_gene_label("cd274") == "CD274"


def test_cell_line_names_match_across_spellings():
    l428 = next(c for c in CHL_LINES if c.name == "L-428")
    for spelling in ("L-428", "L428", "l 428", "L_428"):
        assert l428.matches(spelling), spelling
    assert not l428.matches("L-1236")


def test_found_and_missing_lines_are_both_reported():
    labels = ["HeLa", "L428", "KARPAS1106P", "K562"]
    found, missing = find_lines(labels, PANEL)
    assert found == {"L-428": 1, "KARPAS-1106P": 2}
    # Everything else in the panel must come back as missing, not vanish.
    assert len(found) + len(missing) == len(PANEL)


def test_nodular_sclerosis_filter_keeps_only_reported_nschl():
    all_chl = lines_for("cHL")
    ns = lines_for("cHL", nodular_sclerosis_only=True)
    assert set(ns) < set(all_chl)
    assert all("nodular sclerosis" in c.subtype for c in ns)
    # KM-H2 is mixed cellularity and must be excluded by this flag.
    assert not any(c.name == "KM-H2" for c in ns)


def test_pmbcl_has_no_histological_subtype_filter():
    # PMBCL lines are not NScHL; asking for that filter is a user error and
    # must say so rather than returning an empty panel.
    try:
        lines_for("PMBCL", nodular_sclerosis_only=True)
    except ValueError as exc:
        assert "PMBCL" in str(exc)
    else:
        raise AssertionError("must refuse a subtype filter that cannot apply")


def test_group_mean_is_arithmetic_not_geometric():
    # A gene high in one line and off in the other must stay visible.
    genes = ["A", "B"]
    by_line = {"x": np.array([100.0, 10.0]), "y": np.array([0.0, 10.0])}
    assert np.allclose(group_tpm(by_line, 2), [50.0, 10.0])


def test_bulk_and_single_cell_paths_agree_exactly():
    """The claim the whole phase rests on: TPM/1e6*1e4 == TPM/100.

    A bulk profile and a pseudobulk profile must come out on one scale, or
    nothing downstream can be compared. Both routes go through `normalise`.
    """
    measured = [f"G{i:04d}" for i in range(200)] + list(SHARED_LESION_GENES)
    dec = _celllines_decoder(measured)
    rng = np.random.default_rng(0)
    tpm = rng.lognormal(1.0, 1.5, len(measured)) * 4.0

    via_bulk = baseline_from_tpm(tpm, measured, dec, "bulk")
    via_counts = from_counts(tpm[None, :], measured, dec, label="counts")
    assert via_bulk.genes == via_counts.genes
    assert np.abs(via_bulk.ctrl_expr - via_counts.ctrl_expr).max() == 0.0


def test_saved_baseline_reloads_unchanged():
    """A profile written by Phase 1 and read by Phase 3 must be the same profile.

    This pins a bug that was live: storing the aligned, already-log1p profile
    meant `from_counts` normalised it a SECOND time on load, rescaling every
    value (Pearson fell to 0.83). Storing TPM over the full gene list is exact.
    """
    import tempfile

    measured = [f"G{i:04d}" for i in range(300)] + list(SHARED_LESION_GENES)
    dec = _celllines_decoder(measured)
    rng = np.random.default_rng(3)
    by_line = {"L-428": rng.lognormal(1, 1.5, len(measured)) * 3,
               "HDLM-2": rng.lognormal(1, 1.5, len(measured)) * 3}
    built = group_baseline(by_line, measured, dec, "NSCHL")

    path = Path(tempfile.mkdtemp()) / "nschl.npz"
    np.savez_compressed(
        path,
        counts=group_tpm(by_line, len(measured))[None, :],
        genes=np.array(measured, dtype=object),
    )
    data = np.load(path, allow_pickle=True)
    reloaded = from_counts(data["counts"], [str(g) for g in data["genes"]],
                           dec, label="reloaded")
    assert built.genes == reloaded.genes
    assert np.abs(built.ctrl_expr - reloaded.ctrl_expr).max() == 0.0
    assert np.abs(built.baseline - reloaded.baseline).max() == 0.0


def test_lesion_check_passes_when_the_9p24_genes_are_on():
    measured = [f"G{i:04d}" for i in range(100)] + list(SHARED_LESION_GENES)
    dec = _celllines_decoder(measured)
    tpm = np.full(len(measured), 5.0)
    for g in SHARED_LESION_GENES:
        tpm[measured.index(g)] = 250.0
    chk = qc_shared_lesion(baseline_from_tpm(tpm, measured, dec, "ok"))
    assert chk.ok and set(chk.detected) == set(SHARED_LESION_GENES)


def test_lesion_check_fails_when_pd_l1_is_silent():
    """The check must fire on a silent PD-L1, not wave it through.

    If CD274 reads as off in a tumour typed at 100% PD-L1, the data is wrong
    and every downstream number is wasted GPU time.
    """
    measured = [f"G{i:04d}" for i in range(100)] + list(SHARED_LESION_GENES)
    dec = _celllines_decoder(measured)
    tpm = np.full(len(measured), 5.0)
    tpm[measured.index("CD274")] = 0.0
    tpm[measured.index("JAK2")] = 0.0
    chk = qc_shared_lesion(baseline_from_tpm(tpm, measured, dec, "bad"))
    assert not chk.ok
    assert "WARNING" in chk.summary()


def test_per_line_baselines_give_one_profile_per_line():
    from cglab.celllines import per_line_baselines

    measured = [f"G{i:04d}" for i in range(80)] + list(SHARED_LESION_GENES)
    dec = _celllines_decoder(measured)
    rng = np.random.default_rng(5)
    by_line = {c.name: rng.lognormal(1, 1.2, len(measured)) * 3 for c in PMBCL_LINES}
    out = per_line_baselines(by_line, measured, dec, "PMBCL")
    assert len(out) == len(PMBCL_LINES)
    assert [b.label for b in out] == [f"PMBCL:{c.name}" for c in PMBCL_LINES]
    # Distinct lines must give distinct profiles - otherwise the "error bar"
    # across lines is an artefact.
    assert not np.allclose(out[0].ctrl_expr, out[1].ctrl_expr)


def test_group_baseline_refuses_a_width_mismatch():
    dec = _celllines_decoder(["A", "B", "C"] + list(SHARED_LESION_GENES))
    try:
        group_baseline({"x": np.ones(5)}, ["A", "B", "C"], dec, "oops")
    except ValueError as exc:
        assert "columns" in str(exc)
    else:
        raise AssertionError("a gene-count mismatch must raise")


def test_empty_group_is_refused():
    dec = _celllines_decoder(["A"] + list(SHARED_LESION_GENES))
    try:
        group_tpm({}, 1)
    except ValueError as exc:
        assert "No cell lines" in str(exc)
    else:
        raise AssertionError("an empty group must raise, not average nothing")


def _run_all() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = []
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL  {fn.__name__}: {exc}")
            failures.append(fn.__name__)
    print(f"\n{len(fns) - len(failures)}/{len(fns)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
