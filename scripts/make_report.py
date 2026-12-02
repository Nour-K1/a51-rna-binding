"""Render the A51 benchmark-track report as a styled PDF."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

OUT = Path("/Users/nourkanaan/Downloads/a51-rna-binding/A51_Benchmark_Report.pdf")

TEAL = colors.HexColor("#17818E")
DARK = colors.HexColor("#123B46")
BAND = colors.HexColor("#EAF2F4")
RULE = colors.HexColor("#C9D8DC")
GREY = colors.HexColor("#5A6B70")
INK = colors.HexColor("#1B2A2E")

PAGE_W, PAGE_H = A4
M = 19 * mm

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22,
                    leading=26, textColor=INK, alignment=TA_LEFT, spaceAfter=3)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5,
                     leading=13, textColor=GREY, spaceAfter=11)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13,
                    leading=16, textColor=TEAL, spaceBefore=13, spaceAfter=6)
H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=9.8,
                    leading=13, textColor=DARK, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("BODY", parent=ss["Normal"], fontName="Helvetica", fontSize=8.8,
                      leading=12.8, textColor=INK, spaceAfter=6)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=7.8, leading=10.8, textColor=GREY)
CELL = ParagraphStyle("CELL", parent=ss["Normal"], fontName="Helvetica", fontSize=7.5,
                      leading=9.6, textColor=INK)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
CELLH = ParagraphStyle("CELLH", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
MONO = ParagraphStyle("MONO", parent=BODY, fontName="Courier", fontSize=7.8, leading=11)


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GREY)
    canvas.drawString(M, PAGE_H - M + 6 * mm,
                      "A51 HACKATHON  /  BENCHMARK AND ABLATION TRACK")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.6)
    canvas.line(M, PAGE_H - M + 4 * mm, PAGE_W - M, PAGE_H - M + 4 * mm)
    canvas.line(M, M - 4 * mm, PAGE_W - M, M - 4 * mm)
    canvas.drawString(M, M - 8 * mm, "A51  /  Technical report  /  2 December 2026")
    canvas.drawRightString(PAGE_W - M, M - 8 * mm, str(doc.page))
    canvas.restoreState()


def table(rows, widths, align_right=(), font=CELL):
    data = []
    for ri, row in enumerate(rows):
        data.append([Paragraph(str(c), CELLH if ri == 0 else font) for c in row])
    total = sum(widths)
    avail = PAGE_W - 2 * M
    t = Table(data, colWidths=[w / total * avail for w in widths],
              repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
    ]
    for r in range(2, len(data), 2):
        style.append(("BACKGROUND", (0, r), (-1, r), BAND))
    for c in align_right:
        style.append(("ALIGN", (c, 1), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(style))
    return t


def build():
    doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=M, rightMargin=M,
                          topMargin=M, bottomMargin=M,
                          title="A51 — RNA-protein function prediction: benchmark report",
                          author="A51 Hackathon")
    doc.addPageTemplates([PageTemplate(
        id="main",
        frames=[Frame(M, M, PAGE_W - 2 * M, PAGE_H - 2 * M, id="f")],
        onPage=on_page)])
    s = []

    s.append(Paragraph("RNA–protein function prediction: benchmark and ablation report", H1))
    s.append(Paragraph("2 December 2026 &nbsp;•&nbsp; Katz et al., Nat Commun 12:1576 (2021) "
                       "&nbsp;•&nbsp; 25,063 measured pairs, 9,850 RNA sites, 3 phage coat proteins", SUB))

    # --- 1 summary
    s.append(Paragraph("1. Summary", H2))
    s.append(Paragraph(
        "A gradient-boosted model using loop-anchored secondary-structure features reaches Pearson "
        "r = 0.551 on held-out RNA sites, 0.490 on held-out sequence clusters and 0.430 on sites far "
        "from any wild type, against a replicate noise ceiling of 0.757. A convolutional baseline "
        "equivalent to the published approach reaches 0.468, 0.390 and 0.274 on the same folds.", BODY))
    s.append(Paragraph(
        "Six external information sources were evaluated on the same benchmark: ViennaRNA ensemble "
        "thermodynamics, RNA-FM embeddings, RibonanzaNet embeddings, RibonanzaNet predicted chemical "
        "reactivity, ESM-2 protein embeddings, and network-guided label propagation. None improved "
        "prediction. The measured improvement over the baseline derives from the secondary structure "
        "already distributed with the dataset, encoded in loop-anchored coordinates, together with "
        "hyperparameter optimisation.", BODY))
    s.append(Paragraph(
        "<b>Scope.</b> This report covers the benchmark and ablation track. It does not cover the "
        "MLP, specificity-metric, foldability-confidence or PDB-contact experiments reported "
        "separately; those use a different evaluation metric and the values are not interchangeable.",
        SMALL))

    # --- 2 label
    s.append(Paragraph("2. Data and label treatment", H2))
    s.append(Paragraph(
        "The label, rscore, is a responsiveness score derived from a dose–response series across "
        "inducer concentrations. It is not a dissociation constant. Its distribution is strongly "
        "left-skewed: median −0.86, minimum −249. Values below approximately zero correspond to an "
        "unrepressed reporter, where magnitude carries little information, yet they dominate both a "
        "squared loss and a Pearson correlation.", BODY))
    s.append(Paragraph(
        "Katz et al. report replicate agreement of r = 0.76. Reproducing that figure determines the "
        "label transform:", BODY))
    rows = [["Label treatment", "Replicate agreement (n = 55 pairs)"],
            ["raw rscore", "0.636"],
            ["clip at −20", "<b>0.757</b>"],
            ["clip at −10", "0.822"],
            ["clip at −5", "0.880"],
            ["signed log1p", "0.692"]]
    s.append(table(rows, [45, 55], align_right=(1,)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Clipping at −20 is the point at which the measured ceiling matches the published value; "
        "tighter clipping raises apparent agreement by removing real variation. All results below use "
        "y = clip(rscore, −20, ∞). The ceiling carries a 95% bootstrap interval of [0.570, 0.867], "
        "reflecting the small number of replicate pairs.", BODY))

    # --- 3 splits
    s.append(Paragraph("3. Evaluation design", H2))
    s.append(Paragraph(
        "97% of rows share an RNA site with another row, because each site is measured against up to "
        "three proteins. All evaluation splits group by RNA site. Six splits were defined, each "
        "corresponding to a distinct generalisation question.", BODY))
    rows = [
        ["Split", "Question", "Construction", "Test size"],
        ["S0 row-random", "none; leakage control", "5-fold over rows, sites shared across folds", "~5,000"],
        ["S1 site", "an unmeasured site, known protein", "5-fold grouped by aptamer sequence", "~5,000"],
        ["S2 cluster", "a site with no close relative in training",
         "greedy centroid clustering at 3 edits, then pruning of any test site within 3 edits of a "
         "training site", "~1,200"],
        ["S3 edit-shell", "a site far from every wild type",
         "train on sites ≤6 edits from a wild type, test on ≥10; buffer discarded", "3,643"],
        ["S4 LOPO", "an unseen coat protein", "hold out all rows for one protein", "~8,000"],
        ["S5 LOPO-strict", "an unseen protein and an unseen site",
         "hold out one protein and half its sites from training", "12,555"],
    ]
    s.append(table(rows, [16, 26, 44, 14]))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Single-linkage clustering is unsuitable for this library: it is a dense mutational scan, and "
        "at a 3-edit threshold 83.5% of sites chain into one cluster. Greedy centroid clustering gives "
        "3,588 clusters with the largest covering 3.1% of sites. Because greedy clustering bounds "
        "cluster radius but permits adjacent clusters to touch, S2 additionally prunes test rows whose "
        "site has any training site within 3 edits. This removes roughly three quarters of each test "
        "fold.", BODY))
    s.append(Paragraph(
        "The pruning was verified independently: label propagation along RNA–RNA similarity finds a "
        "training relative within 3 edits for 83.1% of S1 test rows and 0.0% of S2 test rows.", BODY))
    s.append(Paragraph(
        "Columns excluded from all feature matrices: design_class (prefixed with the protein the "
        "variant was designed against), edit distances to each wild type (used to define S3), "
        "identifiers, and replicate group. The construct suffix field was also excluded: it correlates "
        "0.151 with the label but varies with construction batch rather than RNA biology.", BODY))

    # --- 4 features
    s.append(Paragraph("4. Feature inventory", H2))
    s.append(Paragraph(
        "Feature counts below include the three protein one-hot columns appended for tree models. "
        "Rungs are cumulative: each adds its block to L1 unless stated.", BODY))

    s.append(Paragraph("4.1 L0 — sequence only (451 columns)", H3))
    rows = [
        ["Family", "n", "Definition"],
        ["k-mer counts, k = 1", "4", "Occurrences of each nucleotide in the site"],
        ["k-mer counts, k = 2", "16", "Occurrences of each dinucleotide"],
        ["k-mer counts, k = 3", "64", "Occurrences of each trinucleotide"],
        ["k-mer counts, k = 4", "256", "Occurrences of each tetranucleotide"],
        ["5′-anchored one-hot", "108", "Nucleotide identity at absolute positions 0–26, zero padded"],
        ["Protein one-hot", "3", "MS2, PP7, Qβ indicator"],
    ]
    s.append(table(rows, [26, 8, 66]))

    s.append(Paragraph("4.2 L1 — loop-anchored structure (691 columns)", H3))
    s.append(Paragraph(
        "Adds 240 columns derived from the dot-bracket structure distributed with the dataset. "
        "Positions are indexed outwards from the hairpin loop rather than from the 5′ end: offset 0 "
        "is loop interior, −1 the base pair nearest the loop on the 5′ side, +1 its partner. A base "
        "pair then occupies the same coordinate in a 19-nt and a 25-nt site.", BODY))
    rows = [
        ["Family", "n", "Definition"],
        ["Loop-anchored stem one-hot", "96",
         "Nucleotide identity at stem offsets −12…−1 and +1…+12"],
        ["Loop-anchored loop one-hot", "48",
         "Nucleotide identity at loop interior positions 0–11"],
        ["Base-pair identity by depth", "84",
         "Pair type at each depth d = 1…12 from the loop: AU, UA, GC, CG, GU, UG, or unpaired "
         "(the unpaired category is how a bulge is represented)"],
        ["Scalar hairpin geometry", "12",
         "Site length; minimum free energy; MFE per nucleotide; loop length; number of base pairs; "
         "number of bulged positions; GC fraction; loop composition (A, C, G, U counts); "
         "loop-detected flag"],
    ]
    s.append(table(rows, [26, 8, 66]))

    s.append(Paragraph("4.3 L1b — extended structure (1,029 columns)", H3))
    rows = [
        ["Family", "n", "Definition"],
        ["Loop-anchored dinucleotide", "272",
         "Dinucleotide identity at adjacent loop-anchored offsets −9…+8, capturing local context "
         "in the fold"],
        ["Loop k-mer composition", "20",
         "Mono- and dinucleotide counts within the hairpin loop treated as a unit"],
        ["Paired state by depth and arm", "18",
         "Whether position at depth d is paired, recorded separately for the 5′ and 3′ arms"],
        ["Bulge by depth and arm", "18",
         "Whether position at depth d is an unpaired interruption, per arm"],
        ["Extended scalar geometry", "10",
         "Helix count; longest and mean helix length; 5′ and 3′ arm lengths; arm asymmetry; "
         "bulge counts per arm and total; free energy per helix"],
    ]
    s.append(table(rows, [26, 8, 66]))

    s.append(Paragraph("4.4 External blocks", H3))
    rows = [
        ["Block", "n", "Contents", "Source"],
        ["ViennaRNA ensemble (L2)", "25",
         "Ensemble free energy; ensemble diversity; recomputed MFE; Boltzmann probability of the MFE "
         "structure and of the designed structure; their energy difference; mean unpaired "
         "probability; mean positional entropy; loop unpaired probability and entropy; stem paired "
         "probability and entropy; fraction of high-confidence positions; base-pair probability at "
         "each depth d = 1…12",
         "ViennaRNA 2.8.0 partition function"],
        ["Language model (L3)", "128",
         "Mean-pooled per-residue hidden states plus loop-anchored slices at offsets −6…+6, "
         "concatenated and reduced by PCA",
         "RNA-FM or RibonanzaNet, frozen"],
        ["Chemical reactivity (L4)", "69",
         "Predicted DMS and 2A3 reactivity at loop-anchored offsets −9…+9; learned pairing weight by "
         "offset; mean and standard deviation of each probe; loop and stem means and their contrast; "
         "disagreement with the dot-bracket",
         "RibonanzaNet prediction heads"],
        ["Protein descriptors", "2–24",
         "Either amino-acid composition with length, charge, hydropathy and aromaticity, or "
         "mean-pooled ESM-2 residue states reduced to 2 components",
         "RBPs.csv; ESM-2 t12 35M"],
    ]
    s.append(table(rows, [20, 7, 48, 25]))

    # --- 5 ablation
    s.append(Paragraph("5. Ablation results", H2))
    s.append(Paragraph(
        "LightGBM, default configuration, pooled out-of-fold predictions, Pearson r on the clipped "
        "label. One implementation throughout, so rows are directly comparable.", BODY))
    rows = [
        ["Split", "L0", "L1", "L1b", "L2", "L3", "L4"],
        ["S0 row-random", "0.5514", "<b>0.5664</b>", "0.5671", "0.5648", "0.5399", "0.5483"],
        ["S1 site", "0.5227", "<b>0.5431</b>", "0.5436", "0.5387", "0.5081", "0.5195"],
        ["S2 cluster", "0.4395", "<b>0.4687</b>", "0.4727", "0.4698", "0.4387", "0.4532"],
        ["S3 edit-shell", "0.3655", "<b>0.4061</b>", "0.3984", "0.4173", "0.3763", "0.3991"],
        ["S4 LOPO → MS2", "0.3963", "0.4073", "0.4059", "0.4028", "0.3997", "0.3963"],
        ["S4 LOPO → PP7", "0.4796", "0.4892", "0.4846", "0.4864", "0.4882", "0.4839"],
        ["S4 LOPO → Qβ", "0.4996", "0.5076", "0.5109", "0.5043", "0.5002", "0.5047"],
        ["S5 LOPO-strict", "0.3684", "0.3813", "0.3834", "0.3843", "0.3722", "0.3734"],
    ]
    s.append(table(rows, [26, 12, 13, 12, 12, 12, 13], align_right=(1, 2, 3, 4, 5, 6)))
    s.append(Spacer(1, 6))
    s.append(Paragraph("Binder average precision, same runs; random baseline ≈ 0.12.", BODY))
    rows = [
        ["Split", "L0", "L1", "L2", "L3", "L4"],
        ["S1 site", "0.2117", "<b>0.2166</b>", "0.2154", "0.1913", "0.2006"],
        ["S2 cluster", "0.1414", "<b>0.1592</b>", "0.1547", "0.1339", "0.1432"],
        ["S3 edit-shell", "0.1979", "<b>0.2157</b>", "0.1974", "0.1524", "0.1830"],
        ["S5 strict", "0.1402", "0.1391", "0.1391", "0.1341", "0.1381"],
    ]
    s.append(table(rows, [28, 14, 16, 14, 14, 14], align_right=(1, 2, 3, 4, 5)))
    s.append(Spacer(1, 5))
    s.append(Paragraph(
        "L1 improves on L0 across S0–S3, with the largest margins on the two hardest splits: +0.029 on "
        "unseen clusters and +0.041 on sites far from a wild type, against +0.020 in distribution. No "
        "rung improves S5. L1b, L2, L3 and L4 are flat or negative relative to L1.", BODY))

    # --- 6 external detail
    s.append(Paragraph("6. External information sources in detail", H2))
    rows = [
        ["Source", "Configuration", "Result against L1"],
        ["ViennaRNA ensemble", "partition function, ensemble diversity, positional entropy, "
         "Boltzmann probability of designed fold", "−0.004 site, +0.011 cluster"],
        ["RNA-FM", "12-layer RNA language model; all 13 hidden layers swept; bare sequence and "
         "construct-context variants", "best layer 4 = 0.434 standalone, against 0.523 for k-mer counts"],
        ["RibonanzaNet", "chemical-mapping model, 11.4M parameters, hidden states", "0.333 standalone; "
         "−0.035 added to L1"],
        ["RibonanzaNet reactivity", "predicted DMS and 2A3 per-nucleotide reactivity", "−0.024 site, "
         "−0.016 cluster"],
        ["Folding term in the model", "label offset by c·log P(fold), coefficient fitted on training "
         "folds", "optimal c = 0 on every split"],
        ["ESM-2 protein embedding", "mean-pooled residue states, reduced to 2 components",
         "LOPO → PP7 falls from 0.486 to 0.029"],
        ["Network propagation", "label propagation along RNA–RNA similarity, training labels only",
         "AUPRC +0.013 on S1, −0.012 on S2"],
    ]
    s.append(table(rows, [20, 42, 38]))
    s.append(Spacer(1, 5))
    s.append(Paragraph(
        "The folding-term result has a direct explanation in the data: log P(fold) correlates 0.0726 "
        "with the label, with mean −0.81 and standard deviation 0.70. The library consists of designed "
        "hairpins selected to adopt their intended structure, so folding probability is close to "
        "constant and carries little discriminative information.", BODY))
    s.append(Paragraph(
        "ESM-2 reproduces the known protein relationships correctly — cosine similarity MS2–Qβ 0.9897, "
        "PP7–Qβ 0.9712, PP7–MS2 0.9625, matching the rank order of sequence identity (0.293, 0.241, "
        "0.202). Transfer nonetheless degrades, because with three proteins the embedding takes two "
        "distinct values in training and the held-out protein falls outside that range.", BODY))

    # --- 7 tuning
    s.append(Paragraph("7. Hyperparameter optimisation", H2))
    s.append(Paragraph(
        "A 40-trial random search was run on S1 fold-0 training rows only, with a site-grouped inner "
        "validation slice. The selected configuration was fixed before any test evaluation.", BODY))
    rows = [["Split", "defaults", "tuned", "tuned + 5 seeds", "gain"],
            ["S1 site", "0.5386", "0.5480", "<b>0.5509</b>", "+0.012"],
            ["S2 cluster", "0.4627", "0.4873", "<b>0.4903</b>", "+0.028"],
            ["S3 edit-shell", "0.3847", "0.4230", "<b>0.4296</b>", "+0.045"],
            ["S4 LOPO", "0.4046", "0.4057", "0.4060", "+0.001"],
            ["S5 strict", "0.3839", "0.3899", "0.3929", "+0.009"]]
    s.append(table(rows, [26, 16, 16, 22, 14], align_right=(1, 2, 3, 4)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Selected: num_leaves 63, learning_rate 0.02, min_child_samples 40, feature_fraction 0.4, "
        "bagging_fraction 0.8, lambda_l2 5.0, n_estimators 1200. The configuration is substantially "
        "more regularised than the defaults, and the gain is largest on the out-of-distribution "
        "splits.", BODY))
    s.append(Paragraph(
        "Explicit feature pruning was evaluated separately using a support threshold, a criterion "
        "independent of the label. Removing the 14 constant and 30 rarest columns leaves predictions "
        "numerically identical; removing 201 columns changes results by at most 0.0035. Gradient "
        "boosting does not select zero-gain features, so feature_fraction acts by decorrelating the "
        "ensemble rather than by filtering noise.", BODY))

    # --- 8 architectures
    s.append(Paragraph("8. Model architectures", H2))
    rows = [["Model", "S1 site", "S2 cluster", "S3 edit-shell", "Capacity", "Tuned"],
            ["LightGBM + L1", "<b>0.5431</b>", "<b>0.4687</b>", "<b>0.4061</b>", "600 trees", "no"],
            ["CNN + structure channels", "0.4817", "0.4103", "0.3418", "212k parameters", "no"],
            ["CNN, sequence only", "0.4682", "0.3901", "0.2742", "212k parameters", "no"],
            ["GNN over base-pair graph", "0.4542", "0.3719", "0.3390", "250k parameters", "no"],
            ["Ridge + L1", "0.4623", "0.3774", "0.3128", "linear", "no"]]
    s.append(table(rows, [28, 13, 13, 15, 18, 9], align_right=(1, 2, 3)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "The sequence-only CNN corresponds to the published approach: a deep network trained on the "
        "assay with no external information. With no model tuned, the margin of the boosted model over "
        "that baseline is +0.075 on unseen sites, +0.079 on unseen clusters and +0.132 on sites far "
        "from a wild type.", BODY))
    s.append(Paragraph(
        "Adding structure channels to the CNN improves it by +0.014, +0.020 and +0.068 on the same "
        "three splits, reproducing the direction and the split-dependence of the effect observed in "
        "the boosted models on an architecture with no shared inductive bias.", BODY))
    s.append(Paragraph("8.1 Model specifications", H3))
    rows = [
        ["Model", "Specification", "Training"],
        ["Ridge", "Closed-form solution via eigendecomposition of the Gram matrix; features "
         "standardised; RNA features interacted with the protein one-hot so each protein receives "
         "its own coefficients",
         "Regularisation strength selected from {1, 10, 10², 10³, 10⁴} on an inner validation slice"],
        ["Gradient boosting", "LightGBM and scikit-learn HistGradientBoosting, compared directly "
         "(within 0.007 of each other; LightGBM ≈ 9× faster). Protein appended as three columns "
         "rather than interacted, since trees construct interactions internally",
         "Early stopping on a 15% inner validation slice, patience 50–80 rounds"],
        ["Convolutional network", "Three 1-D convolution blocks, kernel 5, 128 channels, batch "
         "normalisation, GELU, dropout 0.15; masked mean and max pooling; protein one-hot "
         "concatenated at the head. Structure enters as extra input channels: a paired flag and a "
         "16-dimensional loop-offset embedding",
         "AdamW, one-cycle schedule, up to 80 epochs, early stopping on a site-grouped inner split"],
        ["Graph network", "Four message-passing layers over a dense 27×27 adjacency, with separate "
         "weight matrices for backbone and base-pair edges; node features are base identity, "
         "loop-offset embedding and paired flag; layer normalisation with residual connections",
         "AdamW, one-cycle schedule, up to 70 epochs, early stopping, patience 8"],
        ["Binder classifier", "LightGBM classifier on the same features, predicting P(rscore > 3.5)",
         "Same early-stopping protocol as the regressor"],
    ]
    s.append(table(rows, [18, 46, 36]))
    s.append(Spacer(1, 5))

    s.append(Paragraph(
        "Row-level leakage was quantified by comparing S0 with S1 across model classes: −0.006 for "
        "ridge, +0.028 for boosted trees, +0.034 for the CNN and +0.035 for the GNN. Inflation "
        "increases with model capacity and plateaus near 0.035. Site-level agreement between proteins "
        "is 0.294 (MS2–PP7), 0.340 (MS2–Qβ) and 0.388 (PP7–Qβ), against 0.757 for replicates of the "
        "same pair; of 6,003 fully crossed sites only 312 bind more than one protein.", BODY))

    # --- 9 specificity
    s.append(Paragraph("9. Structural basis of the improvement", H2))
    s.append(Paragraph(
        "The improvement from L1 was decomposed by perturbation type on the S2 split, separating "
        "variants whose designed secondary structure is preserved from those whose structure is "
        "disrupted.", BODY))
    rows = [["Perturbation", "n", "L0", "L1", "gain"],
            ["structure disrupted", "1,207", "0.422", "0.511", "<b>+0.089</b>"],
            ["structure preserved", "4,775", "0.417", "0.460", "+0.043"]]
    s.append(table(rows, [34, 12, 14, 14, 16], align_right=(1, 2, 3, 4)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "The gain is approximately twice as large where the fold varies. The ratio is model-dependent: "
        "2.1:1 for HistGradientBoosting, 2.0:1 for LightGBM, 17:1 for ridge regression.", BODY))
    s.append(Paragraph(
        "The underlying biology is present in the measurements. Among variants tested against the "
        "protein they were designed from, 36.7% are strong binders when the stem is altered but "
        "pairing is preserved, against 7.0% when the loop is altered and the structure is not "
        "preserved.", BODY))
    s.append(Paragraph(
        "In-silico mutagenesis over 1,200 sites, with the fold held fixed, gives mean absolute change "
        "in predicted rscore of 1.211 in the loop against 0.895 in the stem for MS2 (ratio 1.35), "
        "1.155 against 0.890 for PP7 (1.30) and 1.358 against 1.139 for Qβ (1.19). Sensitivity decays "
        "with distance from the loop. Qβ shows a distinct maximum at loop offset −8.", BODY))

    # --- 10 design
    s.append(Paragraph("10. Design application", H2))
    s.append(Paragraph(
        "Orthogonality calls were validated on held-out sites before any sequence was proposed. On S2 "
        "fold 0, a site counts as orthogonal when its measured rscore exceeds 3.5 on the target and "
        "falls below 1.0 on both other proteins. Two scoring functions were compared: the margin "
        "between predicted rscores, and the product of predicted binding probabilities.", BODY))
    rows = [["Target", "base rate", "margin, precision@50", "probability product, precision@50", "enrichment"],
            ["MS2", "0.017", "0.060", "<b>0.080</b>", "4.7×"],
            ["PP7", "0.051", "0.120", "<b>0.140</b>", "2.7×"],
            ["Qβ", "0.101", "0.140", "<b>0.160</b>", "1.6×"]]
    s.append(table(rows, [12, 16, 24, 32, 16], align_right=(1, 2, 3, 4)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Fifteen candidate sites were proposed, five per protein, generated by ViennaRNA inverse "
        "folding and retained only where the minimum-free-energy fold matches the intended structure, "
        "at least 6 edits from any measured site and at least 8 edits from each other.", BODY))
    s.append(Paragraph(
        "<b>Falsifiable prediction.</b> On synthesis of the top 50 candidates per target, at least "
        "three times the base rate should bind the target and neither off-target for MS2 and PP7. For "
        "Qβ, no enrichment above chance is predicted.", BODY))

    s.append(Paragraph("10.1 Index of experiments", H2))
    rows = [
        ["Experiment", "Question", "Script"],
        ["Noise ceiling", "What is the measurable upper bound, and which label transform matches "
         "the published value?", "data.py (noise_ceiling)"],
        ["Ablation ladder", "Does each added information source improve prediction?", "run_ablation.py"],
        ["Ensemble descriptors", "Does partition-function thermodynamics add to the shipped "
         "structure?", "compute_ensemble.py"],
        ["Language model embeddings", "Do frozen pretrained RNA representations transfer?",
         "compute_embeddings.py"],
        ["Layer sweep", "Is the negative result an artefact of using the final layer?",
         "sweep_rnafm_layers.py"],
        ["Chemical reactivity", "Does a predicted experimental observable add information?",
         "compute_chemical.py"],
        ["Thermodynamic term", "Does folding probability help as a structural term rather than a "
         "feature?", "run_thermo_term.py"],
        ["Cross-protein transfer", "Can an unseen coat protein be predicted, and does a protein "
         "representation help?", "run_lopo.py"],
        ["Network guidance", "Does propagating labels along RNA similarity help?",
         "run_network_guided.py"],
        ["Convolutional baseline", "How does the published architecture perform on these splits?",
         "run_cnn.py"],
        ["Graph network", "Does encoding the fold in the model beat encoding it in features?",
         "run_gnn.py"],
        ["Per-protein models", "Do separate models per protein beat one shared model?",
         "run_per_protein.py"],
        ["Binder classifier", "Is a classification objective better for binder ranking?",
         "run_classifier.py"],
        ["Rank ensemble", "Does combining regressor and classifier rankings help?", "run_ensemble.py"],
        ["Hyperparameter search", "How much is available from tuning alone?", "tune_gbm.py"],
        ["In-silico mutagenesis", "Which fold positions drive the prediction?", "run_attribution.py"],
        ["Orthogonal design", "Can orthogonal sites be proposed and the calls validated?",
         "run_design2.py"],
    ]
    s.append(table(rows, [22, 54, 24]))

    # --- 11 limitations
    s.append(Paragraph("11. Limitations", H2))
    rows = [
        ["Limitation", "Quantification", "Consequence"],
        ["Dynamic range compression", "predicted standard deviation 3.80 against 7.85 measured",
         "Rankings are usable; absolute predicted rscores are not calibrated"],
        ["Binder ranking", "AUPRC 0.217 at a 0.123 base rate for the regressor",
         "A dedicated binder classifier reaches 0.297 on the same features"],
        ["S5 performance", "0.38–0.39 across all feature sets and interventions",
         "Simultaneous protein and site novelty is not addressed by any method tested"],
        ["Noise ceiling precision", "55 replicate pairs; 95% CI [0.570, 0.867]",
         "Relative differences are better supported than absolute percentages of ceiling"],
        ["Tuning asymmetry", "only the boosted model was tuned",
         "Part of the architecture margin reflects tuning rather than model class"],
        ["RibonanzaNet port", "secondary-structure head gives 0.2% exact-partner agreement",
         "Those columns were removed before the reactivity rung was re-evaluated; the result was "
         "unchanged"],
        ["Cross-assay comparison", "Buenrostro 2014 deposits raw reads only (SRA SRP040276)",
         "Per-sequence affinities are not retrievable without the original image pipeline"],
    ]
    s.append(table(rows, [22, 34, 44]))

    # --- 12 repro
    s.append(Paragraph("12. Reproducibility", H2))
    s.append(Paragraph(
        "All results regenerate from scripts in the repository at a fixed seed. Thirteen tests assert "
        "the load-bearing properties: that the clipped replicate correlation reproduces 0.757; that no "
        "honest split shares an RNA site between training and test; that the S2 three-edit separation "
        "holds; that no excluded column reaches a feature matrix; and that greedy clustering does not "
        "chain.", BODY))
    rows = [
        ["Component", "Module"],
        ["Loading, label transform, noise ceiling", "src/a51_rna_binding/data.py"],
        ["Split construction, clustering, pruning", "src/a51_rna_binding/splits.py"],
        ["Sequence and loop-anchored structural features", "src/a51_rna_binding/features.py"],
        ["ViennaRNA ensemble descriptors", "src/a51_rna_binding/biophysics.py"],
        ["RNA language model embeddings", "src/a51_rna_binding/embed.py"],
        ["RibonanzaNet chemical reactivity", "src/a51_rna_binding/chemical.py"],
        ["Convolutional and graph models", "src/a51_rna_binding/cnn.py, gnn.py"],
        ["Metrics, bootstrap intervals, ablation runner", "src/a51_rna_binding/evaluate.py"],
        ["Orthogonality scoring and candidate generation", "src/a51_rna_binding/design.py"],
    ]
    s.append(table(rows, [52, 48], font=CELL))
    s.append(Spacer(1, 5))
    s.append(Paragraph(
        "Environment: Python 3.11, LightGBM 4.7.0, ViennaRNA 2.8.0, PyTorch 2.15, "
        "multimolecule for RNA-FM and RibonanzaNet. Model weights for RibonanzaNet are an unofficial "
        "port under AGPL-3.0.", SMALL))

    doc.build(s)
    print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    build()
