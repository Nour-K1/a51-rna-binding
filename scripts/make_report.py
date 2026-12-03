"""Render the A51 benchmark-track report as a styled PDF."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, PageTemplate, Paragraph, Spacer,
    Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "A51_Benchmark_Report.pdf"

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
        "already distributed with the dataset, together with hyperparameter optimisation. Within "
        "that structural block, a leave-one-family-out ablation locates the gain in twelve aggregate "
        "shape descriptors rather than in the position-by-position encoding (§9.3).", BODY))
    s.append(Paragraph(
        "<b>Scope.</b> Every figure here was measured on the splits and label transform "
        "defined in sections 2 and 3, including the specificity metric (§9.1), the MLP "
        "comparison (§9.2) and the reliability analysis (§10).",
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
        "The pruning was verified independently, with a neighbour lookup rather than with the code "
        "that built the splits: a training relative within 3 edits exists for 98.5% of S0 test rows, "
        "84.2% of S1 test rows, and 0.0% of S2 and S3 test rows.", BODY))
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
    s.append(CondPageBreak(60 * mm))
    s.append(Paragraph("5. Ablation results", H2))
    s.append(Paragraph(
        "LightGBM, default configuration, pooled out-of-fold predictions, Pearson r on the clipped "
        "label. One implementation throughout, so rows are directly comparable.", BODY))
    rows = [
        ["Split", "L0", "L1", "L1b", "L2", "L3", "L4"],
        ["S0 row-random", "0.5516", "<b>0.5647</b>", "0.5644", "0.5627", "0.5356", "0.5476"],
        ["S1 site", "0.5232", "<b>0.5425</b>", "0.5398", "0.5358", "0.5073", "0.5216"],
        ["S2 cluster", "0.4370", "<b>0.4701</b>", "0.4750", "0.4728", "0.4355", "0.4490"],
        ["S3 edit-shell", "0.3725", "<b>0.4150</b>", "0.4043", "0.4200", "0.3820", "0.4033"],
        ["S4 LOPO → MS2", "0.3972", "0.4070", "0.4020", "0.4021", "0.3946", "0.4032"],
        ["S4 LOPO → PP7", "0.4844", "0.4873", "0.4924", "0.4938", "0.4908", "0.4809"],
        ["S4 LOPO → Qβ", "0.4918", "0.5030", "0.4975", "0.5048", "0.4935", "0.4914"],
        ["S5 LOPO-strict", "0.3642", "0.3821", "0.3842", "0.3811", "0.3661", "0.3750"],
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
         "folds", "no c beats 0 by more than 0.002; c ≥ 1 clearly hurts"],
        ["ESM-2 protein embedding", "mean-pooled residue states, reduced to 2 components",
         "LOPO → PP7 falls from 0.479 to 0.000"],
        ["Network propagation", "label propagation along RNA–RNA similarity, training labels only",
         "AUPRC +0.003 on S1, −0.020 on S2"],
    ]
    s.append(table(rows, [20, 42, 38]))
    s.append(Spacer(1, 5))
    s.append(Paragraph(
        "The folding-term result has a direct explanation in the data: log P(fold) correlates 0.0726 "
        "with the label, with mean −0.81 and standard deviation 0.70. The library consists of designed "
        "hairpins selected to adopt their intended structure, so folding probability is close to "
        "constant and carries little discriminative information.", BODY))
    s.append(Paragraph(
        "Stated precisely, because an earlier version of this report overstated it: the best "
        "coefficient is not exactly zero on every split. On two of the four it is 0.25, but by "
        "0.0011 and 0.0002 — far inside the bootstrap interval on these splits — while on the other "
        "two zero wins. What the sweep supports is that the term buys nothing, not that its optimum "
        "is identically zero. Beyond c = 1 every split degrades, and by c = 4 the loss is 0.03 to "
        "0.09.", BODY))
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
    s.append(CondPageBreak(60 * mm))
    s.append(Paragraph("8. Model architectures", H2))
    rows = [["Model", "S1 site", "S2 cluster", "S3 edit-shell", "Capacity", "Tuned"],
            ["LightGBM + L1", "<b>0.5425</b>", "<b>0.4701</b>", "<b>0.4150</b>", "600 trees", "no"],
            ["CNN + structure channels", "0.4817", "0.4103", "0.3418", "212k parameters", "no"],
            ["CNN, sequence only", "0.4682", "0.3901", "0.2742", "212k parameters", "no"],
            ["MLP 1024-512, multi-head", "0.5155", "0.4482", "0.3518", "1.2M parameters", "no"],
            ["GNN over base-pair graph", "0.4542", "0.3719", "0.3390", "250k parameters", "no"],
            ["Ridge + L1", "0.4623", "0.3774", "0.3128", "linear", "no"]]
    s.append(table(rows, [28, 13, 13, 15, 18, 9], align_right=(1, 2, 3)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "The sequence-only CNN corresponds to the published approach: a deep network trained on the "
        "assay with no external information. The CNN and GNN rows pool the first three of five "
        "site-grouped folds, since run_cnn.py and run_gnn.py default to --max-folds 3, while the tree "
        "rows pool all five; re-scoring the trees on those same three folds gives 0.5363, 0.4625 and "
        "0.4150 (matched_folds_lgbm.csv). On identical rows, with no model tuned, the margin of the "
        "boosted model over that baseline is +0.068 on unseen sites, +0.072 on unseen clusters and "
        "+0.141 on sites far from a wild type.", BODY))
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
         "Regularisation strength chosen from {1, 10, 100, 1000, 10000} on an inner validation slice"],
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
        ["Multilayer perceptron", "Two hidden layers with batch normalisation, GELU and "
         "dropout 0.3, over the same feature vector the trees receive. The multi-head "
         "variant runs a shared trunk on RNA features alone, then predicts a common "
         "response plus three protein-specific corrections constrained to sum to zero, "
         "which makes the split identifiable",
         "AdamW, one-cycle schedule, up to 120 epochs, early stopping on a site-grouped "
         "inner split, three seeds"],
        ["Binder classifier", "LightGBM classifier on the same features, predicting P(rscore > 3.5)",
         "Same early-stopping protocol as the regressor"],
    ]
    s.append(table(rows, [18, 46, 36]))
    s.append(Spacer(1, 5))

    s.append(Paragraph(
        "Row-level leakage was quantified by comparing S0 with S1 across model classes: −0.003 for "
        "ridge, +0.022 for boosted trees, +0.034 for the CNN and +0.035 for the GNN. Inflation "
        "increases with model capacity and plateaus near 0.035. Site-level agreement between proteins "
        "is 0.294 (MS2–PP7), 0.340 (MS2–Qβ) and 0.388 (PP7–Qβ), against 0.757 for replicates of the "
        "same pair; of 6,003 fully crossed sites only 312 bind more than one protein.", BODY))

    # --- 9 specificity and what the model learned
    s.append(CondPageBreak(60 * mm))
    s.append(Paragraph("9. What the model learned", H2))
    s.append(Paragraph(
        "The improvement from L1 was decomposed by perturbation type on the S2 split, "
        "separating variants whose designed secondary structure is preserved from those "
        "whose structure is disrupted.", BODY))
    rows = [["Perturbation", "n", "L0", "L1", "gain"],
            ["fold disrupted by the mutation", "941", "0.3667", "0.4499", "<b>+0.083</b>"],
            ["fold preserved (equals the wild type's)", "4,775", "0.4385", "0.4587", "+0.020"]]
    s.append(table(rows, [34, 12, 14, 14, 16], align_right=(1, 2, 3, 4)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Fold features help several times more where the fold varies. The two absolute "
        "gains are what this report defends, not their ratio: 266 of these 5,982 rows are "
        "wild types, controls and literature sites carrying no pairing annotation, and the "
        "ratio moves between 2.1:1 and 4.1:1 depending on whether they are excluded, as "
        "here, or assigned to a group. The direction and rough size hold under every "
        "choice. The effect also reproduces on the convolutional network (+0.014, +0.020 "
        "and +0.068 across the three splits), an architecture sharing no inductive bias "
        "with trees.", BODY))
    s.append(Paragraph(
        "The data carry the stated biology independently: 36.7% of variants bind when "
        "the stem is altered but pairing and GC are preserved, 25.7% when GC is not "
        "preserved, 15.4% when pairing is broken and 10.4% when the loop is "
        "altered. In-silico mutagenesis over 1,200 sites, with the fold held fixed, "
        "recovers it without being told: loop/stem sensitivity ratio 1.40 (MS2), 1.26 "
        "(PP7), 1.22 (Q\u03b2), decaying with distance from the loop. Outside the loop the "
        "three proteins differ, as the original work reports: MS2 peaks at loop offset "
        "\u22123, while PP7 and Q\u03b2 both peak at \u22128.", BODY))

    s.append(Paragraph("9.3 Which structural features carry the gain", H3))
    s.append(Paragraph(
        "Feature importance is the wrong instrument here: a one-hot column, a k-mer "
        "count and a base-pair identity all encode the same nucleotide, and importance "
        "divides credit between correlated inputs arbitrarily. Each family was therefore "
        "removed from the full model in turn, which answers the question that matters "
        "\u2014 what is lost without it.", BODY))
    rows = [["Family removed", "n", "S1", "S2", "S3", "loss (S1 / S2 / S3)"],
            ["nothing (full L1)", "\u2014", "0.5425", "0.4701", "0.4150", "\u2014"],
            ["loop-anchored stem identity", "96", "0.5404", "0.4725", "0.4240",
             "0.002 / \u22120.002 / \u22120.009"],
            ["loop interior identity", "48", "0.5374", "0.4733", "0.4063",
             "0.005 / \u22120.003 / 0.009"],
            ["base-pair identity by depth", "84", "0.5390", "0.4715", "0.4047",
             "0.004 / \u22120.001 / 0.010"],
            ["<b>hairpin geometry scalars</b>", "<b>12</b>", "<b>0.5266</b>",
             "<b>0.4406</b>", "<b>0.3737</b>", "<b>0.016 / 0.030 / 0.041</b>"],
            ["all structure (back to L0)", "240", "0.5232", "0.4370", "0.3725",
             "0.019 / 0.033 / 0.043"]]
    s.append(table(rows, [30, 7, 12, 12, 12, 27], align_right=(1, 2, 3, 4)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "<b>Twelve scalars account for most of the structural gain</b> \u2014 0.016, 0.030 "
        "and 0.041 against 0.019, 0.033 and 0.043 for the entire 240-column block. The "
        "228 positional columns, which encode nucleotide identity at each loop-anchored "
        "offset, cost between 0.002 and 0.010 when removed, and on two splits their "
        "removal is a small improvement.", BODY))
    s.append(Paragraph(
        "No individual scalar dominates. Removing one costs at most 0.006 on average "
        "(folding energy per nucleotide 0.0063, loop cytosine count 0.0058, GC fraction "
        "0.0046, base-pair count 0.0039), against 0.029 for all twelve together. They "
        "are individually redundant and collectively decisive: each encodes an "
        "overlapping facet of hairpin shape, so the others absorb any single loss.", BODY))
    s.append(Paragraph(
        "This corrects an earlier reading of our own result. Loop-anchored indexing was "
        "presented as the central idea; the ablation places the gain in aggregate "
        "geometry instead \u2014 how tightly the hairpin folds, how many pairs it makes, "
        "what sits in the loop. It is also the more coherent reading, since it explains "
        "why adding ViennaRNA ensemble terms gained nothing: folding energy per "
        "nucleotide already carried that information.", BODY))

    s.append(Paragraph("9.1 Specificity", H3))
    s.append(Paragraph(
        "Overall correlation is dominated by a shared component \u2014 whether an RNA binds "
        "anything at all. Removing each RNA's mean response before correlating leaves "
        "only the protein-specific part. A model predicting one value for all three "
        "proteins scores zero by construction, which the offset-only ridge confirms.", BODY))
    rows = [["Model (S1 site)", "overall r", "specificity", "binder AP"],
            ["ridge, protein offset only", "0.4371", "0.0102", "0.1322"],
            ["LightGBM + L0", "0.5232", "0.2655", "0.2072"],
            ["LightGBM + L1", "0.5425", "0.2826", "0.2174"],
            ["LightGBM + L1, tuned", "<b>0.5470</b>", "<b>0.2893</b>", "0.2147"],
            ["LightGBM + L1, per protein", "0.5413", "0.2725", "0.2405"],
            ["binder classifier", "\u2014", "0.2031", "<b>0.2973</b>"]]
    s.append(table(rows, [34, 22, 22, 22], align_right=(1, 2, 3)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "A specificity of 0.281 establishes that the 0.54 overall correlation is not "
        "merely shared bindability. The classifier's overall r is omitted: it outputs a "
        "probability, and correlating that against rscore would be meaningless.", BODY))

    s.append(Paragraph("9.2 Multilayer perceptrons", H3))
    s.append(Paragraph(
        "A plain MLP over the same feature vector was tested after independent analysis "
        "reported MLPs beating trees on specificity. Three seeds, specificity shown:", BODY))
    rows = [["Split", "MLP 1024-512", "MLP multi-head", "MLP 2048-1024", "boosted trees"],
            ["S1 site", "0.2345", "0.2556", "0.2297", "<b>0.2893</b>"],
            ["S2 cluster", "0.2031", "0.2155", "0.1949", "<b>0.2511</b>"],
            ["S3 edit-shell", "0.1898", "<b>0.1960</b>", "0.1256", "0.1898"]]
    s.append(table(rows, [24, 19, 19, 19, 19], align_right=(1, 2, 3, 4)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Trees win on overall correlation everywhere. The multi-head variant \u2014 a shared "
        "RNA response plus zero-sum protein corrections \u2014 beats the flat MLP "
        "consistently and overtakes trees on binder ranking on the two out-of-"
        "distribution splits (+0.005 and +0.013) and on edit-shell specificity. Wider "
        "networks are worse, which with 9,850 distinct sites is the expected direction. "
        "The reported MLP advantage therefore reproduces only partially.", BODY))

    # --- 10 reliability
    s.append(CondPageBreak(60 * mm))
    s.append(Paragraph("10. Where the model can be trusted", H2))
    s.append(Paragraph(
        "Rank correlation between each candidate indicator and the absolute error of a "
        "five-seed averaged prediction.", BODY))
    rows = [["Indicator", "S1 site", "S2 cluster", "S3 edit-shell"],
            ["folding energy per nucleotide", "<b>0.309</b>", "<b>0.382</b>", "<b>0.352</b>"],
            ["model disagreement across seeds", "0.290", "0.307", "0.268"],
            ["ensemble diversity", "0.148", "0.185", "0.180"],
            ["probability of the designed fold", "0.107", "0.127", "0.117"],
            ["sequence novelty", "\u22120.020", "0.012", "\u22120.022"]]
    s.append(table(rows, [40, 20, 20, 20], align_right=(1, 2, 3)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Retaining the most confident 30% by folding energy cuts mean absolute error "
        "from 5.09 to 3.57 on S1, against 5.14 for random selection of the same size. "
        "Folding stability and model disagreement are the two useful indicators and are "
        "complementary \u2014 one is a property of the molecule, the other of the model. "
        "Sequence novelty, the intuitive choice, carries no information.", BODY))
    s.append(Paragraph(
        "Filtering to a favourable subset is not the same as predicting reliability. "
        "These curves show where the model is wrong; they do not deliver a calibrated "
        "interval, which would require fitting an error model on separate data.", BODY))

    s.append(Paragraph("10.1 Calibration of the binder classifier", H3))
    rows = [["Predicted probability", "n", "mean predicted", "observed rate", "gap"],
            ["0.0 \u2013 0.1", "2830", "0.067", "0.063", "\u22120.004"],
            ["0.1 \u2013 0.2", "2318", "0.141", "0.128", "\u22120.013"],
            ["0.2 \u2013 0.3", "570", "0.238", "0.233", "\u22120.005"],
            ["0.3 \u2013 0.4", "182", "0.343", "0.297", "\u22120.046"],
            ["0.4 \u2013 0.5", "58", "0.446", "0.414", "\u22120.032"]]
    s.append(table(rows, [28, 14, 20, 20, 18], align_right=(1, 2, 3, 4)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Brier score 0.098, expected calibration error 0.010 against a base rate of "
        "0.118. The probabilities mean what they say, which is what licenses scoring "
        "orthogonality as a product of three of them. Bins above 0.5 hold 22 and 2 "
        "observations and are not interpretable.", BODY))

    # --- 11 design
    s.append(CondPageBreak(60 * mm))
    s.append(Paragraph("11. Design", H2))
    s.append(Paragraph(
        "Orthogonality calls were validated on held-out sites before any sequence was "
        "proposed. A site counts as orthogonal when its measured rscore exceeds 3.5 on "
        "the target and falls below 1.0 on both others. Because the claim concerns "
        "candidates at a particular distance from known sequence, validation is "
        "stratified by distance to the nearest measured site, with bootstrap intervals "
        "on the lift over random selection.", BODY))
    rows = [["Target", "1\u20132 edits", "3\u20134 edits", "5\u20136 edits"],
            ["MS2", "2.5\u00d7 [0.0, 10.1]", "<b>3.8\u00d7 [1.3, 6.4]</b>", "0.0\u00d7 [0.0, 0.0]"],
            ["PP7", "2.2\u00d7 [0.6, 4.0]", "<b>3.9\u00d7 [2.2, 5.5]</b>", "2.5\u00d7 [0.0, 6.0]"],
            ["Q\u03b2", "2.7\u00d7 [1.4, 4.5]", "0.9\u00d7 [0.3, 1.7]", "1.6\u00d7 [0.0, 3.2]"]]
    s.append(table(rows, [14, 29, 29, 28], align_right=(1, 2, 3)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Three cells exclude chance. Candidates are therefore generated inside the "
        "3\u20134 edit band and for MS2 and PP7 only; Q\u03b2 is unsupported beyond "
        "near-duplicates and no Q\u03b2 candidates are proposed. Two comparability faults "
        "were corrected before these numbers were read: lift depends on k, so k is a "
        "fixed fraction of each band; and novelty must mean distance to all measured "
        "sites rather than to a fold's training sites, since 45% of held-out sites have "
        "a closer relative in another test fold.", BODY))

    s.append(Paragraph("11.1 Generation", H3))
    s.append(Paragraph(
        "Blind inverse folding optimises structure and ignores sequence, and yielded one "
        "usable MS2 candidate in 1500. Generation therefore seeds from the recognition "
        "motif: loop and bulged positions held at wild-type identity, stems randomised "
        "with other valid pairs, fold repaired by inverse folding and re-checked. This "
        "also matches the cassette application, which wants sites sharing a recognition "
        "element and differing elsewhere. Candidates are then refined by hill climbing "
        "on stem pairs.", BODY))

    s.append(Paragraph("11.2 Two controls on the proposals", H3))
    rows = [["Control", "MS2", "PP7"],
            ["searcher score (the model guiding the search)", "0.387", "0.366"],
            ["<b>independent judge, disjoint training sites</b>", "<b>0.175</b>", "<b>0.261</b>"],
            ["judge on unoptimised seeds", "0.075", "0.099"],
            ["transfer over unoptimised seeds", "<b>2.3\u00d7</b>", "<b>2.6\u00d7</b>"]]
    s.append(table(rows, [48, 26, 26], align_right=(1, 2)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Hill climbing against a model inflates that model's own score two- to "
        "threefold, so candidates are also scored by a judge trained on a disjoint half "
        "of the sites. Both proteins retain a real advantage under it. Separately, three "
        "independent runs share no sequences: the procedure is reproducible, the "
        "specific sequences are draws from a pool, and they are presented as examples "
        "rather than as a ranked selection.", BODY))

    s.append(Paragraph("11.3 Candidates", H3))
    rows = [["For", "Sequence", "P(MS2)", "P(PP7)", "P(Q\u03b2)", "judge", "edits"],
            ["MS2", "ACGUGAGAAUUAUCCGCGU", "<b>0.513</b>", "0.090", "0.133", "0.312", "3"],
            ["MS2", "AUCUGAGUAUUAGCCAGAU", "<b>0.494</b>", "0.079", "0.100", "0.316", "3"],
            ["MS2", "ACGAGACCAUUAGGUUCGU", "<b>0.494</b>", "0.115", "0.167", "0.159", "3"],
            ["PP7", "GAGUGAGAAUAUAUGGAUUCCACUC", "0.117", "<b>0.610</b>", "0.325", "0.325", "4"],
            ["PP7", "CAAGCAUCAUAUAUGGAUGAGCUUG", "0.100", "<b>0.602</b>", "0.322", "0.266", "4"],
            ["PP7", "CAGUCAUUCUAUAUGGAGAAGACUG", "0.074", "<b>0.595</b>", "0.284", "0.277", "4"]]
    s.append(table(rows, [8, 37, 12, 12, 12, 11, 8], align_right=(2, 3, 4, 5, 6)))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "Six of twelve proposals from one run. Every candidate has its target as the "
        "most likely protein, which is enforced: an earlier version proposed four of "
        "fifteen for a protein the model did not rank highest. The full set is in "
        "results/tables/design_validated.csv.", BODY))
    s.append(Paragraph(
        "<b>Falsifiable prediction.</b> On synthesis of the top 50 per target from this "
        "procedure, at least twice the base rate should bind the target and neither "
        "off-target, for MS2 and PP7. For Q\u03b2, no enrichment above chance is "
        "predicted.", BODY))

    # --- 12 limitations
    s.append(CondPageBreak(60 * mm))
    s.append(Paragraph("12. Scope and limits", H2))
    s.append(Paragraph("12.1 What the numbers claim", H3))
    s.append(Paragraph(
        "The model is a ranker, not a calibrated predictor. Its predicted standard "
        "deviation is 3.80 against 7.85 measured, so it orders sites correctly while "
        "pulling extremes toward the mean. That is what design requires, since only the "
        "top of a ranking is synthesised, and it is not sufficient if the goal were an "
        "absolute rscore. Every result above is a ranking claim. The architecture margin "
        "in \u00a78 is quoted between untuned models on both sides; the effect of tuning is "
        "reported separately in \u00a77.", BODY))

    s.append(Paragraph("12.2 Where the data runs out", H3))
    s.append(Paragraph(
        "Four limits are properties of this dataset rather than of the method, and no "
        "model removes them.", BODY))
    rows = [
        ["Limit", "Why it cannot be resolved here"],
        ["Noise ceiling, 95% CI [0.570, 0.867]",
         "Only 55 replicate pairs exist. Relative differences are better supported than "
         "absolute percentages of ceiling."],
        ["Orthogonality unverifiable past about 4 edits",
         "Measured sites lie at most ~10 edits apart, and bands past 4 hold too few "
         "positives to carry an interval. There is nothing further out to test against."],
        ["S5 at 0.38\u20130.39 across every rung and intervention",
         "An unseen protein together with an unseen site is the wall of this library; "
         "nothing tested moves it."],
        ["Cross-assay comparison",
         "Buenrostro 2014 deposits raw sequencing reads only (SRA SRP040276). "
         "Per-sequence affinities would require re-running the authors' image pipeline "
         "on images that were never deposited."],
    ]
    s.append(table(rows, [36, 64]))

    s.append(Paragraph("12.3 One test not completed, one tool at fault", H3))
    s.append(Paragraph(
        "End-to-end fine-tuning of RNA-FM was attempted five times and never finished on "
        "this hardware. It is the falsifier attached to the strongest negative result in "
        "this report, so it is stated rather than dropped: that negative rests on frozen "
        "embeddings across all thirteen layers, which is a different experiment from "
        "training the encoder.", BODY))
    s.append(Paragraph(
        "RibonanzaNet's secondary-structure head, in the unofficial port used here, gives "
        "0.2% exact-partner agreement with the dot-bracket. Those columns were removed "
        "and the chemical-reactivity rung re-evaluated without them; the result was "
        "unchanged.", BODY))

    s.append(CondPageBreak(60 * mm))
    s.append(Paragraph("13. Reproducibility", H2))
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
