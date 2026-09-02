// Build the AMIA HSSP one-page manuscript (Times New Roman 12pt, US Letter, 1" margins)
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, AlignmentType, PageBreak,
  Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
} = require("docx");

const FONT = "Times New Roman";
const S = 22;   // 11pt body to fit one page
const DIR = __dirname;   // resolve relative to this script, so the build survives folder renames

// ---- run helpers ----
const r = (t, o = {}) => new TextRun({ text: t, font: FONT, size: S, ...o });
const sup = (t) => new TextRun({ text: t, font: FONT, size: S, superScript: true });
// run-in section: bold header then body
const section = (header, runs, opts = {}) =>
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 244 },
    children: [new TextRun({ text: header + "  ", font: FONT, size: S, bold: true }), ...runs],
    ...opts,
  });
const italLabel = (t) => new TextRun({ text: t, font: FONT, size: S, italics: true });

// ---- header block ----
const title = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 120 },
  children: [new TextRun({
    text: "Functionally Grounded Evaluation of Machine-Learning Predictors for Reclassifying BRCA1 Missense Variants of Uncertain Significance",
    font: FONT, size: 28, bold: true })],
});
const authors = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 40 },
  children: [r("Rishik Kondadadi"), sup("1")],
});
const affil = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 90 },
  children: [sup("1"), new TextRun({ text: "Eastview High School, Apple Valley, MN, USA", font: FONT, size: S, italics: true })],
});

// ---- abstract (italic, justified, 66 words) ----
const abstract = new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 244 },
  children: [
    new TextRun({ text: "Abstract  ", font: FONT, size: S, bold: true }),
    italLabel("Variants of uncertain significance (VUS) dominate clinical BRCA1 sequencing, yet computational predictors are benchmarked circularly against the databases that trained them. We evaluated seven predictors and a meta-classifier against two ClinVar-independent functional assays. Near-perfect ClinVar accuracy (AUROC 0.99) collapsed to 0.79 on VUS. AlphaMissense beat classical tools under saturation editing, but no ordering survived a second assay; none proved reliably accurate. Functional, leakage-free benchmarking is essential."),
  ],
});

// ---- introduction ----
const intro = section("Introduction", [
  r("Most BRCA1 missense variants found in clinical sequencing are variants of uncertain significance (VUS), leaving patients without an actionable interpretation. Computational predictors are widely used to prioritize VUS, but they are typically evaluated against clinical databases such as ClinVar that also informed their training—an evaluation circularity that inflates apparent accuracy"),
  sup("1"),
  r(". We asked how well these tools actually agree with direct, experimental measurements of BRCA1 function, and whether a machine-learning meta-classifier that combines them improves VUS reclassification."),
]);

// ---- methods (with italic sub-labels) ----
const methods = new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 244 },
  children: [
    new TextRun({ text: "Methods  ", font: FONT, size: S, bold: true }),
    italLabel("Design and data. "),
    r("Retrospective computational study of all 6,350 BRCA1 missense single-nucleotide variants in ClinVar (GRCh38; release 2026-07-20), of which 1,904 are VUS. "),
    italLabel("Features and model. "),
    r("Each variant was annotated with population frequencies (gnomAD v4), four classical predictors (REVEL"),
    sup("2"), r(", CADD"), sup("3"), r(", PolyPhen-2, SIFT), evolutionary conservation, a zero-shot protein-language-model score (ESM-2"),
    sup("4"), r("), and AlphaMissense"), sup("5"),
    r(". A gradient-boosted meta-classifier with probability calibration was trained on 359 high-confidence (≥2-star) pathogenic/benign labels. "),
    italLabel("Ground truth. "),
    r("Predictions were validated against two multiplexed functional assays—saturation genome editing"),
    sup("6"),
    r(" and homology-directed repair"),
    sup("7"),
    r("—that are independent of ClinVar; to avoid leakage, meta-classifier performance was measured only on held-out variants excluded from training. "),
    italLabel("Main outcome measures. "),
    r("Area under the ROC (AUROC) and precision-recall (AUPRC) curves against functional truth, with cluster-bootstrap confidence intervals and a two-one-sided-test (TOST) of equivalence."),
  ],
});

// ---- results ----
const results = section("Results", [
  r("Under conventional ClinVar cross-validation the meta-classifier reached AUROC 0.994, exceeding every individual tool—but this collapsed on the independent functional assays (Figure 1, Table 1). Against saturation editing, leakage-free AUROC fell to 0.880 overall and 0.785 on VUS. The deep-learning predictors AlphaMissense (0.798) and ESM-2 (0.794) outperformed classical tools such as REVEL (0.690; AUROC gain 0.11, 95% CI 0.04–0.19), though only AlphaMissense's margin over CADD survived Bonferroni correction, and it was indistinguishable from ESM-2. Ensembling gave no benefit (AlphaMissense statistically equivalent to the meta-classifier; TOST, 0.05 margin). On a second, mechanistically different assay all predictors were only weakly informative (AUROC 0.60–0.68); no ordering survived correction for multiple comparisons, so the deep-learning advantage neither replicated nor reversed, and a region-matched analysis shows this reflects the assay readout rather than the two assays covering different protein domains. All predictors were miscalibrated against functional truth."),
]);

// ---- discussion ----
const discussion = section("Discussion", [
  r("Conventional ClinVar benchmarks substantially overstate the accuracy of BRCA1 variant predictors; against independent functional assays, and especially on the VUS that most need interpretation, performance is far lower and no tool is reliably accurate. Contemporary deep-learning predictors outperform legacy tools under one assay, but this advantage is assay-dependent and does not fully replicate, and combining predictors adds nothing over the best single one. Computational evidence under the ACMG/AMP framework"),
  sup("8"),
  r(" should therefore be weighed using leakage-free, multi-assay functional benchmarks rather than circular database concordance, and reported predictor accuracies should be interpreted cautiously in clinical variant interpretation."),
]);

// ================= PAGE 2: figure, table, references =================
const png = fs.readFileSync(DIR + "/figures/fig3_auroc_subsets.png");
const figure = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 20, after: 40 },
  children: [new ImageRun({ type: "png", data: png, transformation: { width: 262, height: 278 } })],
});
const figCaption = new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 90 },
  children: [
    new TextRun({ text: "Figure 1. ", font: FONT, size: 22, bold: true }),
    new TextRun({ text: "Leakage-free AUROC against saturation-genome-editing functional truth across three subsets (all held-out variants, VUS, and a hard subset where CADD and PolyPhen-2 disagree). Accuracy is far below the circular ClinVar benchmark. On the hard subset the deep-learning predictors, meta-classifier and REVEL stay informative; CADD and PolyPhen-2 define it, so their bars there are confounded.", font: FONT, size: 22 }),
  ],
});

// Table 1
const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: NB, bottom: NB, left: NB, right: NB, insideHorizontal: NB, insideVertical: NB };
const line = (color = "000000", size = 6) => ({ style: BorderStyle.SINGLE, size, color });
const cell = (txt, { bold = false, align = AlignmentType.CENTER, w } = {}) =>
  new TableCell({
    width: { size: w, type: WidthType.DXA }, margins: { top: 20, bottom: 20, left: 60, right: 60 },
    children: [new Paragraph({ alignment: align, children: [new TextRun({ text: txt, font: FONT, size: 20, bold })] })],
  });
const COLS = [1900, 1180, 1120, 1120, 1120];
const TW = COLS.reduce((a, b) => a + b, 0);
const headRow = (cells) => new TableRow({ children: cells });
const tableCaption = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 60 },
  children: [
    new TextRun({ text: "Table 1. ", font: FONT, size: 22, bold: true }),
    new TextRun({ text: "AUROC by evaluation regime: circular ClinVar cross-validation versus leakage-free functional truth on two independent assays (SGE, HDR). Accuracy collapses off the training database, especially on VUS.", font: FONT, size: 22 }),
  ],
});
const rowData = [
  ["Predictor", "ClinVar CV", "SGE all", "SGE VUS", "HDR VUS"],
  ["Meta-classifier", "0.994", "0.880", "0.785", "0.594"],
  ["AlphaMissense", "0.961", "0.887", "0.798", "0.616"],
  ["ESM-2", "0.954", "0.848", "0.794", "0.676"],
  ["REVEL", "0.914", "0.837", "0.690", "0.544"],
  ["CADD", "0.958", "0.801", "0.698", "0.628"],
];
const rows = rowData.map((cells, i) => {
  const isHead = i === 0;
  const tcs = cells.map((c, j) =>
    new TableCell({
      width: { size: COLS[j], type: WidthType.DXA },
      margins: { top: 20, bottom: 20, left: 60, right: 60 },
      borders: {
        top: isHead ? line() : NB, bottom: (isHead || i === rowData.length - 1) ? line() : NB, left: NB, right: NB,
      },
      children: [new Paragraph({
        alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [new TextRun({ text: c, font: FONT, size: 20, bold: isHead })],
      })],
    }));
  return new TableRow({ children: tcs });
});
const table = new Table({ columnWidths: COLS, width: { size: TW, type: WidthType.DXA }, rows, borders: noBorders });

const refHeader = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 140, after: 60 },
  children: [new TextRun({ text: "References", font: FONT, size: S, bold: true })],
});
const REFS = [
  "Grimm DG, Azencott CA, Aicheler F, et al. The evaluation of tools used to predict the impact of missense variants is hindered by two types of circularity. Hum Mutat. 2015;36(5):513-523.",
  "Ioannidis NM, Rothstein JH, Pejaver V, et al. REVEL: an ensemble method for predicting the pathogenicity of rare missense variants. Am J Hum Genet. 2016;99(4):877-885.",
  "Rentzsch P, Witten D, Cooper GM, Shendure J, Kircher M. CADD: predicting the deleteriousness of variants throughout the human genome. Nucleic Acids Res. 2019;47(D1):D886-D894.",
  "Lin Z, Akin H, Rao R, et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. Science. 2023;379(6637):1123-1130.",
  "Cheng J, Novati G, Pan J, et al. Accurate proteome-wide missense variant effect prediction with AlphaMissense. Science. 2023;381(6664):eadg7492.",
  "Findlay GM, Daza RM, Martin B, et al. Accurate classification of BRCA1 variants with saturation genome editing. Nature. 2018;562(7726):217-222.",
  "Starita LM, Islam MM, Banerjee T, et al. A multiplex homology-directed DNA repair assay reveals the impact of more than 1,000 BRCA1 missense substitution variants on protein function. Am J Hum Genet. 2018;103(4):498-508.",
  "Richards S, Aziz N, Bale S, et al. Standards and guidelines for the interpretation of sequence variants: a joint consensus recommendation of the American College of Medical Genetics and Genomics and the Association for Molecular Pathology. Genet Med. 2015;17(5):405-424.",
];
const refParas = REFS.map((t, i) => new Paragraph({
  spacing: { after: 28 }, indent: { left: 360, hanging: 360 },
  children: [new TextRun({ text: `${i + 1}. ${t}`, font: FONT, size: 20 })],
}));

const pageBreak = new Paragraph({ children: [new PageBreak()] });

const doc = new Document({
  // Without these the docx carries LibreOffice's defaults, and the converted
  // PDF reports Author "Un-named" — which is what an AMIA reviewer's metadata
  // pane shows on a single-author submission.
  creator: "Rishik Kondadadi",
  title: "Functionally Grounded Evaluation of Machine-Learning Predictors "
       + "for Reclassifying BRCA1 Missense Variants of Uncertain Significance",
  description: "AMIA High School Scholars Program submission",
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    children: [
      title, authors, affil, abstract, intro, methods, results, discussion,
      pageBreak, figure, figCaption, tableCaption, table,
      new Paragraph({ spacing: { after: 40 }, children: [] }),
      refHeader, ...refParas,
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(DIR + "/AMIA_HSSP_BRCA1.docx", buf);
  console.log("wrote AMIA_HSSP_BRCA1.docx");
});
