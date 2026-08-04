# Functionally Grounded Evaluation of Machine-Learning Predictors for Reclassifying BRCA1 Missense Variants of Uncertain Significance

**Author:** [TODO]
**Affiliation:** [TODO]

## Abstract

Variants of uncertain significance (VUS) are the dominant outcome of clinical *BRCA1* sequencing, yet the computational predictors used to triage them are almost always benchmarked against the same clinical databases that helped train them, producing optimistic and circular performance estimates. We assemble a reproducible pipeline that annotates all 6,350 *BRCA1* missense single-nucleotide variants (SNVs) in ClinVar with population-frequency features from gnomAD, four established pathogenicity predictors (REVEL, CADD, PolyPhen-2, SIFT), evolutionary conservation, a zero-shot protein language model score (ESM-2), and AlphaMissense. We train a calibrated gradient-boosted meta-classifier on 359 high-confidence ClinVar labels and evaluate every predictor against an orthogonal ground truth: saturation genome editing (SGE) function scores that are independent of ClinVar. Under conventional ClinVar cross-validation, the meta-classifier attains a near-ceiling AUROC of 0.991; against the SGE ground truth, however, the honest AUROC falls to 0.874 overall and to 0.70–0.80 on VUS, quantifying the inflation directly. Two findings are robust. First, modern deep-learning predictors (AlphaMissense, ESM-2) substantially outperform the classical tools on functionally validated VUS, whereas ensembling them yields only marginal additional gain: AlphaMissense alone matches the full eleven-feature meta-classifier and slightly exceeds it on VUS. Second, on variants where REVEL and CADD disagree, REVEL degrades to chance (AUROC 0.494) while the meta-classifier and the deep-learning predictors remain informative. We release calibrated, abstention-aware probabilities for 1,904 *BRCA1* VUS. Our results argue that functional grounding, calibration, and the adoption of contemporary predictors—rather than ensembling for its own sake—should guide computational evidence in variant interpretation.

## 1. Introduction

Clinical sequencing of the tumor-suppressor gene *BRCA1* routinely returns missense substitutions whose consequences cannot be resolved from existing evidence. These variants of uncertain significance (VUS) constitute the majority of missense entries for the gene in ClinVar and place a persistent burden on clinical decision-making: a laboratory that observes a VUS in a patient cannot responsibly translate it into management. Reducing this pool of uncertainty is therefore an active area of research, and computational predictors of variant effect are one of the principal tools brought to bear on it.

The difficulty is that computational evidence is easy to overstate. Most missense predictors are trained, directly or indirectly, on curated pathogenic and benign variants drawn from the same clinical repositories against which they are subsequently evaluated. The resulting overlap between training and evaluation data—termed circularity—produces performance estimates that do not transfer to genuinely unseen variants, and it disproportionately flatters accuracy on the well-characterized variants that need prediction least. VUS, by definition, are the variants for which independent evidence is scarcest and for which predictor reliability is least well established.

This paper addresses that gap. Rather than asking how well predictors agree with ClinVar, we ask how well they agree with a direct, experimental measurement of *BRCA1* function that is independent of ClinVar. High-throughput saturation genome editing (SGE) provides such a measurement for thousands of *BRCA1* SNVs. Using SGE as an orthogonal ground truth, we evaluate both individual predictors and a calibrated meta-classifier, with particular attention to the subset of variants currently classified as VUS and to the subset on which established tools disagree.

Our contributions are as follows.

- We build a fully reproducible annotation and modeling pipeline for all *BRCA1* missense SNVs in ClinVar, integrating population-frequency, conservation, classical-predictor, protein-language-model, and AlphaMissense features.
- We train and calibrate a gradient-boosted meta-classifier and benchmark it, alongside seven individual predictors, against SGE function scores that were not used in training.
- We quantify the gap between circular (ClinVar) and non-circular (functional) evaluation, and we show that this gap is large.
- We demonstrate that contemporary deep-learning predictors outperform classical tools on functionally validated VUS, that ensembling adds little beyond the best single modern predictor, and that classical tools can degrade to chance on variants where they disagree.
- We release calibrated, abstention-aware pathogenicity probabilities for 1,904 *BRCA1* VUS.

The remainder of the paper is organized as follows. Section 2 reviews the data sources, evidence framework, and predictors on which we build. Section 3 states the prediction and evaluation problem formally. Section 4 describes the methodology, and Section 5 the pipeline architecture. Section 6 details the experimental setup. Section 7 reports results, Section 8 interprets them, and Sections 9 and 10 discuss limitations and future work before Section 11 concludes.

## 2. Background and Related Work

### 2.1 Clinical variant databases

ClinVar aggregates submitted interpretations of genetic variants and assigns each a clinical significance—pathogenic, likely pathogenic, uncertain significance, likely benign, or benign—together with a review status that reflects the strength and concordance of the supporting submissions (Landrum et al., 2018). For *BRCA1*, many entries are curated by a ClinGen expert panel, providing a subset of high-confidence labels. gnomAD reports allele frequencies aggregated across large, ancestrally diverse population cohorts (Chen et al., 2024); high population frequency is strong evidence against a role in a rare, highly penetrant disorder.

### 2.2 The ACMG/AMP evidence framework

Variant interpretation is commonly framed within the ACMG/AMP guidelines (Richards et al., 2015), which combine evidence codes of varying strength. Computational predictions contribute supporting evidence toward pathogenic (PP3) or benign (BP4) classifications, and their strength has since been calibrated on validation data (Pejaver et al., 2022). Population frequency contributes stand-alone or strong benign evidence (BA1, BS1), while experimental demonstration of a functional effect contributes strong pathogenic or benign evidence (PS3, BS3). Our modeling targets and abstention tiers are designed to map onto this framework.

### 2.3 Missense pathogenicity predictors

We consider seven predictors spanning three generations. REVEL is an ensemble meta-predictor combining thirteen component scores and is the primary computational tool recommended under current guidance (Ioannidis et al., 2016). CADD scores variants by predicted deleteriousness relative to the genome (Rentzsch et al., 2019). PolyPhen-2 (Adzhubei et al., 2010) and SIFT (Ng and Henikoff, 2003) are earlier, widely cited tools. AlphaMissense is a recent deep-learning classifier trained with weak labels derived from population frequency and structural context (Cheng et al., 2023). ESM-2 is a protein language model whose masked-token likelihoods yield a zero-shot estimate of variant tolerance without task-specific supervision (Lin et al., 2023). We additionally include evolutionary conservation scores (phyloP and phastCons).

### 2.4 Multiplexed functional assays and circularity

Multiplexed assays of variant effect measure the functional consequences of many variants in parallel. For *BRCA1*, saturation genome editing in a haploid cell line yields function scores for nearly all possible SNVs across the essential regions of the gene, classifying each variant as functional, intermediate, or loss-of-function (Findlay et al., 2018). Because these measurements are experimental and independent of clinical databases, they offer an evaluation target that avoids the circularity that arises when predictors are assessed against the labels used to train them (Grimm et al., 2015). We use SGE function scores in exactly this role.

## 3. Problem Statement

We consider the binary discrimination of pathogenic from benign *BRCA1* missense SNVs and its application to VUS reclassification, under two evaluation regimes.

Let each variant $v$ be described by a feature vector $x_v \in \mathbb{R}^d$ derived from population-frequency, conservation, and predictor annotations. A classifier $f$ produces a calibrated probability $\hat{p}_v = f(x_v) \in [0,1]$ that $v$ is pathogenic. We seek $f$ that (i) discriminates accurately, (ii) is well calibrated so that $\hat{p}_v$ can be interpreted as evidence strength, and (iii) supports principled abstention on genuinely ambiguous variants rather than forcing a call.

The central methodological requirement concerns evaluation. Training labels are drawn from ClinVar, which is not independent of most predictors in $x_v$. We therefore distinguish:

- **Circular evaluation:** cross-validated discrimination against held-out ClinVar labels.
- **Non-circular evaluation:** discrimination against SGE function scores, which are independent of ClinVar and of the predictors.

We report both and treat the non-circular estimate as the primary measure of real-world utility, with particular emphasis on two hard subsets: variants currently labeled VUS, and variants on which established predictors disagree.

## 4. Methodology

### 4.1 Variant set and labels

We parsed the GRCh38 ClinVar release dated 2026-07-20 and retained records annotated to *BRCA1*, yielding 15,301 variants. Restricting to single-nucleotide missense variants produced 6,350 SNVs, the study cohort. Each variant's clinical significance was mapped to one of four groups—pathogenic (including likely pathogenic), benign (including likely benign), VUS, or other (conflicting or non-interpretable)—and each ClinVar review status was mapped to its standard star rating.

For training, we used only high-confidence labels: missense SNVs with at least two review stars and an unambiguous pathogenic or benign classification. This produced 359 labeled variants (160 pathogenic, 199 benign). The 1,904 VUS constitute the reclassification targets. Table 1 summarizes the cohort.

**Table 1. Composition of the *BRCA1* missense-SNV cohort.**

| Class | All missense SNVs | High-confidence (≥2 stars) |
|---|---:|---:|
| Pathogenic / likely pathogenic | 226 | 160 |
| Benign / likely benign | 482 | 199 |
| Uncertain significance (VUS) | 1,904 | 697 |
| Other (conflicting / non-interpretable) | 3,738 | 1 |
| **Total** | **6,350** | **1,057** |

### 4.2 Feature acquisition

Each variant was annotated with eleven features grouped into four families. Coverage is reported in Table 2.

- **Population frequency (gnomAD v4).** Global allele frequency, population-maximum allele frequency, and homozygote count were retrieved via the gnomAD GraphQL API. Of the 6,350 cohort variants, 1,988 were observed in gnomAD; the remaining variants were assigned zero frequency, because absence from a large reference cohort is itself evidence of rarity. Allele frequencies were $\log_{10}$-transformed, and homozygote counts were transformed as $\log_{10}(n+1)$.
- **Classical predictors.** CADD (v1.7, PHRED-scaled) was obtained by remote tabix query; REVEL (v1.3) was obtained by download and region filtering; SIFT and PolyPhen-2 were obtained from the Ensembl VEP REST API using the MANE Select transcript ENST00000357654. SIFT scores were reoriented as $1 - \text{SIFT}$ so that higher values indicate greater predicted damage.
- **Conservation.** phyloP and phastCons (100-way) scores were read directly from UCSC bigWig tracks over the *BRCA1* locus.
- **Deep-learning predictors.** AlphaMissense pathogenicity scores were obtained by download, indexing, and region slicing. The ESM-2 score is described in Section 4.3.

**Table 2. Feature sources and coverage over 6,350 missense SNVs.**

| Feature | Source | Non-missing |
|---|---|---:|
| Global / popmax allele frequency, homozygote count | gnomAD v4 (GraphQL) | 1,988 observed (6,350 imputed) |
| CADD (PHRED) | CADD v1.7 (remote tabix) | 6,350 |
| REVEL | REVEL v1.3 | 6,349 |
| SIFT, PolyPhen-2 | Ensembl VEP (MANE) | 6,290 |
| phyloP100, phastCons100 | UCSC bigWig | 6,350 |
| ESM-2 log-likelihood ratio | ESM-2 (650M) | 6,290 |
| AlphaMissense | AlphaMissense (hg38) | 6,290 |

### 4.3 Zero-shot ESM-2 scoring

We scored each missense substitution with the ESM-2 650M-parameter protein language model using the wild-type-marginals approximation. The canonical *BRCA1* protein sequence (UniProt P38398; 1,863 residues) exceeds the model's context window, so we tiled it into three overlapping windows and assigned each residue the log-probabilities from the window in which it was most central. For a substitution of wild-type residue $a$ by mutant residue $b$ at position $i$, the variant score is the log-likelihood ratio

$$\text{LLR}(i, a \rightarrow b) = \log P(b \mid \text{context}_i) - \log P(a \mid \text{context}_i),$$

where more negative values indicate lower tolerance for the substitution. Variant-to-protein mapping (residue index and amino-acid change) was obtained from the Ensembl VEP MANE transcript; the wild-type residue matched the UniProt sequence for all 6,297 mapped variants, confirming correct alignment. We used the scalar LLR as a single feature rather than the model's high-dimensional embeddings, because the limited number of training labels would make embedding-based features prone to overfitting.

### 4.4 Meta-classifier and calibration

The meta-classifier is a histogram-based gradient-boosted decision tree, chosen for its native handling of missing values and insensitivity to feature scaling. It was wrapped in a Platt (sigmoid) calibration layer with internal cross-validation so that its outputs are interpretable as probabilities. Hyperparameters are listed in Table 3.

**Table 3. Meta-classifier hyperparameters.**

| Parameter | Value |
|---|---|
| Base estimator | Histogram gradient-boosted trees |
| Maximum depth | 3 |
| Maximum iterations | 200 |
| Learning rate | 0.05 |
| L2 regularization | 1.0 |
| Minimum samples per leaf | 10 |
| Calibration | Sigmoid (Platt), 5-fold |
| Random seed | 42 |

Calibrated probabilities were partitioned into abstention-aware tiers aligned with ACMG supporting evidence: $\hat{p} \geq 0.90$ and $\hat{p} \geq 0.65$ lean pathogenic; $\hat{p} \leq 0.10$ and $\hat{p} \leq 0.35$ lean benign; the intermediate band is reported as uncertain rather than forced to a call.

### 4.5 Functional ground truth and evaluation protocol

SGE function scores and their categorical classes (functional, intermediate, loss-of-function) were obtained from the Findlay et al. (2018) supplementary data. Because these data are reported in hg19 coordinates, we lifted them to GRCh38 using the dual-coordinate mapping present in the REVEL file, avoiding a separate liftover dependency. After mapping, 2,144 SGE variants aligned to GRCh38 positions (1,526 functional, 447 loss-of-function, 171 intermediate), of which 2,108 intersected our annotated cohort.

For binary evaluation we discarded intermediate variants and scored loss-of-function against functional, yielding 1,937 evaluable variants (435 loss-of-function, 1,502 functional). We report AUROC against this label, Spearman correlation against the continuous function score, and results on three subsets: all evaluable variants, the 300 currently classified as VUS, and the 446 on which REVEL (threshold 0.5) and CADD (threshold 20) disagree.

## 5. Pipeline Architecture

The system is a linear, file-based pipeline in which each stage consumes the outputs of prior stages and writes an intermediate table, making every step independently inspectable and reproducible. The stages are: (1) ClinVar parsing and labeling; (2) gnomAD and CADD annotation; (3) SIFT and PolyPhen-2 retrieval; (4) feature-matrix assembly; (5) meta-classifier training and VUS scoring; (6) functional validation; (7) conservation annotation; (8) protein-level annotation; (9) ESM-2 scoring; and (10) expanded-feature retraining and ablation. Data flow from public sources through annotation into a single modeling matrix, then into training, calibration, and the two evaluation regimes.

**Figure 1.** End-to-end annotation, training, and evaluation pipeline.

## 6. Experimental Setup

Circular evaluation used out-of-fold predictions from stratified five-fold cross-validation repeated twenty times with distinct partitions; we report the mean AUROC and its 2.5–97.5 percentile range across repeats, together with average precision (AUPRC) and the Brier score for calibration. For individual predictors, discrimination was computed directly from the predictor score, with bootstrap confidence intervals. Non-circular evaluation used the SGE protocol of Section 4.5. The feature ablation added feature families cumulatively—base predictors and frequency, then conservation, then ESM-2, then AlphaMissense—and evaluated each configuration under the non-circular protocol.

Software versions were Python 3.14, scikit-learn 1.9, pandas 3.0, PyTorch 2.13 (Metal Performance Shaders backend), and Transformers 5.14. Data versions were ClinVar 2026-07-20, gnomAD v4, CADD v1.7, REVEL v1.3, AlphaMissense (hg38), ESM-2 650M, and UCSC 100-way phyloP and phastCons.

## 7. Results

### 7.1 Circular evaluation overstates performance

Under ClinVar cross-validation, the seven-feature meta-classifier attained an AUROC of 0.991 (95% range 0.988–0.993), an AUPRC of 0.992, and a Brier score of 0.030, exceeding every individual predictor (Table 4). Adding the four additional features raised the cross-validated AUROC marginally to 0.993 (0.989–0.995). These near-ceiling values are characteristic of circular evaluation and, as Section 7.2 shows, do not survive an independent test.

**Table 4. Cross-validated discrimination against held-out ClinVar labels (circular).**

| Model | AUROC | 95% range |
|---|---:|---:|
| Meta-classifier (7 features) | 0.991 | 0.988–0.993 |
| CADD | 0.958 | 0.936–0.976 |
| REVEL | 0.914 | 0.878–0.945 |
| SIFT | 0.888 | 0.856–0.918 |
| PolyPhen-2 | 0.684 | 0.626–0.738 |

### 7.2 Non-circular evaluation against functional ground truth

Against SGE function scores, discrimination fell markedly for every method. The seven-feature meta-classifier attained an AUROC of 0.874 overall (Spearman $-0.507$ against the continuous score), compared with 0.991 under ClinVar cross-validation. The classical predictors ranked REVEL (0.861), CADD (0.833), SIFT (0.737), and PolyPhen-2 (0.633). This 0.10–0.12 reduction from the circular estimate quantifies the inflation directly.

### 7.3 Deep-learning predictors lead on VUS

The subset of 300 VUS with SGE measurements is the most decision-relevant. Here all methods weakened, but the ranking changed: the deep-learning predictors AlphaMissense (0.798) and ESM-2 (0.794) clearly led the classical tools, which clustered near 0.69 (Table 5). The full eleven-feature meta-classifier reached 0.785 on this subset—competitive with, but not superior to, AlphaMissense alone. On the complete evaluable set, AlphaMissense alone (0.904) essentially matched the full meta-classifier (0.906). Ensembling therefore contributed little beyond the strongest single modern predictor.

**Table 5. Discrimination against SGE function (AUROC). Subsets: all evaluable variants (n = 1,937), VUS only (n = 300), and REVEL–CADD disagreement (n = 446).**

| Method | All | VUS | Disagreement |
|---|---:|---:|---:|
| **Individual predictors** | | | |
| AlphaMissense | 0.904 | 0.798 | 0.809 |
| ESM-2 (LLR) | 0.866 | 0.794 | 0.793 |
| REVEL | 0.861 | 0.690 | 0.494 |
| CADD | 0.833 | 0.698 | 0.764 |
| SIFT | 0.737 | 0.693 | 0.814 |
| phyloP100 | 0.643 | 0.606 | 0.672 |
| PolyPhen-2 | 0.633 | 0.575 | 0.586 |
| **Meta-classifier (cumulative ablation)** | | | |
| Base (7 features) | 0.874 | 0.704 | 0.818 |
| + conservation | 0.870 | 0.703 | 0.836 |
| + ESM-2 | 0.889 | 0.760 | 0.848 |
| + AlphaMissense (11 features) | 0.906 | 0.785 | 0.863 |

### 7.4 Classical tools can degrade to chance on disagreement

On the 446 variants where REVEL and CADD disagree, REVEL's discrimination collapsed to 0.494—indistinguishable from chance—while CADD (0.764), SIFT (0.814), ESM-2 (0.793), and AlphaMissense (0.809) remained informative. The meta-classifier was the most robust configuration on this subset (0.863). This pattern indicates that predictor agreement, not any single tool, carries the reliable signal, and that reliance on a single classical predictor is least safe precisely where tools conflict.

### 7.5 Feature ablation

The cumulative ablation (Table 5) shows that conservation added negligibly (0.874 to 0.870 overall), consistent with its signal already being captured by CADD. ESM-2 produced the largest gain among the requested additions, raising VUS discrimination from 0.703 to 0.760. AlphaMissense produced the final increment to 0.906 overall and 0.863 on disagreement. The trajectory confirms that the improvement is driven by contemporary predictors rather than by ensembling additional classical or conservation features.

### 7.6 VUS reclassification output

Applying the calibrated seven-feature model to all 1,904 VUS yielded the tier distribution in Table 6: 768 variants received confident calls ($\hat{p} \geq 0.90$ or $\hat{p} \leq 0.10$), while 219 remained in the uncertain band. Of the VUS, 371 overlapped SGE measurements and 300 had binary functional labels; on these, model and assay agreed for 184 of 300 variants (61.3%). Calibrated probabilities for all VUS are released with the associated predictor scores.

**Table 6. Reclassification tiers for 1,904 *BRCA1* VUS (calibrated seven-feature model).**

| Tier | Count |
|---|---:|
| Likely pathogenic (lean) | 128 |
| Pathogenic supporting | 181 |
| Uncertain | 219 |
| Benign supporting | 736 |
| Likely benign (lean) | 640 |

## 8. Discussion

The central practical message is that the evaluation regime, not merely the model, determines the reported quality of computational variant evidence. A meta-classifier that appears near-perfect under ClinVar cross-validation performs at AUROC 0.87 overall and 0.70–0.80 on VUS when tested against an independent functional assay. Because VUS are the variants for which predictions are actually consulted, the functional estimate—not the circular one—should inform how much weight computational evidence receives.

A second message concerns which predictors to trust. Contemporary deep-learning predictors outperformed the classical tools on functionally validated VUS by a clear margin, and a single modern predictor was competitive with an eleven-feature ensemble. For deployment, this favors adopting strong modern predictors over accumulating and ensembling legacy scores; the marginal benefit of ensembling must be weighed against its added complexity and maintenance cost. Calibration and abstention are the components that most directly support clinical use: a calibrated probability can be mapped to ACMG supporting evidence, and an explicit uncertain tier prevents overcommitment on genuinely ambiguous variants.

The disagreement analysis has an operational implication. Because a leading classical predictor degraded to chance exactly where predictors conflict, interpretation workflows should treat predictor discordance as a signal to down-weight computational evidence or to seek orthogonal data, rather than defaulting to any single tool.

In terms of scalability and generalization, the pipeline relies entirely on public APIs and downloadable resources and is organized as independent, inspectable stages. The same design transfers to any gene with an available multiplexed functional assay, subject to the caveats below.

## 9. Limitations

This study examines a single gene, *BRCA1*, and its conclusions may not transfer to genes with different functional architectures or assay designs. The high-confidence training set is small (359 variants), which constrains model complexity and widens uncertainty on the circular estimates. The SGE assay, although independent of ClinVar, is itself a proxy for clinical pathogenicity: it measures cellular function in a haploid cell line and may not capture all disease mechanisms, and we excluded intermediate-class variants from binary evaluation. Coordinate mapping via the REVEL dual-coordinate table restricted the functionally evaluable set to positions represented in that resource. We did not include BayesDel, substituting AlphaMissense, which was the strongest single predictor observed. Finally, the population-maximum allele frequency was computed from available population subgroups rather than from a filtering-allele-frequency estimator, which may affect the frequency-based features for rare variants. [TODO: confirm whether any additional predictor versions or thresholds require reporting.]

## 10. Future Work

Several extensions follow directly. The pipeline can be applied to additional clinically important genes with multiplexed functional data, such as *TP53*, *PTEN*, and *MSH2*, to test generalization. The functional ground truth can be broadened by incorporating additional assays and by modeling the intermediate class explicitly rather than discarding it. Feature integration could add splicing-aware predictors for variants near exon boundaries. Prospective comparison against ClinGen expert-panel reclassifications would test whether model-prioritized VUS are subsequently resolved in the predicted direction. Finally, richer uncertainty quantification—beyond a single calibrated probability—could better express confidence on the variants that remain in the uncertain tier.

## 11. Conclusion

We evaluated computational predictors for *BRCA1* missense VUS against an orthogonal functional ground truth and found that conventional ClinVar-based evaluation substantially overstates performance. On functionally validated variants, and especially on VUS, modern deep-learning predictors outperformed classical tools, while ensembling them added little beyond the best single predictor. A leading classical tool degraded to chance on variants where predictors disagreed. We release calibrated, abstention-aware probabilities for 1,904 VUS. The results support functional grounding, calibration, and the adoption of contemporary predictors as the priorities for computational evidence in variant interpretation.

## References

Adzhubei, I. A., et al. (2010). A method and server for predicting damaging missense mutations (PolyPhen-2). *Nature Methods*.

Chen, S., et al. (2024). A genomic mutational constraint map using variation in 76,156 human genomes (gnomAD v4). *Nature*.

Cheng, J., et al. (2023). Accurate proteome-wide missense variant effect prediction with AlphaMissense. *Science*.

Findlay, G. M., et al. (2018). Accurate classification of BRCA1 variants with saturation genome editing. *Nature*.

Grimm, D. G., et al. (2015). The evaluation of tools used to predict the impact of missense variants is hindered by two types of circularity. *Human Mutation*.

Ioannidis, N. M., et al. (2016). REVEL: an ensemble method for predicting the pathogenicity of rare missense variants. *American Journal of Human Genetics*.

Landrum, M. J., et al. (2018). ClinVar: improving access to variant interpretations and supporting evidence. *Nucleic Acids Research*.

Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2). *Science*.

McLaren, W., et al. (2016). The Ensembl Variant Effect Predictor. *Genome Biology*.

Ng, P. C., and Henikoff, S. (2003). SIFT: predicting amino acid changes that affect protein function. *Nucleic Acids Research*.

Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*.

Pejaver, V., et al. (2022). Calibration of computational tools for missense variant pathogenicity classification and ClinGen recommendations for PP3/BP4 criteria. *American Journal of Human Genetics*.

Rentzsch, P., et al. (2019). CADD: predicting the deleteriousness of variants throughout the human genome. *Genome Medicine*.

Richards, S., et al. (2015). Standards and guidelines for the interpretation of sequence variants: ACMG/AMP recommendations. *Genetics in Medicine*.

[Citation Needed: verify complete bibliographic details—volume, issue, and page numbers—for all references prior to submission.]
