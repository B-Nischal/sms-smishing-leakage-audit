# Auditing Data Leakage & Lightweight Structural-Semantic Models for SMS Spam and Smishing Detection

**Authors:** Nischal Bhattarai, Sarthak Parajuli  
**Department of Computer Science, University of South Dakota**

This repository contains the full experimental pipeline for our research paper auditing standard SMS spam benchmarks and evaluating lightweight, CPU-friendly models for spam and modern smishing detection.

---

## Why We Built This

Published benchmarks on the UCI SMS Spam Collection routinely report accuracies above 98.5%, but a closer look shows that much of that performance is inflated by hidden data leakage. When we reproduced the top pipeline from Şenol et al. (2026) — Bag-of-Words + QuantileTransformer + Logistic Regression — we matched their exact numbers (**0.9886 accuracy, 0.9559 F1**), and uncovered three methodological issues:

1. **Post-cleaning template leakage:** The raw UCI dataset has 403 exact duplicates. Replacing digits and URLs with placeholder tokens collapses near-duplicate spam campaigns into 477 exact duplicates. Under a standard 70/30 stratified split, **189 of 1,672 test messages (11.3%)** and **26.3% of test spam** appear verbatim in the training set.
2. **Omitted preprocessing runtime:** The reported "< 2 s on CPU" only timed `LogisticRegression.fit()` (0.81 s). Dense `QuantileTransformer.fit_transform` actually took **77.4 s** out of **78.5 s** total (98.7%). Swapping in a sparse `Binarizer` matches the exact same F1 while training ~700x faster (0.11 s).
3. **Underpowered significance testing:** A two-sided exact Wilcoxon test across 5 folds has a mathematical floor of `p = 0.0625`, meaning it can never reach `p < 0.05`.

---

## Our Approach

To measure real generalization without template overlap, we deduplicated the UCI corpus (5,171 unique messages), grouped near-duplicate campaigns via TF-IDF cosine similarity (`>= 0.85`, yielding 4,979 clusters), and built a fixed **60/20/20 `StratifiedGroupKFold` split** (3,105 train / 1,040 validation / 1,026 locked test).

Before destructive text cleaning, we extract 14 raw-text structural features and prune them via drop-one cross-validation to five high-signal features (**Meta5**):
- `cta_urgency_count`
- `has_url`
- `char_len`
- `excl_count`
- `digit_count`

We combine Meta5 with two lightweight, CPU-only tiers and benchmark them against classical baselines and a fine-tuned compact transformer (`prajjwal1/bert-tiny`):
- **Tier 1 (Fast):** Binarized BoW + Meta5 + Logistic Regression (6.9K params)
- **Tier 2 (Full):** Binarized BoW + Meta5 + frozen `all-MiniLM-L6-v2` embeddings + Logistic Regression

---

## Key Results

### 1. Locked UCI Holdout Benchmark (N = 1,026, Zero Template Overlap)

| Model | Params | F1 | PR-AUC | FP / FN | CPU Latency (ms/SMS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fair Baseline: BoW + Binarizer + LR | 6.9K | 0.9447 | 0.9799 | 0 / 13 | 0.022 |
| Paper Winner: BoW + Quantile + LR | 6.9K | 0.9447 | 0.9810 | 0 / 13 | 0.828 |
| TF-IDF (1,2) + Linear SVM | 10.0K | 0.9536 | 0.9823 | 0 / 11 | 0.027 |
| **Tier 1: BoW + Meta5 + LR (t=0.41)** | **6.9K** | **0.9540** | **0.9830** | **1 / 10** | **0.061** |
| **Tier 2: BoW + Meta5 + MiniLM (t=0.12)** | **22.7M** | **0.9590** | **0.9894** | **3 / 7** | **14.173** |
| **Fine-Tuned BERT-Tiny** | **4.39M** | **0.9633** | **0.9915** | **3 / 6** | **3.211** |

### 2. Zero-Shot 15-Year Temporal Drift (847 Unseen Mendeley Smishing Messages)

After removing the 85.8% overlap between the Mendeley SMS phishing dataset and UCI, we evaluated our UCI-trained models with **no retraining**:

| Model (Zero-Shot) | External F1 | Smishing Recall | FP / FN |
| :--- | :---: | :---: | :---: |
| Fair Baseline: BoW + Binarizer + LR | 0.8713 | 78.78% | 2 / 86 |
| **Tier 1: BoW + Meta5 + LR (t=0.41)** | **0.9709** | **96.33%** | **5 / 17** |
| **Tier 2: BoW + Meta5 + MiniLM (t=0.12)** | **0.9753** | **98.37%** | **10 / 9** |

### 3. Explainability & 2026 Reality Check
- **SHAP & Faithfulness:** Exact interventional SHAP shows Meta5 drives **61.9%** of Tier 2's log-odds attribution (`digit_count` and `cta_urgency_count` rank #1 and #2). Masking just the top two SHAP features drops mean spam probability from `0.949` to `0.368` (135.7x higher AOPC than random deletion).
- **Modern Transactional Ham Risk:** On a 30-message 2026 diagnostic probe (20 legitimate OTPs, bank alerts, and delivery texts + 10 modern smishing lures), Tier 1 and Tier 2 catch 80%–90% of modern smishing, but all 2011-trained models flag 35%–65% of legitimate automated alerts as spam. Modern deployment requires calibrating on contemporary transactional ham.

---

## Repository Structure

The experiments are organized as sequential Google Colab notebooks (Stages 1–9):
- **Stage 1–2:** UCI data loading, exact reproduction of Şenol et al. (2026), and runtime profiling
- **Stage 3:** Deduplication, TF-IDF cosine template clustering, and leakage-free 60/20/20 splits
- **Stage 4:** Raw-text structural meta-feature extraction (Meta14) and frozen MiniLM embeddings
- **Stage 5:** Modality ablations, drop-one feature pruning (Meta5), and OOF threshold tuning
- **Stage 6:** Exact interventional SHAP explainability and perturbation faithfulness (AOPC)
- **Stage 7:** Locked holdout test evaluation, bootstrap CIs, McNemar tests, and latency profiling
- **Stage 8:** Zero-shot external drift (Mendeley smishing) and 2026 transactional-ham probe
- **Stage 9:** Fine-tuned `prajjwal1/bert-tiny` comparison and Pareto efficiency analysis

---

## Datasets
- **UCI SMS Spam Collection:** Almeida et al. (2011)
- **Mendeley SMS Phishing Dataset (`Dataset_5971.csv`):** Mishra & Soni (2022)
