# Lab 01 — N-Gram Language Model & Text Classification

## Overview

This notebook implements two foundational NLP tasks: n-gram language modeling and text classification. The notebook includes data preprocessing, model implementations, and evaluation.

## Contents

| File | Description |
|------|-------------|
| `NLP-Lab1.ipynb` | Notebook with code, experiments, and analysis |

## Part 1: N-Gram Language Model

- **Dataset:** Shakespeare plays from the NLTK Gutenberg corpus (Julius Caesar & Macbeth for training, Hamlet for testing)
- **Preprocessing:** Lowercasing, regex cleaning, tokenization, optional stopword removal & lemmatization
- **Implementation:**
  - N-gram generation and counting (unigram, bigram, trigram)
  - Probability estimation with **Laplace (Add-1) Smoothing**
  - **Perplexity** evaluation on held-out test data
  - **Text generation** using the trained language model

### Key Concepts
- Conditional probability: $P(w_n | w_1, \dots, w_{n-1})$
- Perplexity: $PP(W) = P(w_1 w_2 \dots w_N)^{-1/N}$
- Laplace smoothing to handle unseen n-grams

## 🧪 Part 2: Text Classification (Emotion Recognition)

- **Dataset:** Emotion Recognition dataset from HuggingFace (`avsolatorio/mteb-emotion-avs_triplets`)
- **Feature Extraction:** TF-IDF vectorization (with and without stopwords)
- **Models Implemented:**
  - **Logistic Regression from Scratch** — Mini-batch gradient descent with L2 regularization, softmax output, and cross-entropy loss
  - **Naive Bayes from Scratch**
  - **Scikit-learn baselines** — `LogisticRegression`, `SGDClassifier`
- **Evaluation Metrics (from scratch):**
  - Confusion matrix
  - Precision, Recall, F1-Score (per-class and macro-averaged)
  - Comparison with scikit-learn metrics

### Key Results

| Model | Accuracy (no stopwords) |
|-------|------------------------|
| LogisticRegression (sklearn) | **70.37%** |
| SGDClassifier (sklearn) | **70.28%** |
| Scratch LR (best config) | 57.75% |

### Key Findings
- Removing stopwords consistently improved performance across all models
- Scikit-learn models outperform scratch implementations due to optimized solvers, adaptive learning rates, and numerical stability
- The scratch implementation is most analogous to `SGDClassifier` with `loss='log_loss'`

## Technologies

- Python, NumPy, NLTK, scikit-learn, Matplotlib, Seaborn, Pandas
