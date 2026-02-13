# Lab 02 — Word2Vec (SGNS) & Neural Sequence Tagging (NER)

## Overview

This notebook implements Word2Vec (skip-gram with negative sampling) and applies the trained embeddings to a sequence tagging task (NER). Implementation and training use PyTorch.

## Contents

| File | Description |
|------|-------------|
| `NLP-Lab2.ipynb` | Notebook with code, training loops, and evaluations |

## Part 1: Word2Vec — Skip-Gram with Negative Sampling (SGNS)

- **Dataset:** CoNLL-2003 NER dataset from HuggingFace
- **Preprocessing:** Lowercasing, punctuation removal, vocabulary building with `<UNK>` token
- **Implementation:**
  - Skip-gram pair generation with configurable window size (default: 5)
  - Negative sampling using smoothed unigram distribution: $P(w) \propto \text{Count}(w)^{0.75}$
  - Custom `SkipGramNegativeSampling` model class in PyTorch
  - SGNS loss function: $\mathcal{L} = -\left(\log\sigma(\mathbf{v}_t^\top \mathbf{u}_c) + \sum_{k=1}^K \log\sigma(-\mathbf{v}_t^\top \mathbf{u}_k)\right)$
  - Training with `SparseAdam` optimizer
- **Outputs:** Target (V) and Context (U) embedding matrices saved for downstream tasks

## 🧪 Part 2: Neural Sequence Tagging (NER)

### 2.1 Feed-Forward Neural Network (FFNN)

- **Architecture:** Word embeddings → Hidden layers → Softmax output over NER tags
- **Two approaches:**
  - **Single-word embedding** as input
  - **Window-based embedding** — concatenation of surrounding word embeddings for context
- **Hyperparameter tuning:** Grid search over learning rate, hidden dimension, and window size
- **Best config found:** `LR=0.001, Hidden=256, Window=1`

### 2.2 Recurrent Neural Networks (Bonus)

- RNN/LSTM-based sequence tagging for capturing long-range dependencies
- Comparison with the FFNN approach

### Key Concepts
- Dense word representations vs. sparse one-hot encodings
- Context window approach for capturing local word relationships
- NER tag classification (PER, ORG, LOC, MISC, O)

## 🛠️ Technologies

- Python, PyTorch, NumPy, HuggingFace Datasets, Matplotlib, Google Colab
