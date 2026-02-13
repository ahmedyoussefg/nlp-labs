# Lab 03 — Machine Translation (French → English)

## Overview

This notebook presents two approaches to neural machine translation (French → English): a Transformer implemented in PyTorch and an RNN-based sequence-to-sequence model with attention. Both approaches include training and evaluation using BLEU.

## Contents

| File | Description |
|------|-------------|
| `NLP-Lab3.ipynb` | Notebook with both architectures, training, and evaluation |

## Part 1: Transformer-Based Translation

- **Dataset:** Parallel French-English corpus (tokenized with HuggingFace `AutoTokenizer`)
- **Architecture (from scratch in PyTorch):**
  - Multi-Head Self-Attention
  - Positional Encoding (sinusoidal)
  - Encoder-Decoder architecture with cross-attention
  - Layer normalization and residual connections
- **Training:** Custom training loop with checkpointing
- **Decoding:** Beam Search with configurable beam width
- **Evaluation:** BLEU score on held-out test set
- **Attention Visualization:** Cross-attention, encoder self-attention, and decoder causal-masked self-attention heatmaps
- **Hyperparameter Experiments:**
  - Baseline: `d_model=32, d_ff=128, lr=1e-3, dropout=0.1, epochs=10`
  - Variation: `d_model=64, d_ff=256, lr=5e-4, dropout=0.25, epochs=40`
  - Justification for each change provided with analysis

### Key Design Decisions
- Maintained the $d_{ff} \approx 4 \times d_{model}$ ratio
- Increased dropout to combat overfitting on small dataset (~2,000 sentences)
- Lowered learning rate with larger model to ensure stable convergence

## 🧪 Part 2: RNN-Based Seq2Seq with Attention

- **Encoder:** Bidirectional LSTM (captures forward + backward context)
- **Decoder:** Unidirectional LSTM with **Bahdanau (Additive) Attention**
- **Training Features:**
  - Label smoothing for better generalization
  - Gradient clipping to prevent exploding gradients
  - Learning rate scheduling with linear warmup
  - Early stopping and checkpoint saving
  - Teacher forcing with **scheduled sampling** (ratio decays over epochs)
- **Decoding:** Beam Search with length normalization penalty
- **Evaluation:** BLEU-4 score, attention heatmap visualization
- **Live Demo:** Interactive French → English translation console

### Comparison

Both architectures are evaluated on the same test set, allowing direct comparison of:
- Translation quality (BLEU scores)
- Attention patterns
- Training dynamics

## 🛠️ Technologies

- Python, PyTorch, HuggingFace Transformers & Tokenizers, NLTK (BLEU), Matplotlib, Seaborn, Google Colab
