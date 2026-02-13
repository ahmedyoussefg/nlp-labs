# Natural Language Processing

This repository contains four hands-on NLP lab notebooks with implementations, experiments, and analysis. Each lab is organized into its own folder with a short README describing the contents.

## Labs overview

| # | Lab | Topics | Key Models |
|---|-----|--------|------------|
| 1 | [N-Gram & Text Classification](Lab01-NGram-and-Text-Classification/) | N-gram LM, Perplexity, TF-IDF, Emotion Recognition | Logistic Regression (scratch), Naive Bayes, sklearn baselines |
| 2 | [Word2Vec & Sequence Tagging](Lab02-Word2Vec-and-Sequence-Tagging/) | Word Embeddings, Skip-Gram, NER | Word2Vec (SGNS), FFNN, RNN |
| 3 | [Machine Translation](Lab03-Machine-Translation/) | Seq2Seq, Attention, Translation (FR→EN) | Transformer (scratch), BiLSTM + Bahdanau Attention |
| 4 | [LLM Fine-Tuning](Lab04-LLM-Fine-Tuning/) | FFT, QLoRA, SFT, DPO, Safety Alignment | XLM-RoBERTa, Qwen2-1.5B |

## Team members

These labs were completed by:

- [Ahmed Youssef](https://github.com/ahmedyoussefg)
- [Asser Ossama](https://github.com/asserelzeki6)
- [Mohamed Tarek](https://github.com/MohamedTarek26)

## Repository structure

```
├── README.md                                  # You are here
├── Lab01-NGram-and-Text-Classification/
│   ├── README.md                              # Lab description & results
│   └── NLP-Lab1.ipynb                         # Notebook
├── Lab02-Word2Vec-and-Sequence-Tagging/
│   ├── README.md
│   └── NLP-Lab2.ipynb
├── Lab03-Machine-Translation/
│   ├── README.md
│   └── NLP-Lab3.ipynb
└── Lab04-LLM-Fine-Tuning/
    ├── README.md
    └── NLP-Lab4.ipynb
```

## What's inside each lab

### Lab 01 — N-Gram Language Model & Text Classification
- Build N-gram language models (unigram, bigram, trigram) on Shakespeare corpus
- Implement Laplace smoothing and perplexity evaluation
- Emotion classification using TF-IDF features with **Logistic Regression from scratch** (mini-batch SGD, L2 regularization)
- Naive Bayes classifier and comparison with scikit-learn baselines
- Confusion matrix and evaluation metrics implemented from scratch

### Lab 02 — Word2Vec & Neural Sequence Tagging
- Implement **Word2Vec (Skip-Gram with Negative Sampling)** from scratch in PyTorch
- Train word embeddings on the CoNLL-2003 dataset
- Use trained embeddings for **Named Entity Recognition (NER)** using a feed-forward neural network
- Window-based embedding concatenation for capturing local context
- Hyperparameter tuning with grid search

### Lab 03 — Machine Translation (French → English)
- Build a full **Transformer from scratch** (multi-head attention, positional encoding, encoder-decoder)
- Implement an **RNN-based Seq2Seq with Bahdanau Attention** (BiLSTM encoder + attention decoder)
- Beam search decoding with length normalization
- BLEU score evaluation and attention visualization (cross-attention heatmaps)
- Comparative analysis of Transformer vs. RNN architectures

### Lab 04 — LLM Fine-Tuning & Safety Alignment
- **Full Fine-Tuning (FFT)** of XLM-RoBERTa as baseline
- **QLoRA SFT** of Qwen2-1.5B (4-bit quantization + LoRA adapters) for Python code generation
- **Direct Preference Optimization (DPO)** for safety alignment with systematic β hyperparameter study
- Multi-axis safety evaluation: hard safety, jailbreak resistance, capability retention
- Production vs. scientific training analysis (1-epoch vs. 3-epoch)

## Technologies & Libraries

| Category | Tools |
|----------|-------|
| **Frameworks** | PyTorch, HuggingFace Transformers, TRL, PEFT |
| **NLP Libraries** | NLTK, scikit-learn |
| **Data** | HuggingFace Datasets, NLTK Gutenberg Corpus |
| **Optimization** | BitsAndBytes (4-bit quantization), LoRA/QLoRA |
| **Tracking** | Weights & Biases |
| **Compute** | Google Colab, Kaggle (T4/P100 GPUs) |
| **Visualization** | Matplotlib, Seaborn |
