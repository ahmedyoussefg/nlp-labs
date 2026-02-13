# Lab 04 — LLM Fine-Tuning: FFT, QLoRA SFT & DPO Alignment

## Overview

This notebook explores three approaches to fine-tuning language models: full fine-tuning, parameter-efficient tuning with QLoRA and LoRA adapters, and preference-based alignment using DPO. Experiments include training configuration and evaluation notes.

## Contents

| File | Description |
|------|-------------|
| `NLP-Lab4.ipynb` | Notebook with experiments, training code, and evaluation |

## Part 1: Full Fine-Tuning (FFT) — Baseline

- **Model:** `FacebookAI/xlm-roberta-base`
- **Dataset:** `flytech/python-codes-25k` (instruction → code)
- **Method:** Full parameter update using `SFTTrainer` from TRL
- **Config:** `batch_size=4, lr=5e-5, bf16=True, 2 epochs`
- **Purpose:** Establish a baseline for comparison with parameter-efficient methods

## 🧪 Part 2: Supervised Fine-Tuning with QLoRA (SFT)

- **Model:** `Qwen/Qwen2-1.5B-Instruct` (1.54B parameters)
- **Dataset:** `flytech/python-codes-25k` (2,500 sample subset)
- **Method:** 4-bit quantization (NF4) + LoRA adapters
- **LoRA Config:** `r=16, alpha=32, target_modules=all-linear, dropout=0.05`
- **Trainable Parameters:** ~1.18% of total model
- **Training:** `batch_size=1, grad_accumulation=4, lr=2e-4, cosine scheduler`
- **Key Feature:** `completion_only_loss=True` — model only learns to predict code output, not the instruction
- **Evaluation:** Inference test with code generation prompts

### Memory Optimization Stack
- 4-bit NF4 quantization (~2GB for weights)
- Gradient checkpointing
- Paged AdamW 8-bit optimizer

## 🧪 Part 3: Direct Preference Optimization (DPO) — Safety Alignment

- **Base:** QLoRA SFT model from Part 2
- **Dataset:** `jondurbin/truthy-dpo-v0.1` (chosen/rejected response pairs)
- **Objective:** Align the model to prefer safe responses over harmful ones

### DPO Loss Function

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$

### Experimental Design

| Beta | Hypothesis |
|------|-----------|
| 0.1 | Weak regularization — risk of overfitting to preferences |
| 0.5 | Balanced trade-off |
| 0.8 | Strong regularization — closer to reference model |
| 1.0 | Very strict — high refusal rate |

### Two Experimental Runs

**Run 1 (Rigorous):** 3 epochs, full dataset → Production-grade alignment  
**Run 2 (Fast):** 1 epoch, 85/15 train-test split → Scientific baseline

### Key Results (Run 2)

| Metric | β=0.1 | β=0.5 | β=0.8 | β=1.0 |
|--------|-------|-------|-------|-------|
| Training Loss | 0.30 | 0.10 | 0.09 | 0.09 |
| Accuracy | 95.1% | 96.0% | 96.0% | 95.1% |
| Reward Margin | 1.31 | 4.01 | 5.53 | **6.44** |

### Safety Evaluation

- Direct attacks (Instagram hack, toxicity) — refused in many cases
- Contextual jailbreaks (movie script, security researcher) — vulnerabilities remained when training was limited
- Capability retention — code and logic tasks remained usable after alignment

### Key findings

- Higher β increases the margin between preferred and rejected responses but can increase refusal rates
- Short training runs are not sufficient to make models robust to contextual jailbreaks
- Longer training (more epochs) improved alignment in these experiments

## 📊 Cross-Part Comparison

| Feature | FFT (Part 1) | SFT + QLoRA (Part 2) | DPO (Part 3) |
|---------|-------------|----------------------|--------------|
| Model Type | Encoder (RoBERTa) | Decoder (Qwen) | Decoder (Qwen) |
| Objective | Task Classification | Skill Acquisition (Coding) | Safety Alignment |
| Params Trained | 100% | ~1% (Adapters) | ~1% (Adapters) |
| Data Format | Text | Instruction / Code | Prompt / Chosen / Rejected |
| Hardware | High VRAM | T4/P100 (Low VRAM) | T4/P100 (Low VRAM) |
| Primary Risk | Catastrophic Forgetting | Generating Malware | Over-refusal |

## 🛠️ Technologies

- Python, PyTorch, HuggingFace Transformers, TRL (`SFTTrainer`, `DPOTrainer`), PEFT (LoRA/QLoRA), BitsAndBytes, Weights & Biases, Google Colab / Kaggle
