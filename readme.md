# SemEval-2026 Task 3 (DimASTE): Retrieval-Augmented LoRA Fine-Tuning with Qwen2.5-14B

This repository contains our system for **SemEval-2026 Task 3 (DimASTE Subtask 2)**, which focuses on extracting sentiment triplets *(Aspect, Opinion, Valence-Arousal)* from multilingual text.

Our approach combines:

* **Parameter-Efficient Fine-Tuning (LoRA)**
* **Retrieval-Augmented Prompting (semantic similarity)**
* **Qwen2.5-14B-Instruct**

---

## 🚀 Overview

The pipeline consists of three main stages:

1. **Semantic Index Construction**
2. **LoRA Fine-Tuning (per language-domain)**
3. **Retrieval-Augmented Inference**

---

## 📂 Project Structure

```
.
├── data/
│   ├── train/
│   ├── dev/
│   └── test/
│
├── src/
│   ├── train_lora.py
│   ├── build_semantic_index.py
│   ├── qwen14b_f_pre_sh.py
│   └── evaluate2.py
│
├── scripts/
│   ├── build_all_semantic_index.sh
│   ├── run_all_lora.sh
│   └── run_all_qwen14b_pre.sh
│
├── outputs/
│   ├── semantic_index/
│   ├── model/
│   └── preds/
│
└── README.md
```

---

## ⚙️ Requirements

### Environment Setup (Optional)

```bash
conda create -n dimaste python=3.10 -y
conda activate dimaste
```

### Install Dependencies

```bash
pip install -r requirements.txt
```


---

## 🧠 Method

### 1. Semantic Retrieval

We construct a semantic index using:

* `paraphrase-multilingual-mpnet-base-v2`
* cosine similarity for top-K retrieval

### 2. LoRA Fine-Tuning

We fine-tune **Qwen2.5-14B-Instruct** using:

* LoRA (r=16, α=32)
* 4-bit quantization (NF4)
* instruction tuning with structured JSON output

### 3. Retrieval-Augmented Inference

At inference time:

* Retrieve top-K similar samples
* Inject them into prompt as demonstrations
* Generate structured triplet outputs

---

## 🏃 How to Run

### Step 1️⃣ Build Semantic Index

```bash
bash scripts/build_all_semantic_index.sh
```

---

### Step 2️⃣ Train Models (8 language-domain models)

```bash
bash scripts/run_all_lora.sh
```

---

### Step 3️⃣ Inference

```bash
bash scripts/run_all_qwen14b_pre.sh
```

---

### Step 4️⃣ Evaluation

```bash
export GOLD_PATH=data/dev/xxx_gold.jsonl
export PRED_PATH=outputs/preds/xxx.jsonl

python src/evaluate2.py
```

---

## 🌍 Supported Languages & Domains

| Language | Domain             |
| -------- | ------------------ |
| eng      | laptop, restaurant |
| zho      | laptop, restaurant |
| jpn      | hotel              |
| rus      | restaurant         |
| tat      | restaurant         |
| ukr      | restaurant         |

Each *(language, domain)* pair is trained as an independent model.

---

## 📊 Key Design Choices

* **Language-domain specific training** improves VA regression accuracy
* **Retrieval augmentation** stabilizes subjective VA predictions
* **Strict JSON output constraint** ensures evaluation consistency

---

## 📦 Outputs

* Semantic index: `outputs/semantic_index/*.pt`
* Trained LoRA adapters: `outputs/model/*`
* Predictions: `outputs/preds/*.jsonl`

---

## 📄 Code Availability

We will release our code and trained model weights at:

```
https://github.com/your-username/your-repo
```

---

## 📌 Notes

* All scripts should be executed from the project root directory.
* Ensure environment variables are correctly set in scripts.
* GPU with ≥24GB VRAM recommended (or multi-GPU setup).

---

## 🏆 Acknowledgements

* SemEval-2026 Task Organizers
* HuggingFace Transformers & PEFT
* Qwen Team (Alibaba)

---
