# 🤖 Advanced Project — NLP Pipeline with DistilBERT, GPT-2 & LangChain

> **ML Projects Portfolio** | ShadowFox Internship

A deep learning NLP pipeline showcasing transformer fine-tuning, creative text generation, and LLM prompt chaining — built with HuggingFace Transformers and LangChain.

---

## 📋 Overview

| Component | Model | Purpose |
|---|---|---|
| **Sentiment Classification** | `distilbert-base-uncased` | Binary sentiment on IMDB reviews |
| **Text Generation** | `gpt2` | Open-ended creative text completion |
| **LLM Chaining** | GPT-2 + LangChain | Prompt-templated Q&A |

---

## 🔍 Pipeline Steps

```
IMDB Dataset ──► Tokenise (DistilBERT, max_len=128)
             ──► Fine-tune (2 epochs, AdamW, lr=2e-5)
             ──► Evaluate (Accuracy, F1, Precision, Recall)
             ──► Plot Training Loss
             ──► Sentiment Inference on Custom Examples
             ──► GPT-2 Text Generation
             ──► LangChain Prompt Chaining
             ──► Research Discussion Questions
```

---

## 📊 Evaluation Metrics (expected)

| Metric | Value |
|---|---|
| **Accuracy** | ~89–92% |
| **F1 Score** | ~89–91% |
| **Precision** | ~88–92% |
| **Recall** | ~88–91% |

> *Results are approximate and depend on hardware (GPU vs. CPU) and epoch count.*

---

## 🚀 Usage

```bash
# Navigate to the project directory
cd 03_advanced

# Run the full pipeline
python nlp_pipeline.py
```

> ⚠️ First run will download DistilBERT and GPT-2 weights (~500 MB). A GPU is recommended but not required.

---

## 🧠 Architecture Highlights

### DistilBERT Fine-tuning
- Pre-trained on English Wikipedia + BookCorpus
- Fine-tuned for 2 epochs on 2,000 IMDB examples
- Classification head: linear layer (hidden → 2 logits)
- Optimiser: AdamW with `lr=2e-5`

### GPT-2 Text Generation
- Causal language model — auto-regressive token prediction
- Generates up to 100 tokens per prompt
- Configured with `pad_token = eos_token` to avoid padding warnings

### LangChain Integration
- `HuggingFacePipeline` wraps the GPT-2 text-generation pipeline
- `PromptTemplate` adds structured framing before the user query
- `LLMChain` orchestrates prompt → LLM → response

---

## 📦 Key Dependencies

```
torch, transformers, datasets, tqdm, scikit-learn, matplotlib
langchain, langchain-community
```

---

## 🔬 Research Discussion Questions

1. How well does DistilBERT capture sentiment context compared to GPT-2 in free text?
2. Does GPT-2 demonstrate creativity at the cost of factual consistency?
3. How does fine-tuning impact classification accuracy vs. using a pre-trained model only?
4. What are the trade-offs between model interpretability and task performance?
